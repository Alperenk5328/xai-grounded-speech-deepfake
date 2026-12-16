"""PartialSpoof dataset, protocol, VAD timestamp, and XAI/SHAP evidence loader.

Enforces speaker-disjoint official CM protocols:
  database/protocols/PartialSpoof_LA_cm_protocols/PartialSpoof.LA.cm.{train,dev,eval}.trl.txt
Label convention (consistent across repository):
  0 = Fake / Spoof (CON_*)
  1 = Real / Bonafide (LA_*)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import wave
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class UtteranceRecord:
    utt_id: str
    speaker_id: str
    system_id: str
    label: int  # 0 = spoof (fake), 1 = bonafide (real)
    wav_path: Path


def load_waveform_16k_mono(
    wav_path: Path,
    target_sr: int = 16000,
    max_sec: Optional[float] = 6.0,
    normalize: bool = True,
) -> torch.Tensor:
    """Load audio as 1D float32 tensor [T_wav] at 16 kHz mono (Windows-safe via soundfile or stdlib wave)."""
    try:
        import soundfile as sf
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
    except ImportError:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            data = pcm.reshape(-1, n_ch).mean(axis=1) if n_ch > 1 else pcm
    wav = torch.from_numpy(data)

    if sr != target_sr:
        import torchaudio.functional as AF
        wav = AF.resample(wav, orig_freq=sr, new_freq=target_sr)

    if max_sec is not None and max_sec > 0:
        max_samples = int(target_sr * max_sec)
        if wav.numel() > max_samples:
            wav = wav[:max_samples]

    if normalize and wav.numel() > 1:
        wav = F.layer_norm(wav, wav.shape)
    return wav


def parse_cm_protocol(
    database_root: Path,
    split: str,
    require_audio_exists: bool = True,
    max_samples: Optional[int] = None,
    balanced_subset: bool = True,
    seed: int = 42,
) -> List[UtteranceRecord]:
    """Parse PartialSpoof.LA.cm.{train,dev,eval}.trl.txt in speaker-disjoint protocol."""
    assert split in ("train", "dev", "eval"), f"Invalid split: {split}"
    proto_path = (
        database_root
        / "protocols"
        / "PartialSpoof_LA_cm_protocols"
        / f"PartialSpoof.LA.cm.{split}.trl.txt"
    )
    wav_dir = database_root / split / "con_wav"

    records: List[UtteranceRecord] = []
    if proto_path.exists():
        with open(proto_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                spk_id, utt_id, _, sys_id, key = parts[:5]
                label = 0 if key.lower() == "spoof" else 1
                wav_path = wav_dir / f"{utt_id}.wav"
                if require_audio_exists and not wav_path.exists():
                    continue
                records.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        speaker_id=spk_id,
                        system_id=sys_id,
                        label=label,
                        wav_path=wav_path,
                    )
                )
    elif wav_dir.exists():
        # Fallback directory scan if protocol file is absent
        for wav_path in sorted(wav_dir.glob("*.wav")):
            if wav_path.name.startswith("._"):
                continue
            utt_id = wav_path.stem
            if "CON" in utt_id:
                label, sys_id = 0, "CON"
            elif "LA" in utt_id:
                label, sys_id = 1, "-"
            else:
                continue
            records.append(
                UtteranceRecord(
                    utt_id=utt_id,
                    speaker_id="UNKNOWN",
                    system_id=sys_id,
                    label=label,
                    wav_path=wav_path,
                )
            )

    if max_samples is not None and len(records) > max_samples:
        rng = np.random.default_rng(seed)
        if balanced_subset:
            spoofs = [r for r in records if r.label == 0]
            bonafides = [r for r in records if r.label == 1]
            half = max_samples // 2
            n_b = min(len(bonafides), half)
            n_s = min(len(spoofs), max_samples - n_b)
            idx_s = rng.choice(len(spoofs), size=n_s, replace=False) if n_s > 0 else []
            idx_b = rng.choice(len(bonafides), size=n_b, replace=False) if n_b > 0 else []
            sampled = [spoofs[i] for i in idx_s] + [bonafides[i] for i in idx_b]
            rng.shuffle(sampled)
            records = list(sampled)
        else:
            idx = rng.choice(len(records), size=max_samples, replace=False)
            records = [records[i] for i in sorted(idx)]

    return records


def load_spoof_intervals_from_vad(
    database_root: Path, split: str, utt_id: str, merge_gap_sec: float = 0.05
) -> List[Tuple[float, float]]:
    """Load ground-truth spoof intervals [(start_s, end_s), ...] from PartialSpoof v1.2 VAD files.

    In database/vad/{split}/{utt_id}.vad:
      <start_sec> <end_sec> <label>   where 0=spoof, 1=bonafide, 2=non-speech
    Adjacent spoof intervals separated only by tiny non-speech gaps (<= merge_gap_sec) are merged.
    """
    vad_path = database_root / "vad" / split / f"{utt_id}.vad"
    intervals: List[Tuple[float, float]] = []
    if vad_path.exists():
        with open(vad_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                st, et, lab = float(parts[0]), float(parts[1]), int(parts[2])
                if lab == 0 and et > st:
                    if intervals and (st - intervals[-1][1]) <= merge_gap_sec:
                        intervals[-1] = (intervals[-1][0], et)
                    else:
                        intervals.append((st, et))
        return intervals

    # Fallback: segment_labels/{split}_seglab_0.16.npy
    seglab_path = database_root / "segment_labels" / f"{split}_seglab_0.16.npy"
    if seglab_path.exists():
        seglab_dict = np.load(str(seglab_path), allow_pickle=True).item()
        if utt_id in seglab_dict:
            arr = seglab_dict[utt_id]
            res = 0.16
            in_spoof = False
            st = 0.0
            for idx, val in enumerate(arr):
                is_spoof = str(val) == "0"
                if is_spoof and not in_spoof:
                    st = idx * res
                    in_spoof = True
                elif not is_spoof and in_spoof:
                    intervals.append((st, idx * res))
                    in_spoof = False
            if in_spoof:
                intervals.append((st, len(arr) * res))
    return intervals


def load_reference_explanation(res_root: Path, split: str, utt_id: str) -> Optional[str]:
    """Load existing XAI-grounded target explanation from res/ for Stage 2/3 adapter alignment."""
    candidates = []
    if split == "train":
        candidates.append(res_root / "one_model_4XAI" / "train" / "one_model_4XAI" / f"{utt_id}.txt")
    elif split == "dev":
        candidates.append(res_root / "three_model_4XAI" / f"{utt_id}.txt")
        candidates.append(res_root / "one_model_4XAI" / "dev" / "one_model_3XAI" / f"{utt_id}.txt")
    elif split == "eval":
        candidates.append(res_root / "one_model_4XAI" / "test" / "one_model_4XAI" / f"{utt_id}.txt")
        candidates.append(res_root / "three_model_4XAI" / f"{utt_id}.txt")

    for path in candidates:
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text
    return None


def load_individual_xai_evidence(
    xai_text_root: Path, split: str, utt_id: str, foundation_models: Sequence[str] = ("wav2vec", "hubert", "wavlm")
) -> Dict[str, object]:
    """Load available IG, Saliency, LIME, and OpenSMILE SHAP text snippets for an utterance."""
    evidence: Dict[str, object] = {"xai": {}, "shap": None}
    for fm in foundation_models:
        fm_dict: Dict[str, str] = {}
        for method in ("IG", "saliency", "Saliency", "lime", "LIME"):
            p = xai_text_root / fm / split / method / f"{utt_id}.txt"
            if p.exists():
                key = method.upper() if method.upper() == "IG" else method.lower()
                fm_dict[key] = p.read_text(encoding="utf-8", errors="replace").strip()
        if fm_dict:
            evidence["xai"][fm] = fm_dict

    shap_path = xai_text_root / "opensmile" / split / "shap" / f"{utt_id}.txt"
    if shap_path.exists():
        evidence["shap"] = shap_path.read_text(encoding="utf-8", errors="replace").strip()
    return evidence


class PartialSpoofDataset(Dataset):
    """PyTorch Dataset yielding 16 kHz mono waveforms, labels, and utterance metadata."""

    def __init__(
        self,
        records: Sequence[UtteranceRecord],
        sample_rate: int = 16000,
        max_audio_sec: Optional[float] = 6.0,
    ) -> None:
        self.records = list(records)
        self.sample_rate = sample_rate
        self.max_audio_sec = max_audio_sec

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        wav = load_waveform_16k_mono(
            rec.wav_path, target_sr=self.sample_rate, max_sec=self.max_audio_sec
        )
        return {
            "utt_id": rec.utt_id,
            "speaker_id": rec.speaker_id,
            "system_id": rec.system_id,
            "label": rec.label,
            "waveform": wav,
            "duration_sec": float(wav.numel()) / float(self.sample_rate),
        }


def collate_waveforms(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Pad variable-length waveforms and construct sample-level attention_mask [B, T_max]."""
    lengths = [item["waveform"].numel() for item in batch]
    max_len = max(lengths)
    bsz = len(batch)

    padded = torch.zeros((bsz, max_len), dtype=torch.float32)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        wav = item["waveform"]
        n = wav.numel()
        padded[i, :n] = wav
        attention_mask[i, :n] = 1

    labels = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
    return {
        "utt_ids": [str(item["utt_id"]) for item in batch],
        "speaker_ids": [str(item["speaker_id"]) for item in batch],
        "system_ids": [str(item["system_id"]) for item in batch],
        "durations_sec": [float(item["duration_sec"]) for item in batch],
        "input_values": padded,
        "attention_mask": attention_mask,
        "labels": labels,
    }
