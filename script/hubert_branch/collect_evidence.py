"""3-Arm Evidence Collector & Self-Contained XAI / OpenSMILE SHAP Extractor (Windows-compatible).

Unifies evidence across the three arms of Figure 3:
  1. Arm 1 (Foundation Anti-Spoofing + IG / Saliency / LIME):
     - Reads existing XAI_text/{model}/{split}/{IG,saliency,lime}/{utt_id}.txt if available, OR
     - Computes Windows-native IG, Saliency, and Audio-LIME time/frequency attribution regions
       directly using Hugging Face anti-spoofing model ("DavidCombei/wavLM-base-Deepfake_V2") + Captum!
  2. Arm 2 (OpenSMILE eGeMAPSv02 + Permutation SHAP):
     - Reads existing XAI_text/opensmile/{split}/shap/{utt_id}.txt if available, OR
     - Extracts 88-dim eGeMAPSv02 functionals via opensmile, trains/loads the acoustic MLP,
       and runs Permutation SHAP to produce Top-3 acoustic feature contributions!
  3. Arm 3 (HuBERT Base SSL Metadata):
     - Reads ssl_metadata JSON produced by train_stage1_mlp.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients, Saliency
from sklearn.linear_model import LinearRegression
from tqdm import tqdm
from transformers import AutoModelForAudioClassification

from .config import ProjectConfig
from .dataset import (
    UtteranceRecord,
    load_individual_xai_evidence,
    load_reference_explanation,
    load_spoof_intervals_from_vad,
    load_waveform_16k_mono,
    parse_cm_protocol,
)


class _FoundationAntiSpoofWrapper(nn.Module):
    """Windows-native Foundation Anti-Spoofing wrapper (no fairseq required) for Captum IG/Saliency/LIME."""

    def __init__(self, model_name: str = "DavidCombei/wavLM-base-Deepfake_V2") -> None:
        super().__init__()
        self.model_name = model_name
        try:
            self.model = AutoModelForAudioClassification.from_pretrained(model_name, use_kernels=False)
        except TypeError:
            self.model = AutoModelForAudioClassification.from_pretrained(model_name)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values).logits


def _peak_tf_region_from_attr(
    attr_wav: torch.Tensor, sample_rate: int = 16000, window_sec: float = 0.5, freq_band_hz: float = 2000.0
) -> Tuple[Tuple[float, float], Tuple[int, int]]:
    """Find the single strongest [start-end] s and [low-high] Hz attribution region from STFT magnitude."""
    arr = attr_wav.squeeze().detach().float().cpu().numpy()
    dur_sec = len(arr) / float(sample_rate)
    stft_mag = np.abs(librosa.stft(arr, n_fft=1024, hop_length=512))  # [513, T_frames]
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=1024)
    times = librosa.frames_to_time(np.arange(stft_mag.shape[1]), sr=sample_rate, hop_length=512)

    # Peak time window
    time_energy = stft_mag.sum(axis=0)
    peak_t_idx = int(np.argmax(time_energy)) if len(time_energy) > 0 else 0
    center_t = float(times[peak_t_idx]) if len(times) > 0 else dur_sec * 0.5
    t_st = round(max(0.0, center_t - window_sec * 0.5), 2)
    t_et = round(min(dur_sec, t_st + window_sec), 2)
    if t_et <= t_st:
        t_et = round(t_st + 0.25, 2)

    # Peak frequency band within peak time slice
    t_mask = (times >= t_st) & (times <= t_et)
    sub_spec = stft_mag[:, t_mask] if np.any(t_mask) else stft_mag
    freq_energy = sub_spec.sum(axis=1)
    peak_f_idx = int(np.argmax(freq_energy))
    center_f = float(freqs[peak_f_idx])
    max_f = sample_rate // 2
    f_lo = int(max(0, round((center_f - freq_band_hz * 0.5) / 500.0) * 500))
    f_hi = int(min(max_f, f_lo + int(freq_band_hz)))
    if f_hi <= f_lo:
        f_hi = min(max_f, f_lo + 1000)
    return (t_st, t_et), (f_lo, f_hi)


def _compute_foundation_xai_on_the_fly(
    foundation_model: _FoundationAntiSpoofWrapper,
    wav_1d: torch.Tensor,
    target_class: int,
    device: torch.device,
    sample_rate: int = 16000,
) -> Dict[str, str]:
    """Compute IG, Saliency, and Audio-LIME structured text regions directly on Windows."""
    foundation_model.eval()
    x = wav_1d.unsqueeze(0).to(device).requires_grad_(True)
    dur_sec = wav_1d.numel() / float(sample_rate)

    # 1. Saliency
    sal = Saliency(foundation_model)
    attr_sal = sal.attribute(x, target=target_class, abs=True)
    sal_t, sal_f = _peak_tf_region_from_attr(attr_sal, sample_rate=sample_rate)

    # 2. Integrated Gradients (16 steps for fast 4GB VRAM execution)
    ig = IntegratedGradients(foundation_model)
    attr_ig = ig.attribute(x, target=target_class, n_steps=16, internal_batch_size=4)
    ig_t, ig_f = _peak_tf_region_from_attr(attr_ig, sample_rate=sample_rate)

    # 3. Audio LIME (24 time segments, 48 perturbations)
    wav_det = wav_1d.unsqueeze(0).to(device)
    n_seg, n_samp = 24, 48
    total_len = wav_det.shape[1]
    seg_len = max(1, total_len // n_seg)
    rng = np.random.default_rng(42)
    masks = rng.integers(0, 2, size=(n_samp, n_seg))
    masks[0, :] = 1  # Ensure non-singular

    probs_list: List[float] = []
    with torch.no_grad():
        for b_start in range(0, n_samp, 8):
            batch_masks = masks[b_start : b_start + 8]
            pert = []
            for m in batch_masks:
                tmp = wav_det.clone()
                for j in range(n_seg):
                    if m[j] == 0:
                        tmp[:, j * seg_len : min((j + 1) * seg_len, total_len)] = 0.0
                pert.append(tmp)
            batch_t = torch.cat(pert, dim=0)
            logits = foundation_model(batch_t)
            p = torch.softmax(logits, dim=-1)[:, target_class]
            probs_list.extend(p.float().cpu().tolist())

    reg = LinearRegression().fit(masks, np.asarray(probs_list))
    best_seg = int(np.argmax(reg.coef_))
    seg_dur = dur_sec / float(n_seg)
    l_st = round(best_seg * seg_dur, 2)
    l_et = round(min(dur_sec, (best_seg + 1) * seg_dur), 2)

    return {
        "IG": f"TIME_REGION: [{ig_t[0]}-{ig_t[1]}] seconds\nFREQUENCY_REGION: [{ig_f[0]}-{ig_f[1]}] Hz",
        "saliency": f"TIME_REGION: [{sal_t[0]}-{sal_t[1]}] seconds\nFREQUENCY_REGION: [{sal_f[0]}-{sal_f[1]}] Hz",
        "lime": f"TIME_REGION: [{l_st}-{l_et}] seconds",
    }


class _AcousticMLP(nn.Module):
    """88-dim OpenSMILE eGeMAPSv02 MLP matching script/predict/MLP_opensmile.py."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(88, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _prepare_opensmile_shap_pipeline(train_records: List[UtteranceRecord], max_fit: int = 300):
    """Fit a fast OpenSMILE eGeMAPSv02 MLP + Permutation SHAP explainer when precomputed SHAP files are absent."""
    import opensmile
    import shap

    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    feature_names = list(smile.feature_names)

    fit_recs = train_records[: min(len(train_records), max_fit)]
    feats_list, labels_list = [], []
    for r in tqdm(fit_recs, desc="Extracting OpenSMILE train baseline", leave=False):
        df = smile.process_file(str(r.wav_path))
        feats_list.append(df.values.squeeze().astype(np.float32))
        labels_list.append(r.label)

    x_raw = np.stack(feats_list, axis=0)
    y_arr = np.asarray(labels_list, dtype=np.int64)
    mean = x_raw.mean(axis=0)
    std = x_raw.std(axis=0) + 1e-6
    x_norm = (x_raw - mean) / std

    mlp = _AcousticMLP()
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    x_t = torch.tensor(x_norm, dtype=torch.float32)
    y_t = torch.tensor(y_arr, dtype=torch.long)

    mlp.train()
    for _ in range(25):
        opt.zero_grad()
        loss = crit(mlp(x_t), y_t)
        loss.backward()
        opt.step()
    mlp.eval()

    real_bg = x_norm[y_arr == 1][:30]
    if len(real_bg) < 5:
        real_bg = x_norm[:30]

    def predict_fake_logit(data_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = mlp(torch.tensor(data_np, dtype=torch.float32))
        return out[:, 0].numpy()

    explainer = shap.explainers.Permutation(predict_fake_logit, real_bg)
    return smile, feature_names, mean, std, explainer


def _compute_shap_text_single(smile, feature_names: List[str], mean: np.ndarray, std: np.ndarray, explainer, wav_path: Path) -> str:
    feat_raw = smile.process_file(str(wav_path)).values.squeeze().astype(np.float32)
    feat_norm = ((feat_raw - mean) / std).reshape(1, -1)
    shap_vals = explainer(feat_norm, max_evals=300).values[0]

    pos = [
        (feature_names[i], float(shap_vals[i]), float(feat_raw[i]))
        for i in range(len(feature_names))
        if shap_vals[i] > 0
    ]
    pos.sort(key=lambda item: item[1], reverse=True)
    top3 = pos[:3]
    if not top3:
        return "No positive contribution features found."
    lines = []
    for name, s_val, o_val in top3:
        lines.append(f"{name} (SHAP={s_val:+.4f}, PhysicalValue={o_val:.4f})")
    return "\n".join(lines)


def main() -> None:
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Collect 3-Arm XAI + SHAP + HuBERT SSL Evidence Bundle")
    parser.add_argument("--split", type=str, default="dev", choices=["train", "dev", "eval"])
    parser.add_argument("--ssl_metadata_json", type=str, required=True)
    parser.add_argument("--compute_missing_xai", action="store_true", help="Compute Foundation IG/Saliency/LIME & OpenSMILE SHAP on the fly if missing")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--only_with_reference", action="store_true", help="Keep only utterances that have a res/ reference explanation (for Stage 2/3 training)")
    parser.add_argument("--output_jsonl", type=str, default=None)
    args = parser.parse_args()

    cfg.ensure_dirs()
    ssl_meta_map: Dict[str, Dict[str, object]] = json.loads(
        Path(args.ssl_metadata_json).read_text(encoding="utf-8")
    )
    all_records = parse_cm_protocol(
        cfg.database_root, args.split, require_audio_exists=True, max_samples=None, seed=cfg.seed
    )
    records = [r for r in all_records if r.utt_id in ssl_meta_map]
    if args.only_with_reference:
        records = [r for r in records if load_reference_explanation(cfg.res_root, args.split, r.utt_id)]
    if args.max_samples is not None and len(records) > args.max_samples:
        # Prioritize spoof samples that also have VAD intervals for rich XAI evaluation, plus bonafide samples
        spoofs = [r for r in records if r.label == 0]
        bonas = [r for r in records if r.label == 1]
        n_b = min(len(bonas), max(2, args.max_samples // 4))
        n_s = min(len(spoofs), args.max_samples - n_b)
        records = spoofs[:n_s] + bonas[:n_b]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    foundation_model: Optional[_FoundationAntiSpoofWrapper] = None
    shap_tuple = None

    if args.compute_missing_xai:
        print("Initializing Windows-native Foundation XAI (WavLM Anti-Spoof) + OpenSMILE Permutation SHAP...")
        foundation_model = _FoundationAntiSpoofWrapper("DavidCombei/wavLM-base-Deepfake_V2").to(device)
        train_recs = parse_cm_protocol(cfg.database_root, "train", require_audio_exists=True, max_samples=300)
        if not train_recs:
            train_recs = records
        shap_tuple = _prepare_opensmile_shap_pipeline(train_recs, max_fit=250)

    out_path = (
        Path(args.output_jsonl)
        if args.output_jsonl
        else (cfg.output_root / "metadata" / f"evidence_{args.split}.jsonl")
    )

    count = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for rec in tqdm(records, desc=f"Collecting 3-Arm Evidence ({args.split})"):
            if rec.utt_id not in ssl_meta_map:
                continue
            ev = load_individual_xai_evidence(cfg.xai_text_root, args.split, rec.utt_id)
            xai_dict: Dict[str, Dict[str, str]] = ev["xai"]  # type: ignore[assignment]
            shap_txt: Optional[str] = ev["shap"]  # type: ignore[assignment]

            if args.compute_missing_xai:
                if not xai_dict and foundation_model is not None:
                    wav = load_waveform_16k_mono(rec.wav_path, target_sr=cfg.sample_rate, max_sec=cfg.max_audio_sec)
                    target_cls = int(ssl_meta_map[rec.utt_id].get("pred_class", 0))
                    xai_dict = {
                        "wavlm_antispoof": _compute_foundation_xai_on_the_fly(
                            foundation_model, wav, target_class=target_cls, device=device, sample_rate=cfg.sample_rate
                        )
                    }
                if not shap_txt and shap_tuple is not None:
                    smile, f_names, mean, std, explainer = shap_tuple
                    shap_txt = _compute_shap_text_single(smile, f_names, mean, std, explainer, rec.wav_path)

            gt_intervals = load_spoof_intervals_from_vad(cfg.database_root, args.split, rec.utt_id)
            ref_exp = load_reference_explanation(cfg.res_root, args.split, rec.utt_id)

            bundle = {
                "utt_id": rec.utt_id,
                "split": args.split,
                "wav_path": str(rec.wav_path),
                "true_label": rec.label,
                "gt_spoof_intervals": gt_intervals,
                "ssl_metadata": ssl_meta_map[rec.utt_id],
                "xai": xai_dict,
                "shap": shap_txt,
                "reference_explanation": ref_exp,
            }
            fout.write(json.dumps(bundle, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} unified 3-arm evidence records to {out_path}")


if __name__ == "__main__":
    main()
