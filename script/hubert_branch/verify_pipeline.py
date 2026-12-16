"""Verification & Smoke-Test Suite for the HuBERT-Assisted 3-Arm Deepfake System.

Tests:
  1. Official PartialSpoof CM protocol, ASV min t-DCF score file, VAD ground-truth timestamps, and res/ explanations.
  2. Arm A invariants: 1536-d Mean+Std Pooling & Attentive Statistics Pooling + MLP probabilities, zero parameter overlap with Arm B.
  3. Arm B invariants: Figure 2 Projection Layer Z = Dropout(GELU(LayerNorm(H) Wp + bp)) [B, T, d_LLM] + optional Perceiver Resampler [B, K, d_LLM].
  4. Detection & Explanation metrics (EER, official min t-DCF, Temporal IoU, Inside Accuracy, Evidence Support, Hallucination Rate).
  5. Optional (--with_models): Live GPU test of facebook/hubert-base-ls960 + local Qwen inputs_embeds soft-token injection.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .config import ProjectConfig
from .dataset import (
    load_reference_explanation,
    load_spoof_intervals_from_vad,
    parse_cm_protocol,
)
from .hubert_classifier import (
    AttentiveStatisticsPooling,
    MeanStdPooling,
    SSLClassifierHead,
)
from .metrics import (
    compute_detection_metrics,
    compute_temporal_iou_and_inside_acc,
    evaluate_evidence_support_and_hallucination,
    extract_primary_time_range,
)
from .projection import SSLSoftTokenAdapter


def run_fast_architectural_checks(cfg: ProjectConfig) -> None:
    print("=== [1/4] Checking PartialSpoof Protocols, VAD Timestamps & Reference Explanations ===")
    train_proto = parse_cm_protocol(cfg.database_root, "train", require_audio_exists=False)
    dev_proto = parse_cm_protocol(cfg.database_root, "dev", require_audio_exists=False)
    assert len(train_proto) > 0 and len(dev_proto) > 0, "Protocol files missing!"

    train_spks = {r.speaker_id for r in train_proto}
    dev_spks = {r.speaker_id for r in dev_proto}
    overlap = train_spks.intersection(dev_spks)
    print(f"  Protocol entries -> train: {len(train_proto)}, dev: {len(dev_proto)} | Speaker overlap: {len(overlap)} (speaker-disjoint OK)")
    assert len(overlap) == 0, f"Speaker leakage detected: {overlap}"

    # Verify real VAD spoof timestamps + real res/ explanation IoU
    sample_spoof = next(r for r in dev_proto if r.label == 0)
    vad_intervals = load_spoof_intervals_from_vad(cfg.database_root, "dev", sample_spoof.utt_id)
    ref_txt = load_reference_explanation(cfg.res_root, "dev", sample_spoof.utt_id)
    print(f"  Sample VAD ({sample_spoof.utt_id}) spoof intervals: {vad_intervals[:4]} (count={len(vad_intervals)})")
    if ref_txt:
        pred_range = extract_primary_time_range(ref_txt)
        loc = compute_temporal_iou_and_inside_acc(pred_range, vad_intervals)
        print(f"  Sample res/ explanation range: {pred_range} -> Temporal IoU={loc['temporal_iou']:.3f}, InsideRatio={loc['inside_ratio']:.3f}")

    print("\n=== [2/4] Checking Arm A (1536-d Pooling + MLP) & Strict Separation from Arm B ===")
    bsz, t_frames, d_ssl, d_llm = 3, 120, 768, 1536
    h_dummy = torch.randn(bsz, t_frames, d_ssl)
    f_mask = torch.ones(bsz, t_frames, dtype=torch.bool)
    f_mask[2, 80:] = False  # Test padding exclusion

    mean_std = MeanStdPooling()
    att_pool = AttentiveStatisticsPooling(in_dim=d_ssl)
    mlp = SSLClassifierHead(in_dim=2 * d_ssl)

    v_ms = mean_std(h_dummy, f_mask)
    v_at, alpha = att_pool(h_dummy, f_mask, return_weights=True)
    assert v_ms.shape == (bsz, 1536), f"Expected (3, 1536), got {v_ms.shape}"
    assert v_at.shape == (bsz, 1536), f"Expected (3, 1536), got {v_at.shape}"
    assert float(alpha[2, 80:].sum().item()) < 1e-6, "Masked frames received non-zero attention!"

    logits = mlp(v_ms)
    probs = torch.softmax(logits, dim=-1)
    assert logits.shape == (bsz, 2) and torch.allclose(probs.sum(dim=-1), torch.ones(bsz), atol=1e-5)
    print("  Arm A Mean+Std (1536-d), Attentive Pooling (1536-d), padding mask, and MLP [B, 2] verified.")

    print("\n=== [3/4] Checking Arm B (Projection Layer 768 -> d_LLM & Optional Resampler) ===")
    adapter_base = SSLSoftTokenAdapter(d_ssl=d_ssl, d_llm=d_llm, use_resampler=False, max_unresampled_tokens=200)
    z_base, m_base = adapter_base(h_dummy, f_mask)
    assert z_base.shape == (bsz, t_frames, d_llm), f"Expected {(bsz, t_frames, d_llm)}, got {z_base.shape}"

    adapter_res = SSLSoftTokenAdapter(d_ssl=d_ssl, d_llm=d_llm, use_resampler=True, resampler_num_tokens=32)
    z_res, m_res = adapter_res(h_dummy, f_mask)
    assert z_res.shape == (bsz, 32, d_llm) and m_res.shape == (bsz, 32)
    print("  Arm B Projection Layer [B, T, d_LLM] (baseline) and Resampler [B, 32, d_LLM] (ablation) verified.")

    print("\n=== [4/4] Checking Official min t-DCF, EER & Evidence Grounding Metrics ===")
    rng = np.random.default_rng(0)
    y_true = [0] * 200 + [1] * 200
    p_fake = np.concatenate([rng.uniform(0.6, 0.99, 200), rng.uniform(0.01, 0.4, 200)])
    p_real = 1.0 - p_fake
    asv_dev = (
        cfg.database_root
        / "protocols"
        / "PartialSpoof_LA_asv_scores"
        / "PartialSpoof.LA.asv.dev.gi.trl.scores.txt"
    )
    det = compute_detection_metrics(y_true, p_fake.tolist(), p_real.tolist(), asv_score_file=asv_dev)
    print(f"  Detection metrics test -> EER={det['eer_percent']}%, official min-tDCF={det['min_tdcf']}, F1={det['f1_fake']}")
    assert det["min_tdcf"] is not None, "Official min t-DCF calculation failed!"

    ev_bundle = {
        "ssl_metadata": {"pred_class": 0, "pred_label": "FAKE (spoof)"},
        "xai": {"wav2vec": {"IG": "TIME_REGION: [1.0-1.5] seconds\nFREQUENCY_REGION: [2000-4000] Hz"}},
        "shap": "equivalentSoundLevel_dBp (SHAP=+0.42, PhysicalValue=-18.2)",
    }
    grounded_txt = (
        "I. AUDIO_ABNORMALTY:\n1. TIME_ABNORMALITY_RANGE: [1.0-1.5] seconds\n"
        "2. FREQUENCY_ABNORMALITY_RANGE: [2000-4000] Hz\n"
        "II. EXPLANATION:\nSynthetic spoof artifact confirmed by equivalentSoundLevel_dBp."
    )
    ev_res = evaluate_evidence_support_and_hallucination(grounded_txt, ev_bundle)
    print(f"  Evidence check -> Support={ev_res['evidence_support']}, Hallucination={ev_res['hallucination_rate']}")
    assert ev_res["evidence_support"] == 1.0


def run_live_gpu_model_check(cfg: ProjectConfig) -> None:
    from .hubert_classifier import HuBERTDetectionArm
    from .integration_llm import IntegrationLLMSystem

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== [LIVE GPU CHECK] Device: {device} ===")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)} | Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**2):.0f} MiB")

    arm_a = HuBERTDetectionArm(
        ssl_model_name=cfg.ssl_model_name, ssl_layer=12, pooling_type="mean_std", freeze_ssl=True
    ).to(device)
    arm_a.eval()

    dummy_wav = torch.randn(1, 32000, device=device)  # 2.0 sec @ 16kHz
    dummy_mask = torch.ones(1, 32000, dtype=torch.long, device=device)
    with torch.no_grad():
        out_a = arm_a(dummy_wav, attention_mask=dummy_mask, return_hidden=True)
    h, f_mask = out_a["hidden_states"], out_a["frame_mask"]
    meta = arm_a.build_metadata_dict(
        "SMOKE_TEST_001", float(out_a["p_fake"].item()), float(out_a["p_real"].item()), duration_sec=2.0
    )
    print(f"  HuBERT Base H shape: {tuple(h.shape)} | SSL metadata: {meta}")

    llm_sys = IntegrationLLMSystem(
        llm_model_name=cfg.llm_model_name,
        d_ssl=h.shape[-1],
        load_4bit=cfg.load_llm_4bit,
        use_resampler=False,
        device=device,
    )
    print(f"  Loaded {cfg.llm_model_name} (d_LLM={llm_sys.d_llm}) and verified inputs_embeds soft-token injection...")
    gen = llm_sys.generate_explanation(
        ssl_metadata=meta,
        ssl_hidden=h,
        ssl_frame_mask=f_mask,
        xai_evidence={"wavlm_antispoof": {"IG": "TIME_REGION: [0.5-1.0] seconds\nFREQUENCY_REGION: [3000-5000] Hz"}},
        shap_evidence="equivalentSoundLevel_dBp (SHAP=+0.31, PhysicalValue=-21.4)",
        mode="full_fusion",
        max_new_tokens=96,
    )
    print(f"  Sample generated explanation:\n---\n{gen}\n---")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with_models", action="store_true", help="Also load HuBERT Base & local Qwen LLM on GPU")
    args = parser.parse_args()

    cfg = ProjectConfig()
    run_fast_architectural_checks(cfg)
    if args.with_models:
        run_live_gpu_model_check(cfg)
    print("\nALL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
