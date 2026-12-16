"""Unified Quantitative & Qualitative Evaluator (Figure 3 & Section 7).

Evaluates:
  1. Detection Performance (EER, official min t-DCF, ROC-AUC, F1, Precision, Recall, Accuracy)
  2. Explanation Quality on Spoof Utterances:
     - Temporal IoU against PartialSpoof VAD ground-truth spoof timestamps
     - Inside Accuracy (containment ratio & binary >=50% hit rate, Paper 5.10)
     - Evidence Support & Hallucination Rate (claim verification against XAI + SHAP + SSL metadata)
     - Faithfulness (audio deletion confidence drop Delta P(fake) when masking predicted [start-end] s)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

from .config import ProjectConfig
from .dataset import load_waveform_16k_mono
from .hubert_classifier import HuBERTDetectionArm
from .metrics import (
    compute_detection_metrics,
    compute_temporal_iou_and_inside_acc,
    evaluate_evidence_support_and_hallucination,
    extract_primary_time_range,
)


@torch.no_grad()
def compute_audio_deletion_faithfulness(
    arm_a_model: HuBERTDetectionArm,
    wav_path: Path,
    pred_range: Optional[tuple[float, float]],
    device: torch.device,
    sample_rate: int = 16000,
    max_sec: float = 6.0,
) -> Optional[float]:
    """Measure Delta P(fake) = P_orig(fake) - P_masked(fake) when zeroing out predicted anomaly interval."""
    if pred_range is None or not wav_path.exists():
        return None

    wav = load_waveform_16k_mono(wav_path, target_sr=sample_rate, max_sec=max_sec)
    st_idx = max(0, int(pred_range[0] * sample_rate))
    et_idx = min(wav.numel(), int(pred_range[1] * sample_rate))
    if et_idx <= st_idx:
        return None

    wav_orig = wav.unsqueeze(0).to(device)
    wav_masked = wav_orig.clone()
    wav_masked[:, st_idx:et_idx] = 0.0
    attn = torch.ones_like(wav_orig, dtype=torch.long)

    p_orig = float(arm_a_model(wav_orig, attention_mask=attn)["p_fake"].item())
    p_mask = float(arm_a_model(wav_masked, attention_mask=attn)["p_fake"].item())
    return p_orig - p_mask


def main() -> None:
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Evaluate Detection & Explanation Metrics (Section 7)")
    parser.add_argument("--exp_name", type=str, required=True)
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "eval", "train"])
    parser.add_argument("--ssl_metadata_json", type=str, default=None)
    parser.add_argument("--generated_jsonl", type=str, default=None)
    parser.add_argument("--stage1_ckpt", type=str, default=None, help="Optional Arm A checkpoint for Faithfulness deletion test")
    args = parser.parse_args()

    cfg.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary: Dict[str, object] = {"exp_name": args.exp_name, "split": args.split}

    # 1. Detection Evaluation
    if args.ssl_metadata_json and Path(args.ssl_metadata_json).exists():
        meta_map: Dict[str, Dict[str, object]] = json.loads(
            Path(args.ssl_metadata_json).read_text(encoding="utf-8")
        )
        y_true, p_fake, p_real = [], [], []
        for item in meta_map.values():
            if "true_label" in item:
                y_true.append(int(item["true_label"]))  # type: ignore[arg-type]
                p_fake.append(float(item["p_fake"]))  # type: ignore[arg-type]
                p_real.append(float(item["p_real"]))  # type: ignore[arg-type]

        asv_file = None
        if args.split in ("dev", "eval"):
            asv_file = (
                cfg.database_root
                / "protocols"
                / "PartialSpoof_LA_asv_scores"
                / f"PartialSpoof.LA.asv.{args.split}.gi.trl.scores.txt"
            )
        det_metrics = compute_detection_metrics(y_true, p_fake, p_real, asv_score_file=asv_file)
        summary["detection_metrics"] = det_metrics
        print(f"[{args.exp_name}] Detection ({args.split}): EER={det_metrics['eer_percent']}% | min-tDCF={det_metrics['min_tdcf']} | F1={det_metrics['f1_fake']}")

    # 2. Explanation Evaluation
    if args.generated_jsonl and Path(args.generated_jsonl).exists():
        arm_a_model: Optional[HuBERTDetectionArm] = None
        if args.stage1_ckpt and Path(args.stage1_ckpt).exists():
            ck = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
            arm_a_model = HuBERTDetectionArm(
                ssl_model_name=ck["ssl_model"],
                ssl_layer=ck["ssl_layer"],
                pooling_type=ck["pooling"],
                freeze_ssl=True,
            ).to(device)
            arm_a_model.pooling.load_state_dict(ck["pooling_state"])
            arm_a_model.mlp.load_state_dict(ck["mlp_state"])
            if ck.get("backbone_state") is not None:
                arm_a_model.backbone.load_state_dict(ck["backbone_state"])
            arm_a_model.eval()

        ious, inside_ratios, inside_hits = [], [], []
        supports, hallucinations = [], []
        faith_drops = []
        parsed_time_count = 0
        total_gen = 0

        with open(args.generated_jsonl, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        for ln in tqdm(lines, desc="Evaluating Explanations"):
            rec = json.loads(ln)
            total_gen += 1
            gen_txt = str(rec.get("generated_explanation", ""))
            pred_t = extract_primary_time_range(gen_txt)
            if pred_t is not None:
                parsed_time_count += 1

            # Ground-truth temporal localization on spoof samples
            gt_intervals = [tuple(iv) for iv in rec.get("gt_spoof_intervals", [])]
            if int(rec.get("true_label", 0)) == 0 and gt_intervals:
                loc = compute_temporal_iou_and_inside_acc(pred_t, gt_intervals)
                ious.append(loc["temporal_iou"])
                inside_ratios.append(loc["inside_ratio"])
                inside_hits.append(loc["inside_hit"])

            ev_scores = evaluate_evidence_support_and_hallucination(gen_txt, rec)
            supports.append(ev_scores["evidence_support"])
            hallucinations.append(ev_scores["hallucination_rate"])

            if arm_a_model is not None and pred_t is not None and int(rec.get("true_label", 0)) == 0:
                drop = compute_audio_deletion_faithfulness(
                    arm_a_model,
                    Path(str(rec["wav_path"])),
                    pred_t,
                    device=device,
                    sample_rate=cfg.sample_rate,
                    max_sec=cfg.max_audio_sec,
                )
                if drop is not None:
                    faith_drops.append(drop)

        exp_metrics = {
            "num_evaluated": total_gen,
            "time_range_parse_rate": round(parsed_time_count / max(1, total_gen), 4),
            "mean_temporal_iou": round(float(np.mean(ious)), 4) if ious else None,
            "mean_inside_ratio": round(float(np.mean(inside_ratios)), 4) if inside_ratios else None,
            "inside_accuracy": round(float(np.mean(inside_hits)), 4) if inside_hits else None,
            "mean_evidence_support": round(float(np.mean(supports)), 4) if supports else None,
            "mean_hallucination_rate": round(float(np.mean(hallucinations)), 4) if hallucinations else None,
            "mean_faithfulness_delta_pfake": round(float(np.mean(faith_drops)), 4) if faith_drops else None,
            "positive_faithfulness_rate": round(float(np.mean([d > 0 for d in faith_drops])), 4) if faith_drops else None,
        }
        summary["explanation_metrics"] = exp_metrics
        print(
            f"[{args.exp_name}] Explanation ({args.split}): Temporal IoU={exp_metrics['mean_temporal_iou']} | "
            f"Inside Acc={exp_metrics['inside_accuracy']} | Support={exp_metrics['mean_evidence_support']} | "
            f"Hallucination={exp_metrics['mean_hallucination_rate']}"
        )

    json_out = cfg.output_root / "reports" / f"{args.exp_name}_{args.split}_full_eval.json"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Also write clean Markdown report
    md_lines = [f"# Evaluation Report: `{args.exp_name}` (`{args.split}`)", ""]
    if "detection_metrics" in summary:
        dm: Dict[str, object] = summary["detection_metrics"]  # type: ignore[assignment]
        md_lines.extend([
            "## 1. Detection Metrics (Arm A)",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Samples | {dm.get('num_samples')} |",
            f"| **EER (%)** | **{dm.get('eer_percent')}%** |",
            f"| **min t-DCF** | **{dm.get('min_tdcf')}** |",
            f"| ROC-AUC | {dm.get('roc_auc')} |",
            f"| F1 (Fake) | {dm.get('f1_fake')} |",
            f"| Precision (Fake) | {dm.get('precision_fake')} |",
            f"| Recall (Fake) | {dm.get('recall_fake')} |",
            f"| Accuracy | {dm.get('accuracy')} |",
            "",
        ])
    if "explanation_metrics" in summary:
        em: Dict[str, object] = summary["explanation_metrics"]  # type: ignore[assignment]
        md_lines.extend([
            "## 2. Explanation Metrics (3-Arm Integration LLM)",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Evaluated Explanations | {em.get('num_evaluated')} |",
            f"| **Temporal IoU** | **{em.get('mean_temporal_iou')}** |",
            f"| **Inside Accuracy (>=50% overlap)** | **{em.get('inside_accuracy')}** |",
            f"| Inside Containment Ratio | {em.get('mean_inside_ratio')} |",
            f"| **Evidence Support** | **{em.get('mean_evidence_support')}** |",
            f"| **Hallucination Rate** | **{em.get('mean_hallucination_rate')}** |",
            f"| Faithfulness (Mean Delta P(fake)) | {em.get('mean_faithfulness_delta_pfake')} |",
            f"| Positive Faithfulness Rate | {em.get('positive_faithfulness_rate')} |",
            "",
        ])

    md_out = cfg.output_root / "reports" / f"{args.exp_name}_{args.split}_full_eval.md"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved evaluation reports:\n - {json_out}\n - {md_out}")


if __name__ == "__main__":
    main()
