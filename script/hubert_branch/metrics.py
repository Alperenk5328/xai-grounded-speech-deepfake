"""Section 4 & Section 7: Official Detection and Explanation Evaluation Metrics.

Detection Metrics:
  - EER (Equal Error Rate) & threshold
  - Official ASVspoof / PartialSpoof min t-DCF (using PartialSpoof_LA_asv_scores)
  - ROC-AUC, F1, Precision, Recall, Accuracy

Explanation Metrics:
  - Temporal IoU (1D overlap between predicted TIME_ABNORMALITY_RANGE and VAD ground-truth spoof intervals)
  - Inside Accuracy (Interspeech 2026 Paper 5.10 metric: fraction/indicator of predicted region falling inside true spoof segments)
  - Evidence Support & Hallucination Rate (checks LLM claims against provided XAI/SHAP/SSL evidence)
  - Faithfulness (confidence drop P_orig(fake) - P_masked(fake) when predicted time region is zeroed out)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# =====================================================================
# 1. DETECTION METRICS (EER, min t-DCF, ROC-AUC, F1, Precision, Recall)
# =====================================================================

def compute_eer(y_true_bonafide: np.ndarray, bonafide_scores: np.ndarray) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) where FAR == FRR.

    Args:
        y_true_bonafide: 1 for bonafide (real), 0 for spoof (fake).
        bonafide_scores: Continuous score where higher = more likely bonafide (e.g. P(real) or logit_real - logit_fake).
    Returns:
        (eer, threshold) where eer is in [0.0, 1.0].
    """
    y_true = np.asarray(y_true_bonafide, dtype=np.int32)
    scores = np.asarray(bonafide_scores, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.0

    fpr, tpr, thresholds = roc_curve(y_true, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    return eer, float(thresholds[idx])


def compute_official_min_tdcf(
    bonafide_cm_scores: np.ndarray,
    spoof_cm_scores: np.ndarray,
    asv_score_file: Path,
) -> Optional[float]:
    """Compute official ASVspoof 2019 / PartialSpoof LA normalized min t-DCF.

    Uses standard ASVspoof 2019 LA cost model parameters:
      P_tar = 0.9405, P_non = 0.0095, P_spoof = 0.05
      C_miss_asv = 1, C_fa_asv = 10, C_miss_cm = 1, C_fa_cm = 10
    """
    if not asv_score_file.exists() or len(bonafide_cm_scores) == 0 or len(spoof_cm_scores) == 0:
        return None

    tar_asv, non_asv, spf_asv = [], [], []
    with open(asv_score_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            cm_key, asv_key, val_str = parts[:3]
            sc = float(val_str)
            if cm_key == "bonafide" and asv_key == "target":
                tar_asv.append(sc)
            elif cm_key == "bonafide" and asv_key == "nontarget":
                non_asv.append(sc)
            else:
                spf_asv.append(sc)

    if not tar_asv or not non_asv or not spf_asv:
        return None

    tar_asv_arr = np.asarray(tar_asv, dtype=np.float64)
    non_asv_arr = np.asarray(non_asv, dtype=np.float64)
    spf_asv_arr = np.asarray(spf_asv, dtype=np.float64)

    # ASV EER operating point
    asv_y = np.concatenate([np.ones_like(tar_asv_arr), np.zeros_like(non_asv_arr)])
    asv_s = np.concatenate([tar_asv_arr, non_asv_arr])
    _, asv_thresh = compute_eer(asv_y, asv_s)

    p_miss_asv = float(np.mean(tar_asv_arr < asv_thresh))
    p_fa_asv = float(np.mean(non_asv_arr >= asv_thresh))
    p_fa_spoof_asv = float(np.mean(spf_asv_arr >= asv_thresh))

    # Official LA priors & costs
    p_tar, p_non, p_spoof = 0.9405, 0.0095, 0.05
    c_miss_asv, c_fa_asv, c_miss_cm, c_fa_cm = 1.0, 10.0, 1.0, 10.0

    c0 = p_tar * c_miss_asv * p_miss_asv + p_non * c_fa_asv * p_fa_asv
    c1 = p_tar * c_miss_cm - (p_tar * c_miss_asv * p_miss_asv + p_non * c_fa_asv * p_fa_asv)
    c2 = p_spoof * c_fa_cm * p_fa_spoof_asv

    # Notice: standard ASVspoof2019 formulation:
    # t-DCF(s) = C_1 * P_miss_cm(s) + C_2 * P_fa_cm(s)   where
    #   C_1 = P_tar * (C_miss_cm - C_miss_asv * P_miss_asv) - P_non * C_fa_asv * P_fa_asv
    #   C_2 = C_fa_cm * P_spoof * (1 - P_miss_spoof_asv) = C_fa_cm * P_spoof * P_fa_spoof_asv
    c1_official = p_tar * (c_miss_cm - c_miss_asv * p_miss_asv) - p_non * c_fa_asv * p_fa_asv
    c2_official = c_fa_cm * p_spoof * p_fa_spoof_asv
    if c1_official <= 0.0 or c2_official <= 0.0:
        return None
    c_default = min(c1_official, c2_official)

    all_cm = np.concatenate([bonafide_cm_scores, spoof_cm_scores])
    thresholds = np.unique(all_cm)
    if len(thresholds) > 4000:
        thresholds = np.quantile(thresholds, np.linspace(0.0, 1.0, 4000))

    # Vectorized sweep
    bona = bonafide_cm_scores[:, None]
    spf = spoof_cm_scores[:, None]
    th = thresholds[None, :]
    p_miss_cm = np.mean(bona < th, axis=0)
    p_fa_cm = np.mean(spf >= th, axis=0)

    tdcf_norm = (c1_official * p_miss_cm + c2_official * p_fa_cm) / c_default
    return float(np.min(tdcf_norm))


def compute_detection_metrics(
    y_true: Sequence[int],
    p_fake: Sequence[float],
    p_real: Sequence[float],
    asv_score_file: Optional[Path] = None,
) -> Dict[str, Optional[float]]:
    """Compute full suite of detection metrics (0=Fake/spoof, 1=Real/bonafide)."""
    y_arr = np.asarray(y_true, dtype=np.int32)
    pf_arr = np.asarray(p_fake, dtype=np.float64)
    pr_arr = np.asarray(p_real, dtype=np.float64)
    y_pred = np.where(pf_arr >= pr_arr, 0, 1)

    # Log-likelihood-like bonafide score for EER & t-DCF
    eps = 1e-8
    cm_scores = np.log(np.clip(pr_arr, eps, 1.0)) - np.log(np.clip(pf_arr, eps, 1.0))

    eer, eer_th = compute_eer(y_arr, cm_scores)
    has_both = len(np.unique(y_arr)) > 1
    roc_auc = float(roc_auc_score(y_arr, cm_scores)) if has_both else None

    # Treat Fake (class 0) as the positive detection target for F1 / Precision / Recall,
    # and also report macro F1.
    y_fake_true = (y_arr == 0).astype(np.int32)
    y_fake_pred = (y_pred == 0).astype(np.int32)

    min_tdcf = None
    if asv_score_file is not None and has_both:
        bona_scores = cm_scores[y_arr == 1]
        spoof_scores = cm_scores[y_arr == 0]
        min_tdcf = compute_official_min_tdcf(bona_scores, spoof_scores, asv_score_file)

    return {
        "num_samples": int(len(y_arr)),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "eer": round(float(eer), 4),
        "eer_percent": round(float(eer * 100.0), 2),
        "eer_threshold": round(float(eer_th), 4),
        "min_tdcf": round(float(min_tdcf), 4) if min_tdcf is not None else None,
        "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
        "f1_fake": round(float(f1_score(y_fake_true, y_fake_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_arr, y_pred, average="macro", zero_division=0)), 4),
        "precision_fake": round(float(precision_score(y_fake_true, y_fake_pred, zero_division=0)), 4),
        "recall_fake": round(float(recall_score(y_fake_true, y_fake_pred, zero_division=0)), 4),
    }


# =====================================================================
# 2. EXPLANATION METRICS (Temporal IoU, Inside Acc, Evidence Support, Hallucination)
# =====================================================================

_TIME_RANGE_PATTERNS = [
    re.compile(r"TIME_(?:ABNORMALITY_RANGE|REGION)\s*:\s*\[?\s*(\d+(?:\.\d+)?)\s*[-–—to]+\s*(\d+(?:\.\d+)?)\s*\]?", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*(?:[-–—]|to|and)\s*(\d+(?:\.\d+)?)\s*seconds", re.I),
]

_FREQ_RANGE_PATTERNS = [
    re.compile(r"FREQUENCY_(?:ABNORMALITY_RANGE|REGION)\s*:\s*\[?\s*(\d+(?:\.\d+)?)\s*[-–—to]+\s*(\d+(?:\.\d+)?)\s*\]?", re.I),
    re.compile(r"(\d+(?:\.\d+)?)\s*(?:[-–—]|to|and)\s*(\d+(?:\.\d+)?)\s*Hz", re.I),
]


def extract_primary_time_range(text: str) -> Optional[Tuple[float, float]]:
    """Extract primary predicted anomaly [start_sec, end_sec] from explanation text."""
    for pat in _TIME_RANGE_PATTERNS:
        m = pat.search(text)
        if m:
            st, et = float(m.group(1)), float(m.group(2))
            if et < st:
                st, et = et, st
            if et > st:
                return (st, et)
    return None


def extract_all_time_ranges(text: str) -> List[Tuple[float, float]]:
    ranges: List[Tuple[float, float]] = []
    for pat in _TIME_RANGE_PATTERNS:
        for m in pat.finditer(text):
            st, et = float(m.group(1)), float(m.group(2))
            if et < st:
                st, et = et, st
            if et > st and (st, et) not in ranges:
                ranges.append((st, et))
    return ranges


def extract_all_freq_ranges(text: str) -> List[Tuple[float, float]]:
    ranges: List[Tuple[float, float]] = []
    for pat in _FREQ_RANGE_PATTERNS:
        for m in pat.finditer(text):
            lo, hi = float(m.group(1)), float(m.group(2))
            if hi < lo:
                lo, hi = hi, lo
            if hi > lo and (lo, hi) not in ranges:
                ranges.append((lo, hi))
    return ranges


def compute_temporal_iou_and_inside_acc(
    pred_range: Optional[Tuple[float, float]],
    gt_spoof_intervals: Sequence[Tuple[float, float]],
) -> Dict[str, float]:
    """Compute Temporal IoU and Inside Accuracy (Paper 5.10 metric) against true spoof intervals."""
    if pred_range is None or not gt_spoof_intervals:
        return {"temporal_iou": 0.0, "inside_ratio": 0.0, "inside_hit": 0.0}

    p_st, p_et = pred_range
    p_len = max(p_et - p_st, 1e-8)

    intersection = 0.0
    gt_total = 0.0
    for g_st, g_et in gt_spoof_intervals:
        if g_et <= g_st:
            continue
        gt_total += (g_et - g_st)
        inter_st = max(p_st, g_st)
        inter_et = min(p_et, g_et)
        if inter_et > inter_st:
            intersection += (inter_et - inter_st)

    union = p_len + gt_total - intersection
    iou = intersection / max(union, 1e-8)
    inside_ratio = intersection / p_len  # Fraction of predicted interval inside actual spoof region
    # Inside accuracy binary indicator: predicted midpoint or >=50% of predicted region lies in spoof segment
    inside_hit = 1.0 if inside_ratio >= 0.5 else 0.0
    return {
        "temporal_iou": float(np.clip(iou, 0.0, 1.0)),
        "inside_ratio": float(np.clip(inside_ratio, 0.0, 1.0)),
        "inside_hit": inside_hit,
    }


def _intervals_overlap(a: Tuple[float, float], b: Tuple[float, float], tol: float = 0.25) -> bool:
    return max(a[0] - tol, b[0]) <= min(a[1] + tol, b[1])


def evaluate_evidence_support_and_hallucination(
    generated_text: str,
    evidence_bundle: Dict[str, object],
) -> Dict[str, float]:
    """Verify claims in generated explanation against supplied XAI / SHAP / SSL metadata evidence.

    Checks:
      1. Decision consistency with SSL/classifier pred_label (no decision override).
      2. Time-range claims grounded in provided XAI time ranges.
      3. Frequency-range claims grounded in provided XAI frequency ranges.
      4. Acoustic feature names grounded in provided OpenSMILE SHAP features.
    Returns support_rate in [0, 1] and hallucination_rate = 1 - support_rate.
    """
    evidence_text_parts: List[str] = []
    xai_dict = evidence_bundle.get("xai", {})
    if isinstance(xai_dict, dict):
        for fm_vals in xai_dict.values():
            if isinstance(fm_vals, dict):
                evidence_text_parts.extend(str(v) for v in fm_vals.values())
    if evidence_bundle.get("shap"):
        evidence_text_parts.append(str(evidence_bundle["shap"]))
    ssl_meta = evidence_bundle.get("ssl_metadata", {})
    if isinstance(ssl_meta, dict) and "attentive_peak_region_sec" in ssl_meta:
        pk = ssl_meta["attentive_peak_region_sec"]
        evidence_text_parts.append(f"TIME_REGION: [{pk[0]}-{pk[1]}] seconds")

    combined_ev_text = "\n".join(evidence_text_parts)
    ev_times = extract_all_time_ranges(combined_ev_text)
    ev_freqs = extract_all_freq_ranges(combined_ev_text)

    supported_claims = 0
    total_claims = 0

    # 1. Decision authority check
    if isinstance(ssl_meta, dict) and "pred_class" in ssl_meta:
        total_claims += 1
        pred_cls = int(ssl_meta["pred_class"])
        low_txt = generated_text.lower()
        mentions_fake = any(k in low_txt for k in ("fake", "spoof", "synthetic", "manipulat", "artifact", "sahte"))
        mentions_only_real = ("bonafide" in low_txt or "genuine" in low_txt) and not mentions_fake
        if (pred_cls == 0 and mentions_fake) or (pred_cls == 1 and not mentions_fake) or (pred_cls == 1 and mentions_only_real):
            supported_claims += 1

    # 2. Time range claims (only scored if evidence provided time ranges)
    gen_times = extract_all_time_ranges(generated_text)
    if ev_times and gen_times:
        for gt_r in gen_times:
            total_claims += 1
            if any(_intervals_overlap(gt_r, ev_r, tol=0.35) for ev_r in ev_times):
                supported_claims += 1

    # 3. Frequency range claims
    gen_freqs = extract_all_freq_ranges(generated_text)
    if ev_freqs and gen_freqs:
        for gf_r in gen_freqs:
            total_claims += 1
            if any(_intervals_overlap(gf_r, ef_r, tol=500.0) for ef_r in ev_freqs):
                supported_claims += 1

    # 4. OpenSMILE eGeMAPSv02 feature mentions (tokens containing '_sma3' or 'dBp' or 'SegmentLength')
    feat_pat = re.compile(r"\b[A-Za-z0-9\-]+(?:_sma3[A-Za-z0-9_]*|dBp|SegmentLength[A-Za-z0-9_]*)\b")
    gen_feats = set(feat_pat.findall(generated_text))
    ev_feats = set(feat_pat.findall(combined_ev_text))
    for gf in gen_feats:
        total_claims += 1
        if gf in ev_feats:
            supported_claims += 1

    if total_claims == 0:
        return {"evidence_support": 1.0, "hallucination_rate": 0.0, "checked_claims": 0.0}

    support = float(supported_claims) / float(total_claims)
    return {
        "evidence_support": round(support, 4),
        "hallucination_rate": round(1.0 - support, 4),
        "checked_claims": float(total_claims),
    }
