"""Stage 1 Training & Evaluation: HuBERT Base SSL Detection Arm (Experiments E1-E4, E8).

Examples:
  # E1: HuBERT Base (Layer 12, frozen) + Mean/Std 1536-d Pooling + MLP
  python -m script.hubert_branch.train_stage1_mlp --exp_name E1_hubert_meanstd

  # E2: Layer comparison (6, 8, 10, 12)
  python -m script.hubert_branch.train_stage1_mlp --exp_name E2_layer8 --ssl_layer 8

  # E3: Attentive Statistics Pooling
  python -m script.hubert_branch.train_stage1_mlp --exp_name E3_attentive --pooling attentive

  # E4: Unfreeze top 2 HuBERT Transformer layers
  python -m script.hubert_branch.train_stage1_mlp --exp_name E4_finetune2 --unfreeze_last_n 2 --epochs 6

  # E8: Backbone comparison (Wav2Vec2-Base / WavLM-Base)
  python -m script.hubert_branch.train_stage1_mlp --exp_name E8_wavlm --ssl_model microsoft/wavlm-base
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import ProjectConfig
from .dataset import PartialSpoofDataset, collate_waveforms, parse_cm_protocol
from .hubert_classifier import HuBERTDetectionArm
from .metrics import compute_detection_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_arm_a(
    model: HuBERTDetectionArm,
    loader: DataLoader,
    device: torch.device,
    asv_score_file: Optional[Path] = None,
    use_amp: bool = True,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Dict[str, object]]]:
    """Evaluate Arm A detector and build per-utterance SSL metadata dictionary."""
    model.eval()
    y_true: List[int] = []
    p_fakes: List[float] = []
    p_reals: List[float] = []
    metadata_map: Dict[str, Dict[str, object]] = {}

    amp_enabled = use_amp and (device.type == "cuda")
    for batch in tqdm(loader, desc="Evaluating Arm A", leave=False):
        wavs = batch["input_values"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"]
        durations = batch["durations_sec"]

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            out = model(input_values=wavs, attention_mask=mask, return_hidden=False)

        pf_batch = out["p_fake"].float().cpu().numpy()
        pr_batch = out["p_real"].float().cpu().numpy()
        frame_attn = out.get("frame_attn")

        for i, utt_id in enumerate(batch["utt_ids"]):
            y_true.append(int(labels[i].item()))
            pf = float(pf_batch[i])
            pr = float(pr_batch[i])
            p_fakes.append(pf)
            p_reals.append(pr)

            peak_region: Optional[Tuple[float, float]] = None
            if frame_attn is not None:
                weights = frame_attn[i].float().cpu().numpy()
                dur = float(durations[i])
                if len(weights) > 0 and dur > 0:
                    peak_idx = int(np.argmax(weights))
                    center_s = (peak_idx + 0.5) / len(weights) * dur
                    half_w = min(0.25, dur * 0.15)
                    peak_region = (max(0.0, center_s - half_w), min(dur, center_s + half_w))

            meta = model.build_metadata_dict(
                utt_id=utt_id,
                p_fake=pf,
                p_real=pr,
                duration_sec=float(durations[i]),
                peak_time_sec=peak_region,
            )
            meta["true_label"] = int(labels[i].item())
            metadata_map[utt_id] = meta

    metrics = compute_detection_metrics(
        y_true=y_true, p_fake=p_fakes, p_real=p_reals, asv_score_file=asv_score_file
    )
    return metrics, metadata_map


def main() -> None:
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Stage 1: HuBERT Base SSL Classifier (Arm A)")
    parser.add_argument("--exp_name", type=str, default="E1_hubert_base_meanstd")
    parser.add_argument("--ssl_model", type=str, default=cfg.ssl_model_name)
    parser.add_argument("--ssl_layer", type=int, default=cfg.ssl_layer)
    parser.add_argument("--pooling", type=str, default=cfg.pooling_type, choices=["mean_std", "attentive"])
    parser.add_argument("--unfreeze_last_n", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=cfg.epochs_stage1)
    parser.add_argument("--batch_size", type=int, default=cfg.batch_size)
    parser.add_argument("--lr_mlp", type=float, default=cfg.lr_mlp)
    parser.add_argument("--lr_ssl", type=float, default=cfg.lr_ssl_finetune)
    parser.add_argument("--max_audio_sec", type=float, default=cfg.max_audio_sec)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_dev_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--eval_test", action="store_true", help="Run final evaluation on eval split if available")
    parser.add_argument("--seed", type=int, default=cfg.seed)
    args = parser.parse_args()

    cfg.ensure_dirs()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.exp_name}] Device: {device} | SSL: {args.ssl_model} (Layer {args.ssl_layer}) | Pooling: {args.pooling}")

    train_records = parse_cm_protocol(
        cfg.database_root, "train", require_audio_exists=True, max_samples=args.max_train_samples, seed=args.seed
    )
    dev_records = parse_cm_protocol(
        cfg.database_root, "dev", require_audio_exists=True, max_samples=args.max_dev_samples, seed=args.seed
    )
    if not train_records or not dev_records:
        raise RuntimeError(
            f"Missing audio files under {cfg.database_root} (found train={len(train_records)}, dev={len(dev_records)})."
        )

    print(f"Loaded speaker-disjoint splits -> train: {len(train_records)} | dev: {len(dev_records)}")

    train_loader = DataLoader(
        PartialSpoofDataset(train_records, sample_rate=cfg.sample_rate, max_audio_sec=args.max_audio_sec),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_waveforms,
        pin_memory=(device.type == "cuda"),
    )
    dev_loader = DataLoader(
        PartialSpoofDataset(dev_records, sample_rate=cfg.sample_rate, max_audio_sec=args.max_audio_sec),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_waveforms,
        pin_memory=(device.type == "cuda"),
    )

    model = HuBERTDetectionArm(
        ssl_model_name=args.ssl_model,
        ssl_layer=args.ssl_layer,
        pooling_type=args.pooling,
        freeze_ssl=True,
        unfreeze_last_n_layers=args.unfreeze_last_n,
        mlp_hidden_dims=cfg.mlp_hidden_dims,
        mlp_dropout=cfg.mlp_dropout,
    ).to(device)

    # Class-weighted CrossEntropyLoss (PartialSpoof has ~90% spoof, ~10% bonafide)
    n_spoof = sum(1 for r in train_records if r.label == 0)
    n_bona = max(1, sum(1 for r in train_records if r.label == 1))
    total_n = n_spoof + n_bona
    class_weights = torch.tensor(
        [total_n / (2.0 * max(1, n_spoof)), total_n / (2.0 * n_bona)],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    head_params = list(model.pooling.parameters()) + list(model.mlp.parameters())
    ssl_trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": args.lr_mlp}]
    if ssl_trainable:
        param_groups.append({"params": ssl_trainable, "lr": args.lr_ssl})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    dev_asv_scores = (
        cfg.database_root
        / "protocols"
        / "PartialSpoof_LA_asv_scores"
        / "PartialSpoof.LA.asv.dev.gi.trl.scores.txt"
    )

    ckpt_path = cfg.output_root / "checkpoints" / f"{args.exp_name}_best.pt"
    best_eer = 1.0
    history: List[Dict[str, object]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            wavs = batch["input_values"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                out = model(input_values=wavs, attention_mask=mask, return_hidden=False)
                loss = criterion(out["logits"], labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        avg_loss = running_loss / max(1, n_batches)
        dev_metrics, dev_meta = evaluate_arm_a(
            model, dev_loader, device=device, asv_score_file=dev_asv_scores, use_amp=amp_enabled
        )
        elapsed = time.time() - t0
        cur_eer = float(dev_metrics["eer"] or 1.0)
        print(
            f"Epoch {epoch:02d} ({elapsed:.1f}s) | Loss: {avg_loss:.4f} | "
            f"DEV EER: {dev_metrics['eer_percent']:.2f}% | min-tDCF: {dev_metrics['min_tdcf']} | "
            f"F1: {dev_metrics['f1_fake']:.4f} | AUC: {dev_metrics['roc_auc']}"
        )
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "dev_metrics": dev_metrics})

        if cur_eer <= best_eer:
            best_eer = cur_eer
            torch.save(
                {
                    "exp_name": args.exp_name,
                    "ssl_model": args.ssl_model,
                    "ssl_layer": args.ssl_layer,
                    "pooling": args.pooling,
                    "pooling_state": model.pooling.state_dict(),
                    "mlp_state": model.mlp.state_dict(),
                    "ssl_finetuned_layers": args.unfreeze_last_n,
                    "backbone_state": model.backbone.state_dict() if args.unfreeze_last_n > 0 else None,
                    "best_dev_metrics": dev_metrics,
                },
                ckpt_path,
            )
            meta_out_path = cfg.output_root / "metadata" / f"{args.exp_name}_dev_ssl_metadata.json"
            meta_out_path.write_text(json.dumps(dev_meta, indent=2), encoding="utf-8")

    # Reload best model and export train (and optional eval) metadata + final report
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.pooling.load_state_dict(best_ckpt["pooling_state"])
    model.mlp.load_state_dict(best_ckpt["mlp_state"])
    if best_ckpt.get("backbone_state") is not None:
        model.backbone.load_state_dict(best_ckpt["backbone_state"])

    train_eval_loader = DataLoader(
        PartialSpoofDataset(train_records, sample_rate=cfg.sample_rate, max_audio_sec=args.max_audio_sec),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_waveforms,
    )
    train_metrics, train_meta = evaluate_arm_a(model, train_eval_loader, device=device, use_amp=amp_enabled)
    (cfg.output_root / "metadata" / f"{args.exp_name}_train_ssl_metadata.json").write_text(
        json.dumps(train_meta, indent=2), encoding="utf-8"
    )

    final_report: Dict[str, object] = {
        "exp_name": args.exp_name,
        "ssl_model": args.ssl_model,
        "ssl_layer": args.ssl_layer,
        "pooling": args.pooling,
        "unfreeze_last_n": args.unfreeze_last_n,
        "train_metrics": train_metrics,
        "best_dev_metrics": best_ckpt["best_dev_metrics"],
        "history": history,
    }

    if args.eval_test:
        eval_records = parse_cm_protocol(
            cfg.database_root, "eval", require_audio_exists=True, max_samples=args.max_eval_samples, seed=args.seed
        )
        if eval_records:
            eval_loader = DataLoader(
                PartialSpoofDataset(eval_records, sample_rate=cfg.sample_rate, max_audio_sec=args.max_audio_sec),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_waveforms,
            )
            eval_asv_scores = (
                cfg.database_root
                / "protocols"
                / "PartialSpoof_LA_asv_scores"
                / "PartialSpoof.LA.asv.eval.gi.trl.scores.txt"
            )
            eval_metrics, eval_meta = evaluate_arm_a(
                model, eval_loader, device=device, asv_score_file=eval_asv_scores, use_amp=amp_enabled
            )
            final_report["eval_metrics"] = eval_metrics
            (cfg.output_root / "metadata" / f"{args.exp_name}_eval_ssl_metadata.json").write_text(
                json.dumps(eval_meta, indent=2), encoding="utf-8"
            )
            print(f"FINAL EVAL -> EER: {eval_metrics['eer_percent']:.2f}% | min-tDCF: {eval_metrics['min_tdcf']}")

    report_path = cfg.output_root / "reports" / f"{args.exp_name}_stage1_report.json"
    report_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"Saved Stage 1 checkpoint to {ckpt_path} and report to {report_path}")


if __name__ == "__main__":
    main()
