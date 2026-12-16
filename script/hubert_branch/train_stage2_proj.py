"""Stage 2 & Stage 3 Training + Inference: Projection Layer Alignment & 3-Arm LLM Explanation (E5-E7).

Training Stages (Section 2.4):
  - Stage 2 (default): Freeze HuBERT Base + Freeze LLM; train ONLY Projection Layer (+ optional Resampler)
                       using existing XAI-grounded reference explanations from res/one_model_4XAI/.
  - Stage 3 (--use_lora): Freeze HuBERT Base; jointly refine Projection Layer + LoRA adapters on LLM.

Inference Modes (Section 7):
  - E5 (--mode metadata_only): LLM receives SSL metadata only (no soft tokens).
  - E6 (--mode soft_tokens):   LLM receives HuBERT soft tokens via inputs_embeds + SSL metadata.
  - E7 (--mode full_fusion):   LLM receives Foundation XAI + OpenSMILE SHAP + HuBERT soft tokens & metadata.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from .config import ProjectConfig
from .dataset import load_waveform_16k_mono
from .hubert_classifier import SSLBackboneWrapper
from .integration_llm import IntegrationLLMSystem, format_evidence_prompt


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_evidence_jsonl(path: Path, require_reference: bool = False, max_items: int | None = None) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if require_reference and not obj.get("reference_explanation"):
                continue
            if not Path(str(obj["wav_path"])).exists():
                continue
            items.append(obj)
            if max_items is not None and len(items) >= max_items:
                break
    return items


def main() -> None:
    cfg = ProjectConfig()
    parser = argparse.ArgumentParser(description="Stage 2/3 Projection Layer Alignment & E5-E7 Generation")
    parser.add_argument("--exp_name", type=str, default="E7_hubert_3arm_fusion")
    parser.add_argument("--mode", type=str, default="full_fusion", choices=["metadata_only", "soft_tokens", "full_fusion"])
    parser.add_argument("--ssl_model", type=str, default=cfg.ssl_model_name)
    parser.add_argument("--ssl_layer", type=int, default=cfg.ssl_layer)
    parser.add_argument("--llm_model", type=str, default=cfg.llm_model_name)
    parser.add_argument("--load_4bit", action="store_true", default=cfg.load_llm_4bit)
    parser.add_argument("--no_4bit", action="store_true", help="Disable 4-bit quantization")
    parser.add_argument("--use_resampler", action="store_true", default=cfg.use_resampler)
    parser.add_argument("--resampler_tokens", type=int, default=cfg.resampler_num_tokens)
    parser.add_argument("--use_lora", action="store_true", help="Stage 3: enable LoRA joint refinement")
    parser.add_argument("--train_jsonl", type=str, default=None, help="Train evidence JSONL for Stage 2/3 alignment")
    parser.add_argument("--eval_jsonl", type=str, required=True, help="Dev/Eval evidence JSONL for generation")
    parser.add_argument("--adapter_ckpt", type=str, default=None, help="Load pretrained adapter checkpoint")
    parser.add_argument("--epochs", type=int, default=cfg.epochs_stage2)
    parser.add_argument("--lr", type=float, default=cfg.lr_projector)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_train_samples", type=int, default=400)
    parser.add_argument("--max_eval_samples", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=cfg.max_new_tokens)
    parser.add_argument("--skip_train", action="store_true", help="Run inference only (e.g. for E5 metadata_only)")
    parser.add_argument("--seed", type=int, default=cfg.seed)
    args = parser.parse_args()

    cfg.ensure_dirs()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_4bit = args.load_4bit and (not args.no_4bit)

    print(f"[{args.exp_name}] Loading frozen SSL backbone: {args.ssl_model} (Layer {args.ssl_layer})")
    ssl_backbone = SSLBackboneWrapper(
        model_name=args.ssl_model, selected_layer=args.ssl_layer, freeze=True
    ).to(device)
    ssl_backbone.eval()

    print(f"[{args.exp_name}] Loading Integration LLM: {args.llm_model} (4bit={use_4bit}, resampler={args.use_resampler}, lora={args.use_lora})")
    system = IntegrationLLMSystem(
        llm_model_name=args.llm_model,
        d_ssl=ssl_backbone.hidden_size,
        load_4bit=use_4bit,
        use_resampler=args.use_resampler,
        resampler_num_tokens=args.resampler_tokens,
        proj_dropout=cfg.proj_dropout,
        use_lora=args.use_lora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        device=device,
    )
    print(f"Dynamic d_LLM detected from {args.llm_model}: {system.d_llm}")

    adapter_save_path = cfg.output_root / "checkpoints" / f"{args.exp_name}_adapter.pt"
    if args.adapter_ckpt and Path(args.adapter_ckpt).exists():
        ckpt = torch.load(args.adapter_ckpt, map_location=device, weights_only=False)
        system.adapter.load_state_dict(ckpt["adapter_state"])
        print(f"Loaded pretrained adapter from {args.adapter_ckpt}")

    # === STAGE 2 / 3 ADAPTER ALIGNMENT TRAINING ===
    if not args.skip_train and args.mode in ("soft_tokens", "full_fusion") and args.train_jsonl:
        train_items = load_evidence_jsonl(
            Path(args.train_jsonl), require_reference=True, max_items=args.max_train_samples
        )
        if not train_items:
            print("Warning: No train items with reference explanations found; skipping adapter training.")
        else:
            print(f"Starting Stage {'3 (Adapter+LoRA)' if args.use_lora else '2 (Adapter Alignment)'} on {len(train_items)} samples...")
            trainable_params = [p for p in system.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=cfg.weight_decay)

            for epoch in range(1, args.epochs + 1):
                random.shuffle(train_items)
                system.adapter.train()
                if args.use_lora:
                    system.llm.train()
                optimizer.zero_grad(set_to_none=True)
                running_loss = 0.0

                pbar = tqdm(enumerate(train_items), total=len(train_items), desc=f"Align Epoch {epoch}/{args.epochs}")
                for step, item in pbar:
                    wav = load_waveform_16k_mono(
                        Path(str(item["wav_path"])), target_sr=cfg.sample_rate, max_sec=cfg.max_audio_sec
                    )
                    wav_batch = wav.unsqueeze(0).to(device)
                    mask_batch = torch.ones_like(wav_batch, dtype=torch.long)

                    with torch.no_grad():
                        h, f_mask = ssl_backbone(wav_batch, attention_mask=mask_batch)

                    user_prompt = format_evidence_prompt(
                        ssl_metadata=item["ssl_metadata"],  # type: ignore[arg-type]
                        xai_evidence=item.get("xai"),  # type: ignore[arg-type]
                        shap_evidence=item.get("shap"),  # type: ignore[arg-type]
                        mode=args.mode,
                    )
                    target_txt = str(item["reference_explanation"])
                    loss = system.forward_loss(
                        user_prompts=[user_prompt],
                        target_texts=[target_txt],
                        ssl_hiddens=h,
                        ssl_frame_masks=f_mask,
                        inject_soft_tokens=True,
                    )
                    (loss / args.grad_accum).backward()
                    running_loss += float(loss.item())

                    if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_items):
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                    pbar.set_postfix({"loss": f"{running_loss / (step + 1):.4f}"})

                torch.save(
                    {
                        "exp_name": args.exp_name,
                        "d_ssl": ssl_backbone.hidden_size,
                        "d_llm": system.d_llm,
                        "use_resampler": args.use_resampler,
                        "adapter_state": system.adapter.state_dict(),
                    },
                    adapter_save_path,
                )
            print(f"Saved trained Projection Layer adapter to {adapter_save_path}")

    # === INFERENCE / EXPLANATION GENERATION (E5, E6, E7) ===
    eval_items = load_evidence_jsonl(
        Path(args.eval_jsonl), require_reference=False, max_items=args.max_eval_samples
    )
    out_gen_path = cfg.output_root / "explanations" / f"{args.exp_name}_generated.jsonl"
    print(f"Generating explanations ({args.mode}) for {len(eval_items)} samples -> {out_gen_path}")

    with open(out_gen_path, "w", encoding="utf-8") as fout:
        for item in tqdm(eval_items, desc=f"Generating ({args.mode})"):
            h, f_mask = None, None
            if args.mode in ("soft_tokens", "full_fusion"):
                wav = load_waveform_16k_mono(
                    Path(str(item["wav_path"])), target_sr=cfg.sample_rate, max_sec=cfg.max_audio_sec
                )
                wav_batch = wav.unsqueeze(0).to(device)
                mask_batch = torch.ones_like(wav_batch, dtype=torch.long)
                with torch.no_grad():
                    h, f_mask = ssl_backbone(wav_batch, attention_mask=mask_batch)

            gen_text = system.generate_explanation(
                ssl_metadata=item["ssl_metadata"],  # type: ignore[arg-type]
                ssl_hidden=h,
                ssl_frame_mask=f_mask,
                xai_evidence=item.get("xai"),  # type: ignore[arg-type]
                shap_evidence=item.get("shap"),  # type: ignore[arg-type]
                mode=args.mode,
                max_new_tokens=args.max_new_tokens,
            )
            record_out = dict(item)
            record_out["generated_explanation"] = gen_text
            record_out["generation_mode"] = args.mode
            fout.write(json.dumps(record_out, ensure_ascii=False) + "\n")

    print(f"Completed explanation generation: {out_gen_path}")


if __name__ == "__main__":
    main()
