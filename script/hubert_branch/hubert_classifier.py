"""Figure 1 - Arm A: HuBERT Base SSL Encoder + Pooling (Mean+Std / Attentive) + MLP Classifier.

Architectural invariants from the design document (Section 1.1 & 1.2):
  1. Raw 16 kHz mono audio -> HuBERT Base -> H in R^(B x T x 768) from selected layer.
  2. Arm A summarizes H along time into a 1536-dim utterance vector (Mean + Std pooling
     for E1 baseline, or Attentive Statistics Pooling for E3 ablation).
  3. Arm A NEVER passes through the Projection Layer (strictly separate from Arm B).
  4. Produces independent Fake/Real probabilities and SSL metadata; LLM never overrides it.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLBackboneWrapper(nn.Module):
    """Hugging Face SSL speech encoder wrapper supporting HuBERT, Wav2Vec2, and WavLM (E1-E4, E8)."""

    def __init__(
        self,
        model_name: str = "facebook/hubert-base-ls960",
        selected_layer: int = 12,
        freeze: bool = True,
        unfreeze_last_n_layers: int = 0,
    ) -> None:
        super().__init__()
        from transformers import AutoModel
        self.model_name = model_name
        try:
            self.encoder = AutoModel.from_pretrained(model_name, use_kernels=False)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size: int = int(self.encoder.config.hidden_size)
        self.num_layers: int = int(self.encoder.config.num_hidden_layers)
        self.selected_layer = min(max(1, selected_layer), self.num_layers)

        self.configure_freezing(freeze=freeze, unfreeze_last_n_layers=unfreeze_last_n_layers)

    def configure_freezing(self, freeze: bool = True, unfreeze_last_n_layers: int = 0) -> None:
        if not freeze:
            for p in self.encoder.parameters():
                p.requires_grad = True
            return

        for p in self.encoder.parameters():
            p.requires_grad = False

        if unfreeze_last_n_layers > 0 and hasattr(self.encoder, "encoder"):
            layers = getattr(self.encoder.encoder, "layers", None)
            if layers is not None:
                for layer in layers[-unfreeze_last_n_layers:]:
                    for p in layer.parameters():
                        p.requires_grad = True

    def compute_frame_mask(
        self, attention_mask: Optional[torch.Tensor], num_frames: int, device: torch.device
    ) -> torch.Tensor:
        """Convert waveform attention_mask [B, T_wav] into frame-level mask [B, T_frames]."""
        if attention_mask is None:
            return torch.ones((1, num_frames), dtype=torch.bool, device=device)

        wav_lengths = attention_mask.sum(dim=-1)
        if hasattr(self.encoder, "_get_feat_extract_output_lengths"):
            frame_lengths = self.encoder._get_feat_extract_output_lengths(wav_lengths)
        else:
            ratio = num_frames / float(attention_mask.shape[-1])
            frame_lengths = (wav_lengths.float() * ratio).long().clamp(min=1, max=num_frames)

        frame_lengths = frame_lengths.clamp(min=1, max=num_frames)
        idx = torch.arange(num_frames, device=device).unsqueeze(0)
        return idx < frame_lengths.unsqueeze(1)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        layer_override: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (H, frame_mask) where H has shape [B, T, D_ssl] (D_ssl=768 for HuBERT Base)."""
        target_layer = layer_override if layer_override is not None else self.selected_layer
        has_trainable = any(p.requires_grad for p in self.encoder.parameters())

        ctx = torch.enable_grad() if (self.training and has_trainable) else torch.no_grad()
        with ctx:
            outputs = self.encoder(
                input_values=input_values,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            # hidden_states[0] is CNN feature projection; hidden_states[1..L] are Transformer layers
            hidden_states = outputs.hidden_states
            layer_idx = min(max(1, target_layer), len(hidden_states) - 1)
            h = hidden_states[layer_idx]

        frame_mask = self.compute_frame_mask(attention_mask, h.shape[1], h.device)
        return h, frame_mask


class MeanStdPooling(nn.Module):
    """Section 1.1 Baseline Pooling: Temporal Mean + Standard Deviation -> 2 * D (1536-d)."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, h: torch.Tensor, frame_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if frame_mask is None:
            mean = h.mean(dim=1)
            std = torch.sqrt(h.var(dim=1, unbiased=False) + self.eps)
            return torch.cat([mean, std], dim=-1)

        mask_f = frame_mask.unsqueeze(-1).to(h.dtype)  # [B, T, 1]
        denom = mask_f.sum(dim=1).clamp(min=1.0)  # [B, 1]
        mean = (h * mask_f).sum(dim=1) / denom  # [B, D]
        diff_sq = ((h - mean.unsqueeze(1)) ** 2) * mask_f
        var = diff_sq.sum(dim=1) / denom
        std = torch.sqrt(var + self.eps)
        return torch.cat([mean, std], dim=-1)  # [B, 2*D]


class AttentiveStatisticsPooling(nn.Module):
    """Experiment E3 Pooling: Learned temporal attention weighted Mean + Std -> 2 * D (1536-d)."""

    def __init__(self, in_dim: int = 768, bottleneck_dim: int = 128, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.attn = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(
        self, h: torch.Tensor, frame_mask: Optional[torch.Tensor] = None, return_weights: bool = False
    ):
        scores = self.attn(h).squeeze(-1).float()  # [B, T] (fp32: avoids fp16 overflow under autocast)
        if frame_mask is not None:
            scores = scores.masked_fill(~frame_mask, -1e9)
        alpha = F.softmax(scores, dim=-1).unsqueeze(-1)  # [B, T, 1]

        mean = (alpha * h).sum(dim=1)  # [B, D]
        var = (alpha * ((h - mean.unsqueeze(1)) ** 2)).sum(dim=1)
        std = torch.sqrt(var.clamp(min=0.0) + self.eps)
        pooled = torch.cat([mean, std], dim=-1)  # [B, 2*D]
        if return_weights:
            return pooled, alpha.squeeze(-1)
        return pooled


class SSLClassifierHead(nn.Module):
    """2-class MLP classifier operating on 1536-dim pooled SSL statistics (0=Fake, 1=Real)."""

    def __init__(
        self,
        in_dim: int = 1536,
        hidden_dims: Tuple[int, int] = (512, 128),
        dropout: float = 0.3,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, h1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(h1),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(h2, num_classes),
        )

    def forward(self, pooled_vec: torch.Tensor) -> torch.Tensor:
        return self.net(pooled_vec)


class HuBERTDetectionArm(nn.Module):
    """Complete Arm A module: SSL Encoder -> Pooling (1536-d) -> MLP Classifier -> Fake/Real scores."""

    def __init__(
        self,
        ssl_model_name: str = "facebook/hubert-base-ls960",
        ssl_layer: int = 12,
        pooling_type: str = "mean_std",
        freeze_ssl: bool = True,
        unfreeze_last_n_layers: int = 0,
        mlp_hidden_dims: Tuple[int, int] = (512, 128),
        mlp_dropout: float = 0.3,
        backbone: Optional[SSLBackboneWrapper] = None,
    ) -> None:
        super().__init__()
        self.backbone = (
            backbone
            if backbone is not None
            else SSLBackboneWrapper(
                model_name=ssl_model_name,
                selected_layer=ssl_layer,
                freeze=freeze_ssl,
                unfreeze_last_n_layers=unfreeze_last_n_layers,
            )
        )
        self.pooling_type = pooling_type.lower()
        d_ssl = self.backbone.hidden_size
        if self.pooling_type == "mean_std":
            self.pooling: nn.Module = MeanStdPooling()
        elif self.pooling_type == "attentive":
            self.pooling = AttentiveStatisticsPooling(in_dim=d_ssl)
        else:
            raise ValueError(f"Unsupported pooling_type: {pooling_type}")

        self.mlp = SSLClassifierHead(
            in_dim=2 * d_ssl,
            hidden_dims=mlp_hidden_dims,
            dropout=mlp_dropout,
            num_classes=2,
        )

    def classify_from_hidden(
        self, h: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Run Pooling + MLP on already extracted hidden states H [B, T, 768]."""
        attn_weights = None
        if isinstance(self.pooling, AttentiveStatisticsPooling):
            pooled, attn_weights = self.pooling(h, frame_mask, return_weights=True)
        else:
            pooled = self.pooling(h, frame_mask)
        logits = self.mlp(pooled)
        probs = F.softmax(logits, dim=-1)
        out = {
            "pooled": pooled,
            "logits": logits,
            "probs": probs,
            "p_fake": probs[:, 0],
            "p_real": probs[:, 1],
        }
        if attn_weights is not None:
            out["frame_attn"] = attn_weights
        return out

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h, frame_mask = self.backbone(input_values=input_values, attention_mask=attention_mask)
        out = self.classify_from_hidden(h, frame_mask)
        if return_hidden:
            out["hidden_states"] = h
            out["frame_mask"] = frame_mask
        return out

    def build_metadata_dict(
        self,
        utt_id: str,
        p_fake: float,
        p_real: float,
        duration_sec: Optional[float] = None,
        peak_time_sec: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, object]:
        """Format independent SSL classifier output as structured SSL metadata for Integration LLM."""
        pred_class = 0 if p_fake >= p_real else 1
        pred_label = "FAKE (spoof)" if pred_class == 0 else "REAL (bonafide)"
        confidence = max(p_fake, p_real)
        meta: Dict[str, object] = {
            "utt_id": utt_id,
            "ssl_backbone": self.backbone.model_name,
            "ssl_layer": self.backbone.selected_layer,
            "pooling": self.pooling_type,
            "pred_class": pred_class,
            "pred_label": pred_label,
            "p_fake": round(float(p_fake), 4),
            "p_real": round(float(p_real), 4),
            "confidence": round(float(confidence), 4),
        }
        if duration_sec is not None:
            meta["duration_sec"] = round(float(duration_sec), 3)
        if peak_time_sec is not None:
            meta["attentive_peak_region_sec"] = [round(peak_time_sec[0], 2), round(peak_time_sec[1], 2)]
        return meta
