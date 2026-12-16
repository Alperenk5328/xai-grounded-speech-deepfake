"""Figure 2 - Arm B: Projection Layer (768 -> d_LLM) and Optional Temporal Resampler.

Mathematical specification from Section 2.1:
  Z = Dropout(GELU(LayerNorm(H) W_p + b_p))
where:
  H in R^(B x T x 768)
  W_p in R^(768 x d_LLM), b_p in R^(d_LLM)
  Z in R^(B x T x d_LLM)

d_LLM is NEVER hardcoded; it is passed dynamically from llm.config.hidden_size.
In the initial baseline (Section 1.2 & 8), Temporal Resampler is disabled (use_resampler=False).
When enabled, PerceiverTemporalResampler compresses T frames into K learned soft tokens.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class SSLProjectionLayer(nn.Module):
    """Figure 2 Projection Layer: LayerNorm(d_ssl) -> Linear(d_ssl -> d_llm) -> GELU -> Dropout."""

    def __init__(self, d_ssl: int = 768, d_llm: int = 1536, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_ssl = int(d_ssl)
        self.d_llm = int(d_llm)
        self.norm = nn.LayerNorm(self.d_ssl)
        self.proj = nn.Linear(self.d_ssl, self.d_llm, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # H: [B, T, d_ssl] -> Z: [B, T, d_llm]
        z = self.norm(h)
        z = self.proj(z)
        z = self.act(z)
        z = self.drop(z)
        return z


class PerceiverTemporalResampler(nn.Module):
    """Section 2.3 Optional Temporal Resampler: T variable frames -> K learned query soft tokens."""

    def __init__(
        self,
        d_llm: int,
        num_latents: int = 32,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_llm = int(d_llm)
        self.num_latents = int(num_latents)
        # Ensure num_heads divides d_llm cleanly
        while self.d_llm % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.latents = nn.Parameter(torch.randn(1, self.num_latents, self.d_llm) * 0.02)
        self.norm_q = nn.LayerNorm(self.d_llm)
        self.norm_kv = nn.LayerNorm(self.d_llm)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.d_llm,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(self.d_llm)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_llm, self.d_llm * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_llm * 2, self.d_llm),
            nn.Dropout(dropout),
        )

    def forward(
        self, z: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compress Z [B, T, d_llm] into [B, K, d_llm] with all-valid token mask [B, K]."""
        bsz = z.shape[0]
        queries = self.latents.expand(bsz, -1, -1)  # [B, K, d_llm]
        q = self.norm_q(queries)
        kv = self.norm_kv(z)

        key_padding_mask = (~frame_mask) if frame_mask is not None else None
        attn_out, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        out = queries + attn_out
        out = out + self.ffn(self.norm_ffn(out))
        token_mask = torch.ones((bsz, self.num_latents), dtype=torch.bool, device=z.device)
        return out, token_mask


class SSLSoftTokenAdapter(nn.Module):
    """Combined Arm B Adapter: Projection Layer + Optional Temporal Resampler (or stride downsampling)."""

    def __init__(
        self,
        d_ssl: int,
        d_llm: int,
        dropout: float = 0.1,
        use_resampler: bool = False,
        resampler_num_tokens: int = 32,
        resampler_num_heads: int = 8,
        max_unresampled_tokens: int = 150,
    ) -> None:
        super().__init__()
        self.projection = SSLProjectionLayer(d_ssl=d_ssl, d_llm=d_llm, dropout=dropout)
        self.use_resampler = bool(use_resampler)
        self.max_unresampled_tokens = int(max_unresampled_tokens)
        self.resampler: Optional[PerceiverTemporalResampler] = None
        if self.use_resampler:
            self.resampler = PerceiverTemporalResampler(
                d_llm=d_llm,
                num_latents=resampler_num_tokens,
                num_heads=resampler_num_heads,
                dropout=dropout,
            )

    def forward(
        self, h: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map SSL hidden states H [B, T, d_ssl] to LLM soft tokens [B, T_out, d_llm] + mask."""
        z = self.projection(h)  # [B, T, d_llm]
        if self.use_resampler and self.resampler is not None:
            return self.resampler(z, frame_mask=frame_mask)

        if frame_mask is None:
            frame_mask = torch.ones((z.shape[0], z.shape[1]), dtype=torch.bool, device=z.device)

        # Keep time sequence intact; optionally cap ultra-long sequences on 4 GB GPUs via adaptive avg pool
        if self.max_unresampled_tokens > 0 and z.shape[1] > self.max_unresampled_tokens:
            # Downsample along time while preserving temporal ordering
            z_t = z.transpose(1, 2)  # [B, d_llm, T]
            z_pooled = nn.functional.adaptive_avg_pool1d(z_t, self.max_unresampled_tokens)
            z = z_pooled.transpose(1, 2)
            mask_f = frame_mask.unsqueeze(1).float()
            m_pooled = nn.functional.adaptive_max_pool1d(mask_f, self.max_unresampled_tokens)
            frame_mask = m_pooled.squeeze(1) > 0.5
        return z, frame_mask
