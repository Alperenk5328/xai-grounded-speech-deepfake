"""Figure 3 - Integration LLM with Soft-Token Injection (inputs_embeds) & 3-Arm Evidence Fusion.

Supports Experiments E5, E6, E7 and Training Stages 2 & 3:
  - E5 (mode="metadata_only"): Prompt receives SSL metadata only (no soft tokens).
  - E6 (mode="soft_tokens"):   Injects SSL soft tokens Z in R^(T_or_K x d_LLM) via inputs_embeds + SSL metadata.
  - E7 (mode="full_fusion"):   Combines Foundation XAI (IG/Saliency/LIME) + OpenSMILE SHAP + HuBERT SSL (soft tokens + metadata).

Enforces the architectural rule from Figure 1 & Figure 3:
  "SSL sınıflandırıcısı bağımsız tespit çıktısı üretir; LLM kanıtları açıklar, tek başına karar otoritesi değildir."
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .projection import SSLSoftTokenAdapter


SYSTEM_PROMPT = (
    "You are an expert forensic speech deepfake analyst. "
    "An independent SSL anti-spoofing classifier has already produced the authoritative detection decision. "
    "Rules:\n"
    "1. NEVER override the classifier's Fake/Real decision; explain the evidence supporting it.\n"
    "2. Ground every temporal, spectral, and acoustic claim strictly in the provided XAI, SHAP, and SSL evidence.\n"
    "3. Do NOT hallucinate unsupported time ranges, frequency bands, or acoustic feature names.\n"
    "4. Structure your output with:\n"
    "I. AUDIO_ABNORMALTY:\n"
    "1. TIME_ABNORMALITY_RANGE: [start-end] seconds\n"
    "2. FREQUENCY_ABNORMALITY_RANGE: [low-high] Hz\n\n"
    "II. EXPLANATION:\n"
    "<concise evidence-grounded acoustic and temporal explanation>"
)


def format_evidence_prompt(
    ssl_metadata: Dict[str, object],
    xai_evidence: Optional[Dict[str, Dict[str, str]]] = None,
    shap_evidence: Optional[str] = None,
    mode: str = "full_fusion",
) -> str:
    """Construct structured user prompt for E5 ('metadata_only'), E6 ('soft_tokens'), or E7 ('full_fusion')."""
    lines: List[str] = ["=== INDEPENDENT SSL CLASSIFIER METADATA (AUTHORITATIVE DECISION) ==="]
    lines.append(f"- Utterance ID: {ssl_metadata.get('utt_id', 'unknown')}")
    lines.append(f"- SSL Backbone: {ssl_metadata.get('ssl_backbone', 'facebook/hubert-base-ls960')} (Layer {ssl_metadata.get('ssl_layer', 12)}, {ssl_metadata.get('pooling', 'mean_std')} pooling)")
    lines.append(f"- Authoritative Decision: {ssl_metadata.get('pred_label', 'FAKE (spoof)')}")
    lines.append(f"- P(fake): {ssl_metadata.get('p_fake', 0.0):.4f} | P(real): {ssl_metadata.get('p_real', 0.0):.4f} | Confidence: {ssl_metadata.get('confidence', 0.0):.4f}")
    if "duration_sec" in ssl_metadata:
        lines.append(f"- Audio Duration: {ssl_metadata['duration_sec']} seconds")
    if "attentive_peak_region_sec" in ssl_metadata:
        pk = ssl_metadata["attentive_peak_region_sec"]
        lines.append(f"- SSL Attentive Peak Time Window: [{pk[0]}-{pk[1]}] seconds")

    if mode == "full_fusion":
        lines.append("\n=== ARM 1: FOUNDATION ANTI-SPOOFING XAI ATTRIBUTIONS (IG / SALIENCY / LIME) ===")
        if xai_evidence:
            for fm_name, methods in xai_evidence.items():
                for m_name, snippet in methods.items():
                    clean_snip = " | ".join(s.strip() for s in snippet.splitlines() if s.strip())
                    lines.append(f"- [{fm_name} - {m_name}]: {clean_snip}")
        else:
            lines.append("- No external Foundation XAI regions provided for this sample.")

        lines.append("\n=== ARM 2: OPENSMILE eGeMAPSv02 ACOUSTIC SHAP TOP CONTRIBUTIONS ===")
        if shap_evidence:
            lines.append(shap_evidence.strip())
        else:
            lines.append("- No external OpenSMILE SHAP features provided for this sample.")

    lines.append(
        "\nTask: Synthesize the provided evidence (and attached SSL audio soft-tokens if present) "
        "into a faithful, human-readable forensic explanation without inventing ungrounded claims."
    )
    return "\n".join(lines)


class IntegrationLLMSystem(nn.Module):
    """Wraps a local Causal LM + SSLSoftTokenAdapter with native inputs_embeds soft-token injection."""

    def __init__(
        self,
        llm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        d_ssl: int = 768,
        load_4bit: bool = True,
        use_resampler: bool = False,
        resampler_num_tokens: int = 32,
        resampler_num_heads: int = 8,
        proj_dropout: float = 0.1,
        use_lora: bool = False,
        lora_r: int = 8,
        lora_alpha: int = 16,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.llm_model_name = llm_model_name
        self.device_target = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_cfg = None
        if load_4bit and self.device_target.type == "cuda":
            try:
                from transformers import BitsAndBytesConfig
                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            except Exception:
                quant_cfg = None

        load_kwargs: Dict[str, object] = {"use_kernels": False}
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg
            load_kwargs["device_map"] = {"": self.device_target.index or 0}
        else:
            dtype = torch.float16 if self.device_target.type == "cuda" else torch.float32
            load_kwargs["dtype"] = dtype

        try:
            self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name, **load_kwargs)
        except TypeError:
            load_kwargs.pop("use_kernels", None)
            self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name, **load_kwargs)
        if quant_cfg is None:
            self.llm.to(self.device_target)

        # Freeze base LLM weights (Stage 2 requirement)
        for p in self.llm.parameters():
            p.requires_grad = False

        # Optional Stage 3 LoRA refinement
        self.use_lora = use_lora
        if use_lora:
            from peft import LoraConfig, get_peft_model
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.llm = get_peft_model(self.llm, lora_cfg)

        # Dynamically read d_LLM from actual LLM hidden_size (Section 2.1 requirement)
        self.d_llm: int = int(self.llm.config.hidden_size)
        self.adapter = SSLSoftTokenAdapter(
            d_ssl=d_ssl,
            d_llm=self.d_llm,
            dropout=proj_dropout,
            use_resampler=use_resampler,
            resampler_num_tokens=resampler_num_tokens,
            resampler_num_heads=resampler_num_heads,
        ).to(self.device_target)

        # Pre-tokenize boundary markers around injected SSL soft tokens
        self._audio_bos_ids = self.tokenizer.encode("<|audio_ssl_start|>\n", add_special_tokens=False)
        self._audio_eos_ids = self.tokenizer.encode("\n<|audio_ssl_end|>\n", add_special_tokens=False)

    def _embed_token_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        embed_layer = self.llm.get_input_embeddings()
        return embed_layer(token_ids)

    def _build_chat_prefix_and_target_ids(
        self, user_prompt: str, target_text: Optional[str] = None
    ) -> Tuple[List[int], List[int], List[int]]:
        """Split chat template around where soft tokens are injected (at start of user turn)."""
        messages_prefix = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "__AUDIO_SLOT__" + user_prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages_prefix, tokenize=False, add_generation_prompt=True
        )
        before_slot, after_slot = rendered.split("__AUDIO_SLOT__", 1)
        prefix_ids = self.tokenizer.encode(before_slot, add_special_tokens=False)
        prompt_tail_ids = self.tokenizer.encode(after_slot, add_special_tokens=False)

        target_ids: List[int] = []
        if target_text is not None:
            target_ids = self.tokenizer.encode(
                target_text + self.tokenizer.eos_token, add_special_tokens=False
            )
        return prefix_ids, prompt_tail_ids, target_ids

    def build_single_inputs_embeds(
        self,
        user_prompt: str,
        ssl_hidden: Optional[torch.Tensor] = None,
        ssl_frame_mask: Optional[torch.Tensor] = None,
        inject_soft_tokens: bool = True,
        target_text: Optional[str] = None,
        max_target_tokens: int = 320,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Construct [1, L_total, d_LLM] inputs_embeds (and [1, L_total] labels if target_text given)."""
        prefix_ids, tail_ids, target_ids = self._build_chat_prefix_and_target_ids(
            user_prompt=user_prompt, target_text=target_text
        )
        if target_ids and len(target_ids) > max_target_tokens:
            target_ids = target_ids[:max_target_tokens]

        dev = self.device_target
        embed_dtype = self.llm.get_input_embeddings().weight.dtype

        parts_embeds: List[torch.Tensor] = []
        prefix_t = torch.tensor([prefix_ids], dtype=torch.long, device=dev)
        parts_embeds.append(self._embed_token_ids(prefix_t))

        if inject_soft_tokens and ssl_hidden is not None:
            # ssl_hidden: [1, T, d_ssl]
            z_tokens, z_mask = self.adapter(
                ssl_hidden.to(dev, dtype=torch.float32),
                frame_mask=ssl_frame_mask.to(dev) if ssl_frame_mask is not None else None,
            )
            valid_z = z_tokens[0][z_mask[0]].unsqueeze(0).to(dtype=embed_dtype)  # [1, T_valid, d_LLM]

            bos_t = torch.tensor([self._audio_bos_ids], dtype=torch.long, device=dev)
            eos_t = torch.tensor([self._audio_eos_ids], dtype=torch.long, device=dev)
            parts_embeds.append(self._embed_token_ids(bos_t))
            parts_embeds.append(valid_z)
            parts_embeds.append(self._embed_token_ids(eos_t))

        tail_t = torch.tensor([tail_ids], dtype=torch.long, device=dev)
        parts_embeds.append(self._embed_token_ids(tail_t))

        prompt_embeds = torch.cat(parts_embeds, dim=1)  # [1, L_prompt, d_LLM]
        if not target_ids:
            return prompt_embeds, None

        target_t = torch.tensor([target_ids], dtype=torch.long, device=dev)
        target_embeds = self._embed_token_ids(target_t)
        full_embeds = torch.cat([prompt_embeds, target_embeds], dim=1)

        ignore_prefix = torch.full(
            (1, prompt_embeds.shape[1]), fill_value=-100, dtype=torch.long, device=dev
        )
        labels = torch.cat([ignore_prefix, target_t], dim=1)
        return full_embeds, labels

    def forward_loss(
        self,
        user_prompts: Sequence[str],
        target_texts: Sequence[str],
        ssl_hiddens: Optional[torch.Tensor] = None,
        ssl_frame_masks: Optional[torch.Tensor] = None,
        inject_soft_tokens: bool = True,
    ) -> torch.Tensor:
        """Compute causal LM alignment loss over a batch (with prompt tokens masked by -100)."""
        losses: List[torch.Tensor] = []
        bsz = len(user_prompts)
        for i in range(bsz):
            h_i = ssl_hiddens[i : i + 1] if ssl_hiddens is not None else None
            m_i = ssl_frame_masks[i : i + 1] if ssl_frame_masks is not None else None
            embeds, labels = self.build_single_inputs_embeds(
                user_prompt=user_prompts[i],
                ssl_hidden=h_i,
                ssl_frame_mask=m_i,
                inject_soft_tokens=inject_soft_tokens,
                target_text=target_texts[i],
            )
            attn_mask = torch.ones((1, embeds.shape[1]), dtype=torch.long, device=embeds.device)
            out = self.llm(inputs_embeds=embeds, attention_mask=attn_mask, labels=labels)
            losses.append(out.loss)
        return torch.stack(losses).mean()

    @torch.no_grad()
    def generate_explanation(
        self,
        ssl_metadata: Dict[str, object],
        ssl_hidden: Optional[torch.Tensor] = None,
        ssl_frame_mask: Optional[torch.Tensor] = None,
        xai_evidence: Optional[Dict[str, Dict[str, str]]] = None,
        shap_evidence: Optional[str] = None,
        mode: str = "full_fusion",
        max_new_tokens: int = 256,
    ) -> str:
        """Generate grounded forensic explanation in mode 'metadata_only' (E5), 'soft_tokens' (E6), or 'full_fusion' (E7)."""
        self.llm.eval()
        self.adapter.eval()

        inject_soft = mode in ("soft_tokens", "full_fusion") and (ssl_hidden is not None)
        user_prompt = format_evidence_prompt(
            ssl_metadata=ssl_metadata,
            xai_evidence=xai_evidence,
            shap_evidence=shap_evidence,
            mode=mode,
        )
        inputs_embeds, _ = self.build_single_inputs_embeds(
            user_prompt=user_prompt,
            ssl_hidden=ssl_hidden,
            ssl_frame_mask=ssl_frame_mask,
            inject_soft_tokens=inject_soft,
            target_text=None,
        )
        attn_mask = torch.ones(
            (1, inputs_embeds.shape[1]), dtype=torch.long, device=inputs_embeds.device
        )
        gen_ids = self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        # Note: HuggingFace generate() with inputs_embeds returns ONLY newly generated token IDs
        # in modern transformers, or prompt+new if input_ids were supplied. Handle both cleanly:
        text = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        return text
