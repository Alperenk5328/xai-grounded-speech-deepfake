"""Central configuration for the HuBERT-assisted 3-arm XAI Speech Deepfake system.

Covers Experiments E1-E8 and Stages 1-3 from the technical design document.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ProjectConfig:
    # === Paths ===
    project_root: Path = PROJECT_ROOT
    database_root: Path = field(default_factory=lambda: PROJECT_ROOT / "database")
    res_root: Path = field(default_factory=lambda: PROJECT_ROOT / "res")
    xai_text_root: Path = field(default_factory=lambda: PROJECT_ROOT / "XAI_text")
    output_root: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "hubert_branch")

    # === Audio preprocessing (Section 1: 16 kHz mono) ===
    sample_rate: int = 16000
    max_audio_sec: float = 6.0  # Keeps VRAM bounded on 4 GB GPUs (RTX 3050 Ti)

    # === Arm A: SSL Encoder & Classifier (Experiments E1-E4, E8) ===
    # E1/ default: "facebook/hubert-base-ls960"
    # E8 options:  "facebook/wav2vec2-base", "microsoft/wavlm-base"
    ssl_model_name: str = "facebook/hubert-base-ls960"
    ssl_layer: int = 12  # 1..12 for Base models (E2 compares 6, 8, 10, 12)
    pooling_type: str = "mean_std"  # "mean_std" (E1: 1536-d) or "attentive" (E3: 1536-d)
    freeze_ssl: bool = True  # True in Stage 1 / E1
    unfreeze_last_n_layers: int = 0  # >0 in E4 / Stage 3
    mlp_hidden_dims: Tuple[int, int] = (512, 128)
    mlp_dropout: float = 0.3
    num_classes: int = 2  # 0 = Fake (spoof / CON), 1 = Real (bonafide / LA)

    # === Arm B: Projection Layer & Temporal Resampler (Figure 2, E6-E7) ===
    proj_dropout: float = 0.1
    use_resampler: bool = False  # Disabled in initial baseline per Section 1.2 & 8
    resampler_num_tokens: int = 32  # K learned tokens when use_resampler=True
    resampler_num_heads: int = 8

    # === Integration LLM (Figure 3, E5-E7, Stage 2-3) ===
    # Default sized for local 4 GB VRAM GPU (RTX 3050 Ti) with full inputs_embeds access.
    # Can be switched to "Qwen/Qwen2.5-7B-Instruct" or "Qwen/Qwen3-8B" on larger GPUs.
    llm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    load_llm_4bit: bool = True
    use_lora: bool = False  # Enabled in Stage 3 joint refinement
    lora_r: int = 8
    lora_alpha: int = 16
    max_new_tokens: int = 256

    # === Training hyperparameters ===
    seed: int = 42
    batch_size: int = 8
    lr_mlp: float = 1e-3
    lr_ssl_finetune: float = 2e-5
    lr_projector: float = 2e-4
    weight_decay: float = 1e-4
    epochs_stage1: int = 10
    epochs_stage2: int = 3

    def ensure_dirs(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        (self.output_root / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.output_root / "metadata").mkdir(parents=True, exist_ok=True)
        (self.output_root / "explanations").mkdir(parents=True, exist_ok=True)
        (self.output_root / "reports").mkdir(parents=True, exist_ok=True)
