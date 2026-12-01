"""Configuration utilities for the Adaptive ViT Face-Access pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline_config.yaml"


@dataclass
class PipelineConfig:
    """Central configuration for training, distillation, and inference."""

    title: str = "Adaptive Vision Transformer Distillation for Resource-Aware Real-Time Edge AI"
    subtitle: str = "Two-Stage Mask-Aware Face-Access & Liveness Anti-Spoofing Pipeline"
    image_size: int = 96
    liveness_threshold: float = 0.50
    mask_occlusion_threshold: float = 0.28
    adaptive_exit_confidence: float = 0.88

    # Distillation hyperparameters
    epochs: int = 18
    batch_size: int = 32
    learning_rate: float = 1.2e-3
    base_temperature: float = 3.5
    max_temperature: float = 6.0
    alpha_kd: float = 0.55
    beta_attention: float = 0.25
    gamma_task: float = 0.20

    # Paths
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")
    reports_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "reports")
    demo_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "demo_samples")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PipelineConfig":
        project = raw.get("project", {})
        pipe = raw.get("pipeline", {})
        dist = raw.get("distillation", {})
        return cls(
            title=project.get("title", cls.title),
            subtitle=project.get("subtitle", cls.subtitle),
            image_size=int(pipe.get("image_size", cls.image_size)),
            liveness_threshold=float(pipe.get("liveness_threshold", cls.liveness_threshold)),
            mask_occlusion_threshold=float(pipe.get("mask_occlusion_threshold", cls.mask_occlusion_threshold)),
            adaptive_exit_confidence=float(pipe.get("adaptive_exit_confidence", cls.adaptive_exit_confidence)),
            epochs=int(dist.get("epochs", cls.epochs)),
            batch_size=int(dist.get("batch_size", cls.batch_size)),
            learning_rate=float(dist.get("learning_rate", cls.learning_rate)),
            base_temperature=float(dist.get("base_temperature", cls.base_temperature)),
            max_temperature=float(dist.get("max_temperature", cls.max_temperature)),
            alpha_kd=float(dist.get("alpha_kd", cls.alpha_kd)),
            beta_attention=float(dist.get("beta_attention", cls.beta_attention)),
            gamma_task=float(dist.get("gamma_task", cls.gamma_task)),
        )


def load_config(path: Path | str | None = None) -> PipelineConfig:
    """Load configuration from YAML, falling back to defaults if missing."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return PipelineConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return PipelineConfig.from_dict(raw)
