"""Adaptive Vision Transformer Distillation for Resource-Aware Real-Time Edge AI."""

__version__ = "1.0.0"

from .config import PipelineConfig, load_config
from .pipeline import FaceAccessPipeline, AccessDecision

__all__ = [
    "PipelineConfig",
    "load_config",
    "FaceAccessPipeline",
    "AccessDecision",
]
