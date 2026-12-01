"""End-to-end Two-Stage Mask-Aware Face-Access & Anti-Spoofing Pipeline."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image

from .config import PipelineConfig, load_config
from .datasets import ID_TO_ATTACK
from .features import extract_dual_stream_tensors
from .models import AdaptiveEdgeViT, TeacherViTLiveness, quantize_edge_student
from .stage1_detector import MaskAwareFaceDetector, Stage1Result

ModelVariant = Literal["student_distilled", "student_quantized", "student_baseline", "teacher"]


@dataclass
class AccessDecision:
    """Full decision output across Stage 1 (Mask-Aware Detector) & Stage 2 (Liveness ViT)."""

    model_variant: str
    access_granted: bool
    decision_label: str              # "GRANTED (BONAFIDE)" or "REJECTED (SPOOF ATTACK)"
    liveness_probability: float
    spoof_probability: float
    predicted_attack_type: str
    attack_probabilities: dict[str, float]
    face_detected: bool
    bbox: tuple[int, int, int, int]
    mask_detected: bool
    mask_confidence: float
    lower_face_occlusion_ratio: float
    exit_stage: int
    stage1_latency_ms: float
    stage2_latency_ms: float
    total_latency_ms: float
    diagnostics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FaceAccessPipeline:
    """Coordinates Stage 1 mask-aware detection and Stage 2 ViT anti-spoofing."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or load_config()
        self.stage1 = MaskAwareFaceDetector(mask_occlusion_threshold=self.config.mask_occlusion_threshold)
        self.models: dict[str, torch.nn.Module] = {}
        self._load_available_models()

    def _load_available_models(self) -> None:
        models_dir = self.config.models_dir
        img_size = self.config.image_size

        teacher = TeacherViTLiveness(image_size=img_size)
        t_path = models_dir / "teacher_vit.pt"
        if t_path.exists():
            teacher.load_state_dict(torch.load(t_path, map_location="cpu", weights_only=True))
        teacher.eval()
        self.models["teacher"] = teacher

        baseline = AdaptiveEdgeViT(image_size=img_size, early_exit_threshold=self.config.adaptive_exit_confidence)
        b_path = models_dir / "student_baseline.pt"
        if b_path.exists():
            baseline.load_state_dict(torch.load(b_path, map_location="cpu", weights_only=True))
        baseline.eval()
        self.models["student_baseline"] = baseline

        distilled = AdaptiveEdgeViT(image_size=img_size, early_exit_threshold=self.config.adaptive_exit_confidence)
        d_path = models_dir / "student_distilled.pt"
        if d_path.exists():
            distilled.load_state_dict(torch.load(d_path, map_location="cpu", weights_only=True))
        distilled.eval()
        self.models["student_distilled"] = distilled

        # Quantized INT8 version derived directly from distilled student
        self.models["student_quantized"] = quantize_edge_student(distilled)

    def reload(self) -> None:
        """Reload model weights from disk after training."""
        self._load_available_models()

    @torch.no_grad()
    def evaluate_image(
        self,
        image: Image.Image,
        variant: ModelVariant = "student_distilled",
        allow_early_exit: bool = True,
    ) -> AccessDecision:
        """Run full Stage 1 -> Stage 2 inference on an input PIL image."""
        if variant not in self.models:
            raise ValueError(f"Unknown model variant: {variant}")

        s1: Stage1Result = self.stage1.detect(image)
        t2_start = time.perf_counter()

        rgb_t, spec_t, diagnostics = extract_dual_stream_tensors(
            s1.face_crop,
            size=self.config.image_size,
        )
        rgb_b = rgb_t.unsqueeze(0)
        spec_b = spec_t.unsqueeze(0)
        mask_flag = torch.tensor([1.0 if s1.mask_detected else 0.0], dtype=torch.float32)

        model = self.models[variant]
        if isinstance(model, AdaptiveEdgeViT):
            out = model(rgb_b, spec_b, mask_flag=mask_flag, allow_early_exit=allow_early_exit)
        elif variant == "student_quantized":
            out = model(rgb_b, spec_b, mask_flag=mask_flag, allow_early_exit=allow_early_exit)
        else:
            out = model(rgb_b, spec_b, mask_flag=mask_flag)

        stage2_ms = (time.perf_counter() - t2_start) * 1000.0
        total_ms = s1.latency_ms + stage2_ms

        live_probs = F.softmax(out.liveness_logits, dim=-1)[0]
        spoof_prob = float(live_probs[0].item())
        live_prob = float(live_probs[1].item())

        attack_probs_t = F.softmax(out.attack_logits, dim=-1)[0]
        attack_probs = {
            ID_TO_ATTACK[i]: round(float(attack_probs_t[i].item()), 4)
            for i in range(4)
        }
        pred_attack_idx = int(attack_probs_t.argmax().item())
        predicted_attack = ID_TO_ATTACK[pred_attack_idx]

        # Mask-aware slightly more lenient bonafide margin only when lower face is cleanly masked
        # without high-frequency screen/print artifacts.
        threshold = self.config.liveness_threshold
        granted = s1.face_detected and (live_prob >= threshold)
        if granted:
            predicted_attack = "bonafide"
            decision_label = "GRANTED — LIVE ACCESS VERIFIED"
        else:
            if predicted_attack == "bonafide":
                predicted_attack = "masked_spoof" if s1.mask_detected else "print_photo"
            decision_label = f"REJECTED — SPOOF ATTACK ({predicted_attack.replace('_', ' ').upper()})"

        return AccessDecision(
            model_variant=variant,
            access_granted=granted,
            decision_label=decision_label,
            liveness_probability=round(live_prob, 4),
            spoof_probability=round(spoof_prob, 4),
            predicted_attack_type=predicted_attack,
            attack_probabilities=attack_probs,
            face_detected=s1.face_detected,
            bbox=s1.bbox,
            mask_detected=s1.mask_detected,
            mask_confidence=s1.mask_confidence,
            lower_face_occlusion_ratio=s1.lower_face_occlusion_ratio,
            exit_stage=int(out.exit_stage),
            stage1_latency_ms=round(s1.latency_ms, 3),
            stage2_latency_ms=round(stage2_ms, 3),
            total_latency_ms=round(total_ms, 3),
            diagnostics=diagnostics,
        )
