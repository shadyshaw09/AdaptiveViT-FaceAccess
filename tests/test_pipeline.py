"""Unit and integration tests for Adaptive ViT Face-Access & Anti-Spoofing."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from edge_vit_access.datasets import SampleRecord, generate_synthetic_sample
from edge_vit_access.distillation import AdaptiveDistillationLoss
from edge_vit_access.models import AdaptiveEdgeViT, TeacherViTLiveness, count_parameters, quantize_edge_student
from edge_vit_access.pipeline import FaceAccessPipeline
from edge_vit_access.stage1_detector import MaskAwareFaceDetector


def test_stage1_mask_detection_distinguishes_masked_and_unmasked() -> None:
    detector = MaskAwareFaceDetector(mask_occlusion_threshold=0.28)
    unmasked_img = generate_synthetic_sample(
        SampleRecord("u1", is_live=1, attack_type="bonafide", is_masked=False, seed=101),
        size=160,
    )
    masked_img = generate_synthetic_sample(
        SampleRecord("m1", is_live=1, attack_type="bonafide", is_masked=True, seed=202),
        size=160,
    )

    res_u = detector.detect(unmasked_img)
    res_m = detector.detect(masked_img)

    assert res_u.face_detected is True
    assert res_m.face_detected is True
    assert res_u.mask_detected is False
    assert res_m.mask_detected is True
    assert res_m.lower_face_occlusion_ratio > res_u.lower_face_occlusion_ratio


def test_teacher_significantly_larger_than_adaptive_student() -> None:
    teacher = TeacherViTLiveness(image_size=96)
    student = AdaptiveEdgeViT(image_size=96)

    t_params = count_parameters(teacher)
    s_params = count_parameters(student)

    assert t_params > s_params * 5
    quantized = quantize_edge_student(student)
    assert count_parameters(quantized) > 0


def test_adaptive_distillation_loss_runs_backward() -> None:
    teacher = TeacherViTLiveness(image_size=96)
    student = AdaptiveEdgeViT(image_size=96)
    criterion = AdaptiveDistillationLoss()

    rgb = torch.randn(4, 3, 96, 96)
    spec = torch.randn(4, 3, 96, 96)
    live = torch.tensor([1, 0, 1, 0], dtype=torch.long)
    attack = torch.tensor([0, 1, 0, 2], dtype=torch.long)
    mask = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32)

    with torch.no_grad():
        t_out = teacher(rgb, spec, mask_flag=mask)
    s_out = student(rgb, spec, mask_flag=mask)

    loss, stats = criterion(s_out, t_out, live, attack, mask)
    loss.backward()
    assert float(loss.item()) > 0.0
    assert {"total", "task", "kd", "align"} <= set(stats.keys())


def test_end_to_end_pipeline_and_fastapi_routes() -> None:
    pipeline = FaceAccessPipeline()
    live_sample = generate_synthetic_sample(
        SampleRecord("l1", is_live=1, attack_type="bonafide", is_masked=True, seed=202),
        size=160,
    )
    spoof_sample = generate_synthetic_sample(
        SampleRecord("s1", is_live=0, attack_type="video_replay", is_masked=False, seed=404),
        size=160,
    )

    live_dec = pipeline.evaluate_image(live_sample, variant="student_distilled")
    spoof_dec = pipeline.evaluate_image(spoof_sample, variant="student_distilled")
    assert live_dec.mask_detected is True
    assert live_dec.access_granted is True
    assert spoof_dec.access_granted is False
    assert spoof_dec.total_latency_ms > 0.0

    from app.server import get_report, health, index, list_demo_samples

    health_data = health()
    assert health_data["status"] == "ok"
    assert "student_distilled" in health_data["variants"]
    assert "teacher" in health_data["variants"]

    samples = list_demo_samples()
    assert len(samples) >= 5
    report = get_report()
    assert "student_distilled" in report["models"]
    assert "Adaptive Vision Transformer" in index().body.decode("utf-8")
