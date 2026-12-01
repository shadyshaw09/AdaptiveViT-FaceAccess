"""Standalone evaluation script to re-compute spoof-attack subset metrics & reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from edge_vit_access.config import load_config
from edge_vit_access.datasets import (
    FaceAntiSpoofDataset,
    build_benchmark_records,
    load_casia_fasd_records,
    load_celeba_spoof_records,
)
from edge_vit_access.evaluation import (
    evaluate_model_on_spoof_subsets,
    generate_evaluation_plots,
    write_spoof_rejection_report,
)
from edge_vit_access.models import AdaptiveEdgeViT, TeacherViTLiveness, quantize_edge_student


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models specifically on spoof-attack subsets")
    parser.add_argument("--dataset", choices=["benchmark_suite", "celeba_spoof", "casia_fasd"], default="benchmark_suite")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--test-samples", type=int, default=240)
    args = parser.parse_args()

    cfg = load_config()
    if args.dataset == "celeba_spoof":
        if not args.data_dir:
            raise ValueError("--data-dir is required for celeba_spoof")
        test_recs = load_celeba_spoof_records(args.data_dir, "test")
        ds_name = "CelebA-Spoof"
    elif args.dataset == "casia_fasd":
        if not args.data_dir:
            raise ValueError("--data-dir is required for casia_fasd")
        test_recs = load_casia_fasd_records(args.data_dir, "test")
        ds_name = "CASIA-FASD"
    else:
        test_recs = build_benchmark_records("test", total=args.test_samples, seed=42)
        ds_name = "CelebA-Spoof / CASIA-FASD Aligned Benchmark Suite"

    test_loader = DataLoader(FaceAntiSpoofDataset(test_recs, cfg.image_size), batch_size=cfg.batch_size, shuffle=False)
    device = torch.device("cpu")

    teacher = TeacherViTLiveness(image_size=cfg.image_size)
    teacher.load_state_dict(torch.load(cfg.models_dir / "teacher_vit.pt", map_location="cpu", weights_only=True))

    base = AdaptiveEdgeViT(image_size=cfg.image_size, early_exit_threshold=cfg.adaptive_exit_confidence)
    base.load_state_dict(torch.load(cfg.models_dir / "student_baseline.pt", map_location="cpu", weights_only=True))

    dist = AdaptiveEdgeViT(image_size=cfg.image_size, early_exit_threshold=cfg.adaptive_exit_confidence)
    dist.load_state_dict(torch.load(cfg.models_dir / "student_distilled.pt", map_location="cpu", weights_only=True))

    quant = quantize_edge_student(dist)

    results = {
        "teacher": evaluate_model_on_spoof_subsets(teacher, test_loader, "Teacher ViT", cfg.models_dir / "teacher_vit.pt", device),
        "student_baseline": evaluate_model_on_spoof_subsets(base, test_loader, "Edge Student (No KD)", cfg.models_dir / "student_baseline.pt", device),
        "student_distilled": evaluate_model_on_spoof_subsets(dist, test_loader, "Adaptive Distilled Edge ViT", cfg.models_dir / "student_distilled.pt", device),
        "student_quantized": evaluate_model_on_spoof_subsets(quant, test_loader, "Quantized INT8 Edge ViT", cfg.models_dir / "student_quantized_int8.pt", device),
    }

    existing_hist = None
    prev_json = cfg.reports_dir / "evaluation_report.json"
    if prev_json.exists():
        try:
            existing_hist = json.loads(prev_json.read_text(encoding="utf-8")).get("training_histories")
        except Exception:
            existing_hist = None

    figures = generate_evaluation_plots(results, existing_hist, cfg.reports_dir / "figures")
    bonafide_count = sum(1 for r in test_recs if r.is_live == 1)
    report = {
        "project": {
            "title": cfg.title,
            "subtitle": cfg.subtitle,
            "course": "CSE 471 — Deep Learning for Computer Vision",
            "student": "Gaurav Sharma (Reg ID: 12314623)",
            "institution": "Lovely Professional University",
        },
        "dataset_summary": {
            "name": ds_name,
            "test_samples": len(test_recs),
            "bonafide_count": bonafide_count,
            "spoof_count": len(test_recs) - bonafide_count,
        },
        "models": results,
        "training_histories": existing_hist or {},
        "figures": figures,
    }
    md_path = write_spoof_rejection_report(report, cfg.reports_dir)
    print(f"Updated evaluation report at {md_path}")


if __name__ == "__main__":
    main()
