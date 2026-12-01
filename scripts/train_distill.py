"""Train Teacher ViT, Baseline Edge Student, and Adaptive Distilled Edge Student."""

from __future__ import annotations

import argparse
import dataclasses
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
    save_demo_samples,
)
from edge_vit_access.distillation import (
    train_student_adaptive_distilled,
    train_student_baseline,
    train_teacher,
)
from edge_vit_access.evaluation import (
    evaluate_model_on_spoof_subsets,
    generate_evaluation_plots,
    write_spoof_rejection_report,
)
from edge_vit_access.models import (
    AdaptiveEdgeViT,
    TeacherViTLiveness,
    quantize_edge_student,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & Distill Adaptive Edge ViT for Face Anti-Spoofing")
    parser.add_argument("--dataset", choices=["benchmark_suite", "celeba_spoof", "casia_fasd"], default="benchmark_suite")
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to CelebA-Spoof or CASIA-FASD root")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs per training stage")
    parser.add_argument("--train-samples", type=int, default=420)
    parser.add_argument("--val-samples", type=int, default=140)
    parser.add_argument("--test-samples", type=int, default=240)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)
    cfg = load_config()
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    # Save 1-click Chrome demo samples
    save_demo_samples(cfg.demo_data_dir)

    if args.dataset == "celeba_spoof":
        if not args.data_dir:
            raise ValueError("--data-dir is required for celeba_spoof")
        train_recs = load_celeba_spoof_records(args.data_dir, "train")
        val_recs = load_celeba_spoof_records(args.data_dir, "val") if (args.data_dir / "metas" / "intra_test" / "val_label.txt").exists() else train_recs[:200]
        test_recs = load_celeba_spoof_records(args.data_dir, "test")
        ds_name = "CelebA-Spoof"
    elif args.dataset == "casia_fasd":
        if not args.data_dir:
            raise ValueError("--data-dir is required for casia_fasd")
        all_train = load_casia_fasd_records(args.data_dir, "train")
        split_idx = int(len(all_train) * 0.85)
        train_recs, val_recs = all_train[:split_idx], all_train[split_idx:]
        test_recs = load_casia_fasd_records(args.data_dir, "test")
        ds_name = "CASIA-FASD"
    else:
        train_recs = build_benchmark_records("train", total=args.train_samples, seed=42)
        val_recs = build_benchmark_records("val", total=args.val_samples, seed=42)
        test_recs = build_benchmark_records("test", total=args.test_samples, seed=42)
        ds_name = "CelebA-Spoof / CASIA-FASD Aligned Benchmark Suite"

    train_loader = DataLoader(FaceAntiSpoofDataset(train_recs, cfg.image_size), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(FaceAntiSpoofDataset(val_recs, cfg.image_size), batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(FaceAntiSpoofDataset(test_recs, cfg.image_size), batch_size=cfg.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[1/4] Training Teacher ViT on {ds_name} ({len(train_recs)} train, {len(test_recs)} test) using {device}...")
    teacher = TeacherViTLiveness(image_size=cfg.image_size)
    hist_teacher = train_teacher(teacher, train_loader, val_loader, epochs=max(12, args.epochs + 4), lr=5e-4, device=device)
    teacher_ckpt = cfg.models_dir / "teacher_vit.pt"
    torch.save(teacher.state_dict(), teacher_ckpt)

    print("[2/4] Training Baseline Edge Student (without distillation) for ablation...")
    student_base = AdaptiveEdgeViT(image_size=cfg.image_size, early_exit_threshold=cfg.adaptive_exit_confidence)
    hist_base = train_student_baseline(student_base, train_loader, val_loader, epochs=max(4, args.epochs // 2), lr=8e-4, device=device)
    base_ckpt = cfg.models_dir / "student_baseline.pt"
    torch.save(student_base.state_dict(), base_ckpt)

    print("[3/4] Running Adaptive Vision Transformer Knowledge Distillation -> Edge Student...")
    student_dist = AdaptiveEdgeViT(image_size=cfg.image_size, early_exit_threshold=cfg.adaptive_exit_confidence)
    hist_dist = train_student_adaptive_distilled(
        student_dist,
        teacher,
        train_loader,
        val_loader,
        epochs=max(12, args.epochs + 4),
        lr=cfg.learning_rate,
        base_temp=cfg.base_temperature,
        max_temp=cfg.max_temperature,
        alpha_kd=cfg.alpha_kd,
        beta_attention=cfg.beta_attention,
        gamma_task=cfg.gamma_task,
        device=device,
    )
    dist_ckpt = cfg.models_dir / "student_distilled.pt"
    torch.save(student_dist.state_dict(), dist_ckpt)

    print("[4/4] Applying INT8 Dynamic Quantization & evaluating spoof-attack subsets...")
    student_quant = quantize_edge_student(student_dist)
    quant_ckpt = cfg.models_dir / "student_quantized_int8.pt"
    torch.save(student_quant.state_dict(), quant_ckpt)

    results = {
        "teacher": evaluate_model_on_spoof_subsets(teacher, test_loader, "Teacher ViT", teacher_ckpt, device),
        "student_baseline": evaluate_model_on_spoof_subsets(student_base, test_loader, "Edge Student (No KD)", base_ckpt, device),
        "student_distilled": evaluate_model_on_spoof_subsets(student_dist, test_loader, "Adaptive Distilled Edge ViT", dist_ckpt, device),
        "student_quantized": evaluate_model_on_spoof_subsets(student_quant, test_loader, "Quantized INT8 Edge ViT", quant_ckpt, device),
    }

    histories = {
        "Teacher ViT": dataclasses.asdict(hist_teacher),
        "Edge Student (No KD)": dataclasses.asdict(hist_base),
        "Adaptive Distilled Edge ViT (Ours)": dataclasses.asdict(hist_dist),
    }
    figures = generate_evaluation_plots(results, histories, cfg.reports_dir / "figures")

    bonafide_count = sum(1 for r in test_recs if r.is_live == 1)
    spoof_count = len(test_recs) - bonafide_count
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
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "test_samples": len(test_recs),
            "bonafide_count": bonafide_count,
            "spoof_count": spoof_count,
        },
        "models": results,
        "training_histories": histories,
        "figures": figures,
    }
    md_path = write_spoof_rejection_report(report, cfg.reports_dir)
    print(f"Done! Spoof-Attack Rejection Report written to: {md_path}")
    for key, m in results.items():
        print(
            f"  - {m['model_name']}: Acc={m['overall_accuracy']*100:.2f}%, "
            f"SRR={m['spoof_rejection_rate']*100:.2f}%, APCER={m['apcer']*100:.2f}%, "
            f"BPCER={m['bpcer']*100:.2f}%, Latency={m['cpu_latency_ms']} ms ({m['fps']} FPS), Size={m['model_size_mb']} MB"
        )


if __name__ == "__main__":
    main()
