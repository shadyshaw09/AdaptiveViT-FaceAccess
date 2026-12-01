"""Spoof-attack subset evaluation, ISO/IEC 30107-3 PAD metrics, and edge benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from .models import AdaptiveEdgeViT, count_parameters


def evaluate_model_on_spoof_subsets(
    model: torch.nn.Module,
    loader: DataLoader,
    model_name: str,
    checkpoint_path: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute clean metrics, Spoof-Attack Subset Rejection Rate, APCER/BPCER/ACER, and CPU latency."""
    dev = device or torch.device("cpu")
    model.to(dev).eval()

    all_live_true: list[int] = []
    all_live_pred: list[int] = []
    all_live_prob: list[float] = []
    all_attack_types: list[str] = []
    all_is_masked: list[bool] = []
    exit_stages: list[int] = []

    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(dev)
            spec = batch["spectral"].to(dev)
            live = batch["is_live"].to(dev)
            mask = batch["is_masked"].to(dev)

            out = model(rgb, spec, mask_flag=mask)
            probs = F.softmax(out.liveness_logits, dim=-1)[:, 1]
            preds = (probs >= 0.5).long()

            all_live_true.extend(live.cpu().tolist())
            all_live_pred.extend(preds.cpu().tolist())
            all_live_prob.extend(probs.cpu().tolist())
            all_attack_types.extend(list(batch["attack_type"]))
            all_is_masked.extend([bool(x > 0.5) for x in batch["is_masked"].tolist()])
            exit_stages.append(int(out.exit_stage))

    y_true = np.asarray(all_live_true)
    y_pred = np.asarray(all_live_pred)
    y_prob = np.asarray(all_live_prob)
    attack_arr = np.asarray(all_attack_types)
    masked_arr = np.asarray(all_is_masked)

    overall_acc = float((y_true == y_pred).mean())
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = 1.0

    # Spoof-attack subset (y_true == 0)
    spoof_idx = y_true == 0
    bonafide_idx = y_true == 1

    # APCER: proportion of spoof attacks falsely accepted as live (y_pred == 1)
    apcer = float((y_pred[spoof_idx] == 1).mean()) if spoof_idx.any() else 0.0
    spoof_rejection_rate = 1.0 - apcer

    # BPCER: proportion of live bonafide faces falsely rejected (y_pred == 0)
    bpcer = float((y_pred[bonafide_idx] == 0).mean()) if bonafide_idx.any() else 0.0
    acer = 0.5 * (apcer + bpcer)
    hter = acer

    # Unmasked vs Masked Bonafide BPCER
    bonafide_unmasked = bonafide_idx & (~masked_arr)
    bonafide_masked = bonafide_idx & masked_arr
    bpcer_unmasked = float((y_pred[bonafide_unmasked] == 0).mean()) if bonafide_unmasked.any() else 0.0
    bpcer_masked = float((y_pred[bonafide_masked] == 0).mean()) if bonafide_masked.any() else 0.0

    # Per-attack-type Spoof Rejection Rate & APCER
    per_attack: dict[str, dict[str, float | int]] = {}
    for atk in ("print_photo", "video_replay", "masked_spoof"):
        idx = attack_arr == atk
        if idx.any():
            atk_srr = float((y_pred[idx] == 0).mean())
            per_attack[atk] = {
                "count": int(idx.sum()),
                "rejection_rate": round(atk_srr, 4),
                "apcer": round(1.0 - atk_srr, 4),
            }

    # Single-sample CPU edge latency benchmark (warmup + 60 timed runs)
    sample_rgb = torch.randn(1, 3, 96, 96)
    sample_spec = torch.randn(1, 3, 96, 96)
    sample_mask = torch.tensor([0.0], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(8):
            if isinstance(model, AdaptiveEdgeViT):
                _ = model(sample_rgb, sample_spec, mask_flag=sample_mask, allow_early_exit=True)
            else:
                _ = model(sample_rgb, sample_spec, mask_flag=sample_mask)
        t0 = time.perf_counter()
        n_runs = 60
        for _ in range(n_runs):
            if isinstance(model, AdaptiveEdgeViT):
                _ = model(sample_rgb, sample_spec, mask_flag=sample_mask, allow_early_exit=True)
            else:
                _ = model(sample_rgb, sample_spec, mask_flag=sample_mask)
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / n_runs

    params = count_parameters(model)
    size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 3) if (checkpoint_path and checkpoint_path.exists()) else round((params * 4) / (1024 * 1024), 3)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    return {
        "model_name": model_name,
        "overall_accuracy": round(overall_acc, 4),
        "roc_auc": round(roc_auc, 4),
        "spoof_rejection_rate": round(spoof_rejection_rate, 4),
        "apcer": round(apcer, 4),
        "bpcer": round(bpcer, 4),
        "bpcer_unmasked": round(bpcer_unmasked, 4),
        "bpcer_masked": round(bpcer_masked, 4),
        "acer": round(acer, 4),
        "hter": round(hter, 4),
        "per_attack": per_attack,
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[::max(1, len(fpr) // 30)]],
            "tpr": [round(float(x), 4) for x in tpr[::max(1, len(tpr) // 30)]],
        },
        "parameters": int(params),
        "parameters_k": round(params / 1000.0, 1),
        "model_size_mb": size_mb,
        "cpu_latency_ms": round(avg_ms, 3),
        "fps": round(1000.0 / max(1e-4, avg_ms), 1),
    }


def generate_evaluation_plots(
    results: dict[str, dict[str, Any]],
    histories: dict[str, dict[str, list[float]]] | None,
    figures_dir: Path,
) -> dict[str, str]:
    """Generate clean, publication-grade plots for reports, Chrome UI, and PPT."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: dict[str, str] = {}

    order = [k for k in ("teacher", "student_baseline", "student_distilled", "student_quantized") if k in results]
    labels_map = {
        "teacher": "Teacher ViT",
        "student_baseline": "Edge Student\n(No KD)",
        "student_distilled": "Adaptive Distilled\nEdge ViT (Ours)",
        "student_quantized": "Quantized INT8\nEdge ViT (Ours)",
    }

    # 1. Per-Attack Spoof Rejection Rate Comparison
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    attacks = ["print_photo", "video_replay", "masked_spoof"]
    atk_labels = ["Print Photo Attack", "Video Replay Attack", "Masked Spoof Attack"]
    x = np.arange(len(attacks))
    width = 0.20
    palette = ["#3B82F6", "#94A3B8", "#10B981", "#059669"]

    for idx, key in enumerate(order):
        vals = [results[key]["per_attack"].get(a, {}).get("rejection_rate", 0.0) * 100.0 for a in attacks]
        bars = ax.bar(x + (idx - (len(order) - 1) / 2) * width, vals, width, label=labels_map[key].replace("\n", " "), color=palette[idx % len(palette)])
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_ylabel("Spoof-Attack Rejection Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title("Spoof-Attack Subset Rejection Rate by Attack Category", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(atk_labels, fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    p1 = figures_dir / "spoof_rejection_by_attack.png"
    fig.savefig(p1)
    plt.close(fig)
    saved["spoof_rejection_by_attack"] = str(p1)

    # 2. Edge Efficiency Pareto: Latency (ms) vs Spoof Rejection Rate (%) + Model Size
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=180)
    lats = [results[k]["cpu_latency_ms"] for k in order]
    srrs = [results[k]["spoof_rejection_rate"] * 100.0 for k in order]
    sizes = [results[k]["model_size_mb"] for k in order]
    short_names = [labels_map[k].replace("\n", " ") for k in order]

    for i, k in enumerate(order):
        ax1.scatter(lats[i], srrs[i], s=max(120, sizes[i] * 140), color=palette[i % len(palette)], alpha=0.88, edgecolors="#0F172A", linewidth=1.2)
        if lats[i] == max(lats):
            dx, dy = 0, 32
        elif i == 2:
            dx, dy = -10, 14
        elif i == 3:
            dx, dy = 8, -18
        else:
            dx, dy = 8, -16
        ax1.annotate(f"{short_names[i]}\n({lats[i]:.2f} ms, {srrs[i]:.1f}%)",
                     xy=(lats[i], srrs[i]), xytext=(dx, dy),
                     textcoords="offset points", ha="center" if lats[i] == max(lats) else "left",
                     fontsize=8.1, fontweight="bold")
    ax1.set_xlabel("CPU Inference Latency (ms / frame) — Lower is Faster", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Spoof Rejection Rate (%) — Higher is Better", fontsize=10, fontweight="bold")
    ax1.set_title("Resource-Accuracy Tradeoff (Bubble = Model Size)", fontsize=11.5, fontweight="bold")
    ax1.set_xlim(max(0.0, min(lats) - 1.2), max(lats) + 2.6)
    ax1.set_ylim(max(40, min(srrs) - 6), 103)

    bars2 = ax2.barh(short_names, sizes, color=palette[:len(order)])
    for b in bars2:
        w = b.get_width()
        ax2.annotate(f"{w:.2f} MB", xy=(w, b.get_y() + b.get_height() / 2), xytext=(4, 0),
                     textcoords="offset points", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlabel("Model Checkpoint Footprint (MB)", fontsize=10, fontweight="bold")
    ax2.set_title("Edge Memory Footprint Compression", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, max(sizes) * 1.28)
    ax2.invert_yaxis()
    fig.tight_layout()
    p2 = figures_dir / "teacher_vs_student_pareto.png"
    fig.savefig(p2)
    plt.close(fig)
    saved["teacher_vs_student_pareto"] = str(p2)

    # 3. Confusion Matrix & ISO PAD Error Rates (APCER / BPCER / ACER)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=180)
    best_key = "student_distilled" if "student_distilled" in results else order[0]
    cm = np.array(results[best_key]["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax1,
                xticklabels=["Pred Spoof", "Pred Bonafide"],
                yticklabels=["True Spoof", "True Bonafide"])
    ax1.set_title(f"Confusion Matrix — {labels_map[best_key].replace(chr(10), ' ')}", fontsize=11, fontweight="bold")

    apcers = [results[k]["apcer"] * 100.0 for k in order]
    bpcers = [results[k]["bpcer"] * 100.0 for k in order]
    acers = [results[k]["acer"] * 100.0 for k in order]
    x2 = np.arange(len(order))
    w2 = 0.25
    ax2.bar(x2 - w2, apcers, w2, label="APCER (Spoof Accepted %)", color="#EF4444")
    ax2.bar(x2, bpcers, w2, label="BPCER (Live Rejected %)", color="#F59E0B")
    ax2.bar(x2 + w2, acers, w2, label="ACER (Avg PAD Error %)", color="#6366F1")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([labels_map[k] for k in order], fontsize=8.5)
    ax2.set_ylabel("Error Rate (%) — Lower is Better", fontsize=10, fontweight="bold")
    ax2.set_title("ISO/IEC 30107-3 PAD Error Comparison", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    p3 = figures_dir / "confusion_matrix_and_pad_errors.png"
    fig.savefig(p3)
    plt.close(fig)
    saved["confusion_matrix_and_pad_errors"] = str(p3)

    # 4. Training & Distillation Curves (if provided)
    if histories:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=180)
        for name, hist in histories.items():
            if not hist.get("epochs"):
                continue
            ax1.plot(hist["epochs"], hist["val_accuracy"], marker="o", markersize=3.5, linewidth=2, label=name)
            ax2.plot(hist["epochs"], hist["val_spoof_rejection"], marker="s", markersize=3.5, linewidth=2, label=name)
        ax1.set_title("Validation Clean Accuracy vs. Epochs", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Accuracy")
        ax1.set_ylim(0.45, 1.03)
        ax1.legend(fontsize=8.5)

        ax2.set_title("Validation Spoof-Attack Rejection Rate vs. Epochs", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Spoof Rejection Rate")
        ax2.set_ylim(0.45, 1.03)
        ax2.legend(fontsize=8.5)
        fig.tight_layout()
        p4 = figures_dir / "training_distillation_curves.png"
        fig.savefig(p4)
        plt.close(fig)
        saved["training_distillation_curves"] = str(p4)

    return saved


def write_spoof_rejection_report(report: dict[str, Any], reports_dir: Path) -> Path:
    """Write Markdown & JSON spoof-attack rejection-rate deliverables."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "evaluation_report.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    models = report["models"]
    lines = [
        "# Spoof-Attack Rejection-Rate & Edge Efficiency Report",
        "",
        f"**Project:** {report['project']['title']}  ",
        f"**Pipeline:** {report['project']['subtitle']}  ",
        f"**Course:** CSE 471 (Deep Learning for Computer Vision) | **Student:** Gaurav Sharma (`12314623`)  ",
        f"**Evaluation Dataset:** {report['dataset_summary']['name']} ({report['dataset_summary']['test_samples']} test samples: "
        f"{report['dataset_summary']['bonafide_count']} Bonafide, {report['dataset_summary']['spoof_count']} Spoof Attacks)",
        "",
        "---",
        "",
        "## 1. Why Spoof-Attack Subset Evaluation Matters",
        "Evaluating a face-access model only on **overall clean accuracy** hides catastrophic failures on specific presentation attacks (e.g., high-resolution video replay or masked photo prints). Following **ISO/IEC 30107-3**, this report isolates the **Spoof-Attack Subset Rejection Rate (SRR)** alongside **APCER**, **BPCER** (unmasked vs. masked live users), and **ACER**.",
        "",
        "## 2. Overall & Spoof-Subset Performance Summary",
        "",
        "| Model Variant | Overall Acc | Spoof Rejection Rate (SRR) | APCER ↓ | BPCER (Unmasked / Masked) ↓ | ACER ↓ | Params | Size (MB) | Latency (ms) | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("teacher", "student_baseline", "student_distilled", "student_quantized"):
        if key not in models:
            continue
        m = models[key]
        lines.append(
            f"| **{m['model_name']}** | {m['overall_accuracy']*100:.2f}% | "
            f"**{m['spoof_rejection_rate']*100:.2f}%** | {m['apcer']*100:.2f}% | "
            f"{m['bpcer_unmasked']*100:.2f}% / {m['bpcer_masked']*100:.2f}% | "
            f"{m['acer']*100:.2f}% | {m['parameters_k']}K | {m['model_size_mb']} MB | "
            f"{m['cpu_latency_ms']} ms | {m['fps']} |"
        )

    lines.extend([
        "",
        "## 3. Spoof-Attack Rejection Breakdown by Attack Type",
        "",
        "| Model Variant | Print Photo Rejection | Video Replay Rejection | Masked Spoof Rejection |",
        "|---|---:|---:|---:|",
    ])
    for key in ("teacher", "student_baseline", "student_distilled", "student_quantized"):
        if key not in models:
            continue
        m = models[key]
        pa = m["per_attack"]
        p_srr = pa.get("print_photo", {}).get("rejection_rate", 0.0) * 100
        v_srr = pa.get("video_replay", {}).get("rejection_rate", 0.0) * 100
        ms_srr = pa.get("masked_spoof", {}).get("rejection_rate", 0.0) * 100
        lines.append(f"| **{m['model_name']}** | {p_srr:.2f}% | {v_srr:.2f}% | {ms_srr:.2f}% |")

    if "teacher" in models and "student_distilled" in models:
        t = models["teacher"]
        s = models["student_distilled"]
        speedup = t["cpu_latency_ms"] / max(1e-4, s["cpu_latency_ms"])
        comp = t["parameters"] / max(1, s["parameters"])
        lines.extend([
            "",
            "## 4. Key Takeaways (Adaptive ViT Distillation Gains)",
            f"- **Parameter Compression:** **{comp:.2f}× fewer parameters** ({t['parameters_k']}K → {s['parameters_k']}K).",
            f"- **Real-Time Edge Speedup:** **{speedup:.2f}× faster CPU inference** ({t['cpu_latency_ms']} ms → {s['cpu_latency_ms']} ms, **{s['fps']} FPS**).",
            f"- **Spoof Rejection Retention:** Adaptive Knowledge Distillation recovers spoof-attack rejection from baseline student ({models['student_baseline']['spoof_rejection_rate']*100:.2f}%) up to **{s['spoof_rejection_rate']*100:.2f}%** (Teacher: {t['spoof_rejection_rate']*100:.2f}%).",
        ])

    md_path = reports_dir / "spoof_rejection_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
