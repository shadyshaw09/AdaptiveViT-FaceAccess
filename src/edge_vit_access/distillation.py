"""Adaptive Vision Transformer Knowledge Distillation loss and training loops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .models import AdaptiveEdgeViT, TeacherViTLiveness


@dataclass
class TrainingHistory:
    """Tracks per-epoch training & validation metrics."""

    epochs: list[int]
    train_loss: list[float]
    val_accuracy: list[float]
    val_spoof_rejection: list[float]


class AdaptiveDistillationLoss(nn.Module):
    """Sample-adaptive KD + Attention Map + Feature Alignment loss for Edge ViT.

    Adapts distillation temperature per sample based on:
      1) Teacher predictive entropy (harder/ambiguous spoofs receive higher temperature)
      2) Mask occlusion presence (masked faces rely more on Teacher's upper-face & spectral cues)
    """

    def __init__(
        self,
        base_temp: float = 3.5,
        max_temp: float = 6.0,
        alpha_kd: float = 0.55,
        beta_attention: float = 0.25,
        gamma_task: float = 0.20,
    ) -> None:
        super().__init__()
        self.base_temp = base_temp
        self.max_temp = max_temp
        self.alpha_kd = alpha_kd
        self.beta_attention = beta_attention
        self.gamma_task = gamma_task

    def forward(
        self,
        student_out: Any,
        teacher_out: Any,
        live_targets: torch.Tensor,
        attack_targets: torch.Tensor,
        is_masked: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # 1. Hard task loss (liveness + auxiliary attack subtype + early-exit calibration)
        ce_live = F.cross_entropy(student_out.liveness_logits, live_targets)
        ce_attack = F.cross_entropy(student_out.attack_logits, attack_targets)
        task_loss = 0.75 * ce_live + 0.25 * ce_attack

        # 2. Sample-adaptive temperature from teacher uncertainty + mask difficulty
        with torch.no_grad():
            t_probs = F.softmax(teacher_out.liveness_logits, dim=-1)
            entropy = -(t_probs * torch.log(t_probs.clamp(min=1e-6))).sum(dim=-1)
            norm_entropy = (entropy / 0.6931).clamp(0.0, 1.0)
            difficulty = (0.65 * norm_entropy + 0.35 * is_masked).clamp(0.0, 1.0)
            temps = self.base_temp + (self.max_temp - self.base_temp) * difficulty  # (B,)
            sample_weights = 1.0 + 0.45 * difficulty

        t_col = temps.unsqueeze(-1)
        s_log_p = F.log_softmax(student_out.liveness_logits / t_col, dim=-1)
        t_p = F.softmax(teacher_out.liveness_logits / t_col, dim=-1)
        kl_per_sample = F.kl_div(s_log_p, t_p, reduction="none").sum(dim=-1) * (temps ** 2)
        kd_live = (kl_per_sample * sample_weights).mean()

        s_att_log_p = F.log_softmax(student_out.attack_logits / self.base_temp, dim=-1)
        t_att_p = F.softmax(teacher_out.attack_logits / self.base_temp, dim=-1)
        kd_attack = F.kl_div(s_att_log_p, t_att_p, reduction="batchmean") * (self.base_temp ** 2)
        kd_loss = 0.80 * kd_live + 0.20 * kd_attack

        # 3. Feature & Attention Alignment
        feat_cos = 1.0 - F.cosine_similarity(
            student_out.distill_features,
            teacher_out.distill_features.detach(),
            dim=-1,
        ).mean()
        feat_mse = F.mse_loss(student_out.distill_features, teacher_out.distill_features.detach())

        # Mean attention distribution over heads for final Transformer layer
        s_attn = student_out.attention_maps[-1].mean(dim=1)  # (B, N, N)
        t_attn = teacher_out.attention_maps[-1].detach().mean(dim=1)
        attn_loss = F.mse_loss(s_attn, t_attn)

        align_loss = 0.50 * feat_cos + 0.25 * feat_mse + 0.25 * attn_loss

        total = self.gamma_task * task_loss + self.alpha_kd * kd_loss + self.beta_attention * align_loss
        stats = {
            "total": float(total.item()),
            "task": float(task_loss.item()),
            "kd": float(kd_loss.item()),
            "align": float(align_loss.item()),
        }
        return total, stats


@torch.no_grad()
def _quick_eval(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct, total = 0, 0
    spoof_rejected, spoof_total = 0, 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        spec = batch["spectral"].to(device)
        live = batch["is_live"].to(device)
        mask = batch["is_masked"].to(device)
        out = model(rgb, spec, mask_flag=mask)
        preds = out.liveness_logits.argmax(dim=-1)
        correct += int((preds == live).sum().item())
        total += int(live.numel())

        spoof_mask = live == 0
        if spoof_mask.any():
            spoof_rejected += int((preds[spoof_mask] == 0).sum().item())
            spoof_total += int(spoof_mask.sum().item())

    acc = correct / max(1, total)
    srr = spoof_rejected / max(1, spoof_total)
    return acc, srr


def train_teacher(
    teacher: TeacherViTLiveness,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 14,
    lr: float = 1e-3,
    device: torch.device | None = None,
) -> TrainingHistory:
    """Train the high-capacity Dual-Stream ViT Teacher model."""
    dev = device or torch.device("cpu")
    teacher.to(dev)
    optimizer = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = TrainingHistory([], [], [], [])
    for ep in range(1, epochs + 1):
        teacher.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            rgb = batch["rgb"].to(dev)
            spec = batch["spectral"].to(dev)
            live = batch["is_live"].to(dev)
            attack = batch["attack_label"].to(dev)
            mask = batch["is_masked"].to(dev)

            optimizer.zero_grad()
            out = teacher(rgb, spec, mask_flag=mask)
            loss = 0.75 * F.cross_entropy(out.liveness_logits, live) + 0.25 * F.cross_entropy(out.attack_logits, attack)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.5)
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        val_acc, val_srr = _quick_eval(teacher, val_loader, dev)
        history.epochs.append(ep)
        history.train_loss.append(round(running_loss / max(1, steps), 4))
        history.val_accuracy.append(round(val_acc, 4))
        history.val_spoof_rejection.append(round(val_srr, 4))
    return history


def train_student_baseline(
    student: AdaptiveEdgeViT,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 14,
    lr: float = 1.2e-3,
    device: torch.device | None = None,
) -> TrainingHistory:
    """Train the lightweight Edge Student WITHOUT distillation (ablation baseline)."""
    dev = device or torch.device("cpu")
    student.to(dev)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = TrainingHistory([], [], [], [])
    for ep in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            rgb = batch["rgb"].to(dev)
            spec = batch["spectral"].to(dev)
            live = batch["is_live"].to(dev)
            attack = batch["attack_label"].to(dev)
            mask = batch["is_masked"].to(dev)

            optimizer.zero_grad()
            out = student(rgb, spec, mask_flag=mask)
            loss = 0.75 * F.cross_entropy(out.liveness_logits, live) + 0.25 * F.cross_entropy(out.attack_logits, attack)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1
        scheduler.step()

        val_acc, val_srr = _quick_eval(student, val_loader, dev)
        history.epochs.append(ep)
        history.train_loss.append(round(running_loss / max(1, steps), 4))
        history.val_accuracy.append(round(val_acc, 4))
        history.val_spoof_rejection.append(round(val_srr, 4))
    return history


def train_student_adaptive_distilled(
    student: AdaptiveEdgeViT,
    teacher: TeacherViTLiveness,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 16,
    lr: float = 1.2e-3,
    base_temp: float = 3.5,
    max_temp: float = 6.0,
    alpha_kd: float = 0.55,
    beta_attention: float = 0.25,
    gamma_task: float = 0.20,
    device: torch.device | None = None,
) -> TrainingHistory:
    """Distill knowledge from TeacherViT into AdaptiveEdgeViT using Adaptive KD."""
    dev = device or torch.device("cpu")
    teacher.to(dev).eval()
    student.to(dev)

    criterion = AdaptiveDistillationLoss(
        base_temp=base_temp,
        max_temp=max_temp,
        alpha_kd=alpha_kd,
        beta_attention=beta_attention,
        gamma_task=gamma_task,
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history = TrainingHistory([], [], [], [])
    for ep in range(1, epochs + 1):
        student.train()
        running_loss = 0.0
        steps = 0
        for batch in train_loader:
            rgb = batch["rgb"].to(dev)
            spec = batch["spectral"].to(dev)
            live = batch["is_live"].to(dev)
            attack = batch["attack_label"].to(dev)
            mask = batch["is_masked"].to(dev)

            with torch.no_grad():
                t_out = teacher(rgb, spec, mask_flag=mask)

            optimizer.zero_grad()
            s_out = student(rgb, spec, mask_flag=mask, allow_early_exit=False)
            loss, _ = criterion(s_out, t_out, live, attack, mask)

            # Calibrate the early-exit head on block-2 representations
            b = rgb.shape[0]
            tokens = student.stem_mix(torch.cat([student.rgb_stem(rgb), student.spec_stem(spec)], dim=-1))
            cls_tok = student.cls_token.expand(b, -1, -1) + 0.15 * student.mask_embed(mask.view(b, 1)).unsqueeze(1)
            x_early = torch.cat([cls_tok, tokens], dim=1) + student.pos_embed
            for b_idx in range(len(student.blocks) - 1):
                x_early, _ = student.blocks[b_idx](x_early)
            early_logits = student.early_head(student.norm(x_early)[:, 0])
            early_loss = F.cross_entropy(early_logits, live)

            total_loss = loss + 0.25 * early_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
            optimizer.step()

            running_loss += float(total_loss.item())
            steps += 1
        scheduler.step()

        val_acc, val_srr = _quick_eval(student, val_loader, dev)
        history.epochs.append(ep)
        history.train_loss.append(round(running_loss / max(1, steps), 4))
        history.val_accuracy.append(round(val_acc, 4))
        history.val_spoof_rejection.append(round(val_srr, 4))
    return history
