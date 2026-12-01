"""Vision Transformer Teacher and Adaptive Resource-Aware Edge Student models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ViTOutput:
    """Structured output for both Teacher ViT and Adaptive Edge Student ViT."""

    liveness_logits: torch.Tensor        # (B, 2): [spoof, bonafide]
    attack_logits: torch.Tensor          # (B, 4): [bonafide, print_photo, video_replay, masked_spoof]
    distill_features: torch.Tensor       # (B, D_distill) projected global representation
    attention_maps: list[torch.Tensor]   # List of (B, H, N, N) attention matrices
    exit_stage: int                      # 2 for fast early-exit, 3 for full refinement


class MultiHeadSelfAttention(nn.Module):
    """Explicit Multi-Head Self-Attention returning attention maps for distillation."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn_dropped = self.attn_drop(attn)

        out = (attn_dropped @ v).transpose(1, 2).reshape(b, n, c)
        out = self.proj_drop(self.proj(out))
        return out, attn


class TransformerBlock(nn.Module):
    """Pre-norm ViT encoder block with residual MLP."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 3.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_map = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_map


class DualStreamPatchEmbed(nn.Module):
    """Fuses spatial RGB patches with spectral (2D FFT + micro-texture) patches."""

    def __init__(self, image_size: int = 96, patch_size: int = 16, embed_dim: int = 256) -> None:
        super().__init__()
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        half = embed_dim // 2
        self.rgb_proj = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, half, kernel_size=patch_size // 2, stride=patch_size // 2),
        )
        self.spec_proj = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, half, kernel_size=patch_size // 2, stride=patch_size // 2),
        )
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )

    def forward(self, rgb: torch.Tensor, spectral: torch.Tensor) -> torch.Tensor:
        r = self.rgb_proj(rgb).flatten(2).transpose(1, 2)
        s = self.spec_proj(spectral).flatten(2).transpose(1, 2)
        return self.fusion(torch.cat([r, s], dim=-1))


class TeacherViTLiveness(nn.Module):
    """High-capacity Dual-Stream Vision Transformer Teacher for face anti-spoofing."""

    def __init__(
        self,
        image_size: int = 96,
        patch_size: int = 16,
        embed_dim: int = 256,
        depth: int = 8,
        num_heads: int = 8,
        distill_dim: int = 128,
    ) -> None:
        super().__init__()
        self.patch_embed = DualStreamPatchEmbed(image_size=image_size, patch_size=patch_size, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_embed = nn.Linear(1, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=3.0, dropout=0.1)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.distill_proj = nn.Linear(embed_dim, distill_dim)
        self.liveness_head = nn.Sequential(
            nn.Linear(embed_dim, 96),
            nn.GELU(),
            nn.Linear(96, 2),
        )
        self.attack_head = nn.Linear(embed_dim, 4)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        rgb: torch.Tensor,
        spectral: torch.Tensor,
        mask_flag: torch.Tensor | None = None,
    ) -> ViTOutput:
        b = rgb.shape[0]
        tokens = self.patch_embed(rgb, spectral)
        cls_tok = self.cls_token.expand(b, -1, -1)
        if mask_flag is not None:
            cls_tok = cls_tok + 0.15 * self.mask_embed(mask_flag.view(b, 1)).unsqueeze(1)

        x = torch.cat([cls_tok, tokens], dim=1) + self.pos_embed
        attn_maps: list[torch.Tensor] = []
        for blk in self.blocks:
            x, attn = blk(x)
            attn_maps.append(attn)

        x = self.norm(x)
        cls_repr = x[:, 0]
        patch_mean = x[:, 1:].mean(dim=1)
        fused = 0.65 * cls_repr + 0.35 * patch_mean

        return ViTOutput(
            liveness_logits=self.liveness_head(fused),
            attack_logits=self.attack_head(fused),
            distill_features=self.distill_proj(fused),
            attention_maps=attn_maps,
            exit_stage=len(self.blocks),
        )


class DepthwiseSeparableStem(nn.Module):
    """Lightweight convolutional stem preserving local high-frequency edges for Edge ViT."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=4, stride=4, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x).flatten(2).transpose(1, 2)


class AdaptiveEdgeViT(nn.Module):
    """Resource-Aware Lightweight Edge Student ViT with Adaptive Confidence Early-Exit."""

    def __init__(
        self,
        image_size: int = 96,
        embed_dim: int = 64,
        depth: int = 3,
        num_heads: int = 4,
        distill_dim: int = 128,
        early_exit_threshold: float = 0.88,
    ) -> None:
        super().__init__()
        self.early_exit_threshold = early_exit_threshold
        grid_size = image_size // 16
        num_patches = grid_size * grid_size

        self.rgb_stem = DepthwiseSeparableStem(3, embed_dim // 2)
        self.spec_stem = DepthwiseSeparableStem(3, embed_dim // 2)
        self.stem_mix = nn.Linear(embed_dim, embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_embed = nn.Linear(1, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=2.0, dropout=0.05)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Projection to align with Teacher's feature space during distillation
        self.distill_proj = nn.Linear(embed_dim, distill_dim)

        # Early-exit head after block 2 (saves ~30% Transformer compute on clear samples)
        self.early_head = nn.Linear(embed_dim, 2)
        self.liveness_head = nn.Sequential(
            nn.Linear(embed_dim, 48),
            nn.GELU(),
            nn.Linear(48, 2),
        )
        self.attack_head = nn.Linear(embed_dim, 4)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self,
        rgb: torch.Tensor,
        spectral: torch.Tensor,
        mask_flag: torch.Tensor | None = None,
        allow_early_exit: bool = False,
    ) -> ViTOutput:
        b = rgb.shape[0]
        r_tok = self.rgb_stem(rgb)
        s_tok = self.spec_stem(spectral)
        tokens = self.stem_mix(torch.cat([r_tok, s_tok], dim=-1))

        cls_tok = self.cls_token.expand(b, -1, -1)
        if mask_flag is not None:
            cls_tok = cls_tok + 0.15 * self.mask_embed(mask_flag.view(b, 1)).unsqueeze(1)

        x = torch.cat([cls_tok, tokens], dim=1) + self.pos_embed
        attn_maps: list[torch.Tensor] = []

        exit_stage = len(self.blocks)
        for idx, blk in enumerate(self.blocks):
            x, attn = blk(x)
            attn_maps.append(attn)

            # Resource-aware adaptive early exit during single-sample edge inference
            if allow_early_exit and not self.training and idx == len(self.blocks) - 2 and b == 1:
                early_repr = self.norm(x)[:, 0]
                early_logits = self.early_head(early_repr)
                early_conf = float(F.softmax(early_logits, dim=-1).max().item())
                if early_conf >= self.early_exit_threshold:
                    exit_stage = idx + 1
                    return ViTOutput(
                        liveness_logits=early_logits,
                        attack_logits=self.attack_head(early_repr),
                        distill_features=self.distill_proj(early_repr),
                        attention_maps=attn_maps,
                        exit_stage=exit_stage,
                    )

        x = self.norm(x)
        cls_repr = x[:, 0]
        patch_mean = x[:, 1:].mean(dim=1)
        fused = 0.65 * cls_repr + 0.35 * patch_mean

        return ViTOutput(
            liveness_logits=self.liveness_head(fused),
            attack_logits=self.attack_head(fused),
            distill_features=self.distill_proj(fused),
            attention_maps=attn_maps,
            exit_stage=exit_stage,
        )


def count_parameters(model: nn.Module) -> int:
    """Count total trainable/stored parameters (including quantized modules)."""
    total = sum(p.numel() for p in model.parameters())
    if total == 0:
        # Quantized linear layers store packed weights in _packed_params
        for mod in model.modules():
            if hasattr(mod, "weight") and callable(mod.weight):
                try:
                    total += mod.weight().numel()
                except Exception:
                    pass
    return total


def quantize_edge_student(student: AdaptiveEdgeViT) -> nn.Module:
    """Apply PyTorch INT8 dynamic quantization to Linear layers for edge deployment."""
    student_cpu = student.cpu().eval()
    return torch.ao.quantization.quantize_dynamic(
        student_cpu,
        {nn.Linear},
        dtype=torch.qint8,
    )


def model_summary(model: nn.Module) -> dict[str, Any]:
    """Return compact resource footprint statistics for a model."""
    params = count_parameters(model)
    return {
        "parameters": int(params),
        "parameters_m": round(params / 1e6, 4),
    }
