"""Dual-stream spatial, spectral (2D FFT), and chrominance feature extraction."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import laplace


def pil_to_rgb_array(image: Image.Image, size: int = 96) -> np.ndarray:
    """Resize a PIL image and return float32 RGB array normalized to [0, 1]."""
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Convert [0, 1] RGB image (H, W, 3) to normalized [0, 1] YCbCr."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=-1).astype(np.float32)


def compute_fft_log_spectrum(gray: np.ndarray) -> np.ndarray:
    """Compute centered 2D FFT log-magnitude map normalized to [0, 1].

    Highlights periodic moire grids, screen subpixel harmonics, and halftone dots
    that distinguish replay/print attacks from bonafide skin.
    """
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))
    max_val = float(magnitude.max())
    if max_val > 1e-6:
        magnitude = magnitude / max_val
    return magnitude.astype(np.float32)


def compute_high_freq_residual(gray: np.ndarray) -> np.ndarray:
    """Compute normalized Laplacian high-frequency micro-texture residual."""
    lap = np.abs(laplace(gray.astype(np.float32)))
    p99 = float(np.percentile(lap, 99)) + 1e-6
    return np.clip(lap / p99, 0.0, 1.0).astype(np.float32)


def extract_dual_stream_tensors(
    image: Image.Image,
    size: int = 96,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Convert an RGB image into (rgb_tensor, spectral_tensor, diagnostics).

    Returns:
        rgb_tensor: (3, H, W) tensor normalized around ImageNet-like stats.
        spectral_tensor: (3, H, W) containing [FFT_log_mag, Laplacian_microtexture, Cr-Cb_diff].
        diagnostics: Interpretable scalar indicators for UI/reporting.
    """
    rgb = pil_to_rgb_array(image, size=size)
    ycbcr = rgb_to_ycbcr(rgb)
    gray = ycbcr[..., 0]

    fft_map = compute_fft_log_spectrum(gray)
    micro_tex = compute_high_freq_residual(gray)
    chroma_diff = np.clip((ycbcr[..., 2] - ycbcr[..., 1]) + 0.5, 0.0, 1.0).astype(np.float32)

    spectral = np.stack([fft_map, micro_tex, chroma_diff], axis=0)

    rgb_norm = (rgb.transpose(2, 0, 1) - 0.5) / 0.5
    spec_norm = (spectral - 0.5) / 0.5

    # High-frequency radial energy outside the DC center (moire / screen indicator)
    h, w = fft_map.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    outer_ring = (radius >= min(h, w) * 0.16) & (radius <= min(h, w) * 0.45)
    high_freq_energy = float(fft_map[outer_ring].mean())
    micro_texture_score = float(micro_tex.mean())
    specular_glare_ratio = float((gray > 0.92).mean())

    diagnostics = {
        "fft_outer_energy": round(high_freq_energy, 4),
        "micro_texture_score": round(micro_texture_score, 4),
        "specular_glare_ratio": round(specular_glare_ratio, 4),
        "chroma_balance": round(float(np.abs(ycbcr[..., 2] - 0.5).mean()), 4),
    }
    return torch.from_numpy(rgb_norm), torch.from_numpy(spec_norm), diagnostics
