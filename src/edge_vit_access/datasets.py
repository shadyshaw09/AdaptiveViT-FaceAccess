"""Dataset adapters for CelebA-Spoof, CASIA-FASD, and the built-in benchmark suite."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset

from .features import extract_dual_stream_tensors

ATTACK_LABELS = {
    "bonafide": 0,
    "print_photo": 1,
    "video_replay": 2,
    "masked_spoof": 3,
}
ID_TO_ATTACK = {v: k for k, v in ATTACK_LABELS.items()}


@dataclass(frozen=True)
class SampleRecord:
    """Metadata describing a face-access sample."""

    sample_id: str
    is_live: int  # 1 = Bonafide (Live), 0 = Spoof Attack
    attack_type: str  # bonafide | print_photo | video_replay | masked_spoof
    is_masked: bool
    image_path: Path | None = None
    seed: int = 0


def _render_face_base(rng: np.random.Generator, size: int = 128, masked: bool = False) -> Image.Image:
    """Render a structured synthetic human face with natural skin shading and micro-texture."""
    img = Image.new("RGB", (size, size), color=(
        int(rng.integers(32, 85)),
        int(rng.integers(38, 92)),
        int(rng.integers(45, 105)),
    ))
    draw = ImageDraw.Draw(img)

    # Background subtle gradient
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    grad = ((yy / size) * 28.0 - 14.0)[..., None]
    arr = np.clip(arr + grad, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)

    # Shoulders / neck
    cx, cy = size // 2 + int(rng.integers(-4, 5)), size // 2 + int(rng.integers(-4, 5))
    skin_base = (
        int(rng.integers(175, 232)),
        int(rng.integers(130, 185)),
        int(rng.integers(100, 155)),
    )
    draw.rectangle([cx - size // 4, cy + size // 4, cx + size // 4, size], fill=(55, 70, 95))
    draw.rectangle([cx - size // 10, cy + size // 7, cx + size // 10, cy + size // 3], fill=skin_base)

    # Face oval
    fw = int(size * rng.uniform(0.28, 0.33))
    fh = int(size * rng.uniform(0.35, 0.40))
    draw.ellipse([cx - fw, cy - fh, cx + fw, cy + fh], fill=skin_base)

    # Hair crown
    hair_color = (
        int(rng.integers(20, 65)),
        int(rng.integers(18, 55)),
        int(rng.integers(15, 50)),
    )
    draw.chord([cx - fw - 2, cy - fh - 6, cx + fw + 2, cy - fh // 3], 180, 360, fill=hair_color)

    # Eyes & eyebrows
    eye_y = cy - fh // 5
    eye_dx = fw // 2 - 2
    for side in (-1, 1):
        ex = cx + side * eye_dx
        draw.line([ex - 8, eye_y - 9, ex + 8, eye_y - 10], fill=hair_color, width=2)
        draw.ellipse([ex - 7, eye_y - 4, ex + 7, eye_y + 4], fill=(242, 242, 240))
        draw.ellipse([ex - 3, eye_y - 3, ex + 3, eye_y + 3], fill=(42, 34, 28))

    # Nose bridge
    draw.line([cx, eye_y + 2, cx - 2, cy + 8, cx + 3, cy + 10], fill=(
        max(0, skin_base[0] - 28),
        max(0, skin_base[1] - 26),
        max(0, skin_base[2] - 24),
    ), width=2)

    # Mouth (visible if unmasked)
    mouth_y = cy + fh // 2 - 6
    draw.arc([cx - 12, mouth_y - 4, cx + 12, mouth_y + 6], 0, 180, fill=(165, 78, 82), width=3)

    if masked:
        mask_color = rng.choice([
            (72, 148, 205),   # surgical blue
            (230, 236, 242),  # N95 white
            (46, 52, 60),     # charcoal cloth
        ])
        mask_poly = [
            (cx - fw + 2, cy - 2),
            (cx, cy - 8),
            (cx + fw - 2, cy - 2),
            (cx + fw - 5, cy + fh - 2),
            (cx, cy + fh + 3),
            (cx - fw + 5, cy + fh - 2),
        ]
        draw.polygon(mask_poly, fill=tuple(int(c) for c in mask_color))
        # Mask ear loops & pleat lines
        draw.line([(cx - fw + 2, cy + 4), (cx - fw - 4, cy - 4)], fill=(215, 222, 230), width=2)
        draw.line([(cx + fw - 2, cy + 4), (cx + fw + 4, cy - 4)], fill=(215, 222, 230), width=2)
        for py in (cy + 8, cy + 18, cy + 28):
            draw.line([(cx - fw + 8, py), (cx + fw - 8, py)], fill=(
                max(0, int(mask_color[0]) - 22),
                max(0, int(mask_color[1]) - 22),
                max(0, int(mask_color[2]) - 22),
            ), width=1)

    # Add realistic live skin micro-texture + soft natural illumination + camera sensor noise
    arr = np.asarray(img, dtype=np.float32)
    skin_grain = rng.normal(0.0, 3.8, size=(size, size, 1)).astype(np.float32)
    illumination = np.exp(-((xx - cx) ** 2 + (yy - (cy - 10)) ** 2) / (2.0 * (size * 0.42) ** 2))
    ambient_shift = float(rng.uniform(-16.0, 16.0))
    arr = arr * (0.82 + 0.26 * illumination[..., None]) + skin_grain + ambient_shift
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def apply_spoof_artifacts(
    image: Image.Image,
    attack_type: str,
    rng: np.random.Generator,
    hard_mode: bool = False,
) -> Image.Image:
    """Apply physical print-photo or video-replay attack artifacts to a face image."""
    if attack_type == "bonafide":
        # Real cameras can still exhibit mild JPEG/sensor noise or slight defocus
        if hard_mode and rng.random() < 0.45:
            image = image.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.3, 0.7))))
        return image

    size = image.size[0]
    arr = np.asarray(image, dtype=np.float32)
    # Subtle attacks (e.g., high-DPI matte print or Retina-display replay) have weaker artifacts
    intensity = float(rng.uniform(0.32, 0.65)) if hard_mode else float(rng.uniform(0.65, 1.0))

    if attack_type in ("print_photo", "masked_spoof"):
        blur_r = float(rng.uniform(0.45, 1.15)) * (0.75 + 0.35 * intensity)
        blurred = image.filter(ImageFilter.GaussianBlur(radius=blur_r))
        arr = np.asarray(blurred, dtype=np.float32)
        fade = 1.0 - 0.14 * intensity
        arr = arr * fade + (20.0 * intensity)
        yy, xx = np.mgrid[0:size, 0:size]
        halftone_amp = 7.5 * intensity
        halftone = halftone_amp * np.sin(2 * np.pi * xx / rng.uniform(3.2, 5.2)) * np.sin(2 * np.pi * yy / rng.uniform(3.2, 5.2))
        arr = arr + halftone[..., None]
        if not hard_mode or rng.random() < 0.55:
            border = int(rng.integers(2, 6))
            arr[:border, :] = 215.0
            arr[-border:, :] = 210.0
            arr[:, :border] = 212.0
            arr[:, -border:] = 212.0
        arr[..., 0] *= 1.0 + 0.03 * intensity
        arr[..., 2] *= 1.0 - 0.06 * intensity

    if attack_type == "video_replay":
        yy, xx = np.mgrid[0:size, 0:size]
        freq_x = float(rng.uniform(5.0, 10.5))
        freq_y = float(rng.uniform(6.0, 12.0))
        moire = (13.0 * intensity) * np.sin(2 * np.pi * (xx / freq_x + yy / freq_y))
        scanline = (8.0 * intensity) * np.sin(2 * np.pi * yy / 2.6)
        arr[..., 0] += moire * 0.8 + scanline * 0.5
        arr[..., 1] += moire * 1.0 + scanline * 0.5
        arr[..., 2] += moire * 1.2 + scanline * 0.6 + (9.0 * intensity)
        gx = int(rng.integers(size // 4, 3 * size // 4))
        gy = int(rng.integers(size // 5, size // 2))
        glare = np.exp(-((xx - gx) ** 2 / 140.0 + (yy - gy) ** 2 / 420.0)) * (62.0 * intensity)
        arr += glare[..., None]
        if not hard_mode or rng.random() < 0.50:
            b = 4
            arr[:b, :] = 22.0
            arr[-b:, :] = 22.0
            arr[:, :b] = 22.0
            arr[:, -b:] = 22.0

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def generate_synthetic_sample(record: SampleRecord, size: int = 128) -> Image.Image:
    """Deterministically generate a benchmark face sample from its SampleRecord."""
    rng = np.random.default_rng(record.seed)
    base = _render_face_base(rng, size=size, masked=record.is_masked)
    hard_mode = (record.seed % 3 == 0)
    return apply_spoof_artifacts(base, attack_type=record.attack_type, rng=rng, hard_mode=hard_mode)


def build_benchmark_records(split: Literal["train", "val", "test"], total: int = 480, seed: int = 42) -> list[SampleRecord]:
    """Create balanced records across Bonafide (unmasked & masked) and Spoof Attack subsets."""
    offset = {"train": 1000, "val": 50000, "test": 90000}[split]
    records: list[SampleRecord] = []
    # Mix: 40% bonafide (half masked, half unmasked), 20% print_photo, 20% video_replay, 20% masked_spoof
    for idx in range(total):
        mod = idx % 10
        if mod in (0, 1):
            attack_type, is_live, is_masked = "bonafide", 1, False
        elif mod in (2, 3):
            attack_type, is_live, is_masked = "bonafide", 1, True
        elif mod in (4, 5):
            attack_type, is_live, is_masked = "print_photo", 0, False
        elif mod in (6, 7):
            attack_type, is_live, is_masked = "video_replay", 0, False
        else:
            attack_type, is_live, is_masked = "masked_spoof", 0, True

        records.append(
            SampleRecord(
                sample_id=f"{split}_{idx:04d}_{attack_type}",
                is_live=is_live,
                attack_type=attack_type,
                is_masked=is_masked,
                seed=seed + offset + idx,
            )
        )
    return records


def load_celeba_spoof_records(data_dir: Path, split: str = "test") -> list[SampleRecord]:
    """Parse CelebA-Spoof directory structure & label text files.

    Expected layout:
      data_dir/metas/intra_test/{train_label.txt | test_label.txt}
      Each line: `<relative_image_path> <label_0_live_or_1_spoof>`
    """
    label_file = data_dir / "metas" / "intra_test" / f"{split}_label.txt"
    if not label_file.exists():
        raise FileNotFoundError(
            f"CelebA-Spoof label file not found at {label_file}. "
            "Place CelebA-Spoof under data/CelebA_Spoof or pass --data-dir."
        )
    records: list[SampleRecord] = []
    with label_file.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rel_path, raw_label = parts[0], int(parts[1])
            # CelebA-Spoof convention: 0 = live, 1 = spoof (we normalize to is_live: 1=live, 0=spoof)
            is_live = 1 if raw_label == 0 else 0
            path_lower = rel_path.lower()
            if is_live:
                attack_type = "bonafide"
            elif "replay" in path_lower or "phone" in path_lower or "pc" in path_lower:
                attack_type = "video_replay"
            elif "mask" in path_lower:
                attack_type = "masked_spoof"
            else:
                attack_type = "print_photo"
            records.append(
                SampleRecord(
                    sample_id=f"celeba_{split}_{idx:06d}",
                    is_live=is_live,
                    attack_type=attack_type,
                    is_masked="mask" in path_lower,
                    image_path=data_dir / rel_path,
                    seed=idx,
                )
            )
    return records


def load_casia_fasd_records(data_dir: Path, split: str = "test") -> list[SampleRecord]:
    """Parse CASIA-FASD extracted frame directory (`train_release` / `test_release`)."""
    split_dir = data_dir / f"{split}_release"
    if not split_dir.exists():
        raise FileNotFoundError(f"CASIA-FASD split directory not found at {split_dir}.")
    records: list[SampleRecord] = []
    for idx, img_path in enumerate(sorted(split_dir.rglob("*.jpg"))):
        name = img_path.stem.lower()
        is_live = 1 if ("real" in name or "live" in name or "_1_" in name) else 0
        if is_live:
            attack_type = "bonafide"
        elif "video" in name or "replay" in name:
            attack_type = "video_replay"
        else:
            attack_type = "print_photo"
        records.append(
            SampleRecord(
                sample_id=f"casia_{split}_{idx:06d}",
                is_live=is_live,
                attack_type=attack_type,
                is_masked=False,
                image_path=img_path,
                seed=idx,
            )
        )
    return records


class FaceAntiSpoofDataset(Dataset):
    """PyTorch Dataset returning dual-stream (RGB, Spectral) tensors and targets."""

    def __init__(self, records: list[SampleRecord], image_size: int = 96) -> None:
        self.records = records
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def get_pil_image(self, idx: int) -> Image.Image:
        rec = self.records[idx]
        if rec.image_path is not None and rec.image_path.exists():
            return Image.open(rec.image_path).convert("RGB")
        return generate_synthetic_sample(rec, size=128)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | int | bool]:
        rec = self.records[idx]
        img = self.get_pil_image(idx)
        rgb_t, spec_t, _ = extract_dual_stream_tensors(img, size=self.image_size)
        return {
            "rgb": rgb_t,
            "spectral": spec_t,
            "is_live": torch.tensor(rec.is_live, dtype=torch.long),
            "attack_label": torch.tensor(ATTACK_LABELS[rec.attack_type], dtype=torch.long),
            "is_masked": torch.tensor(1.0 if rec.is_masked else 0.0, dtype=torch.float32),
            "attack_type": rec.attack_type,
            "sample_id": rec.sample_id,
        }


def save_demo_samples(output_dir: Path) -> list[dict[str, str | bool]]:
    """Persist representative sample images & manifest for one-click Chrome demo testing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("live_unmasked.png", "bonafide", 1, False, 101, "Live User (Unmasked)"),
        ("live_masked.png", "bonafide", 1, True, 202, "Live User (Wearing Face Mask)"),
        ("spoof_print_photo.png", "print_photo", 0, False, 303, "Print Photo Attack"),
        ("spoof_video_replay.png", "video_replay", 0, False, 404, "Video Screen Replay Attack"),
        ("spoof_masked_print.png", "masked_spoof", 0, True, 505, "Masked Photo Spoof Attack"),
    ]
    manifest: list[dict[str, str | bool]] = []
    for filename, attack_type, is_live, is_masked, seed, title in specs:
        rec = SampleRecord(
            sample_id=filename.replace(".png", ""),
            is_live=is_live,
            attack_type=attack_type,
            is_masked=is_masked,
            seed=seed,
        )
        img = generate_synthetic_sample(rec, size=192)
        img.save(output_dir / filename)
        manifest.append(
            {
                "id": rec.sample_id,
                "filename": filename,
                "title": title,
                "ground_truth": "bonafide" if is_live else "spoof",
                "attack_type": attack_type,
                "is_masked": is_masked,
            }
        )
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest
