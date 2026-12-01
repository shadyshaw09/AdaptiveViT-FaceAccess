"""Stage 1: Mask-Aware Face Detection and Lower-Face Occlusion Profiling."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .features import rgb_to_ycbcr


@dataclass
class Stage1Result:
    """Output from Stage 1 mask-aware face detection."""

    face_detected: bool
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coordinates
    face_crop: Image.Image
    mask_detected: bool
    mask_confidence: float
    lower_face_occlusion_ratio: float
    skin_coverage_upper: float
    skin_coverage_lower: float
    latency_ms: float


class MaskAwareFaceDetector:
    """Fast, edge-friendly mask-aware face localizer and occlusion profiler.

    Uses YCbCr skin chrominance + facial vertical structure to locate the face
    (including when the lower half is covered by a surgical/N95/cloth mask), then
    compares upper-face (forehead/eyes) vs. lower-face (nose/mouth/chin) skin ratios
    and mask color uniformity to estimate mask occlusion.
    """

    def __init__(self, mask_occlusion_threshold: float = 0.28) -> None:
        self.mask_occlusion_threshold = mask_occlusion_threshold

    @staticmethod
    def _skin_mask(rgb: np.ndarray) -> np.ndarray:
        """Compute YCbCr skin-tone probability mask on [0, 1] RGB array."""
        ycbcr = rgb_to_ycbcr(rgb)
        y = ycbcr[..., 0]
        cb = ycbcr[..., 1]
        cr = ycbcr[..., 2]
        # Standard skin chrominance bounds mapped to [0, 1] normalized YCbCr
        skin = (
            (y > 0.14)
            & (cb >= 0.30)
            & (cb <= 0.51)
            & (cr >= 0.51)
            & (cr <= 0.70)
        )
        return skin

    def detect(self, image: Image.Image) -> Stage1Result:
        """Detect face bounding box, profile mask occlusion, and extract face crop."""
        t0 = time.perf_counter()
        rgb_img = image.convert("RGB")
        w, h = rgb_img.size

        # Downscale for fast Stage-1 edge localization
        work_size = 128
        small = rgb_img.resize((work_size, work_size), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0

        skin = self._skin_mask(arr)
        # Also look for typical surgical/cloth mask regions in center-lower region
        # (bright blue/white/charcoal low-skin regions right below detected upper skin)
        ys, xs = np.where(skin)

        if len(xs) >= 45:
            x1_s, x2_s = int(np.percentile(xs, 4)), int(np.percentile(xs, 96))
            y1_s, y2_s = int(np.percentile(ys, 4)), int(np.percentile(ys, 96))

            # If lower face is masked, skin bounding box only covers eyes/forehead:
            # expand downward proportionally to width to include the masked chin region.
            box_w = max(24, x2_s - x1_s)
            min_expected_h = int(box_w * 1.18)
            if (y2_s - y1_s) < min_expected_h:
                y2_s = min(work_size - 2, y1_s + min_expected_h)

            pad_x = max(6, int(box_w * 0.14))
            pad_y = max(6, int((y2_s - y1_s) * 0.12))
            bx1 = max(0, x1_s - pad_x)
            by1 = max(0, y1_s - pad_y)
            bx2 = min(work_size, x2_s + pad_x)
            by2 = min(work_size, y2_s + pad_y)
            face_detected = True
        else:
            # Fallback center portrait crop if lighting heavily shifts chrominance
            bx1, by1 = int(work_size * 0.14), int(work_size * 0.08)
            bx2, by2 = int(work_size * 0.86), int(work_size * 0.92)
            face_detected = bool(len(xs) >= 12)

        # Map bounding box back to original image pixels
        orig_bbox = (
            int(bx1 * w / work_size),
            int(by1 * h / work_size),
            int(bx2 * w / work_size),
            int(by2 * h / work_size),
        )
        ox1, oy1, ox2, oy2 = orig_bbox
        ox2 = max(ox1 + 16, min(w, ox2))
        oy2 = max(oy1 + 16, min(h, oy2))
        face_crop = rgb_img.crop((ox1, oy1, ox2, oy2))

        # Analyze upper vs lower face region inside the localized box for mask profiling
        roi_skin = skin[by1:by2, bx1:bx2]
        roi_rgb = arr[by1:by2, bx1:bx2]
        rh, rw = roi_skin.shape
        if rh >= 8 and rw >= 8:
            mid = rh // 2
            upper_skin = float(roi_skin[:mid, int(rw * 0.18) : int(rw * 0.82)].mean())
            lower_skin = float(roi_skin[mid:, int(rw * 0.20) : int(rw * 0.80)].mean())
            # Surgical blue / white / dark mask indicator in lower center
            lower_patch = roi_rgb[mid : int(rh * 0.90), int(rw * 0.22) : int(rw * 0.78)]
            blue_mask = float(((lower_patch[..., 2] - lower_patch[..., 0]) > 0.10).mean())
            uniform_low_chroma = float((lower_patch.std(axis=-1) < 0.07).mean())
        else:
            upper_skin, lower_skin, blue_mask, uniform_low_chroma = 0.4, 0.4, 0.0, 0.0

        # Occlusion ratio: drop in lower-face skin relative to upper-face skin + mask color cues
        if upper_skin > 0.08:
            skin_drop = max(0.0, (upper_skin - lower_skin) / (upper_skin + 1e-5))
        else:
            skin_drop = 0.0
        occlusion_ratio = float(
            np.clip(0.62 * skin_drop + 0.28 * blue_mask + 0.15 * uniform_low_chroma, 0.0, 1.0)
        )
        mask_detected = occlusion_ratio >= self.mask_occlusion_threshold
        mask_confidence = float(np.clip(0.5 + (occlusion_ratio - self.mask_occlusion_threshold) * 1.4, 0.05, 0.99))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return Stage1Result(
            face_detected=face_detected,
            bbox=(ox1, oy1, ox2, oy2),
            face_crop=face_crop,
            mask_detected=mask_detected,
            mask_confidence=round(mask_confidence, 4),
            lower_face_occlusion_ratio=round(occlusion_ratio, 4),
            skin_coverage_upper=round(upper_skin, 4),
            skin_coverage_lower=round(lower_skin, 4),
            latency_ms=round(latency_ms, 3),
        )
