"""FastAPI backend serving the Chrome interactive demo & spoof-rejection dashboard."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from edge_vit_access.config import load_config
from edge_vit_access.features import compute_fft_log_spectrum, pil_to_rgb_array, rgb_to_ycbcr
from edge_vit_access.pipeline import FaceAccessPipeline, ModelVariant

cfg = load_config()
pipeline = FaceAccessPipeline(cfg)

app = FastAPI(
    title=cfg.title,
    description=cfg.subtitle,
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_annotated_input(image: Image.Image, bbox: tuple[int, int, int, int], mask_detected: bool, granted: bool) -> str:
    vis = image.convert("RGB").copy()
    draw = ImageDraw.Draw(vis)
    color = (16, 185, 129) if granted else (239, 68, 68)
    x1, y1, x2, y2 = bbox
    for offset in range(3):
        draw.rectangle([max(0, x1 - offset), max(0, y1 - offset), min(vis.width - 1, x2 + offset), min(vis.height - 1, y2 + offset)], outline=color)
    badge = "MASKED FACE" if mask_detected else "UNMASKED FACE"
    draw.rectangle([x1, max(0, y1 - 18), min(vis.width, x1 + 112), max(18, y1)], fill=color)
    draw.text((x1 + 5, max(2, y1 - 15)), badge, fill=(255, 255, 255))
    return _pil_to_data_url(vis)


def _render_fft_preview(image: Image.Image, bbox: tuple[int, int, int, int]) -> str:
    crop = image.convert("RGB").crop(bbox)
    rgb = pil_to_rgb_array(crop, size=96)
    gray = rgb_to_ycbcr(rgb)[..., 0]
    fft = compute_fft_log_spectrum(gray)
    # Apply a clean cyan-indigo-amber pseudo-colormap
    r = np.clip(fft * 2.2 - 0.7, 0.0, 1.0)
    g = np.clip(np.sin(fft * np.pi) * 0.95, 0.0, 1.0)
    b = np.clip(1.0 - fft * 0.75 + 0.25 * fft, 0.0, 1.0)
    heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    heat_img = Image.fromarray(heat).resize((192, 192), Image.Resampling.NEAREST)
    return _pil_to_data_url(heat_img)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "title": cfg.title,
        "subtitle": cfg.subtitle,
        "variants": list(pipeline.models.keys()),
    }


@app.get("/api/report")
def get_report() -> dict[str, Any]:
    report_path = cfg.reports_dir / "evaluation_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not found. Run scripts/train_distill.py first.")
    return json.loads(report_path.read_text(encoding="utf-8"))


@app.get("/api/demo-samples")
def list_demo_samples() -> list[dict[str, Any]]:
    manifest_path = cfg.demo_data_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.get("/api/demo-samples/{filename}")
def get_demo_sample_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = cfg.demo_data_dir / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(target)


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = cfg.reports_dir / "figures" / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(target)


@app.post("/api/analyze")
async def analyze_face(
    variant: str = Form("student_distilled"),
    sample_filename: str | None = Form(None),
    image_base64: str | None = Form(None),
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Run Stage 1 + Stage 2 inference on an uploaded image, webcam capture, or demo sample."""
    img: Image.Image | None = None

    if file is not None:
        raw = await file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    elif image_base64:
        payload = image_base64.split(",", 1)[-1]
        img = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    elif sample_filename:
        safe_name = Path(sample_filename).name
        target = cfg.demo_data_dir / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Demo sample {safe_name} not found")
        img = Image.open(target).convert("RGB")

    if img is None:
        raise HTTPException(status_code=400, detail="Provide an uploaded file, webcam frame, or sample_filename.")

    # Ensure latest checkpoints are loaded if trained recently
    if variant == "compare_all":
        order: list[ModelVariant] = ["teacher", "student_baseline", "student_distilled", "student_quantized"]
        comparisons = [pipeline.evaluate_image(img, variant=v).to_dict() for v in order]
        primary = comparisons[2]  # Adaptive Distilled Edge ViT
        return {
            "primary": primary,
            "comparisons": comparisons,
            "annotated_image": _render_annotated_input(img, tuple(primary["bbox"]), primary["mask_detected"], primary["access_granted"]),
            "fft_preview": _render_fft_preview(img, tuple(primary["bbox"])),
        }

    if variant not in pipeline.models:
        raise HTTPException(status_code=400, detail=f"Unsupported variant: {variant}")

    decision = pipeline.evaluate_image(img, variant=variant)  # type: ignore[arg-type]
    d = decision.to_dict()
    return {
        "primary": d,
        "comparisons": [d],
        "annotated_image": _render_annotated_input(img, decision.bbox, decision.mask_detected, decision.access_granted),
        "fft_preview": _render_fft_preview(img, decision.bbox),
    }
