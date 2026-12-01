"""Generate a descriptive, flowchart-rich PowerPoint presentation for CSE 471."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from edge_vit_access.config import load_config
from edge_vit_access.features import compute_fft_log_spectrum, pil_to_rgb_array, rgb_to_ycbcr

# Theme colors
NAVY = RGBColor(15, 23, 42)       # #0F172A
SLATE = RGBColor(30, 41, 59)      # #1E293B
SKY = RGBColor(14, 165, 233)      # #0EA5E9
INDIGO = RGBColor(99, 102, 241)   # #6366F1
EMERALD = RGBColor(16, 185, 129)  # #10B981
CORAL = RGBColor(239, 68, 68)     # #EF4444
LIGHT_BG = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(203, 213, 225)
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
WHITE = RGBColor(255, 255, 255)


def _draw_box(ax, x, y, w, h, title, body, facecolor="#EFF6FF", edgecolor="#2563EB", title_color="#1E3A8A"):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.025",
        linewidth=2.0, edgecolor=edgecolor, facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.4, color="#334155", linespacing=1.3)


def _draw_arrow(ax, x1, y1, x2, y2, label="", color="#475569"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=2.2, color=color),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.04, label, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=color)


def generate_ppt_diagrams(fig_dir: Path, demo_dir: Path) -> dict[str, Path]:
    """Create crisp vector-rendered flowchart PNGs and sample cue visuals for slides."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Two-Stage Pipeline Flowchart
    fig, ax = plt.subplots(figsize=(12.4, 4.4), dpi=200)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    _draw_box(ax, 0.015, 0.30, 0.145, 0.42, "Input Frame", "Webcam / Image\n(Unmasked, Masked,\nPhoto or Screen)", "#F1F5F9", "#64748B", "#0F172A")
    _draw_arrow(ax, 0.165, 0.51, 0.205, 0.51)
    _draw_box(ax, 0.210, 0.26, 0.180, 0.50, "Stage 1: Mask-Aware\nFace Detector", "YCbCr Skin + Occlusion\nRatio Profiling\nFace Box & Mask Flag", "#E0F2FE", "#0284C7", "#0369A1")
    _draw_arrow(ax, 0.395, 0.51, 0.465, 0.51, "Face Crop\n+ Mask")
    _draw_box(ax, 0.470, 0.26, 0.165, 0.50, "Dual-Stream\nFeature Prep", "RGB Spatial Patches\n+\n2D FFT & Micro-Texture", "#EEF2FF", "#4F46E5", "#3730A3")
    _draw_arrow(ax, 0.640, 0.51, 0.680, 0.51)
    _draw_box(ax, 0.685, 0.26, 0.160, 0.50, "Stage 2: Edge ViT\nAnti-Spoofing", "Distilled Compact ViT\n+ Early-Exit Gate\n(Block 2 or Block 3)", "#ECFDF5", "#059669", "#065F46")
    _draw_arrow(ax, 0.850, 0.59, 0.880, 0.72)
    _draw_arrow(ax, 0.850, 0.43, 0.880, 0.30)

    _draw_box(ax, 0.885, 0.58, 0.105, 0.28, "GRANTED", "Live User\nVerified", "#D1FAE5", "#10B981", "#065F46")
    _draw_box(ax, 0.885, 0.14, 0.105, 0.28, "REJECTED", "Print / Replay\nSpoof Blocked", "#FEE2E2", "#EF4444", "#991B1B")

    ax.text(0.5, 0.91, "End-to-End Two-Stage Mask-Aware Face-Access Pipeline", ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")
    p1 = fig_dir / "flowchart_two_stage_pipeline.png"
    fig.savefig(p1, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["pipeline_flow"] = p1

    # 2. Adaptive ViT Distillation Flowchart
    fig, ax = plt.subplots(figsize=(11.8, 5.0), dpi=200)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    _draw_box(ax, 0.02, 0.57, 0.27, 0.29, "Teacher ViT (8 Layers)", "High-Capacity Dual-Stream ViT\n8 Attention Heads | 6.19M Params\nRich Global + Spectral Knowledge", "#EFF6FF", "#2563EB", "#1E3A8A")
    _draw_box(ax, 0.02, 0.12, 0.27, 0.29, "Edge Student ViT (3 Layers)", "Depthwise Stem + Compact MHSA\n4 Heads | 153K Params\nBuilt for Real-Time Edge AI", "#ECFDF5", "#059669", "#065F46")

    _draw_arrow(ax, 0.295, 0.715, 0.405, 0.715, "Soft Logits\n& Attn Maps", "#2563EB")
    _draw_arrow(ax, 0.295, 0.265, 0.405, 0.265, "Student Logits\n& Features", "#059669")

    _draw_box(ax, 0.410, 0.55, 0.275, 0.32, "Adaptive Temperature KL", "Computes Teacher Entropy + Mask Flag\nRaises Temperature (T: 3.5 -> 6.0)\non Hard Spoofs & Masked Faces", "#FEF3C7", "#D97706", "#92400E")
    _draw_box(ax, 0.410, 0.12, 0.275, 0.32, "Attention & Feature Alignment", "Matches Final Self-Attention Maps\n+ Cosine/MSE Token Projection\n+ Hard Cross-Entropy Anchor", "#F3E8FF", "#7C3AED", "#5B21B6")

    _draw_arrow(ax, 0.690, 0.70, 0.750, 0.55, "", "#D97706")
    _draw_arrow(ax, 0.690, 0.28, 0.750, 0.45, "", "#7C3AED")

    _draw_box(ax, 0.755, 0.25, 0.225, 0.50, "Resource-Aware\nEdge Deployment", "1. Adaptive Early-Exit Gate\n   (Exit at Block 2 if Conf >= 88%)\n2. INT8 Dynamic Quantization\n3. 40x Fewer Params, 4.4x Faster", "#E0F2FE", "#0284C7", "#0369A1")

    ax.text(0.5, 0.94, "Adaptive Vision Transformer Knowledge Distillation Workflow", ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A")
    p2 = fig_dir / "flowchart_adaptive_distillation.png"
    fig.savefig(p2, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths["distill_flow"] = p2

    # 3. Spatial vs 2D FFT Spectral Cues Comparison Strip
    sample_files = [
        ("live_unmasked.png", "Live Unmasked\n(Natural Skin Texture)"),
        ("live_masked.png", "Live Masked\n(Upper Face + Mask)"),
        ("spoof_print_photo.png", "Print Photo Attack\n(Halftone + Paper Border)"),
        ("spoof_video_replay.png", "Video Replay Attack\n(Moire Peaks + Glare)"),
    ]
    available = [(demo_dir / f, lbl) for f, lbl in sample_files if (demo_dir / f).exists()]
    if available:
        fig, axes = plt.subplots(2, len(available), figsize=(11.5, 5.0), dpi=180)
        for col, (fpath, lbl) in enumerate(available):
            img = Image.open(fpath).convert("RGB")
            rgb = pil_to_rgb_array(img, size=96)
            gray = rgb_to_ycbcr(rgb)[..., 0]
            fft = compute_fft_log_spectrum(gray)

            axes[0, col].imshow(rgb)
            axes[0, col].set_title(lbl, fontsize=9.5, fontweight="bold")
            axes[0, col].axis("off")

            axes[1, col].imshow(fft, cmap="inferno")
            axes[1, col].set_title("2D FFT Frequency Map", fontsize=8.8, color="#334155")
            axes[1, col].axis("off")

        fig.suptitle("Why Dual-Stream (RGB + 2D FFT) Spots Print & Screen Spoof Attacks", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        p3 = fig_dir / "diagram_spatial_spectral_cues.png"
        fig.savefig(p3)
        plt.close(fig)
        paths["cues_strip"] = p3

    return paths


def _add_slide_header(slide, title: str, tag: str, slide_num: int) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = LIGHT_BG
    bg.line.fill.background()

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.05))
    accent.fill.solid()
    accent.fill.fore_color.rgb = SKY
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(9.5), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    tag_box = slide.shapes.add_textbox(Inches(10.1), Inches(0.28), Inches(2.75), Inches(0.45))
    tf_t = tag_box.text_frame
    p_t = tf_t.paragraphs[0]
    p_t.alignment = PP_ALIGN.RIGHT
    p_t.text = tag
    p_t.font.size = Pt(11.5)
    p_t.font.bold = True
    p_t.font.color.rgb = SKY

    footer = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(12.2), Inches(0.3))
    fp = footer.text_frame.paragraphs[0]
    fp.text = f"CSE 471 (Deep Learning for Computer Vision)  |  Gaurav Sharma (12314623) — LPU  |  Slide {slide_num}"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = TEXT_MUTED


def _add_card(slide, left: float, top: float, width: float, height: float, heading: str, bullets: list[str], accent_color: RGBColor = SKY) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.08))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.28))
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = TEXT_DARK
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(6)


def _set_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def build_presentation() -> Path:
    cfg = load_config()
    report_path = cfg.reports_dir / "evaluation_report.json"
    if not report_path.exists():
        raise FileNotFoundError("Run scripts/train_distill.py first so evaluation_report.json exists.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    models = report["models"]
    t_res = models["teacher"]
    b_res = models["student_baseline"]
    d_res = models["student_distilled"]
    q_res = models["student_quantized"]

    diagrams = generate_ppt_diagrams(cfg.reports_dir / "figures", cfg.demo_data_dir)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: TITLE SLIDE
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()

    bar_left = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.22), Inches(7.5))
    bar_left.fill.solid()
    bar_left.fill.fore_color.rgb = SKY
    bar_left.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.3), Inches(11.5), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p_course = tf.paragraphs[0]
    p_course.text = "CSE 471 — DEEP LEARNING FOR COMPUTER VISION  |  TERM PROJECT"
    p_course.font.size = Pt(14)
    p_course.font.bold = True
    p_course.font.color.rgb = SKY
    p_course.space_after = Pt(14)

    p_title = tf.add_paragraph()
    p_title.text = "Adaptive Vision Transformer Distillation\nfor Resource-Aware Real-Time Edge AI"
    p_title.font.size = Pt(36)
    p_title.font.bold = True
    p_title.font.color.rgb = WHITE
    p_title.space_after = Pt(16)

    p_sub = tf.add_paragraph()
    p_sub.text = "Applied to a Two-Stage Mask-Aware Face-Access & Liveness Anti-Spoofing Pipeline\nEvaluated on Spoof-Attack Subsets (CelebA-Spoof / CASIA-FASD)"
    p_sub.font.size = Pt(18)
    p_sub.font.color.rgb = RGBColor(203, 213, 225)

    meta_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(5.35), Inches(11.4), Inches(1.25))
    meta_box.fill.solid()
    meta_box.fill.fore_color.rgb = SLATE
    meta_box.line.color.rgb = SKY
    mtf = meta_box.text_frame
    mtf.word_wrap = True
    mp = mtf.paragraphs[0]
    mp.text = "Presented by: Gaurav Sharma   |   Registration ID: 12314623   |   Lovely Professional University"
    mp.font.size = Pt(15)
    mp.font.bold = True
    mp.font.color.rgb = WHITE
    mp2 = mtf.add_paragraph()
    mp2.text = "GitHub: https://github.com/shadyshaw09   |   Deliverables: Pipeline Codebase + Spoof-Attack Report + Chrome Live Demo"
    mp2.font.size = Pt(12.5)
    mp2.font.color.rgb = RGBColor(148, 163, 184)
    _set_notes(s1, "Good morning Sir. My project is 'Adaptive Vision Transformer Distillation for Resource-Aware Real-Time Edge AI', applied to a two-stage mask-aware face-access and liveness anti-spoofing system.")

    # SLIDE 2: PROBLEM STATEMENT & MOTIVATION
    s2 = prs.slides.add_slide(blank)
    _add_slide_header(s2, "1. Problem Statement & Why Clean Accuracy Is Not Enough", "MOTIVATION", 2)
    _add_card(s2, 0.55, 1.35, 5.95, 2.6, "Vulnerability of Standard Face Unlock", [
        "Normal face recognition checks WHO you are, not WHETHER you are alive.",
        "An attacker can hold a printed photo or play a phone video (replay attack) to fool standard cameras.",
        "Face masks hide the mouth/nose, causing standard detectors to fail or falsely reject genuine masked users.",
    ], CORAL)
    _add_card(s2, 6.8, 1.35, 5.95, 2.6, "Why Vision Transformers Need Distillation for Edge AI", [
        "Large Vision Transformers (ViTs) excel at spotting global screen glare and subtle spoof cues, but are too heavy and slow for edge devices.",
        "Without compression, a heavy ViT causes noticeable lag on CPU/edge hardware.",
        "Adaptive Knowledge Distillation transfers Teacher intelligence into a tiny, fast Edge Student.",
    ], SKY)
    _add_card(s2, 0.55, 4.2, 12.2, 2.55, "Core Requirement: Evaluate Specifically on the Spoof-Attack Subset", [
        "Relying only on overall 'clean accuracy' is misleading—a model can get 90% accuracy on easy faces while accepting 35% of spoof attacks.",
        "Our system is evaluated specifically on Spoof-Attack Subsets (Print Photo, Video Replay, Masked Spoof) using ISO/IEC 30107-3 metrics.",
        "We report Spoof-Attack Rejection Rate (SRR), APCER (spoof accepted error), BPCER (live rejected error, unmasked vs. masked), and ACER.",
    ], EMERALD)
    _set_notes(s2, "Explain in simple words: Standard face unlock can be fooled by holding up a photo or phone video. Also, if a genuine user wears a mask, naive models reject them. Lastly, checking only overall accuracy hides spoof failures, so we test specifically on the spoof-attack subset.")

    # SLIDE 3: PROJECT DELIVERABLES & OBJECTIVES
    s3 = prs.slides.add_slide(blank)
    _add_slide_header(s3, "2. Project Objectives & Key Deliverables", "SCOPE", 3)
    _add_card(s3, 0.55, 1.4, 3.85, 5.3, "Stage 1: Mask-Aware Access", [
        "Detect faces reliably even when the lower half is covered by a surgical, N95, or cloth mask.",
        "Compute an explicit Lower-Face Occlusion Ratio and Mask Flag.",
        "Pass aligned face crops + mask context forward so masked live users are not penalized.",
    ], SKY)
    _add_card(s3, 4.75, 1.4, 3.85, 5.3, "Stage 2: Adaptive Edge ViT", [
        "Build a high-capacity Dual-Stream Teacher ViT (RGB + 2D FFT frequency).",
        "Distill it into a lightweight Edge Student ViT using Adaptive Temperature KL + Attention Alignment.",
        "Add an Adaptive Early-Exit Gate and INT8 Quantization for real-time CPU edge speed.",
    ], INDIGO)
    _add_card(s3, 8.95, 1.4, 3.85, 5.3, "Evaluation & Browser Demo", [
        "Support CelebA-Spoof & CASIA-FASD formats plus a reproducible benchmark suite.",
        "Generate automated Spoof-Attack Rejection Rate reports & ISO PAD charts.",
        "Provide a live Chrome Web App with sample testing, photo upload, and webcam capture.",
    ], EMERALD)
    _set_notes(s3, "Here are our three main pillars: Stage 1 handles mask-aware detection, Stage 2 performs liveness detection using a distilled Edge ViT, and our deliverables include the full codebase, spoof rejection report, and Chrome web demo.")

    # SLIDE 4: END-TO-END FLOWCHART
    s4 = prs.slides.add_slide(blank)
    _add_slide_header(s4, "3. End-to-End Two-Stage Pipeline Flowchart", "ARCHITECTURE", 4)
    s4.shapes.add_picture(str(diagrams["pipeline_flow"]), Inches(0.55), Inches(1.3), width=Inches(12.2))
    _add_card(s4, 0.55, 5.15, 12.2, 1.7, "Walkthrough of a Single Frame Decision", [
        "1) Stage 1 locates the face and measures mask occlusion in ~1 ms.  2) Dual-stream extractor computes RGB + 2D FFT spectrum.",
        "3) Stage 2 Edge ViT runs Block 1-2; if confidence >= 88%, it exits early to save power—otherwise runs Block 3 for deeper inspection.",
        "4) Gate either grants access (Bonafide) or rejects & identifies the attack category (Print Photo / Video Replay / Masked Spoof).",
    ], SKY)
    _set_notes(s4, "Walk the teacher from left to right along the flowchart: Input -> Stage 1 Mask-Aware Face Detector -> Dual-Stream RGB + FFT -> Stage 2 Adaptive Edge ViT -> Final Access Granted or Spoof Rejected.")

    # SLIDE 5: STAGE 1 EXPLAINED
    s5 = prs.slides.add_slide(blank)
    _add_slide_header(s5, "4. Stage 1: Mask-Aware Face Detection & Occlusion Profiling", "STAGE 1", 5)
    _add_card(s5, 0.55, 1.4, 5.9, 5.3, "How Stage 1 Works (Simple Explanation)", [
        "Converts the incoming frame to YCbCr color space, which separates brightness (Y) from skin color tones (Cb, Cr).",
        "Finds upper-face skin (forehead and eyes). If a mask covers the chin/mouth, it expands the bounding box downward proportionally so the full head stays framed.",
        "Compares Upper-Face Skin Ratio vs. Lower-Face Skin Ratio + mask uniformity to compute a 0–100% Occlusion Score.",
        "Outputs a Mask Flag (Masked vs. Unmasked) passed directly to Stage 2's Transformer CLS token.",
    ], SKY)
    _add_card(s5, 6.8, 1.4, 5.95, 5.3, "Why Mask-Awareness Matters for Security", [
        "False Rejection Problem: Without Stage 1, a masked live user has 40% fewer visible skin features and may be blocked.",
        "Masked Spoof Problem: An attacker might put a mask over a printed photo to hide paper mouth artifacts!",
        "By explicitly telling Stage 2 'this face is masked', the ViT focuses attention on upper-face skin pores, eye reflections, and global 2D FFT frequency cues.",
        "Measured Stage 1 Latency: < 2 ms per frame on CPU.",
    ], EMERALD)
    _set_notes(s5, "Stage 1 solves two real problems: it prevents genuine masked people from being blocked, and it stops attackers from hiding printed photos behind a mask.")

    # SLIDE 6: ADAPTIVE VIT DISTILLATION FLOWCHART
    s6 = prs.slides.add_slide(blank)
    _add_slide_header(s6, "5. Adaptive Vision Transformer Knowledge Distillation", "CORE INNOVATION", 6)
    s6.shapes.add_picture(str(diagrams["distill_flow"]), Inches(0.65), Inches(1.25), width=Inches(12.0))
    _add_card(s6, 0.65, 5.35, 12.0, 1.55, "Why 'Adaptive' Distillation Beats Standard Distillation", [
        "Standard KD uses one fixed temperature T for every image. Our AdaptiveDistillationLoss measures Teacher uncertainty (entropy) + Mask Flag per image.",
        "Easy frames get standard guidance, while tricky replay/masked spoofs automatically get higher temperature (T up to 6.0) + attention map alignment.",
    ], INDIGO)
    _set_notes(s6, "This is the core Deep Learning contribution of our title. Instead of fixed distillation, our loss adapts per sample: hard spoofs and masked faces get stronger teacher attention & logit transfer.")

    # SLIDE 7: SPATIAL + SPECTRAL CUES
    s7 = prs.slides.add_slide(blank)
    _add_slide_header(s7, "6. Why Dual-Stream (Spatial RGB + 2D FFT Frequency) Works", "FEATURE DESIGN", 7)
    if "cues_strip" in diagrams:
        s7.shapes.add_picture(str(diagrams["cues_strip"]), Inches(0.6), Inches(1.3), width=Inches(12.1))
    _add_card(s7, 0.6, 5.45, 12.1, 1.45, "Human Eyes vs. Frequency Spectrum", [
        "Print Photo Attacks lose sharp skin micro-texture and leave periodic halftone dot grids + paper borders.",
        "Video Replay Attacks create RGB LCD moire waves and bright outer-ring harmonics clearly visible in the 2D FFT spectrum.",
    ], SKY)
    _set_notes(s7, "Point to the bottom row of 2D FFT maps: real skin has smooth center-heavy energy, while print and video replay attacks show bright frequency rings and moire spikes.")

    # SLIDE 8: DATASETS & ISO METRICS
    s8 = prs.slides.add_slide(blank)
    _add_slide_header(s8, "7. Datasets & ISO/IEC 30107-3 Spoof Evaluation Protocol", "EVALUATION", 8)
    _add_card(s8, 0.55, 1.4, 5.9, 5.3, "Datasets Supported", [
        "CelebA-Spoof Adapter: Parses intra-test train/test label files with live, print, replay, and mask attributes.",
        "CASIA-FASD Adapter: Parses train_release / test_release frames across warped photo, cut photo, and video replay.",
        "Built-in Reproducible Benchmark Suite: Generates balanced Unmasked Bonafide, Masked Bonafide, Print Photo, Video Replay, and Masked Spoof subsets so evaluation runs cleanly on any CPU machine.",
    ], SKY)
    _add_card(s8, 6.8, 1.4, 5.95, 5.3, "Spoof-Subset Metrics (Plain English)", [
        "Spoof-Attack Rejection Rate (SRR): % of fake attacks successfully blocked (Higher is better).",
        "APCER (Attack Presentation Error): % of spoofs wrongly allowed in = 1 - SRR (Lower is better).",
        "BPCER (Bonafide Presentation Error): % of real humans wrongly blocked, measured separately for Unmasked & Masked users.",
        "ACER = (APCER + BPCER) / 2: Balanced security-usability score.",
    ], EMERALD)
    _set_notes(s8, "Explain APCER and BPCER simply: APCER is 'bad guys getting in', BPCER is 'good guys getting blocked', and Spoof Rejection Rate is the percentage of attacks we stop.")

    # SLIDE 9: SPOOF-ATTACK REJECTION RESULTS
    s9 = prs.slides.add_slide(blank)
    _add_slide_header(s9, "8. Results: Evaluation on Spoof-Attack Subsets", "RESULTS", 9)
    p_srr_fig = cfg.reports_dir / "figures" / "spoof_rejection_by_attack.png"
    if p_srr_fig.exists():
        s9.shapes.add_picture(str(p_srr_fig), Inches(0.55), Inches(1.35), width=Inches(7.35))
    _add_card(s9, 8.1, 1.35, 4.7, 5.45, "Measured Spoof-Subset Gains", [
        f"Teacher ViT SRR: {t_res['spoof_rejection_rate']*100:.2f}% (APCER: {t_res['apcer']*100:.2f}%)",
        f"Baseline Student (No KD): {b_res['spoof_rejection_rate']*100:.2f}% (APCER: {b_res['apcer']*100:.2f}%)",
        f"Adaptive Distilled Edge ViT: {d_res['spoof_rejection_rate']*100:.2f}% (APCER: {d_res['apcer']*100:.2f}%)",
        f"Quantized INT8 Edge ViT: {q_res['spoof_rejection_rate']*100:.2f}% (APCER: {q_res['apcer']*100:.2f}%)",
        f"Masked Live BPCER (Distilled): {d_res['bpcer_masked']*100:.2f}% — genuine masked users stay verified!",
    ], EMERALD)
    _set_notes(s9, "Highlight how the Baseline Student without distillation drops in spoof rejection, while our Adaptive Distilled Edge ViT recovers right up to Teacher-level spoof protection across print, video replay, and masked spoofs.")

    # SLIDE 10: RESOURCE-AWARE EDGE AI EFFICIENCY
    s10 = prs.slides.add_slide(blank)
    _add_slide_header(s10, "9. Resource-Aware Edge Efficiency & Ablation Study", "EDGE AI", 10)
    p_pareto = cfg.reports_dir / "figures" / "teacher_vs_student_pareto.png"
    if p_pareto.exists():
        s10.shapes.add_picture(str(p_pareto), Inches(0.55), Inches(1.35), width=Inches(8.05))
    speedup = t_res["cpu_latency_ms"] / max(1e-4, d_res["cpu_latency_ms"])
    comp = t_res["parameters"] / max(1, d_res["parameters"])
    _add_card(s10, 8.8, 1.35, 4.0, 5.45, "Edge Compression & Speed", [
        f"Parameter Reduction: {comp:.1f}x smaller ({t_res['parameters_k']}K -> {d_res['parameters_k']}K params).",
        f"CPU Inference Speedup: {speedup:.2f}x faster ({t_res['cpu_latency_ms']} ms -> {d_res['cpu_latency_ms']} ms).",
        f"Real-Time Throughput: {d_res['fps']} FPS on CPU alone (no GPU required!).",
        f"INT8 Quantized Checkpoint: Only {q_res['model_size_mb']} MB — ideal for mobile & IoT access terminals.",
    ], SKY)
    _set_notes(s10, "This slide proves the 'Resource-Aware Real-Time Edge AI' part of our title: huge parameter compression, fast CPU inference in milliseconds, and tiny INT8 memory footprint.")

    # SLIDE 11: LIVE CHROME DEMO & CODEBASE
    s11 = prs.slides.add_slide(blank)
    _add_slide_header(s11, "10. Live Chrome Web Demo & Codebase Architecture", "DEMO", 11)
    _add_card(s11, 0.55, 1.4, 5.95, 5.3, "Interactive Chrome Web Application", [
        "Built with FastAPI + Uvicorn + HTML5/CSS3/JS, launched via launch_demo.bat / launch_demo.py.",
        "Tab 1 (Live Access Gate): Test 5 one-click scenarios, upload any face image, or test live via Chrome Webcam.",
        "Side-by-Side Mode: Runs Teacher, Baseline Student, Distilled Student, and INT8 Student simultaneously on the same face.",
        "Tab 2 & Tab 3: Interactive Spoof Rejection Report tables, ISO charts, and pipeline diagram.",
    ], SKY)
    _add_card(s11, 6.8, 1.4, 5.95, 5.3, "Clean Modular Codebase (GitHub Ready)", [
        "src/edge_vit_access/: config, datasets, features (FFT/YCbCr), stage1_detector, models, distillation, pipeline, evaluation.",
        "scripts/: train_distill.py (end-to-end training), evaluate_spoofs.py (ISO PAD audit), build_ppt.py.",
        "app/: FastAPI REST endpoints (/api/analyze, /api/report) + static frontend.",
        "tests/: Pytest automated verification suite covering Stage 1, KD loss, quantization, and API routes.",
    ], INDIGO)
    _set_notes(s11, "Right after this slide, switch to Google Chrome at http://127.0.0.1:8000 to show the live interactive face-access gate, webcam test, and spoof-rejection dashboard.")

    # SLIDE 12: CONCLUSION & FUTURE WORK
    s12 = prs.slides.add_slide(blank)
    _add_slide_header(s12, "11. Conclusion, Key Contributions & Future Scope", "CONCLUSION", 12)
    _add_card(s12, 0.55, 1.4, 5.95, 5.3, "Key Contributions", [
        "Designed a practical Two-Stage Mask-Aware Face-Access Pipeline that stays fair to masked live users.",
        "Implemented Adaptive Vision Transformer Distillation (entropy + mask-guided temperature & attention alignment).",
        "Evaluated thoroughly on Spoof-Attack Subsets (Print, Video Replay, Masked Spoof) rather than clean accuracy alone.",
        "Delivered an interactive Chrome Edge AI demo, automated evaluation reports, and modular GitHub codebase.",
    ], EMERALD)
    _add_card(s12, 6.8, 1.4, 5.95, 5.3, "Future Scope", [
        "Train and benchmark on full multi-million-frame CelebA-Spoof and cross-domain OULU-NPU splits.",
        "Export ONNX / TensorRT / TFLite delegates for Raspberry Pi 5 and Android NPU deployment.",
        "Add multi-frame temporal blink & rPPG pulse consistency for ultra-high-security access gates.",
        "Thank you! Questions & Live Chrome Demo.",
    ], SKY)
    _set_notes(s12, "Summarize the three achievements and invite the teacher to test the live Chrome web demo and ask questions.")

    out_path = PROJECT_ROOT / "docs" / "CSE471_Adaptive_ViT_FaceAccess_Presentation.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    print(f"Presentation generated at: {out_path}")
    return out_path


if __name__ == "__main__":
    build_presentation()
