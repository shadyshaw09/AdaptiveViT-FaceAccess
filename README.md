# Adaptive Vision Transformer Distillation for Resource-Aware Real-Time Edge AI
## Two-Stage Mask-Aware Face-Access & Liveness / Anti-Spoofing Pipeline

**Course:** CSE 471 — Deep Learning for Computer Vision  
**Student:** Gaurav Sharma (Reg ID: `12314623`)  
**Institution:** Lovely Professional University  
**GitHub:** [https://github.com/shadyshaw09](https://github.com/shadyshaw09)

---

### Overview
This project implements a **two-stage, resource-aware face-access pipeline** powered by **Adaptive Vision Transformer (ViT) Knowledge Distillation** for real-time edge deployment:

1. **Stage 1 — Mask-Aware Face Detection & Occlusion Profiling (`stage1_detector.py`)**:
   - Localizes the face region, estimates upper-vs-lower facial occlusion (mask presence & mask coverage ratio), and extracts a clean aligned face crop.
   - Prevents false rejection of legitimate masked users while flagging masked spoof attempts.

2. **Stage 2 — Adaptive Distilled Edge-ViT Liveness / Anti-Spoofing Classifier (`models.py`, `distillation.py`)**:
   - **Teacher Model (`TeacherViTLiveness`)**: Dual-stream Spatial + Spectral (2D FFT + YCbCr chrominance) Vision Transformer with 6 multi-head self-attention layers.
   - **Student Model (`AdaptiveEdgeViT`)**: Compact depthwise-separable + lightweight MHSA edge transformer with an **Adaptive Confidence Exit Gate** and **INT8 Dynamic Quantization** support.
   - **Adaptive Distillation**: Combines task cross-entropy, sample-adaptive temperature KL divergence (focusing teacher guidance on hard/masked/replay spoofs), and intermediate token/attention alignment.

3. **Spoof-Attack Subset Evaluation (`evaluation.py`)**:
   - Evaluates specifically on **spoof-attack subsets** (Print Photo, Video/Screen Replay, Masked Spoof) rather than relying only on overall clean accuracy.
   - Reports **Spoof Rejection Rate (SRR)**, **APCER**, **BPCER (Unmasked & Masked)**, **ACER**, **HTER**, **ROC-AUC**, and edge resource metrics (Parameters, Size MB, CPU Latency ms, FPS).

---

### Project Structure
```text
AdaptiveViT-FaceAccess/
├── app/                      # FastAPI backend + Chrome-ready interactive web UI
│   ├── server.py
│   └── static/
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── config/
│   └── pipeline_config.yaml
├── data/
│   └── demo_samples/         # Reproducible sample faces & spoof subsets
├── docs/
│   └── CSE471_Adaptive_ViT_FaceAccess_Presentation.pptx
├── models/                   # Trained Teacher, Baseline Student, Distilled & INT8 checkpoints
├── reports/
│   ├── evaluation_report.json
│   ├── spoof_rejection_report.md
│   └── figures/
├── scripts/
│   ├── train_distill.py      # Full training, distillation & benchmark script
│   ├── evaluate_spoofs.py    # Spoof-attack subset evaluation & report generator
│   └── build_ppt.py          # Generates the descriptive PPT with flowcharts
├── src/edge_vit_access/
│   ├── __init__.py
│   ├── config.py
│   ├── datasets.py           # CelebA-Spoof, CASIA-FASD & Benchmark dataset loaders
│   ├── features.py           # Spatial + 2D FFT spectral & chrominance extractors
│   ├── stage1_detector.py    # Mask-aware face detection & occlusion profiler
│   ├── models.py             # Teacher ViT & Adaptive Edge Student ViT
│   ├── distillation.py       # Adaptive KD + attention alignment trainer
│   ├── pipeline.py           # End-to-end two-stage access pipeline
│   └── evaluation.py         # ISO 30107-3 PAD metrics & edge latency benchmarks
├── tests/
│   └── test_pipeline.py
├── launch_demo.py            # Starts server & opens Chrome automatically
├── launch_demo.bat           # Windows double-click launcher for Chrome demo
├── requirements.txt
└── README.md
```

---

### Quick Start (Open in Google Chrome)

1. **Install dependencies (if not already installed):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the evaluation / demo server & open Chrome:**
   ```bash
   python launch_demo.py
   ```
   Or double-click `launch_demo.bat` on Windows. It starts the FastAPI server on `http://127.0.0.1:8000` and launches Google Chrome.

3. **Run Training & Spoof-Subset Evaluation (optional re-train):**
   ```bash
   python scripts/train_distill.py
   python scripts/evaluate_spoofs.py
   ```

4. **Using Full CelebA-Spoof or CASIA-FASD Datasets:**
   ```bash
   python scripts/train_distill.py --dataset celeba_spoof --data-dir /path/to/CelebA_Spoof
   python scripts/train_distill.py --dataset casia_fasd --data-dir /path/to/CASIA-FASD
   ```

5. **Run Unit & Integration Tests:**
   ```bash
   pytest -v
   ```
