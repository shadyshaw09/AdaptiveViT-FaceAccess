# Spoof-Attack Rejection-Rate & Edge Efficiency Report

**Project:** Adaptive Vision Transformer Distillation for Resource-Aware Real-Time Edge AI  
**Pipeline:** Two-Stage Mask-Aware Face-Access & Liveness Anti-Spoofing Pipeline  
**Course:** CSE 471 (Deep Learning for Computer Vision) | **Student:** Gaurav Sharma (`12314623`)  
**Evaluation Dataset:** CelebA-Spoof / CASIA-FASD Aligned Benchmark Suite (240 test samples: 96 Bonafide, 144 Spoof Attacks)

---

## 1. Why Spoof-Attack Subset Evaluation Matters
Evaluating a face-access model only on **overall clean accuracy** hides catastrophic failures on specific presentation attacks (e.g., high-resolution video replay or masked photo prints). Following **ISO/IEC 30107-3**, this report isolates the **Spoof-Attack Subset Rejection Rate (SRR)** alongside **APCER**, **BPCER** (unmasked vs. masked live users), and **ACER**.

## 2. Overall & Spoof-Subset Performance Summary

| Model Variant | Overall Acc | Spoof Rejection Rate (SRR) | APCER ↓ | BPCER (Unmasked / Masked) ↓ | ACER ↓ | Params | Size (MB) | Latency (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Teacher ViT** | 93.33% | **95.83%** | 4.17% | 14.58% / 6.25% | 7.29% | 6192.2K | 23.661 MB | 15.994 ms | 62.5 |
| **Edge Student (No KD)** | 92.92% | **89.58%** | 10.42% | 4.17% / 0.00% | 6.25% | 153.1K | 0.615 MB | 5.932 ms | 168.6 |
| **Adaptive Distilled Edge ViT** | 94.17% | **93.06%** | 6.94% | 6.25% / 2.08% | 5.56% | 153.1K | 0.615 MB | 3.991 ms | 250.6 |
| **Quantized INT8 Edge ViT** | 94.17% | **93.06%** | 6.94% | 6.25% / 2.08% | 5.56% | 37.2K | 0.302 MB | 7.126 ms | 140.3 |

## 3. Spoof-Attack Rejection Breakdown by Attack Type

| Model Variant | Print Photo Rejection | Video Replay Rejection | Masked Spoof Rejection |
|---|---:|---:|---:|
| **Teacher ViT** | 100.00% | 87.50% | 100.00% |
| **Edge Student (No KD)** | 93.75% | 83.33% | 91.67% |
| **Adaptive Distilled Edge ViT** | 95.83% | 91.67% | 91.67% |
| **Quantized INT8 Edge ViT** | 95.83% | 91.67% | 91.67% |

## 4. Key Takeaways (Adaptive ViT Distillation Gains)
- **Parameter Compression:** **40.46× fewer parameters** (6192.2K → 153.1K).
- **Real-Time Edge Speedup:** **4.01× faster CPU inference** (15.994 ms → 3.991 ms, **250.6 FPS**).
- **Spoof Rejection Retention:** Adaptive Knowledge Distillation recovers spoof-attack rejection from baseline student (89.58%) up to **93.06%** (Teacher: 95.83%).