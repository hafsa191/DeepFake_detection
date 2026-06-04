# 🕵️ Deepfake Detection Model

> **Lab Project — AI & Computer Vision**  
> Real-time deepfake detection using multi-feature extraction and ensemble machine learning.

---

## 📋 Project Overview

This project builds a complete AI pipeline to detect deepfake video frames. It simulates
realistic deepfake artefacts, extracts hand-crafted computer vision features, trains multiple
classifiers, and runs a real-time stream detection demo — all without requiring any large
dataset downloads.

---

## 🗂 Project Structure

```
deepfake_detection/
│
├── deepfake_detection.ipynb   ← Main notebook (run this!)
├── utils.py                   ← Data generation + feature extraction + plotting
├── model.py                   ← SVM / Random Forest / GBM / Ensemble classifiers
├── detector.py                ← Real-time video stream detector
├── requirements.txt           ← Python dependencies
├── README.md                  ← This file
│
└── outputs/                   ← All plots and CSVs saved here (auto-created)
    ├── 01_sample_frames.png
    ├── 02_artefact_visualisation.png
    ├── 03_feature_distributions.png
    ├── 04_cross_validation.png
    ├── 05_confusion_matrices.png
    ├── 06_roc_curves.png
    ├── 07_model_comparison.png
    ├── 08_feature_importance.png
    ├── 09_precision_recall.png
    ├── 10_error_analysis.png
    ├── 11_detection_timeline.png
    ├── 12_dashboard_real.png
    ├── 12_dashboard_fake.png
    ├── 13_final_summary.png
    └── model_performance_summary.csv
```

---

## ⚙️ Setup & Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch Jupyter

```bash
jupyter lab
# or
jupyter notebook
```

### 3. Open the notebook

Open `deepfake_detection.ipynb` and run all cells top-to-bottom (`Kernel → Restart & Run All`).

---

## 🔬 How It Works

### Step 1 — Synthetic Data Generation
Real and fake frames are generated programmatically. Fake frames contain:
- GAN-like checkerboard artefacts (from upsampling)
- Over-smoothed skin texture (from GAN rendering)
- Colour saturation mismatch
- Unnatural face boundary bleed

### Step 2 — Feature Extraction (1312 dimensions / frame)

| Feature | Dims | Captures |
|---------|------|---------|
| LBP (Local Binary Patterns) | 256 | Micro-texture randomness |
| DCT Coefficients | 1024 | Frequency-domain anomalies |
| Edge Statistics | 8 | Canny + Sobel boundary patterns |
| Colour Statistics | 15 | Per-channel mean/std + ratios |
| FFT Artefact Features | 9 | Checkerboard & aliasing energy |

### Step 3 — Model Training

Three models are trained using a `StandardScaler → Classifier` pipeline:

| Model | Strength |
|-------|---------|
| SVM (RBF kernel) | High-dimensional feature spaces |
| Random Forest | Interpretability + feature importance |
| Gradient Boosting | Highest accuracy |
| Ensemble (Soft Vote) | Best overall performance |

5-fold stratified cross-validation is used for unbiased evaluation.

### Step 4 — Evaluation

- Confusion matrix (TP, TN, FP, FN)
- ROC curve + AUC
- Precision-Recall curve + AUC
- False Positive Rate & False Negative Rate
- Feature importance (per group)

### Step 5 — Real-Time Stream Detection

A 60-frame video stream is simulated with frames 20–44 being deepfakes.
The `RealTimeDetector` class:
- Processes each frame in sequence
- Applies temporal smoothing (5-frame sliding window)
- Outputs per-frame predictions with confidence scores
- Visualises the detection timeline

---

## 📊 Expected Results

| Model | Accuracy | F1 Score | ROC-AUC |
|-------|----------|---------|---------|
| SVM | ~0.88–0.94 | ~0.88–0.94 | ~0.95–0.98 |
| Random Forest | ~0.90–0.95 | ~0.90–0.95 | ~0.96–0.99 |
| Gradient Boosting | ~0.91–0.96 | ~0.91–0.96 | ~0.97–0.99 |
| **Ensemble** | **~0.92–0.97** | **~0.92–0.97** | **~0.97–0.99** |

*(Results are reproducible with `SEED=42`. Exact numbers vary slightly by environment.)*

---

## 🧠 Lab Objectives Coverage

| Objective | Covered By |
|-----------|-----------|
| Real-time AI deepfake detection | `detector.py` → `RealTimeDetector` |
| Computer vision techniques | LBP, DCT, Canny edges, FFT, Sobel |
| Adversarial examples understanding | Deepfake artefact simulation |
| Model performance analysis | ROC, PR, confusion matrix, CV scores |
| Stakeholder impact analysis | Section 7b in notebook |
| False positive/negative analysis | Section 5b in notebook |

---

## 🚀 Extending the Project

### Use real deepfake datasets
Replace synthetic data with [FaceForensics++](https://github.com/ondyari/FaceForensics)
or [DFDC](https://ai.facebook.com/datasets/dfdc/) datasets. Swap `build_dataset()` with
a loader that reads real video frames.

### Add face detection
Use **MediaPipe** or **MTCNN** to crop the face region before feature extraction —
this removes background noise and improves accuracy significantly.

### Add deep learning
Replace the sklearn classifiers with a pretrained CNN (EfficientNet-B4, Xception) for
higher accuracy on real-world data. The feature extraction pipeline remains useful for
interpretability even alongside neural models.

### Add video-level temporal modelling
Replace the sliding window with an **LSTM** or **Transformer** over frame embeddings for
sequence-aware detection that catches temporally inconsistent deepfakes.

---

## ⚠️ Ethical Notes

- Deepfake detection models are dual-use: published feature patterns can help adversaries evade detection.
- Colour and texture features may exhibit demographic bias — fairness audits are essential.
- Never deploy as a single-point-of-truth; always pair with human review for high-stakes decisions.

---

## 👤 Author

Deepfake Detection Lab Project  
AI & Computer Vision Course
