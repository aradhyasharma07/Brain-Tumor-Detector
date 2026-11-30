# NeuroScan AI — Deep Learning Brain Tumor Classification & Explainability

> **Academic Research & Educational Software** — Not a clinical diagnostic tool.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32-005CED.svg?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Render](https://img.shields.io/badge/Deployment-Render-46E3B7.svg?logo=render&logoColor=white)](https://neuroscan-ai-jcze.onrender.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-16.4-000000.svg?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6.svg?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![TailwindCSS](https://img.shields.io/badge/Tailwind_CSS-v4-38BDF8.svg?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![ResNet-50](https://img.shields.io/badge/Model-ResNet--50-orange.svg)](https://arxiv.org/abs/1512.03385)
[![Test Accuracy](https://img.shields.io/badge/Test_Accuracy-95.06%25-brightgreen.svg)](#model-evaluation--results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

NeuroScan AI is a full-stack deep learning system for automated multi-class classification and visual explainability of brain tumors from MRI scans, developed for academic and educational research. It uses transfer learning with a fine-tuned **ResNet-50** convolutional neural network to classify axial brain MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**.

The deployed backend executes the trained ResNet-50 model using **ONNX Runtime on CPU**, without requiring PyTorch at inference time.

The platform integrates a **4-layer MRI input validation and out-of-distribution (OOD) safeguard engine**, **Grad-CAM visual saliency heatmaps**, in-memory **PDF research report generation via ReportLab**, and a **tabbed radiology workstation dashboard** built with Next.js 16 and Tailwind CSS v4.

---

## Live Application

| Service | Link |
|---|---|
| **Web application** | [Launch NeuroScan AI](https://neuroscan-ai-jcze.onrender.com) |
| **Backend API** | [FastAPI server](https://neuroscan-backend-vr6q.onrender.com) |
| **Interactive API documentation** | [Swagger UI](https://neuroscan-backend-vr6q.onrender.com/docs) |

> [!NOTE]
> Both services are hosted on Render Free. An idle instance may take 50 seconds or more to wake up. Use public research dataset samples only; do not upload identifiable patient data.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Application Preview](#application-preview)
- [Performance Highlights](#performance-highlights)
- [Key Features](#key-features)
  - [1. Four-Class Brain Tumor Classification](#1-four-class-brain-tumor-classification)
  - [2. Multi-Stage MRI Input Validation & OOD Safeguards](#2-multi-stage-mri-input-validation--ood-safeguards)
  - [3. Grad-CAM Explainability & Heatmap Visualization](#3-grad-cam-explainability--heatmap-visualization)
  - [4. Automated PDF Research Report Generation](#4-automated-pdf-research-report-generation)
  - [5. Interactive 3-Tab Diagnostic Dashboard](#5-interactive-3-tab-diagnostic-dashboard)
  - [6. Confidence Scoring & Uncertainty Advisory](#6-confidence-scoring--uncertainty-advisory)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [ResNet-50 Model Architecture](#resnet-50-model-architecture)
- [Dataset & Training Methodology](#dataset--training-methodology)
- [Model Evaluation & Results](#model-evaluation--results)
- [Model Artifacts](#model-artifacts)
- [Project Directory Structure](#project-directory-structure)
- [Installation & Quick Start](#installation--quick-start)
  - [Prerequisites](#prerequisites)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
  - [Environment Variables](#environment-variables)
- [Running the Application](#running-the-application)
- [Cloud Deployment](#cloud-deployment)
- [Application Walkthrough](#application-walkthrough)
- [API Documentation](#api-documentation)
- [Testing & Troubleshooting](#testing--troubleshooting)
- [Limitations](#limitations)
- [Future Scope](#future-scope)
- [Research References](#research-references)
- [Medical & Academic Disclaimer](#medical--academic-disclaimer)
- [Author](#author)
- [GitHub Repository](#github-repository)
- [License](#license)

---

## Project Overview

Intracranial tumors represent one of the most critical oncological challenges worldwide. Prompt, accurate diagnosis is vital for intervention planning, patient prognosis, and surgical navigation. Manual radiologic evaluation of MRI slices requires specialized expertise and can be subjective under heavy clinical workloads.

**Core Objectives:**

1. **Automated Multi-Class Classification:** Distinguish between three tumor categories and the No Tumor dataset class from 2D axial MRI slices.
2. **Defensive Input Validation:** Reduce acceptance of out-of-domain inputs (natural photos, screenshots, synthetic noise, corrupt files) using a 4-layer validation pipeline.
3. **Explainable AI (XAI):** Render Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps overlaid on the original MRI scan to highlight regions guiding the classification decision.
4. **Automated Research Documentation:** Deliver downloadable, in-memory PDF research reports containing classification metrics, paired image visualizations, and clinical notices.
5. **Confidence Scoring & Uncertainty Advisory:** Provide class probability distributions across all four classification categories with elevated uncertainty alerts when confidence falls below 70%.
6. **Intuitive Research Interface:** Provide a dark-mode radiology workstation UI with drag-and-drop ingestion, live API heartbeat monitoring, and a 3-tab results dashboard.

---

## Application Preview

<img src="docs/images/dashboard.jpg" alt="NeuroScan AI — Radiology Workstation Dashboard showing 95.06% test accuracy, model specifications, MRI scan upload zone, and live API status" width="900">

*NeuroScan AI radiology workstation dashboard. The upload zone accepts axial brain MRI scans in JPG, JPEG, PNG, BMP, or WEBP format. Key performance metrics — test accuracy (95.06%), validation accuracy (97.77%), test split (1,600 images), and classification categories (4) — are displayed on the landing screen.*

---

## Performance Highlights

> Reported metrics from the full 1,600-image held-out test split using `backend/evaluate.py` with checkpoint `resnet50_brain_tumor.pth`. Validation accuracy is reported from the best training epoch on the internal validation split — **not** the held-out test split.

| Metric | Value | Dataset / Context |
|---|:---:|---|
| **Held-out Test Accuracy** | **95.06%** | 1,600 test images (1,521 / 1,600 correct) |
| **Peak Validation Accuracy** | **97.77%** | Best epoch during training (Epoch 19, 1,120-image val split) |
| **Training Accuracy at Best Epoch** | **99.55%** | Training split performance at the saved checkpoint epoch |
| **Test Loss (Cross-Entropy)** | **0.8465** | Averaged over 1,600 test images |
| **Training Images** | **4,480** | 80% of 5,600-image Training directory |
| **Validation Images** | **1,120** | 20% of 5,600-image Training directory |
| **Testing Images** | **1,600** | Held-out test split |
| **Total Dataset Images** | **7,200** | Training + Testing combined |
| **Classification Categories** | **4** | Glioma, Meningioma, Pituitary Tumor, No Tumor |
| **Model Input Resolution** | **224 × 224 px** | Standard ResNet-50 input after resize |

> [!IMPORTANT]
> The peak validation accuracy of **97.77%** was recorded on the internal 20% validation split during training. The held-out test accuracy of **95.06%** is the more conservative and meaningful benchmark, evaluated on a held-out 1,600-image test set that was never used during training or model selection.

---

## Key Features

### 1. Four-Class Brain Tumor Classification

The model evaluates axial brain MRI slices and categorizes them into four classification classes:

- **Glioma (Intra-axial Neoplasm):** Tumors arising from glial cells (astrocytes, oligodendrocytes, ependymal cells) infiltrating brain parenchyma.
- **Meningioma (Extra-axial Neoplasm):** Typically slow-growing, benign tumors originating from arachnoid cap cells of the meninges.
- **Pituitary Tumor (Sellar / Neuroendocrine Mass):** Abnormal growths within the sella turcica / pituitary gland region affecting endocrine regulation.
- **No Tumor:** MRI slices labeled as having no tumor in the dataset. This prediction does not establish overall health or exclude other abnormalities.

### 2. Multi-Stage MRI Input Validation & OOD Safeguards

To reduce the risk of predictions on arbitrary images (photos, documents, synthetic noise, corrupt byte streams), the backend implements a **4-layer defense-in-depth validation engine** (`MriValidationService`) executed before and during inference:

- **Layer 1 — Payload & Format Checks:** Verifies file size (≤ 10 MB), allowed extensions (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), PIL format headers, single-frame static image constraints (rejects animated GIFs/APNGs), minimum resolution (64 × 64 px), maximum resolution (1536 × 1536 px, checked before full pixel decoding), and aspect ratio (0.33 ≤ AR ≤ 3.0).
- **Layer 2 — Visual & Photometric Domain Checks:**
  - *Color Saturation:* Mean saturation ≤ 0.12 (genuine brain MRIs are monochromatic grayscale acquisitions).
  - *Peripheral Dark Perimeter:* ≥ 60% of perimeter pixels represent the dark scanner framing (intensity < 0.28), mean border intensity ≤ 0.30.
  - *Central Anatomical Contrast:* Central region mean intensity between 0.05 and 0.85; standard deviation ≥ 0.04 (rejects solid black, blank white, or flat images).
- **Layer 3 — Morphological Cranial Structure Verification:**
  - *High-Frequency Noise:* Laplacian variance check (≤ 4000.0) screens for high-frequency synthetic noise.
  - *Contour & Area Segmentation:* Cranial foreground contour via thresholding; requires cranial area ratio ≥ 10% of total frame.
  - *Centroid Centering:* Cranial mass centroid (cx, cy) must be positioned within 25%–75% of frame dimensions.
- **Layer 4 — Deep Feature & Logit OOD Screening:** Extracts intermediate 512-dimensional feature norms (≤ 3500.0) and raw logit activations (≤ 500.0) from ResNet-50 to screen for anomalous inputs that bypass photometric checks; this is not a validated adversarial defense.

Any validation failure immediately aborts execution and returns an informative **HTTP 400 Bad Request** response.

### 3. Grad-CAM Explainability & Heatmap Visualization

NeuroScan AI integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to improve model interpretability. The deployed `OnnxGradCamService` computes the class gradients analytically from the trained classification head, without an autograd runtime.

- **Target Layer:** Final ResNet-50 residual block (`layer4[-1]`), exported as a 2048 × 7 × 7 activation tensor.
- **Analytical Gradients:** The exported FC weights and 512-dimensional post-ReLU features determine the gradient of the selected class logit with respect to each activation channel.
- **Channel Importance:** For spatial size $H \times W$, first-layer weights $W_1$, second-layer weights $W_2$, and post-ReLU features $h$, the channel weights are:

$$\alpha^c = \frac{(W_{2,c} \odot \mathbf{1}_{h>0})W_1}{HW}$$

- **Heatmap:** $L^c = \mathrm{ReLU}(\sum_k \alpha_k^c A^k)$, followed by min-max normalization and bilinear upsampling.
- **Visualization:** OpenCV `COLORMAP_JET` and alpha blending (0.45) produce the overlay, encoded as a Base64 JPEG data URI.
- **Optional PyTorch Research Backend:** The original autograd-based `GradCamService` remains available for research and comparison.

> [!WARNING]
> Grad-CAM heatmaps — whether illustrative or generated at runtime — highlight computational feature regions that influenced the model's classification decision. They are **not** medically validated tumor segmentation masks or confirmed histological tumor boundaries.

### 4. Automated PDF Research Report Generation

The backend generates structured research reports entirely in memory (`PdfReportService`) using **ReportLab**:

- **In-Memory Buffer (`io.BytesIO`):** No temporary files are written to disk during report generation.
- **Report Contents:**
  - Document header with unique Report ID (`REP-<HEX>`), UTC generation timestamp, model name, and input resolution (224 × 224 px).
  - Primary verdict banner with color-coded severity (Emerald for No Tumor, Crimson for tumor classes) and confidence percentage.
  - Classification probability table: Class Name, Clinical Category, Raw Score, Percentage, and Selection Status.
  - Paired image visualizations: original input MRI and Grad-CAM activation overlay (180 × 180 pt each).
  - Prominent clinical disclaimer callout.
- **Download:** Served via `POST /api/v1/report` as `application/pdf` with `Content-Disposition: attachment; filename="neuroscan_report_<REPORT_ID>.pdf"`.

### 5. Interactive 3-Tab Diagnostic Dashboard

The Next.js frontend (`PredictionResult.tsx`) organizes results into three structured views:

- **Top Summary Dock:** Quick return button ("New Analysis"), unique Prediction ID badge, primary class verdict pill, confidence score, and one-click PDF download with loading spinner.
- **Tab 1 — Overview:**
  - Primary verdict card: category badge, tumor type, clinical summary, and confidence score.
  - Original scan preview with resolution and file size metadata.
  - Multi-class confidence distribution: four progress bars for Glioma, Meningioma, Pituitary, and No Tumor with "TOP SCORE" indicator.
  - Low-confidence amber alert if confidence < 70%.
- **Tab 2 — Explainability (Grad-CAM):**
  - Side-by-side comparison of original MRI and colorized Grad-CAM overlay generated at runtime by the selected Grad-CAM service.
  - Colormap gradient legend (Baseline Blue → Salient Red).
  - Target layer annotation (`ResNet-50 layer4[-1]`).
  - Explainability notice: heatmaps reflect computational feature focus, not confirmed tumor boundaries.
- **Tab 3 — Clinical Report & PDF:**
  - Executive metadata: Report ID, local timestamp, verdict, and confidence.
  - Detailed probability breakdown table.
  - PDF download hub and medical regulatory notice.

### 6. Confidence Scoring & Uncertainty Advisory

The model computes normalized class probabilities via the Softmax function over the 4 output logits:

$$\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{4} e^{z_j}}$$

- **Uncertainty Advisory:** If the highest probability falls below **70.0%**, the dashboard renders an amber advisory recommending inspection of alternative differential classes and review of adjacent axial slices.
- **Scope of Confidence Scores:** These values represent Softmax probabilities — the statistical relative activation strength across the four training classes. **No probability calibration technique (e.g., Platt scaling, temperature scaling) has been applied.** Scores must not be interpreted as empirical clinical probabilities or standalone diagnostic certainty.

> [!WARNING]
> Softmax probabilities can be overconfident for out-of-distribution inputs. The 4-layer validation pipeline mitigates — but does not eliminate — this risk. Confidence scores are not clinically calibrated and must never replace specialist radiological review.

---

## Technology Stack

### Machine Learning & Backend

| Technology | Version | Purpose |
|---|:---:|---|
| **Python** | 3.12 | Core backend programming runtime |
| **PyTorch** | 2.13.0 | Training, evaluation and optional research inference |
| **ONNX Runtime** | 1.32.0 | CPU inference for the deployed model |
| **ONNX** | Opset 18 | Portable FP32 model graph |
| **Torchvision** | 0.28.0 | Pre-trained ResNet-50 weights and image transforms |
| **FastAPI** | 0.141.1 | High-performance asynchronous REST API framework |
| **Pydantic** | 2.13.4 (v2) | Strict data validation, request parsing, schema generation |
| **Starlette** | Resolved dependency | ASGI routing, HTTP exceptions, streaming responses |
| **Pillow (PIL)** | 12.3.0 | Image decoding, format checking, buffer manipulation |
| **OpenCV (`opencv-python-headless`)** | 5.0.0.93 | Morphological contour analysis, Laplacian variance, JET colormap |
| **ReportLab** | ≥ 5.0.0 | In-memory research PDF document generation |
| **Uvicorn** | 0.52.1 | Asynchronous ASGI production server |
| **NumPy** | 2.5.1 | Array operations for pixel and feature computations |

### Frontend Workstation

| Technology | Version | Purpose |
|---|:---:|---|
| **Next.js** | 16.4.x | React framework with App Router and Turbopack bundler |
| **React** | 19.2.8 | Declarative component UI library |
| **Tailwind CSS** | v4 | Utility-first CSS styling and custom scanline animations |
| **Lucide React** | 1.33.0 | Medical and radiological iconography |
| **TypeScript** | 5.x | Strict type safety across client payloads and state models |

> [!NOTE]
> The backend uses `opencv-python-headless` (not `opencv-python`) to avoid display/GUI dependencies in a server environment. This is reflected in `backend/requirements-onnx.txt` and the research dependencies in `backend/requirements.txt`.

---

## System Architecture

### High-Level System Flow

<img src="docs/images/system_architecture.jpg" alt="NeuroScan AI system architecture diagram showing the data flow from User through Next.js Frontend, FastAPI Backend with validation and preprocessing, Fine-Tuned ResNet-50 model, Classification and Grad-CAM outputs, API Response, Next.js Results Dashboard, and PDF Report Generation" width="420">

*High-level system architecture. The user uploads a brain MRI image through the Next.js frontend. The FastAPI backend validates the image, resizes it to 224 × 224, runs fine-tuned ResNet-50 inference through ONNX Runtime, generates a Grad-CAM heatmap, and returns a structured JSON response. Results are displayed in the Next.js dashboard and optionally exported as a PDF report.*

*The existing architecture illustration describes the logical model flow; the runtime-specific implementation is detailed below.*

### Detailed Validation & Inference Pipeline

The following diagram expands the FastAPI backend to show all four validation layers and the parallel inference branches:

```mermaid
flowchart TD
    A["User / Web Browser"] -->|"Upload MRI (.jpg .png etc.)"| B["Next.js Frontend\n(Drag-and-Drop / Preview)"]
    B -->|"POST /api/v1/predict\nmultipart/form-data"| C["FastAPI Inference Server\n(Uvicorn ASGI)"]

    C --> L1["Layer 1: Payload & Format Checks\n• File size ≤ 10 MB\n• Allowed extensions & PIL format\n• Resolution [64–1536 px]\n• Aspect ratio [0.33–3.0]\n• Single-frame static image"]
    L1 --> L2["Layer 2: Visual & Photometric Checks\n• Mean saturation ≤ 0.12\n• Dark perimeter fraction ≥ 60%\n• Center mean intensity [0.05–0.85]\n• Center contrast std ≥ 0.04"]
    L2 --> L3["Layer 3: Morphological Verification\n• Laplacian variance ≤ 4000\n• Cranial contour area ≥ 10%\n• Centroid position [0.25–0.75]"]
    L3 --> M["RGB resize 224 × 224 + normalization\nONNX Runtime CPU inference"]
    M --> L4["Layer 4: Deep Feature OOD Screening\n• Feature norm ≤ 3500\n• Max logit ≤ 500"]

    L1 -->|"Fail → HTTP 400"| ERR["Error Response\n(HTTP 400 Bad Request)"]
    L2 -->|"Fail → HTTP 400"| ERR
    L3 -->|"Fail → HTTP 400"| ERR
    L4 -->|"Fail → HTTP 400"| ERR

    L4 -->|"Validation Passed"| V["Validated logits, features and optional activations"]

    V --> P["Softmax Probabilities\n• 4-class distribution\n• Top predicted class\n• Confidence score"]
    V --> G["Grad-CAM Service\n• Analytical gradients from FC weights\n• Channel importance weights\n• ReLU + bilinear upsample\n• JET colormap α-blend (0.45)"]

    P --> R["API JSON Response\n(PredictionResponse)"]
    G --> R

    R --> D["Next.js Results Dashboard"]
    D --> T1["Tab 1: Overview\n(Verdict, Scores, Progress Bars)"]
    D --> T2["Tab 2: Explainability\n(Side-by-Side Grad-CAM)"]
    D --> T3["Tab 3: Report\n(PDF Download via /api/v1/report)"]
```

---

## ResNet-50 Model Architecture

### Transfer Learning Strategy

The model is initialized with **ImageNet pre-trained weights** (via `torchvision.models.ResNet50_Weights.DEFAULT`). Layers 1–3 are **frozen** to preserve low-level and mid-level visual features (edges, textures, shapes) learned from ImageNet. Only **Layer 4** (the final 3 bottleneck residual blocks) and the **custom classification head** are trained, allowing the network to adapt high-level visual representations to the brain MRI domain.

<img src="docs/images/resnet50_architecture.png" alt="ResNet-50 transfer learning architecture diagram showing: Input MRI 224x224x3, Initial convolution and max pooling, Layer 1 through Layer 3 frozen bottleneck blocks, Layer 4 fine-tuned bottleneck blocks highlighted in blue, Global average pooling, and Fully connected classification layer with 4 outputs" width="400">

*ResNet-50 transfer learning architecture used in NeuroScan AI. Shaded (blue) blocks indicate fine-tuned layers. Note: this diagram is a simplified representation; the actual custom classification head (shown in detail below) includes an intermediate 512-dimensional projection layer not depicted here.*

### Detailed Architecture

```
Input Image [224 × 224 × 3] (RGB, ImageNet-normalized)
        │
        ▼
[ Initial Stem Block ]
  • Conv1: 7×7, 64 channels, stride 2  +  BatchNorm → ReLU
  • MaxPool: 3×3, stride 2
  → Output: 64 × 56 × 56
        │
        ▼
[ Layer 1 — 3 Bottleneck Residual Blocks ]  ◄── FROZEN (ImageNet features)
  → Output: 256 × 56 × 56
        │
        ▼
[ Layer 2 — 4 Bottleneck Residual Blocks ]  ◄── FROZEN
  → Output: 512 × 28 × 28
        │
        ▼
[ Layer 3 — 6 Bottleneck Residual Blocks ]  ◄── FROZEN
  → Output: 1024 × 14 × 14
        │
        ▼
[ Layer 4 — 3 Bottleneck Residual Blocks ]  ◄── FINE-TUNED  [Grad-CAM Target: layer4[-1]]
  → Output: 2048 × 7 × 7
        │
        ▼
[ Adaptive Average Pooling (7×7 → 1×1) ]
  → Output: 2048 features (flattened)
        │
        ▼
[ Custom Classification Head ]
  • Linear  (2048 → 512)
  • ReLU
  • Dropout (p = 0.30)
  • Linear  (512 → 4)
  → Output: 4 raw logits
        │
        ▼
[ Softmax ]
  → [Glioma, Meningioma, Pituitary, No Tumor]
     (probability distribution summing to 1.0)
```

### Parameter Breakdown (Calculated)

| Parameter Group | Count | Percentage |
|---|---:|---:|
| Total Parameters | 24,559,172 | 100% |
| Trainable (Layer 4 + Custom Head) | 16,015,876 | ~65.21% |
| Frozen (Layers 1–3 + Stem) | 8,543,296 | ~34.79% |

> [!NOTE]
> Parameter counts below are calculated from the documented standard ResNet-50 architecture and custom head; confirm against the actual model at runtime. The `get_parameter_counts()` utility function computes these values at runtime by summing `p.numel()` for all parameters filtered by `requires_grad`. Fine-tuning Layer 4 alongside the custom head allows the network to adapt high-level features (tumor contours, tissue contrast, edema margins) while preserving fundamental low-level detectors learned from ImageNet.

---

## Dataset & Training Methodology

### Dataset

The model is reported to have been trained and evaluated on a Brain Tumor MRI dataset organized into stratified training and testing directories totaling **7,200 images**.

> [!NOTE]
> **Dataset Attribution (Probable Source — Pending Confirmation):** Based on the reported Training/Testing directory layout and class naming convention (`glioma`, `meningioma`, `notumor`, `pituitary`), the probable source is:
>
> Nickparvar, M. (2021). *Brain Tumor MRI Dataset*. Kaggle.
> [https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
>
> This attribution has not been independently confirmed from project source files. The local balanced 7,200-image collection may differ from the original distribution; its provenance and any resampling steps remain unconfirmed. Please verify the original dataset license and terms before academic publication or redistribution. The dataset and its images are **not** covered by this project's MIT License.

### Representative Dataset Samples

<img src="docs/images/mri_class_samples.jpg" alt="Four representative MRI dataset labels: (a) Glioma, (b) Meningioma, (c) No Tumor, (d) Pituitary Tumor" width="620">

*Representative MRI samples labeled (a) Glioma, (b) Meningioma, (c) No Tumor, and (d) Pituitary Tumor. Labels illustrate the dataset categories and are not independent radiological interpretations.*

### Dataset Structure

```
Brain Tumor Dataset/
├── Training/                    # 5,600 images (1,400 per class)
│   ├── glioma/      1,400 images
│   ├── meningioma/  1,400 images
│   ├── notumor/     1,400 images
│   └── pituitary/   1,400 images
└── Testing/                     # 1,600 images (400 per class — held-out benchmark)
    ├── glioma/        400 images
    ├── meningioma/    400 images
    ├── notumor/       400 images
    └── pituitary/     400 images
```

**Dataset Splits:**

- **Training Split (80%):** 4,480 images — the 5,600-image Training directory is randomly partitioned by `create_dataloaders()` with a deterministic stratified 80/20 split (`seed=42`). Each class contributes ~1,120 training images.
- **Validation Split (20%):** 1,120 images — 280 images per class, used only for checkpoint selection and learning rate scheduling. Separate from the reported test evaluation.
- **Held-out Test Split:** Exactly 1,600 images (400 per class) held out exclusively for final model benchmarking. These images were never used during training or model selection.
- **Class Balance:** The dataset is perfectly balanced — each class contributes an equal number of images at all splits.

### Image Preprocessing & Augmentation

**Training transforms** (implemented in `dataset_utils.get_transforms()`):

| Transform | Parameters |
|---|---|
| `Resize` | 224 × 224 px |
| `RandomHorizontalFlip` | p = 0.5 |
| `RandomRotation` | ±10° |
| `RandomAffine` | translate ±5%, scale 0.95×–1.05× |
| `ToTensor` | Scales pixel values to [0, 1] |
| `Normalize` | μ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225] (ImageNet) |

**Validation and test transforms** (deterministic — no augmentation):

| Transform | Parameters |
|---|---|
| `Resize` | 224 × 224 px |
| `ToTensor` | Scales pixel values to [0, 1] |
| `Normalize` | μ = [0.485, 0.456, 0.406], σ = [0.229, 0.224, 0.225] (ImageNet) |

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Loss Function | `CrossEntropyLoss` |
| Optimizer | `Adam` |
| Initial Learning Rate | 1 × 10⁻⁴ |
| Batch Size | 32 |
| Epochs | 20 (best-epoch checkpoint saved automatically) |
| LR Scheduler | `ReduceLROnPlateau` (mode=max, factor=0.5, patience=3) |
| Random Seed | 42 |

The best-performing checkpoint (highest validation accuracy, with validation loss as tiebreaker) is automatically saved to `backend/saved_models/resnet50_brain_tumor.pth`. The checkpoint stores model weights, optimizer state, epoch metadata, class-to-index mappings, and architecture identifier.

---

## Model Evaluation & Results

> The metrics below were obtained by running `backend/evaluate.py` against the held-out 1,600-image test split using the locally stored checkpoint `resnet50_brain_tumor.pth`. The test split was not used during training or model selection. Note that patient-level separation and duplicate-image leakage across the Training/Testing directories have not been independently verified; results should be interpreted with this in mind.

### Overall Test Metrics

| Metric | Value |
|---|:---:|
| **Overall Test Accuracy** | **95.06%** (1,521 / 1,600 correct) |
| **Overall Test Loss** | 0.8465 (Cross-Entropy) |
| **Macro Average Precision** | 0.9532 |
| **Macro Average Recall** | 0.9506 |
| **Macro Average F1-Score** | 0.9501 |

### Per-Class Performance

Precision, recall and F1-score below are calculated from the reported confusion matrix. The per-class correct rate equals recall.

| Class | Test Images | Correct | Correct Rate | Precision | Recall | F1-Score |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Glioma** | 400 | 340 | 85.00% | 0.9884 | 0.8500 | 0.9140 |
| **Meningioma** | 400 | 390 | 97.50% | 0.8966 | 0.9750 | 0.9341 |
| **Pituitary Tumor** | 400 | 399 | 99.75% | 0.9901 | 0.9975 | 0.9938 |
| **No Tumor** | 400 | 392 | 98.00% | 0.9378 | 0.9800 | 0.9584 |
| **Macro Average** | 1,600 | 1,521 | — | 0.9532 | 0.9506 | 0.9501 |

### Confusion Matrix

```
                       PREDICTED
                 Glioma  Meningioma  Pituitary  No Tumor   Total
Actual  ─────────────────────────────────────────────────────────
Glioma     │      340          36          1        23  │   400
Meningioma │        4         390          3         3  │   400
Pituitary  │        0           1        399         0  │   400
No Tumor   │        0           8          0       392  │   400
           ─────────────────────────────────────────────────────
Total      │      344         435        403       418  │  1,600
```

### ONNX Runtime Verification

| Metric | Result |
|---|---:|
| Test images compared | 1,600 |
| Matching predicted classes (PyTorch / ONNX) | 1,600 / 1,600 |
| ONNX raw test accuracy | 95.06% |
| Matching validation acceptance decisions | 1,600 / 1,600 |
| Accepted images after visual and deep-feature checks | 1,506 |
| Accuracy among accepted images | 95.09% |
| Maximum confidence difference | 0.0128 percentage points |
| Strict numerical tolerance passes | 1,549 / 1,600 |
| Grad-CAM comparison samples passing | 20 / 20 |

The full dataset comparison used the default ONNX Runtime session configuration; the memory-optimized deployment settings were separately smoke-tested. Matching predicted classes does not imply bitwise identical floating-point outputs. Acceptance testing covered visual and deep-feature checks, not all upload constraints.

### Local Runtime Measurements

| Measurement | Result |
|---|---:|
| Sequential Grad-CAM-enabled requests | 20 / 20 HTTP 200 |
| Process working set after requests | Approximately 199–203 MiB |
| Peak working set | Approximately 304 MiB |
| Mean warm API response time (5 requests) | Approximately 148 ms |

These measurements were taken locally on Windows during ONNX testing, not on Render. Cloud latency, memory accounting and concurrent throughput may differ.

### Discussion of Results

**Glioma (85.00% recall)** is the lowest-performing class: 60 out of 400 Glioma test images are misclassified — 36 predicted as Meningioma, 1 as Pituitary Tumor, and 23 as No Tumor. Glioma has very high precision (0.9884), indicating that when the model predicts Glioma, it is almost always correct — however, it misses a meaningful fraction of actual Glioma cases. The precise cause (e.g., visual overlap between low-grade glioma and normal tissue, intra-class variability, acquisition-dependent contrast) has not been investigated through ablation studies.

**Pituitary Tumor (99.75% recall)** and **No Tumor (98.00% recall)** demonstrate strong classification performance. **Meningioma (97.50% recall)** also performs well, with 4 images predicted as Glioma, 3 as Pituitary Tumor, and 3 as No Tumor.

> [!CAUTION]
> The comparatively lower Glioma recall of **85.00%** is the most significant performance limitation of this model. In a clinical context, missed Glioma detections (false negatives) would be particularly consequential. This underscores why the system must not be used as a clinical diagnostic tool without independent clinical validation.

---

## Model Artifacts

The default deployment uses the following files included in the Git repository:

| Artifact | Purpose | Size |
|---|---|---:|
| `backend/saved_models/resnet50_brain_tumor.onnx` | FP32 ResNet-50 graph (opset 18) | 93.82 MiB |
| `backend/saved_models/onnx_metadata.json` | Model metadata and class mappings | Small JSON |
| `backend/saved_models/gradcam_weights.npz` | Classification head weights for analytical Grad-CAM | 3.68 MiB |

No separate checkpoint download is needed for ONNX inference. The graph exports four logits, 512 post-ReLU features and 2048 × 7 × 7 spatial activations. The CPU session uses one intra-op and one inter-op thread, sequential execution, and disabled CPU memory arena and memory pattern allocation.

### Optional PyTorch Research Checkpoint

The locally evaluated `.pth` checkpoint contains training metadata and optimizer state and is not required for deployment. The [older GitHub release](https://github.com/aradhyasharma07/Brain-Tumor-Detector/releases/tag/v1.0) has not been verified to match the final evaluated checkpoint; do not assume its accuracy is 95.06%.

For training, export or PyTorch comparison, place the verified checkpoint at `backend/saved_models/resnet50_brain_tumor.pth`.

---

## Project Directory Structure

```
Brain-Tumor-Detector/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                     # FastAPI app entry point, CORS, root & health endpoints
│   │   └── routers/
│   │       ├── __init__.py
│   │       └── prediction_router.py    # POST /predict, POST /gradcam, POST /report endpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── resnet_model.py             # ResNet-50 architecture builder and parameter utilities
│   ├── saved_models/
│   │   ├── resnet50_brain_tumor.onnx   # Deployed FP32 model
│   │   ├── onnx_metadata.json          # Model metadata
│   │   └── gradcam_weights.npz         # Analytical Grad-CAM weights
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── prediction_schema.py        # Pydantic v2 response schemas
│   ├── services/
│   │   ├── __init__.py
│   │   ├── gradcam_service.py          # Grad-CAM generator targeting ResNet-50 layer4[-1]
│   │   ├── inference_service.py        # Checkpoint loader, transform pipeline, OOD check, predict
│   │   ├── onnx_inference_service.py   # Lightweight CPU inference
│   │   ├── onnx_gradcam_service.py     # Analytical Grad-CAM
│   │   ├── pdf_service.py              # ReportLab in-memory PDF report generator
│   │   ├── training_service.py         # Training loop, LR scheduling, checkpoint saving
│   │   └── validation_service.py       # 4-layer MRI validation & OOD detection engine
│   ├── utils/
│   │   ├── __init__.py
│   │   └── dataset_utils.py            # PyTorch Dataset, augmentation transforms, DataLoader splits
│   ├── evaluate.py                     # Batch evaluation on the 1,600-image held-out test split
│   ├── evaluate_model.py               # Per-image inference script with CSV export
│   ├── export_onnx.py                  # Export trained model and head weights
│   ├── compare_onnx.py                 # Numerical and classification comparison
│   ├── compare_gradcam.py              # Heatmap equivalence comparison
│   ├── requirements-onnx.txt           # Deployment dependencies
│   ├── requirements.txt                # Python backend dependencies
│   ├── test_features.py                # Feature tests: class scores, Grad-CAM, PDF reports
│   ├── test_validation.py              # 23-test suite for MRI validation & OOD safeguards
│   ├── train.py                        # CLI entry point for model training
│   ├── verify_api.py                   # Automated smoke tests for FastAPI endpoints
│   └── verify_inference.py             # Smoke test for checkpoint loading and inference pipeline
│
├── frontend/
│   ├── app/
│   │   ├── favicon.ico
│   │   ├── globals.css                 # Global styles and Tailwind v4 configuration
│   │   ├── layout.tsx                  # Root layout with metadata
│   │   └── page.tsx                    # Main workstation page and state management
│   ├── components/
│   │   ├── ApiStatus.tsx               # Real-time backend connectivity indicator
│   │   ├── Header.tsx                  # Application navigation bar
│   │   ├── PredictionResult.tsx        # 3-tab results dashboard
│   │   └── UploadZone.tsx              # Drag-and-drop file upload with scanline animations
│   ├── lib/
│   │   └── api.ts                      # API fetch client (predict, health check, PDF download)
│   ├── types/
│   │   └── api.ts                      # TypeScript interfaces for API payloads
│   ├── .env.example                    # Environment variable template
│   ├── next.config.ts
│   ├── package.json
│   ├── postcss.config.mjs
│   └── tsconfig.json
│
├── docs/
│   └── images/
│       ├── dashboard.jpg               # Application dashboard screenshot
│       ├── system_architecture.jpg     # High-level system architecture diagram
│       ├── resnet50_architecture.png   # ResNet-50 transfer learning architecture diagram
│       ├── mri_class_samples.jpg       # Representative MRI samples (all 4 classes)
│
├── package.json                        # Unified project startup
├── LICENSE                             # MIT License — Copyright (c) 2026 Aradhya Sharma
└── README.md
```

---

## Installation & Quick Start

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| **Python** | 3.12 | Tested on Python 3.12.x |
| **Node.js** | ≥ 20.9.0 | Next.js 16 requires Node.js 20.9.0 or later; tested on Node.js 20.x |
| **Git** | Any recent version | — |
| **pip** | Bundled with Python | — |

The deployed ONNX backend runs on CPU; no GPU or PyTorch installation is required.

---

### Backend Setup

**Step 1 — Clone the repository:**

```bash
git clone https://github.com/aradhyasharma07/Brain-Tumor-Detector.git
cd Brain-Tumor-Detector
```

**Step 2 — Navigate to the backend directory:**

```bash
cd backend
```

**Step 3 — Create a Python virtual environment:**

```bash
python -m venv venv_onnx
```

**Step 4 — Activate the virtual environment:**

- **Windows (PowerShell):**
  ```powershell
  .\venv_onnx\Scripts\Activate.ps1
  ```
  > If script execution is restricted, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

- **Windows (Command Prompt):**
  ```cmd
  .\venv_onnx\Scripts\activate.bat
  ```

- **macOS / Linux:**
  ```bash
  source venv_onnx/bin/activate
  ```

**Step 5 — Install Python dependencies:**

```bash
pip install -r requirements-onnx.txt
```

**Step 6 — Verify model artifacts:**

Ensure the three ONNX artifacts listed in [Model Artifacts](#model-artifacts) are present in `backend/saved_models/`. No manual download is required for a complete clone.

---

### Frontend Setup

**Step 1 — Open a second terminal at the repository root and navigate to the frontend directory:**

```bash
cd frontend
```

**Step 2 — Install Node.js dependencies:**

```bash
npm install
```

---

### Environment Variables

The frontend communicates with `http://127.0.0.1:8000` by default. If your backend runs on a different host or port, create a `.env.local` file inside `frontend/` (a template is provided at `frontend/.env.example`):

```env
# frontend/.env.local
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

> The `NEXT_PUBLIC_` prefix causes this value to be bundled into client-side JavaScript. Only use it for non-sensitive public endpoint URLs. Never commit credentials or secrets to version control.

---

## Running the Application

### Unified Startup

After installing the backend and frontend dependencies, run from the repository root:

```bash
npm start
```

This is the project's unified local startup command. Alternatively, start the two services manually as described below.

### Start the FastAPI Backend

From the activated backend terminal (inside `backend/`):

**Windows PowerShell:**

```powershell
$env:INFERENCE_ENGINE="onnx"
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**Linux / macOS:**

```bash
INFERENCE_ENGINE=onnx uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

| URL | Purpose |
|---|---|
| `http://127.0.0.1:8000` | API root |
| `http://127.0.0.1:8000/docs` | Interactive Swagger UI |
| `http://127.0.0.1:8000/health` | Health check endpoint |

### Start the Next.js Frontend

From the frontend terminal (inside `frontend/`):

```bash
npm run dev
```

| URL | Purpose |
|---|---|
| `http://localhost:3000` | Web application |

---

## Cloud Deployment

Both frontend and backend are deployed on Render Free as separate services.

### Backend Configuration

| Setting | Value |
|---|---|
| Root directory | `backend` |
| Build command | `pip install -r requirements-onnx.txt` |
| Start command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1` |
| Environment variable | `INFERENCE_ENGINE=onnx` |
| Python runtime | Python 3.12 |

### Frontend Configuration

Use `frontend` as the application root and set the public backend URL at build time:

```env
NEXT_PUBLIC_API_URL=https://neuroscan-backend-vr6q.onrender.com
```

The Next.js production build uses `npm run build` and is served using `npm start` from the frontend directory.

### Deployment Verification

The hosted backend returned HTTP 200 for MRI prediction with Grad-CAM enabled. The hosted frontend successfully displayed classification results, and Grad-CAM visualization and PDF download were confirmed through manual testing. Exact cloud memory consumption and concurrent-load capacity have not been measured.

---

## Application Walkthrough

1. **Access the Workstation:** Navigate to `http://localhost:3000`. Verify the green API status indicator (`API STATUS: ONLINE`) in the top header.

2. **Upload an MRI Scan:** Drag an axial brain MRI image (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`) onto the upload zone, or click to browse. A client-side preview with scanline animations is displayed immediately.

3. **Trigger Analysis:** Click **"Analyze Scan"**. The image is submitted to `POST /api/v1/predict`, where file and visual checks precede ONNX inference, followed by deep-feature screening and Grad-CAM generation.

4. **Explore Results:**
   - **Overview Tab:** Primary classification verdict, confidence percentage, input scan preview, and four-class probability progress bars.
   - **Explainability Tab:** Side-by-side comparison of the original MRI and the runtime-generated Grad-CAM heatmap overlay.
   - **Report Tab:** Classification metrics table, downloadable PDF via "Download PDF Report."

5. **New Analysis:** Click **"New Analysis"** in the dashboard top bar to return to the upload screen.

---

## API Documentation

### Endpoints

| Method | Endpoint | Description | Request | Success Response |
|---|---|---|---|---|
| `GET` | `/` | API root information | None | `{"message": "Brain Tumor Detection API is active", ...}` |
| `GET` | `/health` | Server health check | None | `{"status": "healthy", "service": "..."}` |
| `GET` | `/api/v1/health` | Health check (versioned alias) | None | `{"status": "healthy", "service": "..."}` |
| `POST` | `/api/v1/predict` | MRI classification with Grad-CAM | `multipart/form-data` — `file`: image; `include_gradcam`: bool query param (default: `true`) | `PredictionResponse` JSON |
| `POST` | `/api/v1/gradcam` | Dedicated Grad-CAM overlay | `multipart/form-data` — `file`: image | `{"status": "success", "predicted_class": "...", "confidence": ..., "gradcam_image": "data:image/jpeg;base64,..."}` |
| `POST` | `/api/v1/report` | Downloadable ReportLab PDF | `multipart/form-data` — `file`: image | Binary `application/pdf` |
| `POST` | `/api/v1/generate-report` | Alias for PDF report generation | `multipart/form-data` — `file`: image | Binary `application/pdf` |

> [!NOTE]
> `include_gradcam` is a **query parameter**, not a form field. Example: `POST /api/v1/predict?include_gradcam=false`

### Sample Prediction Response (`POST /api/v1/predict` — `200 OK`)

Illustrative response; values are examples, not a recorded inference result.

```json
{
  "status": "success",
  "predicted_class": "glioma",
  "confidence": 0.9214,
  "class_index": 0,
  "probabilities": {
    "glioma": 0.9214,
    "meningioma": 0.0574,
    "pituitary": 0.0117,
    "notumor": 0.0095
  },
  "class_scores": [
    {"class_name": "glioma",      "display_name": "Glioma",            "score": 0.9214, "percentage": 92.14, "is_highest": true},
    {"class_name": "meningioma",  "display_name": "Meningioma",        "score": 0.0574, "percentage": 5.74,  "is_highest": false},
    {"class_name": "pituitary",   "display_name": "Pituitary Tumor",   "score": 0.0117, "percentage": 1.17,  "is_highest": false},
    {"class_name": "notumor",     "display_name": "No Tumor Detected", "score": 0.0095, "percentage": 0.95,  "is_highest": false}
  ],
  "gradcam_image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD...",
  "prediction_id": "PRED-8A7B2C10",
  "timestamp": "2026-10-23T16:20:00.123456+00:00"
}
```

The `class_scores` array is always returned in canonical order: **Glioma → Meningioma → Pituitary → No Tumor**, regardless of prediction outcome.

### Error Responses

| HTTP Status | Trigger |
|---|---|
| `400 Bad Request` | File fails any validation layer (non-MRI image, excessive saturation, missing dark perimeter, corrupt stream, empty upload, file size > 10 MB, invalid extension) |
| `422 Unprocessable Entity` | Required `file` multipart field is missing from the request |
| `500 Internal Server Error` | Unexpected runtime failure during tensor inference or PDF rendering |

---

## Testing & Troubleshooting

### Automated Test Suites

The following original research tests require the PyTorch research environment and, where applicable, the verified checkpoint. They are not a requirement for ONNX deployment. Run from the repository root with the appropriate backend virtual environment activated. Start the backend first for tests that call the live API. Expected counts are documented project expectations, not a new test run.

**1. Feature Test Suite (`test_features.py`)** — Validates class score ordering, Grad-CAM hook lifecycle, in-memory PDF generation, and router endpoints.

```bash
python backend/test_features.py
```
*Expected: 8 tests passing.*

**2. MRI Validation & OOD Test Suite (`test_validation.py`)** — 23 automated tests covering valid MRI inputs and rejection of selected invalid inputs with HTTP 400. Tested categories include valid MRI scans (all 4 classes), natural color photographs, grayscale landscapes, document screenshots, dark-mode UI screenshots, corrupted byte streams, empty uploads, disallowed extensions, oversized files, tiny icons, extreme aspect ratios, solid black/white images, full-frame noise, inverted scans, and non-brain synthetic medical images.

```bash
python backend/test_validation.py
```
*Expected: 23 / 23 tests passing (100.0%).*

**3. API Smoke Test (`verify_api.py`)** — Tests health endpoints, valid image classification, extension rejection, and corrupt file detection.

```bash
python backend/verify_api.py
```

**4. Inference Smoke Test (`verify_inference.py`)** — Verifies checkpoint loading, tensor shapes, and single-image inference pipeline.

```bash
python backend/verify_inference.py
```

**5. Test Dataset Evaluation (`evaluate.py`)** — Full batch evaluation across the 1,600-image held-out test split.

```bash
# Replace <path-to-dataset> with the absolute path to your dataset root directory
python backend/evaluate.py --data-dir "<path-to-dataset>"
```

**6. Per-Image CSV Evaluation (`evaluate_model.py`)** — Generates a per-image classification record saved to `backend/test_results.csv`.

```bash
python backend/evaluate_model.py
```

### ONNX Verification

`backend/compare_onnx.py` compares predictions, intermediate tensors and validation decisions against PyTorch. `backend/compare_gradcam.py` compares analytical heatmaps against autograd heatmaps. These research scripts require both runtimes and the verified checkpoint. `backend/export_onnx.py` regenerates the deployment artifacts from the trained model; back up existing artifacts before exporting.

For a deployment smoke test, open the hosted Swagger UI, submit a public dataset MRI to `/api/v1/predict?include_gradcam=true`, and check the response. Test the PDF endpoint and frontend separately.

### Model Training (Optional)

To repeat transfer-learning training on a local copy of the dataset:

```bash
python backend/train.py --data-dir "<path-to-dataset-root>" --epochs 20 --batch-size 32 --lr 0.0001 --seed 42
```

**Warning:** Training may overwrite the existing checkpoint; back it up first.

The best validation-accuracy checkpoint is saved automatically to `backend/saved_models/resnet50_brain_tumor.pth`.

### Troubleshooting

| Problem | Likely Cause | Solution |
|---|---|---|
| Model artifact missing | Incomplete clone or wrong inference engine | Verify all three ONNX files and `INFERENCE_ENGINE=onnx` |
| Hosted application slow on first request | Render Free cold start | Allow the service to wake up and retry |
| Backend returns `HTTP 400` for a valid MRI | Image fails a validation check | Ensure it is a standard axial brain MRI with dark scanner perimeter; check for inversion or heavy compression |
| `API STATUS: OFFLINE` in the frontend | Backend not running or wrong port | Confirm Uvicorn runs at `127.0.0.1:8000`; verify `NEXT_PUBLIC_API_URL` in `frontend/.env.local` |
| PowerShell script execution blocked | PowerShell `ExecutionPolicy` restriction | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating venv |
| `ModuleNotFoundError` after `pip install` | Virtual environment not activated | Activate venv before running any Python commands |
| `npm install` fails or Next.js fails to start | Incompatible Node.js version | Next.js 16 requires Node.js ≥ 20.9.0; use `node -v` to check and upgrade if needed |
| Grad-CAM returns `null` in response | Heatmap generation failure | Check server logs; Grad-CAM failures are caught safely and do not break the prediction response |

---

## Limitations

NeuroScan AI is an academic research and educational demonstration project. The following limitations apply:

1. **Lower Glioma Recall (85.00%):** The model correctly classifies only 85% of Glioma test images. This is the most significant performance gap. High intra-class visual variability and similarity to normal tissue at certain MRI contrasts may contribute, but no ablation study has been conducted to confirm the cause.
2. **2D Single-Slice Classification Only:** The pipeline processes individual 2D axial MRI slices independently. Multi-planar volumetric sequences (coronal, sagittal, 3D T1-CE) are not supported as unified inputs.
3. **Dataset Dependency:** The model is trained exclusively on one publicly available dataset. Performance on MRI scans acquired with different scanner manufacturers, field strengths, or acquisition protocols may degrade.
4. **Heuristic MRI Validation:** The 4-layer validation engine uses heuristic thresholds intended to reduce out-of-domain acceptance but cannot provide a statistical guarantee of rejection for all non-MRI inputs.
5. **Uncalibrated Confidence Probabilities:** Softmax probabilities are not formally calibrated (e.g., via Platt scaling or temperature scaling). Confidence values should not be treated as reliable clinical probability estimates.
6. **Grad-CAM is Not Tumor Segmentation:** Grad-CAM heatmaps identify regions that influenced the classification decision. They do not produce pixel-level tumor boundary masks and have not been validated against neuroradiological ground truth.
7. **Limited Classification Scope:** Only four categories are recognized. Rare tumor subtypes (e.g., medulloblastoma, craniopharyngioma, metastatic lesions) are outside the classification scope and may produce incorrect or high-confidence erroneous results.
8. **No Independent Clinical Validation:** This model has not been evaluated in a clinical setting, validated against pathology-confirmed cases, or reviewed by medical professionals for diagnostic utility.
9. **Free Hosting Constraints:** Idle services can spin down; cloud memory and concurrent throughput have not been independently benchmarked.
10. **Dataset Leakage Not Verified:** Patient-level separation between the Training and Testing directories and the absence of duplicate images across splits have not been independently confirmed. The reported test accuracy should be interpreted with this caveat.

---

## Future Scope

| Enhancement | Description |
|---|---|
| **Probability Calibration** | Apply temperature scaling or Platt scaling to produce better-calibrated confidence probabilities |
| **3D Volumetric Segmentation** | Integrate a 3D U-Net or nnU-Net backbone for volumetric tumor segmentation and edema delineation |
| **DICOM Support** | Direct ingestion of native `.dcm` clinical DICOM files with metadata extraction (TR, TE, field strength) |
| **Multi-Sequence MRI Fusion** | Multi-modal feature fusion accepting co-registered T1, T1-CE, T2, and FLAIR sequences |
| **Expanded Class Coverage** | Add classification support for additional tumor subtypes and rare intracranial pathologies |
| **Containerized Deployment** | Multi-stage Dockerfile and docker-compose configuration for Kubernetes or cloud deployment |
| **Grad-CAM++ / Score-CAM** | Explore higher-fidelity attribution methods as alternatives to standard Grad-CAM |

---

## Research References

1. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://arxiv.org/abs/1512.03385

2. **Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).** Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. https://arxiv.org/abs/1610.02391

3. **Paszke, A., et al. (2019).** PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32. https://pytorch.org

4. **PyTorch Contributors. (2016–present).** Torchvision — Datasets, transforms, and models for computer vision. *PyTorch / torchvision*. https://github.com/pytorch/vision

5. **Ramírez, S. (2018).** FastAPI framework. https://fastapi.tiangolo.com

6. **Vercel, Inc. (2016).** Next.js — The React framework for the web. https://nextjs.org

7. **Nickparvar, M. (2021).** Brain Tumor MRI Dataset. *Kaggle* (probable dataset source — pending confirmation). https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

8. **ONNX.** Open Neural Network Exchange. https://onnx.ai/

9. **ONNX Runtime.** Inference runtime documentation. https://onnxruntime.ai/docs/

---

## Medical & Academic Disclaimer

> [!CAUTION]
> **IMPORTANT REGULATORY AND CLINICAL DISCLAIMER**
>
> NeuroScan AI is an **academic research and educational software project** developed for computer science coursework and portfolio demonstration purposes only.
>
> - **Not a Medical Device:** This software has **NOT** been cleared, approved, or evaluated by the United States Food and Drug Administration (FDA), the European Medicines Agency (EMA), or any equivalent national or international medical regulatory body.
> - **No Clinical Diagnostic Utility:** Predictions, confidence scores, Grad-CAM heatmaps, and PDF reports produced by this system do **NOT** constitute medical advice, clinical diagnosis, surgical planning guidance, or patient prognosis.
> - **No Independent Clinical Validation:** This model has not been evaluated in a clinical setting or validated against pathology-confirmed cases by medical professionals.
> - **Mandatory Professional Consultation:** Never make clinical decisions, alter medical treatment, or delay seeking professional medical advice based on outputs from this application. All brain MRI evaluations must be conducted by a board-certified radiologist, neuro-oncologist, or licensed physician.

---

## Author

**Aradhya Sharma**
GitHub: [@aradhyasharma07](https://github.com/aradhyasharma07)

---

## GitHub Repository

**Suggested repository description:**
> Full-stack brain tumor MRI classification system using fine-tuned ResNet-50 transfer learning (95.06% test accuracy), Grad-CAM explainability, 4-layer OOD validation, ReportLab PDF reports, ONNX Runtime, FastAPI backend, and Next.js dashboard deployed on Render.

**Suggested repository topics:**
`deep-learning` `brain-tumor-detection` `resnet50` `transfer-learning` `grad-cam` `fastapi` `nextjs` `pytorch` `medical-imaging` `explainable-ai` `mri-classification` `computer-vision` `onnx` `onnxruntime` `render`

---

## License

This project is licensed under the [MIT License](LICENSE) — Copyright (c) 2026 Aradhya Sharma.

The MIT License applies to the **NeuroScan AI source code only**. Pre-trained model weights (ImageNet-pretrained ResNet-50 via torchvision), training dataset images, and any externally sourced illustrative images used in project documentation are governed by their own respective licenses and are **not** covered by this project's MIT License.
