# Cost-Aware Environmental Sound Detection (Frame → Segment) — Challenge Pipeline

This repository contains my end-to-end pipeline for **cost-aware multi-label environmental sound detection**.
The goal is not only to maximize standard metrics (AUC/F1), but to **minimize an application-specific cost**
defined by a per-class cost matrix (FP/FN penalties).

> **Core idea:** Train a binary classifier per class on frame-level embeddings, then choose a **decision threshold**
per class that minimizes **expected cost** after aggregating frames into fixed-length segments.

---

## What’s inside?

### Key capabilities
- **Frame-level → Segment-level** aggregation (fixed windows) to match evaluation format  
- **Cost-based evaluation** with per-class FP/FN costs and total cost reporting  
- **Per-class binary models** (shallow neural nets) trained with imbalance handling  
- **Context stacking** (temporal windowing) for richer features  
- **Scaling + PCA** (variance retention) for compact and stable training  

---

## How the pipeline works

### 1) Feature engineering: context stacking
For each frame, I expand the input by stacking a window of neighboring frames on both sides.
If `k=5`, each time step becomes a vector concatenating `2k+1` frames worth of embeddings.

This is implemented as a `stack_context()` helper in training scripts.

### 2) Build training data per class (balanced sampling)
For each class:
- load embeddings + labels
- pick positive frames (where label mean > 0.5)
- sample negatives with a configurable `NEG_RATIO`
- special handling for rare classes (increase positives-per-file when needed)

### 3) Fit scaler + PCA
To stabilize training across files and reduce dimension:
- fit `StandardScaler`
- fit `PCA(n_components=0.95)` to retain 95% variance
- save both to disk for reuse during evaluation

### 4) Train per-class binary classifier
For each class, train a shallow MLP:
- Dense → BatchNorm → LeakyReLU → Dropout
- binary cross entropy
- class weights to counter imbalance
- early stopping on validation loss

Models are saved under `models_cost_aware/`.

### 5) Calibrate threshold for minimum cost (the “cost-aware” part)
Instead of default 0.5 threshold, I scan thresholds from 0 to 1 and pick the one that minimizes cost **after**
segment aggregation:
- aggregate true/pred frames → segments
- compute FP/FN rates (scaled) and apply per-class costs
- choose the threshold with lowest cost

Thresholds are saved to `thresholds_cost_aware.json`.

### 6) Generate segment-level predictions + compute total cost
During evaluation:
- load scaler, PCA, thresholds, and models
- run inference on each file (frame probabilities)
- aggregate to segments, apply thresholds → binary outputs
- export:
  - `predictions_dev_new.csv`
  - `ground_truth_dev_new.csv`
- compute total cost + per-class breakdown

---

## My Contribution (What I Implemented)

This repository reflects my work on building a **cost-aware training and evaluation pipeline** end-to-end.  
My main contributions focus on designing, implementing, and experimenting with mechanisms that explicitly incorporate cost into the machine learning workflow.

Specifically, my work includes:

- **Cost Modeling**  
  I implemented custom cost computation logic to quantify the cost associated with model predictions and training decisions. This logic is centralized and reused across training and evaluation stages.

- **Cost-Aware Training Pipeline**  
  I designed and implemented a training pipeline where cost is integrated into the learning process, allowing models to be optimized not only for predictive performance but also for efficiency-related objectives.

- **Hyperparameter Sweeps and Trade-off Analysis**  
  I implemented automated parameter sweeps to explore how different hyperparameters and cost weights affect the balance between performance and cost, enabling systematic comparison of model configurations.

- **Evaluation Beyond Accuracy**  
  I developed evaluation scripts that assess models using both traditional performance metrics and cost-based criteria, supporting more realistic model selection decisions.

- **Experimentation and Analysis**  
  I conducted extensive exploratory experiments using Jupyter notebooks to test hypotheses, analyze results, and iteratively refine training and evaluation strategies.

Overall, this project represents a hands-on exploration of **cost-sensitive machine learning**, emphasizing experimentation, analysis, and practical trade-offs encountered in real-world ML systems.



