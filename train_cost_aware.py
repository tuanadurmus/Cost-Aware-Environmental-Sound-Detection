import os
import json
import joblib
import numpy as np
import pandas as pd
from glob import glob
from typing import List, Tuple, Dict

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA  # use standard PCA for variance retention
from sklearn.metrics import precision_recall_curve, accuracy_score, roc_auc_score, f1_score

import tensorflow as tf

import tensorflow as tf

# Check for GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU detected and will be used:")
    for gpu in gpus:
        print(" -", gpu)
else:
    print("❌ No GPU detected. Running on CPU.")

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# ─────────────────────────────────────────────────────────
# 🔧 High-level knobs
# ─────────────────────────────────────────────────────────
POS_PER_FILE        = 10
NEG_RATIO           = 10
RARE_FILE_THRESHOLD = 20
RARE_POS_PER_FILE   = 100

# Validation early-stop & cost thresholds
EPOCHS     = 50
BATCH_SIZE = 128

# Context for stacking
CONTEXT    = 5  # consider experimenting with 0,3,5,7

# Paths (run from challenge/ folder)
# Derive paths relative to this script, not cwd
tutorial_dir = os.path.dirname(__file__)
BASE_DIR      = os.path.abspath(os.path.join(tutorial_dir, "..", "classification"))
FEATURE_DIR   = os.path.join(BASE_DIR, "audio_features")
LABEL_DIR     = os.path.join(BASE_DIR, "labels")
MODEL_OUT_DIR = os.path.join(tutorial_dir, "models_cost_aware")
SPLITS_PATH   = os.path.join(tutorial_dir, "splits_cost_aware.json")
SCALER_PATH   = os.path.join(tutorial_dir, "scaler_cost_aware.joblib")
PCA_PATH      = os.path.join(tutorial_dir, "pca_cost_aware.joblib")
RESULTS_CSV   = os.path.join(tutorial_dir, "results_cost_aware.csv")
THRESH_PATH   = os.path.join(tutorial_dir, "thresholds_cost_aware.json")

os.makedirs(MODEL_OUT_DIR, exist_ok=True)

# Import existing cost matrix and helper
from compute_cost import COST_MATRIX, CLASSES, aggregate_targets

# ─────────────────────────────────────────────────────────
# 🛠 Helpers
# ─────────────────────────────────────────────────────────

def stack_context(feats: np.ndarray, k: int) -> np.ndarray:
    T, D = feats.shape
    pad = np.pad(feats, ((k, k), (0, 0)), mode="edge")
    windows = [pad[i:i+T] for i in range(2*k + 1)]
    return np.stack(windows, axis=-1).reshape(T, D*(2*k+1))


def build_xy(file_ids: List[str], cls: str, pos_per_file: int, neg_ratio: int, context: int
) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for fid in file_ids:
        fpath = os.path.join(FEATURE_DIR, f"{fid}.npz")
        lpath = os.path.join(LABEL_DIR, f"{fid}_labels.npz")
        if not (os.path.exists(fpath) and os.path.exists(lpath)): continue

        feats = np.load(fpath)["embeddings"]
        feats_ctx = stack_context(feats, k=context)
        labs     = (np.load(lpath)[cls].mean(axis=1) > 0.5)
        pos_idx  = np.where(labs)[0]
        neg_idx  = np.where(~labs)[0]
        if len(pos_idx) == 0: continue

        np.random.shuffle(pos_idx)
        np.random.shuffle(neg_idx)
        sel_pos = pos_idx[:pos_per_file]
        sel_neg = neg_idx[:len(sel_pos)*neg_ratio]
        sel     = np.hstack([sel_pos, sel_neg])
        np.random.shuffle(sel)

        Xs.append(feats_ctx[sel])
        ys.append(labs[sel].astype(float))

    if not Xs:
        return None, None
    return np.vstack(Xs), np.hstack(ys)


def choose_threshold_min_cost(y_true, y_prob, cls_name, cost_mat):
    best_thr, best_cost = 0.5, float("inf")
    for thr in np.linspace(0,1,101):
        seg_true = aggregate_targets(y_true.reshape(-1,1), f=10).ravel()
        seg_pred = aggregate_targets((y_prob>=thr).astype(int).reshape(-1,1), f=10).ravel()
        N = len(seg_true)
        fp_rate = ((seg_true==0)&(seg_pred==1)).sum()/N * 50
        fn_rate = ((seg_true==1)&(seg_pred==0)).sum()/N * 50
        cost = fp_rate * cost_mat[cls_name]["FP"] + fn_rate * cost_mat[cls_name]["FN"]
        if cost < best_cost:
            best_cost, best_thr = cost, thr
    return best_thr

# ─────────────────────────────────────────────────────────
# 🏗️ Main training function
# ─────────────────────────────────────────────────────────

def train_all_models_shallow():
    # 1) Prepare train/val/test splits
    label_files = glob(os.path.join(LABEL_DIR, "*_labels.npz"))
    file_ids = [os.path.basename(p).split("_")[0] for p in label_files]
    tr, test = train_test_split(file_ids, test_size=0.2, random_state=42)
    train_ids, val_ids = train_test_split(tr, test_size=0.25, random_state=42)
    with open(SPLITS_PATH, 'w') as f:
        json.dump({"train": train_ids, "val": val_ids, "test": test}, f, indent=2)

    # 2) Fit scaler + PCA
    sample = []
    for path in glob(os.path.join(FEATURE_DIR, "*.npz"))[:2000]:
        emb = np.load(path)["embeddings"]
        idx = np.random.choice(len(emb), 50, replace=len(emb)<50)
        sample.append(stack_context(emb[idx], CONTEXT))
    Xsamp = np.vstack(sample)
    scaler = StandardScaler().fit(Xsamp)
    joblib.dump(scaler, SCALER_PATH)

    pca = PCA(n_components=0.95)
    # Fit PCA on full sample for 95% variance retention
    pca = PCA(n_components=0.95).fit(scaler.transform(Xsamp))
    joblib.dump(pca, PCA_PATH)

    # 3) Train per-class
    results, thresholds = [], {}
    for cls in CLASSES:
        # Subsampling parameters
        pos_count = sum((np.load(os.path.join(LABEL_DIR, f"{fid}_labels.npz"))[cls].mean(axis=1)>0.5).any()
                        for fid in train_ids)
        ppf = RARE_POS_PER_FILE if pos_count<RARE_FILE_THRESHOLD else POS_PER_FILE

        Xtr, ytr = build_xy(train_ids, cls, ppf, NEG_RATIO, CONTEXT)
        Xva, yva = build_xy(val_ids, cls, POS_PER_FILE, NEG_RATIO, CONTEXT)
        if Xtr is None or ytr.sum() < 10:
            continue

        # Transform
        Xtr = pca.transform(scaler.transform(Xtr))
        Xva = pca.transform(scaler.transform(Xva))

        # Build shallow network
        D = Xtr.shape[1]
        hidden1 = D
        hidden2 = max(D//2, 32)
        model = models.Sequential([
            layers.Input(D),
            layers.Dense(hidden1, use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.3),
            layers.Dense(hidden2, use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(0.1), layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile('adam', 'binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC()])

        # Class weights
        neg, pos = len(ytr)-ytr.sum(), ytr.sum()
        cw = {0:1.0, 1:(neg+1)/(pos+1)}

        # Fit
        model.fit(Xtr, ytr, validation_data=(Xva, yva),
                  epochs=EPOCHS, batch_size=BATCH_SIZE,
                  class_weight=cw,
                  callbacks=[EarlyStopping('val_loss', patience=5, restore_best_weights=True)],
                  verbose=0)

        # Calibrate threshold for cost on val
        p_val = model.predict(Xva).ravel()
        thr = choose_threshold_min_cost(yva, p_val, cls, COST_MATRIX)
        thresholds[cls] = thr

        # Evaluate on test split
        Xte, yte = build_xy(test, cls, POS_PER_FILE, NEG_RATIO, CONTEXT)
        Xte = pca.transform(scaler.transform(Xte))
        pred_te = model.predict(Xte).ravel()
        y_hat = (pred_te >= thr).astype(int)

        results.append({
            'class': cls,
            'threshold': round(thr,3),
            'f1': round(f1_score(yte, y_hat),3),
            'auc': round(roc_auc_score(yte, pred_te),3)
        })

        # Save model
        model.save(os.path.join(MODEL_OUT_DIR, f"{cls.replace(' ','_')}_shallow.h5"), include_optimizer=False)

    # Save results
    pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)
    with open(THRESH_PATH, 'w') as f:
        json.dump(thresholds, f, indent=2)

    print("Done. Results saved to:")
    print(f" - {RESULTS_CSV}")
    print(f" - {THRESH_PATH}")

if __name__ == '__main__':
    train_all_models_shallow()
