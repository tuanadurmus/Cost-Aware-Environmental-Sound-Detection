#!/usr/bin/env python3
# train_sweep.py

import os
import json
import joblib
import numpy as np
import pandas as pd
from glob import glob
from typing import List, Tuple

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition   import PCA
from sklearn.metrics        import roc_auc_score, f1_score

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

# Check GPU
gpus = tf.config.list_physical_devices('GPU')
print("GPU available:" , "YES" if gpus else "NO")

# ─────────────────────────────────────────────────────────
# High‐level knobs
# ─────────────────────────────────────────────────────────
CONTEXT_LIST = [1, 3, 5]   # stacking window sizes
DEPTH_LIST   = [2, 3]      # number of hidden layers
POS_PER_FILE        = 10
NEG_RATIO           = 10
RARE_FILE_THRESHOLD = 20
RARE_POS_PER_FILE   = 100
EPOCHS     = 50
BATCH_SIZE = 128

# Paths (from challenge/)
HERE        = os.path.dirname(__file__)
BASE_DIR    = os.path.abspath(os.path.join(HERE, "..", "classification"))
FEATURE_DIR = os.path.join(BASE_DIR, "audio_features")
LABEL_DIR   = os.path.join(BASE_DIR, "labels")

from compute_cost import COST_MATRIX, CLASSES, aggregate_targets

# ─────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────
def stack_context(feats: np.ndarray, k: int) -> np.ndarray:
    T, D = feats.shape
    pad = np.pad(feats, ((k, k), (0, 0)), mode="edge")
    windows = [pad[i:i+T] for i in range(2*k + 1)]
    return np.stack(windows, axis=-1).reshape(T, D*(2*k+1))

def build_xy(file_ids: List[str], cls: str, pos_pf: int, neg_ratio: int, context: int
) -> Tuple[np.ndarray,np.ndarray]:
    Xs, ys = [], []
    for fid in file_ids:
        fpath = os.path.join(FEATURE_DIR, f"{fid}.npz")
        lpath = os.path.join(LABEL_DIR,   f"{fid}_labels.npz")
        if not os.path.exists(fpath) or not os.path.exists(lpath):
            continue
        emb = np.load(fpath)["embeddings"]
        feats = stack_context(emb, context)
        labs = (np.load(lpath)[cls].mean(axis=1) > 0.5)
        pos_idx = np.where(labs)[0]
        neg_idx = np.where(~labs)[0]
        if len(pos_idx)==0: continue
        np.random.shuffle(pos_idx); np.random.shuffle(neg_idx)
        sel_pos = pos_idx[:pos_pf]
        sel_neg = neg_idx[:len(sel_pos)*neg_ratio]
        sel = np.hstack([sel_pos, sel_neg])
        np.random.shuffle(sel)
        Xs.append(feats[sel]); ys.append(labs[sel].astype(float))
    if not Xs:
        return None, None
    return np.vstack(Xs), np.hstack(ys)

def choose_thr_cost(y_true, y_prob, cls):
    best_thr, best_cost = 0.5, float("inf")
    for thr in np.linspace(0,1,101):
        seg_t = aggregate_targets(y_true.reshape(-1,1), f=10).ravel()
        seg_p = aggregate_targets((y_prob>=thr).astype(int).reshape(-1,1), f=10).ravel()
        N = len(seg_t)
        fp = ((seg_t==0)&(seg_p==1)).sum()/N*50
        fn = ((seg_t==1)&(seg_p==0)).sum()/N*50
        cost = fp*COST_MATRIX[cls]["FP"] + fn*COST_MATRIX[cls]["FN"]
        if cost<best_cost:
            best_cost, best_thr = cost, thr
    return best_thr

# ─────────────────────────────────────────────────────────
# Main sweep
# ─────────────────────────────────────────────────────────
def main():
    # Build train/val/test splits once
    all_ids = [os.path.basename(p).split("_")[0]
               for p in glob(os.path.join(LABEL_DIR,"*_labels.npz"))]
    tr, test = train_test_split(all_ids, test_size=0.2, random_state=42)
    train_ids, val_ids = train_test_split(tr, test_size=0.25, random_state=42)
    print(f"Split: {len(train_ids)} train, {len(val_ids)} val, {len(test)} test files")

    for ctx in CONTEXT_LIST:
        print(f"\n=== Context window = {ctx} frames on each side ===")
        # Fit scaler & PCA per context
        sample = []
        for path in glob(os.path.join(FEATURE_DIR,"*.npz"))[:2000]:
            emb = np.load(path)["embeddings"]
            idx = np.random.choice(len(emb),50,replace=len(emb)<50)
            sample.append(stack_context(emb[idx],ctx))
        Xsamp = np.vstack(sample)
        scaler = StandardScaler().fit(Xsamp)
        pca    = PCA(n_components=0.95).fit(scaler.transform(Xsamp))
        print("  → Fitted scaler and PCA")

        # Save them
        joblib.dump(scaler, os.path.join(HERE,f"scaler_ctx{ctx}.joblib"))
        joblib.dump(pca,    os.path.join(HERE,f"pca_ctx{ctx}.joblib"))

        for depth in DEPTH_LIST:
            run_name    = f"ctx{ctx}_depth{depth}"
            model_dir   = os.path.join(HERE, f"models_{run_name}")
            os.makedirs(model_dir, exist_ok=True)
            results_csv = os.path.join(HERE, f"results_{run_name}.csv")
            thresh_json = os.path.join(HERE, f"thresholds_{run_name}.json")

            print(f"\n--> Training depth={depth} (hidden layers count)")
            results, thresholds = [], {}

            for cls in CLASSES:
                print(f"   * Class '{cls}': preparing data...", end="", flush=True)
                pos_cnt = sum((np.load(os.path.join(LABEL_DIR,f"{fid}_labels.npz"))[cls]
                               .mean(axis=1)>0.5).any() for fid in train_ids)
                ppf = RARE_POS_PER_FILE if pos_cnt<RARE_FILE_THRESHOLD else POS_PER_FILE

                Xtr,ytr = build_xy(train_ids, cls, ppf, NEG_RATIO, ctx)
                Xva,yva = build_xy(val_ids,   cls, POS_PER_FILE, NEG_RATIO, ctx)
                if Xtr is None or ytr.sum()<10:
                    print(" SKIP (too few positives)")
                    continue

                Xtr = pca.transform(scaler.transform(Xtr))
                Xva = pca.transform(scaler.transform(Xva))
                print(f" data OK (train_pos={int(ytr.sum())})")

                # Hidden sizes: D/(2^i)
                D = Xtr.shape[1]
                hidden = [max(D//(2**i),32) for i in range(depth)]

                # Build model
                model = models.Sequential()
                model.add(layers.Input(D))
                for h in hidden:
                    model.add(layers.Dense(h, use_bias=False))
                    model.add(layers.BatchNormalization())
                    model.add(layers.LeakyReLU(0.1))
                    model.add(layers.Dropout(0.3))
                model.add(layers.Dense(1, activation="sigmoid"))
                model.compile("adam","binary_crossentropy",metrics=[tf.keras.metrics.AUC()])

                # Class weights
                neg, pos = len(ytr)-ytr.sum(), ytr.sum()
                cw = {0:1., 1:(neg+1)/(pos+1)}

                # Train
                print(f"      → fitting...", end="", flush=True)
                model.fit(
                    Xtr, ytr,
                    validation_data=(Xva,yva),
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    class_weight=cw,
                    callbacks=[EarlyStopping("val_loss",patience=5,restore_best_weights=True)],
                    verbose=0
                )
                print(" done")

                # Calibrate threshold
                p_val = model.predict(Xva,verbose=0).ravel()
                thr   = choose_thr_cost(yva,p_val,cls)
                thresholds[cls] = thr
                print(f"      → thr={thr:.2f}", end="", flush=True)

                # Evaluate on test split
                Xte,yte = build_xy(test, cls, POS_PER_FILE, NEG_RATIO, ctx)
                Xte = pca.transform(scaler.transform(Xte))
                p_te = model.predict(Xte,verbose=0).ravel()
                y_hat= (p_te>=thr).astype(int)
                f1 = f1_score(yte,y_hat)
                auc = roc_auc_score(yte,p_te)
                results.append({"class":cls,"thr":round(thr,3),"f1":round(f1,3),"auc":round(auc,3)})
                print(f", f1={f1:.3f}, auc={auc:.3f}")

                # Save model
                model.save(os.path.join(model_dir,f"{cls.replace(' ','_')}.h5"),
                           include_optimizer=False)

            # Write out CSVs
            pd.DataFrame(results).to_csv(results_csv,index=False)
            with open(thresh_json,"w") as f:
                json.dump(thresholds,f,indent=2)
            print(f"-- Completed {run_name}: results→{results_csv}, thresholds→{thresh_json}")

if __name__=="__main__":
    main()
