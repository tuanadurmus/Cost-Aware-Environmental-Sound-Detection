import os
import json
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from compute_cost import get_segment_prediction_df, get_ground_truth_df, total_cost, CLASSES

# Paths
CLASS_DIR = os.path.abspath(os.path.join(__file__, "..", "..", "classification"))
FEAT_DIR  = os.path.join(CLASS_DIR, "audio_features")
LABEL_DIR = os.path.join(CLASS_DIR, "labels")
CHALL_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(CHALL_DIR, "models_cost_aware")
SCALER_PATH = os.path.join(CHALL_DIR, "scaler_cost_aware.joblib")
PCA_PATH    = os.path.join(CHALL_DIR, "pca_cost_aware.joblib")
THRESH_PATH = os.path.join(CHALL_DIR, "thresholds_cost_aware.json")
SPLITS_PATH = os.path.join(CHALL_DIR, "splits_cost_aware.json")

# Load splits, scaler, PCA, and thresholds
splits = json.load(open(SPLITS_PATH))
test_files = splits["test"]
scaler = joblib.load(SCALER_PATH)
pca = joblib.load(PCA_PATH)
thresholds = json.load(open(THRESH_PATH))

# Build predictions dict
predictions = {f: {} for f in test_files}
for cls in CLASSES:
    model = load_model(os.path.join(MODELS_DIR, f"{cls.replace(' ', '_')}_shallow.h5"), compile=False)
    for fid in test_files:
        emb = np.load(os.path.join(FEAT_DIR, f"{fid}.npz"))["embeddings"]
        # context stacking
        ctx = 5
        pad = np.pad(emb, ((ctx,ctx),(0,0)), "edge")
        stacked = np.stack([pad[i:i+emb.shape[0]] for i in range(2*ctx+1)], axis=-1).reshape(emb.shape[0], -1)
        X = pca.transform(scaler.transform(stacked))
        prob = model.predict(X, verbose=0).flatten()
        predictions[fid][cls] = prob

# Segment-level
seg_df = get_segment_prediction_df(predictions, class_names=CLASSES)
for cls in CLASSES:
    seg_df[cls] = (seg_df[cls] >= thresholds[cls]).astype(int)

seg_df.to_csv(os.path.join(CHALL_DIR, "predictions_dev_new.csv"), index=False)
gt_df = get_ground_truth_df([f + ".wav" for f in test_files], dataset_path=CLASS_DIR)
gt_df.to_csv(os.path.join(CHALL_DIR, "ground_truth_dev_new.csv"), index=False)

# Evaluate
total, breakdown = total_cost(seg_df, gt_df)
print(f"New total cost on dev set: {total:.2f}")
print("\nPer-class breakdown:")
for cls, metrics in breakdown.items():
    print(f"{cls:15s}: FP={metrics['FP']}, FN={metrics['FN']}, cost={metrics['cost']:.2f}")
