"""
benchmark.py - Evaluate the trained model on the dataset.

Reports:
  - Accuracy, precision, recall, F1-score, confusion matrix
  - Per-image latency in milliseconds
  - Cost-per-image estimates (on-device vs cloud)

Usage:
    python benchmark.py
    python benchmark.py --data-dir path/to/data --model-path model.pkl
"""

import os
import sys
import time
import platform
import argparse
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)

from features import extract_features

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def is_image(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def benchmark(data_dir, model_path):
    """Run the model on all images in data/real and data/screen."""

    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}. Run train.py first.")
        sys.exit(1)

    model = joblib.load(model_path)

    y_true, y_scores = [], []
    latencies = []

    for label, folder in [(0, "real"), (1, "screen")]:
        folder_path = os.path.join(data_dir, folder)
        if not os.path.isdir(folder_path):
            print(f"WARNING: {folder_path} not found — skipping.")
            continue

        files = sorted(os.listdir(folder_path))
        for fname in files:
            fpath = os.path.join(folder_path, fname)
            if not is_image(fpath):
                continue
            try:
                t0 = time.perf_counter()
                feats = extract_features(fpath)
                proba = model.predict_proba(feats.reshape(1, -1))[0, 1]
                elapsed_ms = (time.perf_counter() - t0) * 1000

                y_true.append(label)
                y_scores.append(proba)
                latencies.append(elapsed_ms)

                tag = "real" if label == 0 else "screen"
                pred_tag = "SCREEN" if proba >= 0.5 else "REAL"
                correct = "[v]" if (proba >= 0.5) == (label == 1) else "[x]"
                print(f"  {correct} [{tag:6s}] {fname:40s} -> {proba:.4f} ({pred_tag})  {elapsed_ms:.1f}ms")
            except Exception as exc:
                print(f"  [SKIP] {fname}: {exc}")

    if len(y_true) == 0:
        print("ERROR: No images processed. Check data directory.")
        sys.exit(1)

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= 0.5).astype(int)

    # ---- Metrics ----
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    avg_lat = np.mean(latencies)
    med_lat = np.median(latencies)

    # ---- Device info ----
    cpu_info = platform.processor() or "unknown CPU"
    device_str = f"{platform.system()} / {cpu_info}"

    # ---- Print report ----
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print(f"\nDataset  : {len(y_true)} images ({int(np.sum(y_true == 0))} real, {int(np.sum(y_true == 1))} screen)")
    print(f"Threshold: 0.50")

    print(f"\n--- Classification Metrics ---")
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")

    print(f"\n--- Confusion Matrix ---")
    print(f"                  Predicted")
    print(f"                  REAL   SCREEN")
    print(f"  Actual REAL   [ {cm[0,0]:4d}   {cm[0,1]:4d} ]")
    print(f"  Actual SCREEN [ {cm[1,0]:4d}   {cm[1,1]:4d} ]")

    print(f"\n--- Detailed Report ---")
    print(classification_report(y_true, y_pred, target_names=["REAL", "SCREEN"]))

    print(f"--- Latency ---")
    print(f"  Mean  : {avg_lat:.1f} ms per image")
    print(f"  Median: {med_lat:.1f} ms per image")
    print(f"  Min   : {min(latencies):.1f} ms")
    print(f"  Max   : {max(latencies):.1f} ms")
    print(f"  Device: {device_str}")

    # ---- Required submission numbers ----
    print(f"\n{'=' * 60}")
    print("NUMBERS FOR SUBMISSION")
    print(f"{'=' * 60}")
    print(f"  Latency: ~{avg_lat:.0f} ms per image, on {device_str}")
    print(f"  Estimated cost per image:")
    print(f"    • On-device: ~$0 (runs free on user's phone)")
    print(f"    • Cloud server: ~$0.01 per 1,000 images")
    print(f"      (Assuming: AWS t3.micro @ $0.0104/hr, ~{1000/avg_lat*1000:.0f} images/hr throughput,")
    print(f"       {avg_lat:.0f}ms per image, pure CPU, no GPU needed)")
    print(f"  Accuracy: {acc*100:.1f}%")

    return acc


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Benchmark recapture detector")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(script_dir, "data"),
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join(script_dir, "model.pkl"),
    )
    args = parser.parse_args()
    benchmark(args.data_dir, args.model_path)


if __name__ == "__main__":
    main()

