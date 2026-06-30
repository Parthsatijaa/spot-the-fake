"""
train.py - Train a lightweight classifier for screen recapture detection.

Workflow:
  1. Load images from data/real/ (label 0) and data/screen/ (label 1).
  2. Extract 33 hand-crafted features per image (see features.py).
  3. Evaluate three classifiers via 5-fold stratified cross-validation:
       - Logistic Regression (fast, interpretable baseline)
       - Random Forest (captures non-linear interactions)
       - Gradient Boosting (usually best accuracy)
  4. Retrain the best classifier on the full dataset.
  5. Save the sklearn Pipeline (scaler + classifier) to model.pkl.

Usage:
    python train.py
    python train.py --data-dir path/to/data  # custom data directory
"""

import os
import sys
import argparse
import time
import numpy as np
import joblib
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from features import extract_features, FEATURE_NAMES


# Supported image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def is_image(path):
    """Check if a file has a supported image extension."""
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def load_dataset(data_dir):
    """
    Walk data_dir/real and data_dir/screen, extract features for every image.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 33)
    y : np.ndarray, shape (n_samples,)   — 0 = real, 1 = screen
    """
    X, y = [], []

    for label, folder in [(0, "real"), (1, "screen")]:
        folder_path = os.path.join(data_dir, folder)
        if not os.path.isdir(folder_path):
            print(f"WARNING: {folder_path} does not exist — skipping.")
            continue

        files = sorted(os.listdir(folder_path))
        for fname in files:
            fpath = os.path.join(folder_path, fname)
            if not is_image(fpath):
                continue
            try:
                feats = extract_features(fpath)
                X.append(feats)
                y.append(label)
                tag = "real" if label == 0 else "screen"
                print(f"  [{tag:6s}] {fname}")
            except Exception as exc:
                print(f"  [SKIP ] {fname}: {exc}")

    return np.array(X), np.array(y)


def train(data_dir, model_path):
    """Train classifiers, pick the best via CV, save to disk."""
    print("=" * 60)
    print("STEP 1 — Loading images & extracting features")
    print("=" * 60)
    t0 = time.time()
    X, y = load_dataset(data_dir)
    elapsed = time.time() - t0

    n_real = int(np.sum(y == 0))
    n_screen = int(np.sum(y == 1))
    print(f"\nDataset : {len(X)} images  ({n_real} real, {n_screen} screen)")
    print(f"Features: {X.shape[1]} per image")
    print(f"Time    : {elapsed:.1f}s  ({elapsed / max(len(X), 1) * 1000:.0f} ms/image)")

    if len(X) < 10:
        print("\nERROR: Need at least 10 images total. "
              "Add more to data/real/ and data/screen/.")
        sys.exit(1)

    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2 — 5-fold stratified cross-validation")
    print("=" * 60)

    classifiers = {
        "LogisticRegression": LogisticRegression(
            C=10.0, max_iter=2000, solver="lbfgs", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            min_samples_leaf=2, random_state=42,
        ),
    }

    n_splits = min(5, min(n_real, n_screen))  # can't have more splits than minority class
    if n_splits < 2:
        print("WARNING: Too few samples for cross-validation. Training on all data.")
        n_splits = 2

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    best_name, best_score, best_pipeline = None, -1, None

    for name, clf in classifiers.items():
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ])
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
        mean = scores.mean()
        std = scores.std()
        print(f"  {name:25s}  {mean:.4f}  (±{std:.4f})  folds={list(np.round(scores, 3))}")

        if mean > best_score:
            best_score = mean
            best_name = name
            best_pipeline = pipeline

    print(f"\n  > Best: {best_name} — CV accuracy {best_score:.4f}")

    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3 — Retrain best model on full dataset & save")
    print("=" * 60)

    best_pipeline.fit(X, y)
    joblib.dump(best_pipeline, model_path)
    print(f"  Model saved to: {model_path}")

    # File size
    model_size = os.path.getsize(model_path)
    if model_size < 1024:
        print(f"  Model size: {model_size} bytes")
    elif model_size < 1024 * 1024:
        print(f"  Model size: {model_size / 1024:.1f} KB")
    else:
        print(f"  Model size: {model_size / (1024 * 1024):.2f} MB")

    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4 — Feature importance")
    print("=" * 60)

    clf_obj = best_pipeline.named_steps["classifier"]

    if hasattr(clf_obj, "feature_importances_"):
        importances = clf_obj.feature_importances_
        top_idx = np.argsort(importances)[::-1]
        print("  Top 10 features:")
        for rank, idx in enumerate(top_idx[:10], 1):
            print(f"    {rank:2d}. {FEATURE_NAMES[idx]:30s}  {importances[idx]:.4f}")
    elif hasattr(clf_obj, "coef_"):
        coefs = np.abs(clf_obj.coef_[0])
        top_idx = np.argsort(coefs)[::-1]
        print("  Top 10 features (by |coefficient|):")
        for rank, idx in enumerate(top_idx[:10], 1):
            print(f"    {rank:2d}. {FEATURE_NAMES[idx]:30s}  {coefs[idx]:.4f}")

    print("\n[OK] Training complete. Run `python predict.py <image>` to classify.")


# ======================================================================
# CLI
# ======================================================================

def main():
    parser = argparse.ArgumentParser(description="Train recapture detector")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
        help="Directory containing real/ and screen/ subfolders (default: ./data)",
    )
    parser.add_argument(
        "--model-path",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl"),
        help="Where to save the trained model (default: ./model.pkl)",
    )
    args = parser.parse_args()

    train(args.data_dir, args.model_path)


if __name__ == "__main__":
    main()

