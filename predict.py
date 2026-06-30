"""
predict.py - One-line recapture detector.

Usage:
    python predict.py some_image.jpg
    -> prints a single float in [0, 1] to stdout
       0 = real photo,  1 = photo of a screen

The script loads a pre-trained sklearn pipeline (model.pkl), extracts
33 hand-crafted CV features, and outputs the model's calibrated
probability that the image is a screen recapture.

Typical latency: ~15-30 ms on a laptop CPU.
"""

import sys
import os
import joblib
import numpy as np

# Resolve paths relative to this script's directory
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(_SCRIPT_DIR, "model.pkl")


def predict(image_path, model_path=_MODEL_PATH):
    """
    Predict whether an image is a real photo (0) or screen recapture (1).

    Parameters
    ----------
    image_path : str
        Path to the image file.
    model_path : str
        Path to the saved sklearn pipeline (model.pkl).

    Returns
    -------
    float
        Probability in [0, 1] that the image is a screen recapture.
    """
    # Lazy import to keep startup fast; these are only needed for feature extraction
    from features import extract_features

    # Load model
    if not os.path.exists(model_path):
        print(f"ERROR: Model file not found at {model_path}. Run train.py first.",
              file=sys.stderr)
        sys.exit(1)

    model = joblib.load(model_path)

    # Extract features
    features = extract_features(image_path)

    # Predict probability of class 1 (screen)
    proba = model.predict_proba(features.reshape(1, -1))[0, 1]

    return float(proba)


def main():
    if len(sys.argv) != 2:
        print("Usage: python predict.py <image_path>", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print(f"ERROR: File not found: {image_path}", file=sys.stderr)
        sys.exit(1)

    try:
        score = predict(image_path)
        # Print ONLY the float — nothing else on stdout
        print(f"{score:.4f}")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

