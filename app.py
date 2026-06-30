"""
app.py - Minimal Flask server for the live webcam demo.

Exposes a single endpoint:
  POST /predict  — accepts an image (multipart form or base64 JSON),
                   returns {"score": 0.93, "label": "SCREEN", "latency_ms": 22.1}

Usage:
    python app.py               # starts on http://localhost:5000
    python app.py --port 8080   # custom port
"""

import os
import sys
import time
import argparse
import base64
import tempfile
import numpy as np
import cv2
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from features import extract_features, extract_features_from_array

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.pkl")
DEMO_DIR = os.path.join(SCRIPT_DIR, "demo")

app = Flask(__name__, static_folder=DEMO_DIR)
CORS(app)  # Allow cross-origin requests from the demo page

# Load model once at startup
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                f"Model not found at {MODEL_PATH}. Run train.py first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Serve the demo page."""
    return send_from_directory(DEMO_DIR, "index.html")


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """
    Accept an image and return the recapture probability.

    Accepts either:
      - Multipart form upload (field name: "image")
      - JSON body with base64-encoded image: {"image": "<base64_data>"}
    """
    t0 = time.perf_counter()

    try:
        model = get_model()
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500

    img_array = None

    # --- Option 1: Multipart form upload ---
    if "image" in request.files:
        file = request.files["image"]
        file_bytes = np.frombuffer(file.read(), dtype=np.uint8)
        img_array = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # --- Option 2: Base64 JSON ---
    elif request.is_json:
        data = request.get_json()
        if "image" in data:
            # Strip data URI prefix if present
            img_b64 = data["image"]
            if "," in img_b64:
                img_b64 = img_b64.split(",", 1)[1]
            img_bytes = base64.b64decode(img_b64)
            img_array = cv2.imdecode(
                np.frombuffer(img_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )

    if img_array is None:
        return jsonify({"error": "No valid image provided. "
                        "Send as multipart 'image' field or JSON {'image': '<base64>'}"}), 400

    # Extract features directly from array (no disk I/O)
    features = extract_features_from_array(img_array)
    proba = float(model.predict_proba(features.reshape(1, -1))[0, 1])

    elapsed_ms = (time.perf_counter() - t0) * 1000

    label = "SCREEN" if proba >= 0.5 else "REAL"

    return jsonify({
        "score": round(proba, 4),
        "label": label,
        "latency_ms": round(elapsed_ms, 1),
    })


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model_loaded": _model is not None})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Recapture detection API server")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print(f"[>>] Starting server at http://localhost:{args.port}")
    print(f"   Demo page: http://localhost:{args.port}/")
    print(f"   API endpoint: POST http://localhost:{args.port}/predict")
    print(f"   Model: {MODEL_PATH}")

    # Pre-load model
    try:
        get_model()
        print("   [OK] Model loaded successfully.")
    except RuntimeError as e:
        print(f"   [!]  {e}")
        print("   The server will start, but /predict will fail until model.pkl exists.")

    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()

