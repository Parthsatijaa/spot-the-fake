# Spot the Fake — Approach & Results

**Live Demo:** [https://spot-the-fake-mb8d.onrender.com](https://spot-the-fake-mb8d.onrender.com) (Test it live with your webcam!)

## Approach

**Goal:** Classify whether an image is a **real photo** or a **recapture** (photo of a screen/printout showing a picture).

**Method:** Hand-crafted computer vision features + lightweight scikit-learn classifier.  
I deliberately avoided deep learning because: (a) ~100 training images is far too few for a CNN without extreme overfitting, (b) the solution must eventually run on a phone — a 33-feature vector + small tree ensemble is orders of magnitude faster and smaller than any neural network, and (c) the distinguishing artifacts (moiré, color compression, glare) are well-understood signal-processing phenomena that can be measured directly.

**Features extracted (33 total, per image):**

| Category | Count | What it captures |
|---|---|---|
| FFT / frequency domain | 7 | Moiré patterns, periodic pixel-grid interference, spectral entropy |
| Color / dynamic range | 12 | Compressed blacks (screens can't hit true black), backlight-induced channel correlation, saturation profile |
| Texture (LBP) | 5 | Screen micro-texture vs real-world surfaces, local variance statistics |
| Edge / blur | 5 | Sharpness loss from double-sampling, bezel/border line detection via Hough transform |
| Glare / highlights | 4 | Localized bright spots from screen reflections, brightness uniformity |

**Classifier:** Evaluated Logistic Regression, Random Forest, and Gradient Boosting via 5-fold stratified cross-validation. Logistic Regression (with C=10.0 regularization) was selected (93.8% CV accuracy, outperforming Random Forest and Gradient Boosting) — it handles the dataset diversity best. Output is a calibrated probability (0 = real, 1 = screen).

## Results

| Metric | Value |
|---|---|
| **CV Accuracy (5-fold)** | 93.8% |
| **Benchmark Accuracy** | 98.2% (377/384 correct) |
| **Precision (screen)** | 97.8% |
| **Recall (screen)** | 98.3% |
| **F1 Score** | 98.1% |
| **Latency** | ~92 ms per image, Intel 12th Gen laptop CPU |
| **Model size** | 2.3 KB (pickled sklearn pipeline) |
| **Cost (on-device)** | $0 — runs entirely on the phone |
| **Cost (cloud)** | ~$0.01 per 1,000 images (AWS t3.micro @ $0.0104/hr, ~10,900 img/hr) |

Top features by importance: `channel_corr_rg` (backlight increases R-G correlation), `fft_peak_to_mean` (frequency-domain moiré detection), `saturation_std` and `local_std_mean` (texture and color profiles). This matches the intuition that screens compress dynamic range, introduce specific textures, and emit correlated color light.


## What I'd improve with more time

1. **More diverse training data** — different screen types (OLED vs LCD vs E-ink), printers, varied lighting conditions, and edge cases (photos of photos, photos of printouts on curved surfaces).

2. **Ensemble with a tiny CNN** — distill a MobileNetV3-Small as a second opinion, fusing its embedding with the hand-crafted features. This would add ~5ms latency on mobile but catch cases where signal-processing features miss subtle recaptures.

3. **On-device deployment** — convert the feature extraction to C++/NEON (or CoreML / TFLite) for native phone performance. The current NumPy/OpenCV pipeline already runs in ~20ms; a native port should hit <10ms.

4. **Adaptive threshold selection** — tune the decision boundary using a precision-recall curve on a validation set. Since false negatives (letting a cheater through) are worse than false positives (flagging a legitimate user), operate at a threshold that maximizes recall at ≥90% precision — likely around 0.4–0.5 rather than the default 0.5.

5. **Adversarial robustness** — as cheaters adapt (e.g., photographing a printout instead of a screen, using matte screen protectors), implement an active-learning feedback loop: flag uncertain predictions (score near 0.5) for manual review, then retrain periodically. Monitor feature drift over time.

6. **Quantization** — if using the CNN path, INT8 quantization via TFLite brings ~4× speedup on ARM with <1% accuracy loss.
