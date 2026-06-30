"""
features.py - Feature extraction for screen recapture detection.

Extracts 33 hand-crafted computer vision features that capture artifacts
typical of photos-of-screens (recaptures):
  - Moiré patterns (frequency domain)
  - Compressed dynamic range / color shifts (color stats)
  - Screen micro-texture (LBP / texture analysis)
  - Blur from double-sampling (edge / sharpness)
  - Screen glare / specular highlights (bright spot analysis)

All features are computed on a fixed 512x512 resize for speed and consistency.
"""

import numpy as np
import cv2

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RESIZE_DIM = 512  # Resize all images to this for consistency + speed

# ---------------------------------------------------------------------------
# Feature names (one per element in the output vector, for interpretability)
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    # FFT / frequency domain (7 features)
    "fft_high_freq_ratio",      # Energy in high-frequency band / total
    "fft_mid_freq_ratio",       # Energy in mid-frequency band / total
    "fft_peak_to_mean",         # Max peak / mean in spectrum (moiré -> spikes)
    "fft_horizontal_energy",    # Energy along horizontal axis (screen H periodicity)
    "fft_vertical_energy",      # Energy along vertical axis (screen V periodicity)
    "fft_hv_dominance",         # H+V energy / diagonal energy ratio
    "fft_spectral_entropy",     # Entropy of power spectrum (regularity measure)

    # Color / dynamic range (12 features)
    "color_std_b", "color_std_g", "color_std_r",   # Per-channel spread
    "color_mean_b", "color_mean_g", "color_mean_r", # Per-channel center
    "pct_near_black",           # % pixels with luminance < 15 (screens can't hit true black)
    "pct_near_white",           # % pixels with luminance > 240
    "saturation_mean",          # Mean saturation (HSV)
    "saturation_std",           # Std of saturation
    "dynamic_range",            # Max - min luminance
    "channel_corr_rg",          # R-G correlation (backlight -> high correlation)

    # Texture (5 features)
    "texture_entropy",          # Shannon entropy of grayscale histogram
    "lbp_uniformity",           # Sum of squared LBP histogram bins
    "lbp_uniform_ratio",        # Ratio of uniform LBP patterns
    "local_std_mean",           # Mean of block-wise std (texture richness)
    "local_std_std",            # Std of block-wise std (texture variation)

    # Edge / blur (5 features)
    "laplacian_variance",       # Variance of Laplacian (sharpness)
    "laplacian_mean",           # Mean |Laplacian|
    "edge_density",             # Ratio of Canny edge pixels
    "border_line_score",        # Hough lines near borders (bezel detection)
    "gradient_coherence",       # Local gradient alignment (regular -> higher)

    # Glare / highlights (4 features)
    "bright_spot_count",        # Number of localized bright blobs
    "bright_area_ratio",        # Total bright area / image area
    "brightness_uniformity",    # 1 - CV of block-wise brightness
    "highlight_sharpness",      # Laplacian magnitude at bright spots
]


# ===========================================================================
# Internal helpers
# ===========================================================================

def _load_and_resize(image_path):
    """Load image from disk, resize to RESIZE_DIM x RESIZE_DIM."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    img = cv2.resize(img, (RESIZE_DIM, RESIZE_DIM), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


# ---------------------------------------------------------------------------
# 1. FFT / frequency-domain features
# ---------------------------------------------------------------------------

def _fft_features(gray):
    """
    Compute frequency-domain features via 2D FFT.

    Moiré patterns from screen pixel grids create periodic spikes in the
    mid-to-high frequency range. We measure:
      - Energy distribution across frequency bands
      - Peak-to-mean ratio (periodic patterns -> sharper peaks)
      - Directional energy (screens often have strong H/V periodicity)
      - Spectral entropy (regular patterns -> lower entropy)
    """
    # 2D FFT, shift DC to center
    f_transform = np.fft.fft2(gray.astype(np.float32))
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)
    log_mag = np.log1p(magnitude)  # log scale for better dynamic range

    h, w = gray.shape
    cy, cx = h // 2, w // 2

    # Distance of each pixel from the center (DC component)
    y_coords, x_coords = np.ogrid[:h, :w]
    dist = np.sqrt((y_coords - cy) ** 2 + (x_coords - cx) ** 2)
    max_dist = np.sqrt(cy ** 2 + cx ** 2)
    norm_dist = dist / max_dist

    total_energy = np.sum(log_mag) + 1e-10

    # Energy in three frequency bands
    high_mask = norm_dist >= 0.5
    mid_mask = (norm_dist >= 0.15) & (norm_dist < 0.5)

    high_freq_ratio = np.sum(log_mag[high_mask]) / total_energy
    mid_freq_ratio = np.sum(log_mag[mid_mask]) / total_energy

    # Peak-to-mean ratio (ignore DC neighborhood)
    mag_no_dc = log_mag.copy()
    mag_no_dc[cy - 2 : cy + 3, cx - 2 : cx + 3] = 0
    peak_to_mean = np.max(mag_no_dc) / (np.mean(mag_no_dc) + 1e-10)

    # Directional energy: thin bands along H and V axes
    band = 3  # half-width of the band in pixels
    h_energy = np.sum(log_mag[cy - band : cy + band + 1, :]) / total_energy
    v_energy = np.sum(log_mag[:, cx - band : cx + band + 1]) / total_energy

    # Compare H+V energy vs diagonal energy
    diag_mask = np.abs(
        np.abs(y_coords - cy) - np.abs(x_coords - cx)
    ) < band
    d_energy = np.sum(log_mag[diag_mask]) / total_energy
    hv_dominance = (h_energy + v_energy) / (d_energy + 1e-10)

    # Spectral entropy (normalized)
    power = magnitude ** 2
    p_norm = power / (np.sum(power) + 1e-10)
    p_pos = p_norm[p_norm > 0]
    spectral_entropy = -np.sum(p_pos * np.log2(p_pos + 1e-15))
    spectral_entropy /= np.log2(h * w)  # normalize to [0, 1]

    return [
        high_freq_ratio,
        mid_freq_ratio,
        peak_to_mean,
        h_energy,
        v_energy,
        hv_dominance,
        spectral_entropy,
    ]


# ---------------------------------------------------------------------------
# 2. Color / dynamic-range features
# ---------------------------------------------------------------------------

def _color_features(img):
    """
    Color distribution and dynamic range statistics.

    Screens have:
      - Compressed dynamic range (backlight prevents true black)
      - Higher R-G channel correlation (uniform backlight)
      - Different saturation profile
    """
    b, g, r = cv2.split(img)

    # Per-channel std and mean
    stds = [float(np.std(ch)) for ch in (b, g, r)]
    means = [float(np.mean(ch)) for ch in (b, g, r)]

    # Near-black / near-white pixel percentages
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    n = gray.size
    pct_near_black = float(np.sum(gray < 15)) / n
    pct_near_white = float(np.sum(gray > 240)) / n

    # Saturation (HSV)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))

    # Dynamic range of luminance
    dynamic_range = float(np.max(gray)) - float(np.min(gray))

    # Red-Green channel correlation
    rf = r.astype(np.float32).ravel()
    gf = g.astype(np.float32).ravel()
    if np.std(rf) > 1e-6 and np.std(gf) > 1e-6:
        corr_rg = float(np.corrcoef(rf, gf)[0, 1])
    else:
        corr_rg = 0.0

    return stds + means + [
        pct_near_black,
        pct_near_white,
        sat_mean,
        sat_std,
        dynamic_range,
        corr_rg,
    ]


# ---------------------------------------------------------------------------
# 3. Texture features (LBP + local statistics)
# ---------------------------------------------------------------------------

def _simple_lbp(gray):
    """
    Compute a simplified Local Binary Pattern image.

    Each pixel is compared to its 8 neighbours; results are encoded as
    an 8-bit number. This captures micro-texture (screen pixel grids
    produce distinctive LBP distributions).

    Implemented manually to avoid a scikit-image dependency.
    """
    h, w = gray.shape
    padded = np.pad(gray.astype(np.int16), 1, mode="edge")

    # 8-connected neighbor offsets (clockwise from top-left)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1),
               (1, 1),   (1, 0),  (1, -1), (0, -1)]

    lbp = np.zeros((h, w), dtype=np.uint8)
    center = padded[1 : 1 + h, 1 : 1 + w]
    for i, (dy, dx) in enumerate(offsets):
        neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        lbp |= (neighbor >= center).astype(np.uint8) << i

    return lbp


def _texture_features(gray):
    """
    Texture analysis via LBP histogram statistics and local variance.
    """
    lbp = _simple_lbp(gray)

    # LBP histogram (256 bins, normalized)
    hist, _ = np.histogram(lbp, bins=256, range=(0, 256))
    hist = hist.astype(np.float32)
    hist /= hist.sum() + 1e-10

    # Uniformity: sum of squared probabilities (peaked -> higher)
    lbp_uniformity = float(np.sum(hist ** 2))

    # Ratio of "uniform" LBP patterns (≤ 2 bit transitions)
    uniform_weight = 0.0
    for val in range(256):
        bits = format(val, "08b")
        transitions = sum(bits[j] != bits[j + 1] for j in range(7))
        transitions += int(bits[7] != bits[0])  # circular
        if transitions <= 2:
            uniform_weight += hist[val]
    lbp_uniform_ratio = float(uniform_weight)

    # Grayscale entropy
    gh, _ = np.histogram(gray, bins=256, range=(0, 256))
    gh = gh.astype(np.float32)
    gh /= gh.sum() + 1e-10
    nz = gh[gh > 0]
    texture_entropy = float(-np.sum(nz * np.log2(nz)))

    # Local standard deviation in 8x8 grid of blocks
    bs = RESIZE_DIM // 8
    local_stds = []
    for i in range(8):
        for j in range(8):
            block = gray[i * bs : (i + 1) * bs, j * bs : (j + 1) * bs]
            local_stds.append(float(np.std(block.astype(np.float32))))

    return [
        texture_entropy,
        lbp_uniformity,
        lbp_uniform_ratio,
        float(np.mean(local_stds)),
        float(np.std(local_stds)),
    ]


# ---------------------------------------------------------------------------
# 4. Edge / blur features
# ---------------------------------------------------------------------------

def _edge_features(gray):
    """
    Sharpness and geometric-edge features.

    Recaptured photos tend to be slightly blurrier and may contain
    strong straight lines at the image borders (screen bezel edges).
    """
    # Laplacian-based sharpness
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(np.var(laplacian))
    lap_mean = float(np.mean(np.abs(laplacian)))

    # Edge density (Canny)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.sum(edges > 0)) / edges.size

    # Hough lines near borders -> bezel detection
    border_line_score = 0.0
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=80,
        minLineLength=RESIZE_DIM // 3,
        maxLineGap=10,
    )
    if lines is not None:
        h, w = gray.shape
        margin = int(0.15 * min(h, w))
        for line in lines:
            x1, y1, x2, y2 = line[0]
            near_border = (
                min(x1, x2) < margin
                or max(x1, x2) > w - margin
                or min(y1, y2) < margin
                or max(y1, y2) > h - margin
            )
            if near_border:
                length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                border_line_score += length / max(h, w)

    # Gradient coherence in 16x16 blocks
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2) + 1e-10
    angle = np.arctan2(sy, sx)

    bs = RESIZE_DIM // 16
    coherences = []
    for i in range(16):
        for j in range(16):
            ba = angle[i * bs : (i + 1) * bs, j * bs : (j + 1) * bs]
            bm = mag[i * bs : (i + 1) * bs, j * bs : (j + 1) * bs]
            sin_s = np.sum(bm * np.sin(2 * ba))
            cos_s = np.sum(bm * np.cos(2 * ba))
            total = np.sum(bm) + 1e-10
            coherences.append(np.sqrt(sin_s ** 2 + cos_s ** 2) / total)

    gradient_coherence = float(np.mean(coherences))

    return [lap_var, lap_mean, edge_density, border_line_score, gradient_coherence]


# ---------------------------------------------------------------------------
# 5. Glare / highlight features
# ---------------------------------------------------------------------------

def _glare_features(img, gray):
    """
    Detect specular highlights / screen glare.

    Screen recaptures often have localized bright blobs from reflections
    on the glass surface, different from natural specular highlights.
    """
    # Threshold for very bright pixels
    _, bright_mask = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)

    # Connected components of bright regions
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright_mask, connectivity=8
    )

    n = gray.size
    spot_count = 0
    bright_area = 0

    for i in range(1, num_labels):  # skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        if 10 < area < n * 0.1:  # reasonable blob size
            spot_count += 1
            bright_area += area

    bright_area_ratio = float(bright_area) / n

    # Brightness uniformity (block-wise)
    bs = RESIZE_DIM // 8
    block_means = []
    for i in range(8):
        for j in range(8):
            block = gray[i * bs : (i + 1) * bs, j * bs : (j + 1) * bs]
            block_means.append(float(np.mean(block)))

    mean_brightness = np.mean(block_means) + 1e-10
    brightness_uniformity = 1.0 - (np.std(block_means) / mean_brightness)

    # Sharpness of highlights (Laplacian at bright spots)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    if np.any(bright_mask > 0):
        highlight_sharpness = float(np.mean(lap[bright_mask > 0]))
    else:
        highlight_sharpness = 0.0

    return [
        float(spot_count),
        bright_area_ratio,
        float(brightness_uniformity),
        highlight_sharpness,
    ]


# ===========================================================================
# Public API
# ===========================================================================

def extract_features(image_path):
    """
    Extract the full 33-element feature vector from a single image.

    Parameters
    ----------
    image_path : str
        Path to the image file (JPEG, PNG, BMP, WebP).

    Returns
    -------
    np.ndarray
        1-D float64 array of length 33.
    """
    img, gray = _load_and_resize(image_path)

    feats = []
    feats.extend(_fft_features(gray))          # 7
    feats.extend(_color_features(img))         # 12
    feats.extend(_texture_features(gray))      # 5
    feats.extend(_edge_features(gray))         # 5
    feats.extend(_glare_features(img, gray))   # 4

    return np.array(feats, dtype=np.float64)


def extract_features_from_array(img_bgr):
    """
    Same as extract_features, but accepts an already-loaded BGR numpy array
    (useful for the webcam demo to avoid saving to disk).

    Parameters
    ----------
    img_bgr : np.ndarray
        BGR image array (H x W x 3, uint8).

    Returns
    -------
    np.ndarray
        1-D float64 array of length 33.
    """
    img = cv2.resize(img_bgr, (RESIZE_DIM, RESIZE_DIM), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    feats = []
    feats.extend(_fft_features(gray))
    feats.extend(_color_features(img))
    feats.extend(_texture_features(gray))
    feats.extend(_edge_features(gray))
    feats.extend(_glare_features(img, gray))

    return np.array(feats, dtype=np.float64)

