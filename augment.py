"""
augment.py - Data augmentation for small datasets.

Takes images from data/real and data/screen and creates augmented copies
with slight variations (rotation, brightness, contrast, crop, flip) to
improve classifier robustness when you only have ~50 images per class.

Usage:
    python augment.py                     # default: 3 augmentations per image
    python augment.py --multiplier 5      # 5 augmentations per image
    python augment.py --preview           # show augmentations without saving
"""

import os
import sys
import argparse
import random
import numpy as np
import cv2


def augment_image(img, seed=None):
    """
    Apply a random combination of augmentations to an image.

    Augmentations:
      - Slight rotation (±15°)
      - Brightness shift (±30)
      - Contrast adjustment (0.7–1.3)
      - Random crop (80–95% of original)
      - Horizontal flip (50% chance)
      - Slight color jitter per channel (±10)
      - Gaussian blur (small kernel, 30% chance)

    Parameters
    ----------
    img : np.ndarray
        BGR image (H x W x 3, uint8).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Augmented BGR image, same size as input.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    h, w = img.shape[:2]
    result = img.copy()

    # 1. Slight rotation (±15°)
    angle = random.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    result = cv2.warpAffine(result, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # 2. Brightness shift (±30)
    brightness = random.randint(-30, 30)
    result = np.clip(result.astype(np.int16) + brightness, 0, 255).astype(np.uint8)

    # 3. Contrast adjustment (0.7–1.3)
    contrast = random.uniform(0.7, 1.3)
    mean = np.mean(result, axis=(0, 1), keepdims=True)
    result = np.clip((result.astype(np.float32) - mean) * contrast + mean, 0, 255).astype(np.uint8)

    # 4. Random crop (80–95% of original, then resize back)
    crop_frac = random.uniform(0.80, 0.95)
    ch, cw = int(h * crop_frac), int(w * crop_frac)
    top = random.randint(0, h - ch)
    left = random.randint(0, w - cw)
    result = result[top : top + ch, left : left + cw]
    result = cv2.resize(result, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Horizontal flip (50%)
    if random.random() > 0.5:
        result = cv2.flip(result, 1)

    # 6. Per-channel color jitter (±10)
    for c in range(3):
        jitter = random.randint(-10, 10)
        result[:, :, c] = np.clip(result[:, :, c].astype(np.int16) + jitter, 0, 255).astype(np.uint8)

    # 7. Slight Gaussian blur (30% chance, small kernel)
    if random.random() < 0.3:
        ksize = random.choice([3, 5])
        result = cv2.GaussianBlur(result, (ksize, ksize), 0)

    return result


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def augment_folder(folder_path, multiplier=3, preview=False):
    """
    Augment all images in a folder, saving results alongside originals.

    Augmented files are named: <original_stem>_aug<N>.<ext>
    """
    files = sorted(os.listdir(folder_path))
    image_files = [f for f in files if os.path.splitext(f)[1].lower() in IMAGE_EXTS]

    # Skip files that are already augmentations
    original_files = [f for f in image_files if "_aug" not in f]

    if not original_files:
        print(f"  No original images found in {folder_path}")
        return 0

    count = 0
    for fname in original_files:
        fpath = os.path.join(folder_path, fname)
        img = cv2.imread(fpath)
        if img is None:
            print(f"  [SKIP] Could not read {fname}")
            continue

        stem, ext = os.path.splitext(fname)

        for i in range(multiplier):
            aug = augment_image(img, seed=hash(f"{fname}_{i}") % (2**31))

            if preview:
                # Show side by side
                display = np.hstack([
                    cv2.resize(img, (400, 400)),
                    cv2.resize(aug, (400, 400)),
                ])
                cv2.imshow(f"Original vs Augmented ({fname}, #{i+1})", display)
                cv2.waitKey(500)
            else:
                out_name = f"{stem}_aug{i+1}{ext}"
                out_path = os.path.join(folder_path, out_name)
                cv2.imwrite(out_path, aug)
                count += 1

    if preview:
        cv2.destroyAllWindows()

    return count


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Augment training images")
    parser.add_argument(
        "--data-dir",
        default=os.path.join(script_dir, "data"),
        help="Data directory with real/ and screen/ subfolders",
    )
    parser.add_argument(
        "--multiplier", "-m",
        type=int, default=3,
        help="Number of augmented copies per original image (default: 3)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Preview augmentations without saving",
    )
    args = parser.parse_args()

    print("=" * 50)
    print(f"Data Augmentation (multiplier={args.multiplier})")
    print("=" * 50)

    total = 0
    for folder in ["real", "screen"]:
        folder_path = os.path.join(args.data_dir, folder)
        if os.path.isdir(folder_path):
            n_original = len([f for f in os.listdir(folder_path)
                            if os.path.splitext(f)[1].lower() in IMAGE_EXTS and "_aug" not in f])
            print(f"\n  {folder}/ : {n_original} original images")
            n = augment_folder(folder_path, args.multiplier, args.preview)
            total += n
            if not args.preview:
                print(f"  -> Created {n} augmented images")
        else:
            print(f"\n  {folder}/ : not found, skipping")

    if not args.preview:
        print(f"\n[OK] Total augmented images created: {total}")
        print("   Re-run train.py to retrain with the augmented dataset.")


if __name__ == "__main__":
    main()

