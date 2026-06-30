"""
collect_data.py - Helper to organize and prepare training images.

Provides utilities for:
  1. Copying images from a source folder into data/real or data/screen
     with clean, consistent naming.
  2. Capturing images from a webcam directly (if available).
  3. Listing current dataset statistics.

Usage:
    python collect_data.py status                  # show dataset stats
    python collect_data.py import real <folder>     # import photos into data/real/
    python collect_data.py import screen <folder>   # import photos into data/screen/
    python collect_data.py webcam real              # capture from webcam into data/real/
    python collect_data.py webcam screen            # capture from webcam into data/screen/
"""

import os
import sys
import shutil
import time
import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")


def ensure_dirs():
    """Create data/real and data/screen if they don't exist."""
    for folder in ["real", "screen"]:
        os.makedirs(os.path.join(DATA_DIR, folder), exist_ok=True)


def show_status():
    """Print current dataset statistics."""
    ensure_dirs()
    print("\n[DATA] Dataset Status")
    print("=" * 40)

    for folder in ["real", "screen"]:
        folder_path = os.path.join(DATA_DIR, folder)
        if os.path.isdir(folder_path):
            files = [f for f in os.listdir(folder_path)
                     if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
            originals = [f for f in files if "_aug" not in f]
            augmented = [f for f in files if "_aug" in f]

            total_size = sum(
                os.path.getsize(os.path.join(folder_path, f))
                for f in files
            )
            size_mb = total_size / (1024 * 1024)

            print(f"\n  {folder}/")
            print(f"    Original images : {len(originals)}")
            print(f"    Augmented images: {len(augmented)}")
            print(f"    Total images    : {len(files)}")
            print(f"    Total size      : {size_mb:.1f} MB")
        else:
            print(f"\n  {folder}/ — not found")

    print()


def import_images(label, source_folder):
    """
    Copy images from source_folder into data/<label>/ with clean naming.

    Files are renamed to: <label>_001.jpg, <label>_002.jpg, etc.
    """
    ensure_dirs()
    target_dir = os.path.join(DATA_DIR, label)

    if not os.path.isdir(source_folder):
        print(f"ERROR: Source folder not found: {source_folder}")
        sys.exit(1)

    # Find existing max index to avoid overwriting
    existing = [f for f in os.listdir(target_dir)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    max_idx = 0
    for f in existing:
        stem = os.path.splitext(f)[0]
        parts = stem.split("_")
        for part in parts:
            try:
                max_idx = max(max_idx, int(part))
            except ValueError:
                pass

    # Copy and rename
    source_files = sorted(os.listdir(source_folder))
    count = 0
    for fname in source_files:
        fpath = os.path.join(source_folder, fname)
        ext = os.path.splitext(fname)[1].lower()
        if ext not in IMAGE_EXTS:
            continue

        # Verify it's a valid image
        img = cv2.imread(fpath)
        if img is None:
            print(f"  [SKIP] {fname}: could not read")
            continue

        max_idx += 1
        new_name = f"{label}_{max_idx:03d}{ext}"
        new_path = os.path.join(target_dir, new_name)
        shutil.copy2(fpath, new_path)
        print(f"  {fname} -> {new_name}  ({img.shape[1]}x{img.shape[0]})")
        count += 1

    print(f"\n[OK] Imported {count} images into data/{label}/")


def webcam_capture(label, camera_index=0):
    """
    Capture images from webcam and save into data/<label>/.

    Controls:
      SPACE / ENTER - capture a photo
      Q / ESC       - quit
    """
    ensure_dirs()
    target_dir = os.path.join(DATA_DIR, label)

    # Find starting index
    existing = [f for f in os.listdir(target_dir)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
    idx = len(existing) + 1

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check your camera connection.")
        sys.exit(1)

    print(f"\n[CAM] Webcam Capture -> data/{label}/")
    print("   SPACE/ENTER = capture  |  Q/ESC = quit")
    print()

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Could not read frame from webcam.")
            break

        # Show live preview with instructions
        display = frame.copy()
        cv2.putText(display, f"Label: {label.upper()} | Captured: {count}",
                     (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, "SPACE=capture  Q=quit",
                     (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.imshow("Capture", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # Q or ESC
            break
        elif key in (ord(" "), 13):  # SPACE or ENTER
            fname = f"{label}_{idx:03d}.jpg"
            fpath = os.path.join(target_dir, fname)
            cv2.imwrite(fpath, frame)
            print(f"  [v] Saved {fname}  ({frame.shape[1]}x{frame.shape[0]})")
            idx += 1
            count += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[OK] Captured {count} images into data/{label}/")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    command = sys.argv[1].lower()

    if command == "status":
        show_status()

    elif command == "import":
        if len(sys.argv) < 4:
            print("Usage: python collect_data.py import <real|screen> <source_folder>")
            sys.exit(1)
        label = sys.argv[2].lower()
        if label not in ("real", "screen"):
            print("ERROR: Label must be 'real' or 'screen'")
            sys.exit(1)
        source = sys.argv[3]
        import_images(label, source)

    elif command == "webcam":
        if len(sys.argv) < 3:
            print("Usage: python collect_data.py webcam <real|screen>")
            sys.exit(1)
        label = sys.argv[2].lower()
        if label not in ("real", "screen"):
            print("ERROR: Label must be 'real' or 'screen'")
            sys.exit(1)
        webcam_capture(label)

    else:
        print(f"Unknown command: {command}")
        print("Available: status, import, webcam")
        sys.exit(1)


if __name__ == "__main__":
    main()

