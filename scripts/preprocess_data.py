import argparse
import json
from pathlib import Path

import cv2
import numpy as np


LABELS = ["idle", "left", "right", "clap"]


def crop_frame(frame, crop_top, crop_bottom):
    h = frame.shape[0]
    y1 = int(h * crop_top)
    y2 = int(h * crop_bottom)
    return frame[y1:y2]


def video_to_motion_image(video_path, image_size, crop_top, crop_bottom):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    mog2 = cv2.createBackgroundSubtractorMOG2(
        history=20,
        varThreshold=25,
        detectShadows=False,
    )
    kernel = np.ones((3, 3), np.uint8)
    accumulator = None
    frame_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = crop_frame(frame, crop_top, crop_bottom)
        frame = cv2.resize(frame, (image_size, image_size))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        mask = mog2.apply(gray)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = (mask > 0).astype(np.float32)

        if accumulator is None:
            accumulator = np.zeros_like(mask, dtype=np.float32)

        # Later frames matter slightly more because the first frames initialize MOG2.
        weight = 0.5 + frame_count / 60.0
        accumulator += mask * weight
        frame_count += 1

    cap.release()

    if accumulator is None or frame_count == 0:
        raise RuntimeError(f"No frames found in video: {video_path}")

    accumulator /= max(accumulator.max(), 1e-6)
    return accumulator.astype(np.float32)


def build_dataset(raw_dir, out_dir, image_size, crop_top, crop_bottom):
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_items = []
    y_items = []
    paths = []

    for label_index, label in enumerate(LABELS):
        label_dir = raw_dir / label
        videos = sorted(label_dir.glob("*.mp4"))
        if not videos:
            raise RuntimeError(f"No .mp4 files found in {label_dir}")

        for video_path in videos:
            motion = video_to_motion_image(video_path, image_size, crop_top, crop_bottom)
            x_items.append(motion[None, :, :])
            y_items.append(label_index)
            paths.append(str(video_path))

    x = np.stack(x_items).astype(np.float32)
    y = np.array(y_items, dtype=np.int64)

    np.save(out_dir / "X_motion.npy", x)
    np.save(out_dir / "y.npy", y)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump({i: label for i, label in enumerate(LABELS)}, f, indent=2)
    with open(out_dir / "paths.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(paths))

    print(f"Saved X: {x.shape} -> {out_dir / 'X_motion.npy'}")
    print(f"Saved y: {y.shape} -> {out_dir / 'y.npy'}")
    for label_index, label in enumerate(LABELS):
        print(f"{label}: {int((y == label_index).sum())}")


def main():
    parser = argparse.ArgumentParser(description="Convert gesture videos to MOG2 motion images.")
    parser.add_argument("--raw-dir", default="dataset/raw_videos")
    parser.add_argument("--out-dir", default="dataset/processed")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--crop-top", type=float, default=0.10)
    parser.add_argument("--crop-bottom", type=float, default=0.95)
    args = parser.parse_args()

    build_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        image_size=args.image_size,
        crop_top=args.crop_top,
        crop_bottom=args.crop_bottom,
    )


if __name__ == "__main__":
    main()
