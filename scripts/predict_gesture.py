import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from preprocess_data import video_to_motion_image
from train_simple_cnn_numpy import SimpleCNN


DEFAULT_LABELS = ["idle", "left", "right", "clap"]


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def load_labels(labels_path):
    if labels_path is None:
        return DEFAULT_LABELS

    path = Path(labels_path)
    if not path.exists():
        return DEFAULT_LABELS

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    labels = []
    for i in range(len(data)):
        labels.append(data[str(i)] if str(i) in data else data[i])
    return labels


def predict_one(video_path, model, labels, image_size, crop_top, crop_bottom):
    motion = video_to_motion_image(
        video_path=video_path,
        image_size=image_size,
        crop_top=crop_top,
        crop_bottom=crop_bottom,
    )
    x = motion[None, None, :, :].astype(np.float32)
    logits = model.forward(x)
    probs = softmax(logits)[0]
    pred_idx = int(np.argmax(probs))
    return labels[pred_idx], float(probs[pred_idx]), probs


def iter_videos(video, folder):
    if video:
        yield Path(video)
        return

    folder = Path(folder)
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
        yield from sorted(folder.glob(ext))


def main():
    parser = argparse.ArgumentParser(description="Predict gesture labels for unlabeled videos.")
    parser.add_argument("--video", help="Path to one unlabeled video.")
    parser.add_argument("--dir", help="Folder containing unlabeled videos.")
    parser.add_argument("--model", default="models/rerun_all_aug/simple_cnn_numpy_model.npz")
    parser.add_argument("--labels", default="dataset/processed/labels.json")
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--crop-top", type=float, default=0.10)
    parser.add_argument("--crop-bottom", type=float, default=0.95)
    args = parser.parse_args()

    if not args.video and not args.dir:
        raise ValueError("Please provide --video or --dir")

    labels = load_labels(args.labels)
    model = SimpleCNN(num_classes=len(labels), input_size=args.image_size, seed=42)
    model.load(args.model)

    found = False
    for video_path in iter_videos(args.video, args.dir):
        found = True
        label, confidence, probs = predict_one(
            video_path=video_path,
            model=model,
            labels=labels,
            image_size=args.image_size,
            crop_top=args.crop_top,
            crop_bottom=args.crop_bottom,
        )
        prob_text = " | ".join(f"{name}: {probs[i]:.3f}" for i, name in enumerate(labels))
        print(f"{video_path} -> {label} ({confidence:.3f})")
        print(f"  {prob_text}")

    if not found:
        print("No videos found.")


if __name__ == "__main__":
    main()
