import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from preprocess_data import LABELS, crop_frame, video_to_motion_image


FIGURES_DIR = ROOT / "report" / "figures"
RUN_DIRS = {
    "No augmentation": ROOT / "models" / "rerun_none",
    "Left only": ROOT / "models" / "rerun_left_aug",
    "All classes": ROOT / "models" / "rerun_all_aug",
}
MAIN_RUN = RUN_DIRS["All classes"]

WHITE = (255, 255, 255)
BLACK = (30, 30, 30)
GRAY = (120, 120, 120)
LIGHT_GRAY = (232, 232, 232)
BLUE = (210, 110, 35)
GREEN = (70, 150, 70)
ORANGE = (45, 145, 245)
RED = (70, 70, 220)
COLORS = [BLUE, GREEN, ORANGE, RED]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def canvas(width, height):
    return np.full((height, width, 3), 255, dtype=np.uint8)


def put_text(image, text, xy, scale=0.65, color=BLACK, thickness=1):
    cv2.putText(
        image,
        str(text),
        xy,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def save(name, image):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    cv2.imwrite(str(path), image)
    print(f"saved {path.relative_to(ROOT)}")


def draw_axes(image, left, top, right, bottom, y_min, y_max, y_ticks=5):
    cv2.line(image, (left, top), (left, bottom), BLACK, 2)
    cv2.line(image, (left, bottom), (right, bottom), BLACK, 2)
    for i in range(y_ticks + 1):
        ratio = i / y_ticks
        y = int(bottom - ratio * (bottom - top))
        value = y_min + ratio * (y_max - y_min)
        cv2.line(image, (left, y), (right, y), LIGHT_GRAY, 1)
        put_text(image, f"{value:.2f}", (left - 58, y + 5), 0.45, GRAY)


def draw_line_chart(image, rect, series, y_min, y_max, title, y_label):
    left, top, right, bottom = rect
    draw_axes(image, left, top, right, bottom, y_min, y_max)
    put_text(image, title, (left, top - 30), 0.78, BLACK, 2)
    put_text(image, y_label, (left - 60, top - 10), 0.48, GRAY)
    max_len = max(len(values) for _, values, _ in series)
    for tick in (1, 20, 40, 60, 80):
        x = int(left + (tick - 1) / max(1, max_len - 1) * (right - left))
        cv2.line(image, (x, bottom), (x, bottom + 5), BLACK, 1)
        put_text(image, tick, (x - 8, bottom + 24), 0.45, GRAY)
    put_text(image, "Epoch", (right - 35, bottom + 45), 0.5, GRAY)

    for name, values, color in series:
        points = []
        for i, value in enumerate(values):
            x = int(left + i / max(1, len(values) - 1) * (right - left))
            clipped = min(max(value, y_min), y_max)
            y = int(bottom - (clipped - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
        cv2.polylines(image, [np.array(points, dtype=np.int32)], False, color, 2, cv2.LINE_AA)

    legend_x = right - 180
    legend_y = top + 18
    for i, (name, _, color) in enumerate(series):
        y = legend_y + i * 26
        cv2.line(image, (legend_x, y), (legend_x + 28, y), color, 3)
        put_text(image, name, (legend_x + 38, y + 5), 0.48, BLACK)


def build_dataset_distribution():
    counts = [len(list((ROOT / "dataset" / "raw_videos" / label).glob("*.mp4"))) for label in LABELS]
    image = canvas(920, 600)
    put_text(image, "Dataset distribution after preprocessing", (45, 50), 0.9, BLACK, 2)
    left, top, right, bottom = 95, 100, 860, 510
    draw_axes(image, left, top, right, bottom, 0, 140, y_ticks=7)
    bar_width = 95
    gap = (right - left) // len(LABELS)
    for i, (label, value) in enumerate(zip(LABELS, counts)):
        x1 = left + i * gap + 48
        x2 = x1 + bar_width
        y = int(bottom - value / 140 * (bottom - top))
        cv2.rectangle(image, (x1, y), (x2, bottom), COLORS[i], -1)
        put_text(image, value, (x1 + 24, y - 14), 0.68, BLACK, 2)
        put_text(image, label, (x1 + 12, bottom + 32), 0.62, BLACK)
    put_text(image, f"Total: {sum(counts)} videos", (680, 575), 0.63, GRAY)
    save("dataset_distribution.png", image)


def colorize_motion(motion, width=210, height=210):
    gray = np.clip(motion * 255, 0, 255).astype(np.uint8)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def build_motion_examples():
    x = np.load(ROOT / "dataset" / "processed" / "X_motion.npy")
    y = np.load(ROOT / "dataset" / "processed" / "y.npy")
    image = canvas(1120, 365)
    put_text(image, "Representative MOG2 motion images", (40, 48), 0.9, BLACK, 2)
    for i, label in enumerate(LABELS):
        indices = np.where(y == i)[0]
        sample = x[indices[len(indices) // 2], 0]
        panel = colorize_motion(sample)
        x1 = 35 + i * 272
        image[90:300, x1:x1 + 210] = panel
        cv2.rectangle(image, (x1, 90), (x1 + 210, 300), BLACK, 1)
        put_text(image, label, (x1 + 70, 335), 0.72, BLACK, 2)
    save("motion_image_examples.png", image)


def read_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def fit_frame(frame, width=210, height=210):
    frame = crop_frame(frame, 0.10, 0.95)
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def build_raw_to_motion():
    video_path = sorted((ROOT / "dataset" / "raw_videos" / "left").glob("*.mp4"))[0]
    frames = read_frames(video_path)
    positions = [0, len(frames) // 2, len(frames) - 1]
    motion = video_to_motion_image(video_path, 32, 0.10, 0.95)
    panels = [fit_frame(frames[index]) for index in positions] + [colorize_motion(motion)]
    labels = ["First frame", "Middle frame", "Last frame", "Accumulated motion"]
    image = canvas(1120, 365)
    put_text(image, "From a short gesture video to one CNN input", (40, 48), 0.9, BLACK, 2)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        x1 = 35 + i * 272
        image[90:300, x1:x1 + 210] = panel
        cv2.rectangle(image, (x1, 90), (x1 + 210, 300), BLACK, 1)
        put_text(image, label, (x1 + 14, 335), 0.58, BLACK, 1)
    save("raw_to_motion_example.png", image)


def build_training_curves(metrics):
    history = metrics["history"]
    image = canvas(1360, 620)
    draw_line_chart(
        image,
        (95, 100, 640, 520),
        [("Loss", history["loss"], RED)],
        0.0,
        1.4,
        "Training loss",
        "Cross entropy",
    )
    draw_line_chart(
        image,
        (790, 100, 1300, 520),
        [
            ("Train accuracy", history["train_acc"], BLUE),
            ("Test accuracy", history["test_acc"], GREEN),
        ],
        0.2,
        1.0,
        "Accuracy by epoch",
        "Accuracy",
    )
    put_text(
        image,
        f"Selected checkpoint: epoch {metrics['best_epoch']} | best test accuracy: {metrics['best_test_accuracy'] * 100:.2f}%",
        (760, 585),
        0.57,
        GRAY,
    )
    save("training_curves.png", image)


def build_augmentation_comparison(all_metrics):
    names = list(all_metrics.keys())
    values = [all_metrics[name]["best_test_accuracy"] * 100 for name in names]
    epochs = [all_metrics[name]["best_epoch"] for name in names]
    image = canvas(960, 610)
    put_text(image, "Comparison of augmentation strategies", (48, 52), 0.9, BLACK, 2)
    left, top, right, bottom = 100, 110, 900, 510
    draw_axes(image, left, top, right, bottom, 88, 94, y_ticks=6)
    bar_width = 120
    gap = (right - left) // len(names)
    for i, (name, value, epoch) in enumerate(zip(names, values, epochs)):
        x1 = left + i * gap + 64
        x2 = x1 + bar_width
        y = int(bottom - (value - 88) / 6 * (bottom - top))
        cv2.rectangle(image, (x1, y), (x2, bottom), COLORS[i], -1)
        put_text(image, f"{value:.2f}%", (x1 + 5, y - 15), 0.62, BLACK, 2)
        put_text(image, name, (x1 - 8, bottom + 34), 0.53, BLACK)
        put_text(image, f"best epoch {epoch}", (x1 - 2, bottom + 62), 0.45, GRAY)
    save("augmentation_comparison.png", image)


def build_confusion_matrix(metrics):
    cm = np.array(metrics["confusion_matrix"], dtype=np.int64)
    image = canvas(790, 700)
    put_text(image, "Confusion matrix on the held-out test set", (42, 52), 0.82, BLACK, 2)
    origin_x, origin_y, cell = 210, 145, 105
    max_value = int(cm.max())
    for row, true_label in enumerate(LABELS):
        put_text(image, true_label, (115, origin_y + row * cell + 62), 0.63, BLACK)
        for col, value in enumerate(cm[row]):
            strength = int(230 * value / max_value)
            color = (255 - strength, 245 - strength // 2, 255)
            x1 = origin_x + col * cell
            y1 = origin_y + row * cell
            cv2.rectangle(image, (x1, y1), (x1 + cell, y1 + cell), color, -1)
            cv2.rectangle(image, (x1, y1), (x1 + cell, y1 + cell), WHITE, 2)
            put_text(image, int(value), (x1 + 42, y1 + 62), 0.72, BLACK, 2)
    for col, label in enumerate(LABELS):
        put_text(image, label, (origin_x + col * cell + 22, origin_y - 22), 0.60, BLACK)
    put_text(image, "Predicted label", (330, 105), 0.64, GRAY)
    put_text(image, "True label", (42, 128), 0.64, GRAY)
    put_text(image, f"Accuracy: {np.trace(cm) / cm.sum() * 100:.2f}% ({np.trace(cm)}/{cm.sum()})", (470, 640), 0.58, GRAY)
    save("confusion_matrix.png", image)


def class_metrics(cm):
    cm = np.asarray(cm, dtype=np.float64)
    precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return precision, recall, f1


def build_per_class_metrics(metrics):
    precision, recall, f1 = class_metrics(metrics["confusion_matrix"])
    image = canvas(1100, 650)
    put_text(image, "Per-class classification metrics", (48, 52), 0.9, BLACK, 2)
    left, top, right, bottom = 100, 110, 1040, 530
    draw_axes(image, left, top, right, bottom, 0, 1, y_ticks=5)
    bar_width = 34
    gap = (right - left) // len(LABELS)
    rows = [("Precision", precision, BLUE), ("Recall", recall, GREEN), ("F1-score", f1, ORANGE)]
    for i, label in enumerate(LABELS):
        base_x = left + i * gap + 48
        for j, (_, values, color) in enumerate(rows):
            value = values[i]
            x1 = base_x + j * (bar_width + 10)
            y = int(bottom - value * (bottom - top))
            cv2.rectangle(image, (x1, y), (x1 + bar_width, bottom), color, -1)
            put_text(image, f"{value * 100:.1f}", (x1 - 1, y - 10), 0.42, BLACK)
        put_text(image, label, (base_x + 28, bottom + 32), 0.60, BLACK)
    legend_x = 385
    for i, (name, _, color) in enumerate(rows):
        x = legend_x + i * 165
        cv2.rectangle(image, (x, 590), (x + 22, 612), color, -1)
        put_text(image, name, (x + 32, 609), 0.52, BLACK)
    save("per_class_metrics.png", image)

    summary = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
        }
        for i, label in enumerate(LABELS)
    }
    summary["macro_average"] = {
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1_score": float(f1.mean()),
    }
    with open(MAIN_RUN / "per_class_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {(MAIN_RUN / 'per_class_metrics.json').relative_to(ROOT)}")


def main():
    all_metrics = {
        name: load_json(run_dir / "simple_cnn_metrics.json")
        for name, run_dir in RUN_DIRS.items()
    }
    main_metrics = all_metrics["All classes"]
    build_dataset_distribution()
    build_motion_examples()
    build_raw_to_motion()
    build_training_curves(main_metrics)
    build_augmentation_comparison(all_metrics)
    build_confusion_matrix(main_metrics)
    build_per_class_metrics(main_metrics)


if __name__ == "__main__":
    main()
