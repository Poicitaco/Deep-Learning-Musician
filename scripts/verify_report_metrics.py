import hashlib
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "models" / "rerun_all_aug" / "simple_cnn_metrics.json"
PER_CLASS_PATH = PROJECT_ROOT / "models" / "rerun_all_aug" / "per_class_metrics.json"
X_PATH = PROJECT_ROOT / "dataset" / "processed" / "X_motion.npy"
Y_PATH = PROJECT_ROOT / "dataset" / "processed" / "y.npy"
LABELS = ["idle", "left", "right", "clap"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(PER_CLASS_PATH, "r", encoding="utf-8") as f:
        per_class = json.load(f)

    x = np.load(X_PATH)
    y = np.load(Y_PATH)
    counts = {LABELS[i]: int((y == i).sum()) for i in range(len(LABELS))}

    confusion_matrix = np.array(metrics["confusion_matrix"], dtype=np.int64)
    correct = int(np.trace(confusion_matrix))
    total = int(confusion_matrix.sum())
    accuracy_from_cm = correct / total

    print("Sanuxibeat report evidence")
    print("==========================")
    print(f"processed_X_shape: {tuple(x.shape)}")
    print(f"processed_y_shape: {tuple(y.shape)}")
    print(f"class_counts: {counts}")
    print(f"train_samples: {metrics['train_samples']}")
    print(f"test_samples: {metrics['test_samples']}")
    print(f"best_epoch: {metrics['best_epoch']}")
    print(f"best_test_accuracy_metrics: {metrics['best_test_accuracy']:.6f}")
    print(f"correct_predictions_from_cm: {correct}/{total}")
    print(f"accuracy_from_cm: {accuracy_from_cm:.6f}")
    print(f"macro_f1: {per_class['macro_average']['f1_score']:.6f}")
    print(f"metrics_sha256: {sha256(METRICS_PATH)}")
    print(f"processed_X_sha256: {sha256(X_PATH)}")
    print(f"processed_y_sha256: {sha256(Y_PATH)}")
    print(f"X_motion_content_sha256: {array_sha256(x)}")
    print(f"y_content_sha256: {array_sha256(y)}")

    if abs(metrics["best_test_accuracy"] - accuracy_from_cm) > 1e-12:
        raise RuntimeError("Metric mismatch: best accuracy does not match confusion matrix.")
    if len(x) != len(y):
        raise RuntimeError("Dataset mismatch: X and y have different sample counts.")

    print("verification: PASS")


if __name__ == "__main__":
    main()
