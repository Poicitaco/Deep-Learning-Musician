import argparse
import json
from pathlib import Path

import numpy as np

from train_cnn_numpy import (
    Conv2D,
    Dense,
    Flatten,
    MaxPool2D,
    ReLU,
    accuracy,
    confusion_matrix,
    softmax_cross_entropy,
    train_test_split,
)


class SimpleCNN:
    def __init__(self, num_classes=4, input_size=32, seed=42):
        rng = np.random.default_rng(seed)
        pooled_size = input_size // 2
        dense_in_features = 8 * pooled_size * pooled_size

        self.layers = [
            Conv2D(1, 8, 3, rng),  # 1x32x32 -> 8x32x32
            ReLU(),
            MaxPool2D(),  # 8x32x32 -> 8x16x16
            Flatten(),  # 8x16x16 -> 2048
            Dense(dense_in_features, num_classes, rng),
        ]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)

    def params_and_grads(self):
        pairs = []
        for layer in self.layers:
            if hasattr(layer, "params_and_grads"):
                pairs.extend(layer.params_and_grads())
        return pairs

    def get_params(self):
        params = []
        for layer in self.layers:
            if hasattr(layer, "w"):
                params.append((layer.w.copy(), layer.b.copy()))
        return params

    def set_params(self, params):
        idx = 0
        for layer in self.layers:
            if hasattr(layer, "w"):
                layer.w[...] = params[idx][0]
                layer.b[...] = params[idx][1]
                idx += 1

    def save(self, path):
        params = {}
        idx = 0
        for layer in self.layers:
            if hasattr(layer, "w"):
                params[f"w{idx}"] = layer.w
                params[f"b{idx}"] = layer.b
                idx += 1
        np.savez(path, **params)

    def load(self, path):
        data = np.load(path)
        idx = 0
        for layer in self.layers:
            if hasattr(layer, "w"):
                layer.w[...] = data[f"w{idx}"]
                layer.b[...] = data[f"b{idx}"]
                idx += 1


def augment_batch(x, y, left_label=1, left_only=False, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    x_aug = x.copy()
    for i in range(len(x_aug)):
        if left_only and y[i] != left_label:
            continue

        shift_y = int(rng.integers(-2, 3))
        shift_x = int(rng.integers(-2, 3))
        image = np.roll(x_aug[i, 0], shift=(shift_y, shift_x), axis=(0, 1))

        if shift_y > 0:
            image[:shift_y, :] = 0
        elif shift_y < 0:
            image[shift_y:, :] = 0

        if shift_x > 0:
            image[:, :shift_x] = 0
        elif shift_x < 0:
            image[:, shift_x:] = 0

        image *= float(rng.uniform(0.9, 1.1))
        image += rng.normal(0.0, 0.02, size=image.shape)
        x_aug[i, 0] = image

    return np.clip(x_aug, 0.0, 1.0).astype(np.float32)


def train(args):
    rng = np.random.default_rng(args.seed)
    x = np.load(args.x)
    y = np.load(args.y)

    train_idx, test_idx = train_test_split(x, y, args.test_ratio, rng)
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    model = SimpleCNN(num_classes=int(y.max()) + 1, input_size=x.shape[-1], seed=args.seed)
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    history = {"loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(x_train))
        epoch_loss = 0.0
        steps = 0

        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start:start + args.batch_size]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]

            if args.augment != "none":
                xb = augment_batch(
                    xb,
                    yb,
                    left_label=args.left_label,
                    left_only=args.augment == "left",
                    rng=rng,
                )

            logits = model.forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            model.backward(dlogits)

            for param, grad in model.params_and_grads():
                grad = np.clip(grad, -args.grad_clip, args.grad_clip)
                param -= args.lr * grad

            epoch_loss += loss
            steps += 1

        train_acc, _ = accuracy(model, x_train, y_train)
        test_acc, test_pred = accuracy(model, x_test, y_test)
        avg_loss = epoch_loss / steps

        history["loss"].append(float(avg_loss))
        history["train_acc"].append(float(train_acc))
        history["test_acc"].append(float(test_acc))

        if test_acc > best_acc:
            best_acc = float(test_acc)
            best_epoch = epoch
            best_params = model.get_params()

        print(
            f"epoch {epoch:03d} | loss {avg_loss:.4f} | "
            f"train_acc {train_acc:.3f} | test_acc {test_acc:.3f}"
        )

    model.set_params(best_params)
    test_acc, test_pred = accuracy(model, x_test, y_test)
    cm = confusion_matrix(y_test, test_pred, int(y.max()) + 1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "simple_cnn_numpy_model.npz"
    model.save(model_path)

    metrics = {
        "architecture": "Conv2D(1->8, 3x3) + ReLU + MaxPool + Flatten + Dense",
        "augment": args.augment,
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "best_epoch": int(best_epoch),
        "best_test_accuracy": float(best_acc),
        "final_test_accuracy_after_restore": float(test_acc),
        "confusion_matrix": cm.tolist(),
        "history": history,
    }
    with open(out_dir / "simple_cnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"best_epoch {best_epoch}")
    print(f"best_test_accuracy {best_acc:.4f}")
    print(f"saved_model {model_path}")
    print("confusion_matrix")
    print(cm)


def main():
    parser = argparse.ArgumentParser(description="Train a small NumPy-only CNN.")
    parser.add_argument("--x", default="dataset/processed/X_motion.npy")
    parser.add_argument("--y", default="dataset/processed/y.npy")
    parser.add_argument("--out-dir", default="models/simple_cnn")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", choices=["none", "all", "left"], default="none")
    parser.add_argument("--left-label", type=int, default=1)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
