import argparse
import json
from pathlib import Path

import numpy as np


class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size, rng):
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.w = rng.normal(0.0, scale, (out_channels, in_channels, kernel_size, kernel_size)).astype(np.float32)
        self.b = np.zeros(out_channels, dtype=np.float32)
        self.pad = kernel_size // 2
        self.x = None
        self.x_padded = None
        self.dw = None
        self.db = None

    def forward(self, x):
        self.x = x
        n, c, h, w = x.shape
        f, _, kh, kw = self.w.shape
        p = self.pad
        self.x_padded = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")
        out = np.zeros((n, f, h, w), dtype=np.float32)

        for i in range(h):
            for j in range(w):
                window = self.x_padded[:, :, i:i + kh, j:j + kw]
                out[:, :, i, j] = np.tensordot(window, self.w, axes=([1, 2, 3], [1, 2, 3]))
        out += self.b[None, :, None, None]
        return out

    def backward(self, dout):
        n, _, h, w = dout.shape
        f, c, kh, kw = self.w.shape
        p = self.pad
        dx_padded = np.zeros_like(self.x_padded, dtype=np.float32)
        self.dw = np.zeros_like(self.w, dtype=np.float32)
        self.db = dout.sum(axis=(0, 2, 3))

        for i in range(h):
            for j in range(w):
                window = self.x_padded[:, :, i:i + kh, j:j + kw]
                self.dw += np.tensordot(dout[:, :, i, j], window, axes=([0], [0]))
                dx_padded[:, :, i:i + kh, j:j + kw] += np.tensordot(dout[:, :, i, j], self.w, axes=([1], [0]))

        if p == 0:
            return dx_padded
        return dx_padded[:, :, p:-p, p:-p]

    def params_and_grads(self):
        return [(self.w, self.dw), (self.b, self.db)]


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size = size
        self.stride = stride
        self.x = None
        self.max_mask = None

    def forward(self, x):
        self.x = x
        n, c, h, w = x.shape
        out_h = h // self.stride
        out_w = w // self.stride
        out = np.zeros((n, c, out_h, out_w), dtype=np.float32)
        self.max_mask = np.zeros_like(x, dtype=bool)

        for i in range(out_h):
            for j in range(out_w):
                y1 = i * self.stride
                x1 = j * self.stride
                window = x[:, :, y1:y1 + self.size, x1:x1 + self.size]
                max_values = window.max(axis=(2, 3), keepdims=True)
                out[:, :, i, j] = max_values[:, :, 0, 0]
                self.max_mask[:, :, y1:y1 + self.size, x1:x1 + self.size] |= window == max_values
        return out

    def backward(self, dout):
        n, c, out_h, out_w = dout.shape
        dx = np.zeros_like(self.x, dtype=np.float32)

        for i in range(out_h):
            for j in range(out_w):
                y1 = i * self.stride
                x1 = j * self.stride
                mask = self.max_mask[:, :, y1:y1 + self.size, x1:x1 + self.size]
                denom = mask.sum(axis=(2, 3), keepdims=True)
                dx[:, :, y1:y1 + self.size, x1:x1 + self.size] += mask * (dout[:, :, i, j][:, :, None, None] / denom)
        return dx


class Flatten:
    def __init__(self):
        self.shape = None

    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Dense:
    def __init__(self, in_features, out_features, rng):
        scale = np.sqrt(2.0 / in_features)
        self.w = rng.normal(0.0, scale, (in_features, out_features)).astype(np.float32)
        self.b = np.zeros(out_features, dtype=np.float32)
        self.x = None
        self.dw = None
        self.db = None

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, dout):
        self.dw = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.w.T

    def params_and_grads(self):
        return [(self.w, self.dw), (self.b, self.db)]


class CNN:
    def __init__(self, num_classes, rng):
        self.layers = [
            Conv2D(1, 8, 3, rng),
            ReLU(),
            MaxPool2D(),
            Conv2D(8, 16, 3, rng),
            ReLU(),
            MaxPool2D(),
            Flatten(),
            Dense(16 * 8 * 8, 64, rng),
            ReLU(),
            Dense(64, num_classes, rng),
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

    def save(self, path):
        params = {}
        idx = 0
        for layer in self.layers:
            if hasattr(layer, "w"):
                params[f"w{idx}"] = layer.w
                params[f"b{idx}"] = layer.b
                idx += 1
        np.savez(path, **params)


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-9).mean()
    dlogits = probs
    dlogits[np.arange(len(y)), y] -= 1.0
    dlogits /= len(y)
    return loss, dlogits


def accuracy(model, x, y, batch_size=64):
    preds = []
    for start in range(0, len(x), batch_size):
        logits = model.forward(x[start:start + batch_size])
        preds.append(logits.argmax(axis=1))
    preds = np.concatenate(preds)
    return float((preds == y).mean()), preds


def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        cm[true, pred] += 1
    return cm


def train_test_split(x, y, test_ratio, rng):
    train_indices = []
    test_indices = []
    for label in sorted(np.unique(y)):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)
        n_test = max(1, int(len(indices) * test_ratio))
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return np.array(train_indices), np.array(test_indices)


def train(args):
    rng = np.random.default_rng(args.seed)
    x = np.load(args.x)
    y = np.load(args.y)

    train_idx, test_idx = train_test_split(x, y, args.test_ratio, rng)
    x_train, y_train = x[train_idx], y[train_idx]
    x_test, y_test = x[test_idx], y[test_idx]

    model = CNN(num_classes=int(y.max()) + 1, rng=rng)

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(x_train))
        epoch_loss = 0.0
        steps = 0

        for start in range(0, len(order), args.batch_size):
            batch_idx = order[start:start + args.batch_size]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]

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
        print(
            f"epoch {epoch:03d} | loss {epoch_loss / steps:.4f} | "
            f"train_acc {train_acc:.3f} | test_acc {test_acc:.3f}"
        )

    _, test_pred = accuracy(model, x_test, y_test)
    cm = confusion_matrix(y_test, test_pred, int(y.max()) + 1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "cnn_numpy_model.npz"
    model.save(model_path)

    np.save(out_dir / "confusion_matrix.npy", cm)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_samples": int(len(x_train)),
                "test_samples": int(len(x_test)),
                "test_accuracy": float((test_pred == y_test).mean()),
                "confusion_matrix": cm.tolist(),
            },
            f,
            indent=2,
        )

    print(f"Saved model: {model_path}")
    print("Confusion matrix:")
    print(cm)


def main():
    parser = argparse.ArgumentParser(description="Train a small CNN using NumPy only.")
    parser.add_argument("--x", default="dataset/processed/X_motion.npy")
    parser.add_argument("--y", default="dataset/processed/y.npy")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
