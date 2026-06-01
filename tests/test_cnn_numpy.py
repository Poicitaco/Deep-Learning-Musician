import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_cnn_numpy import Dense, MaxPool2D, ReLU, softmax_cross_entropy
from train_simple_cnn_numpy import SimpleCNN, augment_batch


def test_simple_cnn_shapes():
    model = SimpleCNN(num_classes=4, input_size=32, seed=0)
    x = np.random.default_rng(0).normal(size=(5, 1, 32, 32)).astype(np.float32)
    logits = model.forward(x)
    assert logits.shape == (5, 4)

    y = np.array([0, 1, 2, 3, 0], dtype=np.int64)
    loss, dlogits = softmax_cross_entropy(logits, y)
    assert np.isfinite(loss)
    assert dlogits.shape == logits.shape

    model.backward(dlogits)
    for param, grad in model.params_and_grads():
        assert param.shape == grad.shape
        assert np.all(np.isfinite(grad))


def test_maxpool_backward_shape_and_route():
    pool = MaxPool2D()
    x = np.array([[[[1, 2], [3, 4]]]], dtype=np.float32)
    out = pool.forward(x)
    assert out.shape == (1, 1, 1, 1)
    assert float(out[0, 0, 0, 0]) == 4.0

    dx = pool.backward(np.ones_like(out))
    expected = np.array([[[[0, 0], [0, 1]]]], dtype=np.float32)
    assert np.array_equal(dx, expected)


def test_relu_backward():
    relu = ReLU()
    x = np.array([[-1.0, 0.0, 2.0]], dtype=np.float32)
    out = relu.forward(x)
    assert np.array_equal(out, np.array([[-0.0, 0.0, 2.0]], dtype=np.float32))
    dx = relu.backward(np.ones_like(x))
    assert np.array_equal(dx, np.array([[0.0, 0.0, 1.0]], dtype=np.float32))


def test_dense_backward_shapes():
    rng = np.random.default_rng(0)
    dense = Dense(3, 2, rng)
    x = rng.normal(size=(4, 3)).astype(np.float32)
    out = dense.forward(x)
    assert out.shape == (4, 2)
    dx = dense.backward(np.ones_like(out))
    assert dx.shape == x.shape
    assert dense.dw.shape == dense.w.shape
    assert dense.db.shape == dense.b.shape


def test_augment_batch_preserves_shape_and_range():
    rng = np.random.default_rng(0)
    x = rng.random((6, 1, 32, 32), dtype=np.float32)
    y = np.array([0, 1, 1, 2, 3, 0], dtype=np.int64)
    x_aug = augment_batch(x, y, left_label=1, left_only=True, rng=rng)
    assert x_aug.shape == x.shape
    assert x_aug.dtype == np.float32
    assert x_aug.min() >= 0.0
    assert x_aug.max() <= 1.0
    assert np.allclose(x_aug[y != 1], x[y != 1])


if __name__ == "__main__":
    test_simple_cnn_shapes()
    test_maxpool_backward_shape_and_route()
    test_relu_backward()
    test_dense_backward_shapes()
    test_augment_batch_preserves_shape_and_range()
    print("all tests passed")
