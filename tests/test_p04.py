import numpy as np

from parcours.datasets.dessins import CLASSES, load_drawings
from parcours.reseau_numpy import MLP, softmax_cross_entropy


def test_backward_matches_numerical_gradient():
    rng = np.random.RandomState(0)
    x, y = rng.randn(6, 5), rng.randint(0, 3, 6)
    net = MLP([5, 7, 3], seed=1, dtype=np.float64)
    loss, g = softmax_cross_entropy(net.forward(x), y)
    net.backward(g)
    for layer in (0, 1):
        for idx in [(0, 0), (1, 2), (2, 1)]:
            if idx[0] >= net.W[layer].shape[0] or idx[1] >= net.W[layer].shape[1]:
                continue
            eps = 1e-6
            net.W[layer][idx] += eps
            lp, _ = softmax_cross_entropy(net.forward(x), y)
            net.W[layer][idx] -= 2 * eps
            lm, _ = softmax_cross_entropy(net.forward(x), y)
            net.W[layer][idx] += eps
            num = (lp - lm) / (2 * eps)
            assert abs(net.gW[layer][idx] - num) / max(1e-8, abs(num) + abs(net.gW[layer][idx])) < 1e-5


def test_loss_decreases_over_5_epochs():
    X, y, _ = load_drawings(per_class=300)
    net = MLP([784, 64, len(CLASSES)], seed=0)
    losses = []
    for _ in range(5):
        for i in range(0, len(y), 64):
            loss, g = softmax_cross_entropy(net.forward(X[i:i + 64]), y[i:i + 64])
            net.backward(g)
            net.step(0.05)
        losses.append(softmax_cross_entropy(net.forward(X), y)[0])
    assert losses[-1] < losses[0] * 0.8


def test_drawings_shape_and_balance():
    X, y, names = load_drawings(per_class=300)
    assert X.shape == (300 * len(CLASSES), 784) and X.dtype == np.float32 and 0 <= X.min() and X.max() <= 1
    assert np.bincount(y).tolist() == [300] * len(CLASSES) and len(names) == 10
