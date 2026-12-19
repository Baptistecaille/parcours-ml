"""Un réseau de neurones entièrement en NumPy (référence pour le projet 5).

Architecture : entrée -> [couche cachée ReLU] x k -> sortie (logits). La perte est l'entropie croisée avec softmax.
"""
from __future__ import annotations

import numpy as np


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Perte moyenne et gradient de la perte par rapport aux logits (forme (n, classes))."""
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    grad = p
    grad[np.arange(n), y] -= 1.0
    return float(loss), grad / n


class MLP:
    def __init__(self, sizes: list[int], seed: int = 0, dtype=np.float32):
        rng = np.random.RandomState(seed)
        # initialisation de He : adaptée à ReLU
        self.W = [(rng.randn(a, b) * np.sqrt(2.0 / a)).astype(dtype) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b, dtype=dtype) for b in sizes[1:]]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Retourne les logits et garde en mémoire ce qu'il faut pour la rétropropagation."""
        self._acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            self._acts.append(x)
        return x

    def backward(self, grad: np.ndarray) -> None:
        """Rétropropage le gradient par rapport aux logits ; remplit self.gW et self.gb."""
        self.gW, self.gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            a = self._acts[i]
            self.gW[i] = a.T @ grad
            self.gb[i] = grad.sum(axis=0)
            if i > 0:
                grad = (grad @ self.W[i].T) * (self._acts[i] > 0)

    def step(self, lr: float, momentum: float = 0.9) -> None:
        for i in range(len(self.W)):
            self.vW[i] = momentum * self.vW[i] - lr * self.gW[i]
            self.vb[i] = momentum * self.vb[i] - lr * self.gb[i]
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x).argmax(axis=1)
