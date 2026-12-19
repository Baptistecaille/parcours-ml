"""Projet 4 : dessins faits à la main (Quick, Draw !, Google, CC-BY-4.0).

Source : https://github.com/googlecreativelab/quickdraw-dataset . Chaque classe fait environ 96 Mo ; on ne télécharge que les premières images.
"""
from __future__ import annotations

import io

import numpy as np
import urllib.request

from parcours.data import USER_AGENT, data_dir

BASE = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
CLASSES = ["cat", "dog", "house", "tree", "car", "bicycle", "sun", "fish", "apple", "airplane"]
SIDE = 28


def _first_rows(name: str, n: int) -> np.ndarray:
    """Lit les n premières images d'un fichier .npy distant grâce à une requête d'octets partielle."""
    url = f"{BASE}{name}.npy"
    head = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-255"})
    with urllib.request.urlopen(head, timeout=60) as r:
        first = r.read()
    buf = io.BytesIO(first)
    version = np.lib.format.read_magic(buf)
    read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, _, dtype = read_header(buf)
    offset = buf.tell()
    n = min(n, shape[0])
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={offset}-{offset + n * SIDE * SIDE - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, SIDE * SIDE)


def load_drawings(per_class: int = 5000, classes: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Retourne (X, y, noms) : X de forme (n, 784) en float32 dans [0, 1], y entier (indice dans `noms`).

    Les classes sont mélangées. Un fichier de cache évite de retélécharger.
    """
    classes = classes or CLASSES
    cache = data_dir() / f"quickdraw_{per_class}_{'-'.join(classes)}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["X"], z["y"], classes
    X = np.concatenate([_first_rows(c, per_class) for c in classes])
    y = np.repeat(np.arange(len(classes)), per_class)
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(y))
    X, y = (X[perm].astype(np.float32) / 255.0), y[perm]
    np.savez_compressed(cache, X=X, y=y)
    return X, y, classes
