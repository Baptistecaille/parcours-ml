"""Projet 5 : races de chats et de chiens (Oxford-IIIT Pets, 37 races, CC-BY-SA-4.0).

Source : O. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, Oxford VGG. Copie : Hugging Face, timm/oxford-iiit-pet.
"""
from __future__ import annotations

import hashlib
import io
import os

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from parcours.data import data_dir, fetch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # le téléchargement par Xet passe par un hôte souvent bloqué
BASE = "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/"
FILES = {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"}
SIDE = 224


def _decode(split: str):
    f = pq.ParquetFile(fetch(BASE + FILES[split], data_dir() / f"pets_{split}.parquet"))
    imgs, labels, names, hashes = [], [], {}, []
    for g in range(f.num_row_groups):
        for r in f.read_row_group(g).to_pylist():
            raw = r["image"]["bytes"]
            hashes.append(hashlib.md5(raw).hexdigest())
            im = Image.open(io.BytesIO(raw)).convert("RGB").resize((SIDE, SIDE))
            imgs.append(np.asarray(im, dtype=np.uint8))
            labels.append(r["label"])
            names[r["label"]] = r["image_id"].rsplit("_", 1)[0]
    return np.stack(imgs), np.array(labels), names, hashes


def _cache() -> dict:
    path = data_dir() / "pets_224.npz"
    if not path.exists():
        Xtr, ytr, n1, h1 = _decode("train")
        Xte, yte, n2, h2 = _decode("test")
        names = {**n1, **n2}
        np.savez(path, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, names=np.array([names[i] for i in range(len(names))]),
                 hash_tr=np.array(h1), hash_te=np.array(h2))
    return dict(np.load(path))


def load_pets(size: int = SIDE) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Retourne (Xtr, ytr, Xte, yte, noms) : images uint8 de forme (n, size, size, 3), étiquettes 0..36, noms des races.

    Découpage officiel du jeu de données (3 680 images d'apprentissage, 3 669 de test).
    """
    z = _cache()
    out = []
    for X in (z["Xtr"], z["Xte"]):
        if size != SIDE:
            t = torch.from_numpy(X).permute(0, 3, 1, 2).float()
            t = torch.nn.functional.interpolate(t, size=(size, size), mode="area")
            X = t.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
        out.append(X)
    return out[0], z["ytr"], out[1], z["yte"], [str(n) for n in z["names"]]


def fingerprints() -> tuple[set[str], set[str]]:
    """Empreintes (md5 des octets) des images d'apprentissage et de test, pour détecter des doublons."""
    z = _cache()
    return set(z["hash_tr"].tolist()), set(z["hash_te"].tolist())


def augment(x: torch.Tensor, generator: torch.Generator | None = None, max_shift: int = 4) -> torch.Tensor:
    """Retournement horizontal aléatoire et petit décalage, image par image. x : (B, C, H, W). N'altère pas x. À n'utiliser que sur l'apprentissage."""
    b, _, h, w = x.shape
    flip = torch.rand(b, generator=generator) < 0.5
    out = torch.where(flip[:, None, None, None], x.flip(-1), x)
    pad = torch.nn.functional.pad(out, (max_shift,) * 4, mode="replicate")
    dx = torch.randint(0, 2 * max_shift + 1, (b,), generator=generator)
    dy = torch.randint(0, 2 * max_shift + 1, (b,), generator=generator)
    return torch.stack([pad[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(b)])
