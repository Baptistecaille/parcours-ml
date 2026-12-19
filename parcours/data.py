"""Téléchargement avec cache et vérification d'empreinte."""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

USER_AGENT = "curl/8"  # PokéAPI refuse le client Python par défaut (403)


def data_dir() -> Path:
    """Dossier de cache des données, hors du dépôt (variable PARCOURS_DATA pour le changer)."""
    d = Path(os.environ.get("PARCOURS_DATA", Path.home() / ".cache" / "parcours"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Télécharge `url` vers `dest` une seule fois ; refuse un fichier dont l'empreinte diffère."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    if sha256 is not None:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest != sha256:
            dest.unlink()
            raise ValueError(f"empreinte inattendue pour {url} : {digest}")
    return dest
