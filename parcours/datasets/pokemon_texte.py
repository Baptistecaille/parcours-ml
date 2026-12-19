"""Projet 7 : deviner le type d'un Pokémon d'après les descriptions de son Pokédex (PokéAPI, texte anglais).

Les types viennent du CSV du projet 0, les descriptions et les chaînes d'évolution de PokéAPI (https://pokeapi.co, usage raisonnable : tout est mis en cache).
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from parcours.data import USER_AGENT, data_dir
from parcours.datasets.pokedex import load_pokedex

API = "https://pokeapi.co/api/v2/pokemon-species/"


def _species(i: int) -> dict:
    req = urllib.request.Request(f"{API}{i}", headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                s = json.load(r)
            en = [e["flavor_text"] for e in s["flavor_text_entries"] if e["language"]["name"] == "en"]
            return {"id": i, "chain": int(s["evolution_chain"]["url"].rstrip("/").split("/")[-1]), "texts": en}
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def _raw(ids: list[int]) -> list[dict]:
    cache = data_dir() / "pokemon_species.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with ThreadPoolExecutor(8) as pool:
        out = list(pool.map(_species, ids))
    cache.write_text(json.dumps(out))
    return out


def _clean(texts: list[str], name: str) -> str:
    seen, parts = set(), []
    for t in texts:
        t = re.sub(r"\s+", " ", t.replace("\f", " ").replace("\n", " ")).strip()
        key = t.lower()
        if key not in seen:
            seen.add(key)
            parts.append(t)
    text = " ".join(parts)
    return re.sub(re.escape(name), "[NOM]", text, flags=re.IGNORECASE)  # on masque le nom du Pokémon dans son propre texte


def load_descriptions() -> tuple[list[str], list[str], list[int]]:
    """Retourne (textes, types, groupes) : un texte par Pokémon (descriptions de toutes les versions des jeux, doublons retirés,
    nom du Pokémon masqué), son premier type, et le numéro de sa chaîne d'évolution.

    Les membres d'une même chaîne (Pichu, Pikachu, Raichu) ont des textes très proches : découpe par groupes.
    """
    dex = load_pokedex().set_index("id")
    ids = sorted(dex.index.tolist())
    raw = {r["id"]: r for r in _raw(ids)}
    texts, labels, groups = [], [], []
    for i in ids:
        r = raw[i]
        if not r["texts"]:
            continue
        texts.append(_clean(r["texts"], str(dex.at[i, "name"])))
        labels.append(dex.at[i, "type1"])
        groups.append(r["chain"])
    return texts, labels, groups
