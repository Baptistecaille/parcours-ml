"""Construit les données du site : jeu/site/levels.json (depuis projets/*/enonce.md) et jeu/site/guide.json (depuis jeu/guide.md).

Seul le fichier enonce.md de chaque projet est lu : les corrigés n'arrivent jamais sur le site.

Usage, à la racine du dépôt : python jeu/build_levels.py
"""

import html
import json
import re
import sys
from pathlib import Path

import markdown

ALL_STEPS = ["enonce", "explorer", "tests", "duel", "rapport"]
EXPECTED_LEVELS = 10
_DIR = re.compile(r"^(\d{2})_(.+)$")
_TITLE_PREFIX = re.compile(r"^Projet\s+\d+\s*:\s*")


def _plain(md_text: str) -> str:
    rendered = markdown.markdown(md_text)
    return html.unescape(re.sub(r"<[^>]+>", "", rendered)).strip()


def _level(directory: Path, level_id: int, slug: str) -> dict:
    text = (directory / "enonce.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError(f"{directory.name}/enonce.md doit commencer par un titre '# '")
    title = _TITLE_PREFIX.sub("", lines[0][2:].strip())
    body = "\n".join(lines[1:]).strip()
    first_paragraph = body.split("\n\n", 1)[0]
    steps = list(ALL_STEPS)
    if level_id == 0:
        steps.remove("duel")
    return {
        "id": level_id,
        "slug": slug,
        "title": title,
        "subtitle": _plain(first_paragraph),
        "steps": steps,
        "html": markdown.markdown(body, extensions=["tables", "fenced_code"]),
    }


def build_levels(projets_dir: Path) -> list[dict]:
    projets_dir = Path(projets_dir)
    found = []
    for directory in sorted(p for p in projets_dir.iterdir() if p.is_dir()):
        match = _DIR.match(directory.name)
        if match and (directory / "enonce.md").exists():
            found.append((int(match.group(1)), match.group(2).split("_")[-1], directory))
    ids = [level_id for level_id, _, _ in found]
    if ids != list(range(EXPECTED_LEVELS)):
        raise ValueError(f"{EXPECTED_LEVELS} projets attendus (00 à {EXPECTED_LEVELS - 1:02d}), trouvé : {ids}")
    return [_level(directory, level_id, slug) for level_id, slug, directory in found]


def build_guide(guide_md: Path) -> dict:
    """Le guide du site : même format que les énoncés, ancres posées avec {#id}."""
    text = Path(guide_md).read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        raise ValueError(f"{guide_md} doit commencer par un titre '# '")
    body = "\n".join(lines[1:]).strip()
    return {
        "title": lines[0][2:].strip(),
        "html": markdown.markdown(body, extensions=["tables", "fenced_code", "attr_list"]),
    }


JEU = Path(__file__).resolve().parent
RACINE = JEU.parent


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        sys.exit(__doc__)
    levels_out = JEU / "site" / "levels.json"
    levels = build_levels(RACINE / "projets")
    levels_out.write_text(json.dumps(levels, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(levels)} niveaux écrits dans {levels_out}")
    guide_out = JEU / "site" / "guide.json"
    guide = build_guide(JEU / "guide.md")
    guide_out.write_text(json.dumps(guide, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"guide écrit dans {guide_out}")


if __name__ == "__main__":
    main(sys.argv)
