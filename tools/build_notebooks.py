"""Transforme chaque projets/*/corrige.py (cellules séparées par `# %%`) en notebook exécuté.

Usage : python tools/build_notebooks.py [dossier_projet ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent.parent


def to_notebook(src: str) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    cells, kind, buf = [], "code", []

    def flush():
        text = "\n".join(buf).strip("\n")
        if not text:
            return
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb.cells = cells
    return nb


def build(project: Path) -> None:
    name = "corrige" if (project / "corrige.py").exists() else "exemple"
    nb = to_notebook((project / f"{name}.py").read_text(encoding="utf-8"))
    ExecutePreprocessor(timeout=3600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(project)}})
    nbformat.write(nb, project / f"{name}.ipynb")
    print("ok", project.name)


if __name__ == "__main__":
    targets = [Path(a).resolve() for a in sys.argv[1:]] or sorted({p.parent for pat in ("corrige.py", "exemple.py") for p in (ROOT / "projets").glob(f"*/{pat}")})
    for p in targets:
        build(p)
