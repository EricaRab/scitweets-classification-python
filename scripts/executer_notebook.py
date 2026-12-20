# -*- coding: utf-8 -*-
"""Exécute le notebook en place et sauvegarde ses sorties.

Usage (depuis la racine du dépôt ou n'importe où) :
    python scripts/executer_notebook.py

Le notebook est exécuté dans son propre dossier (racine du dépôt) afin que
`tweet.csv` et `docs/` soient résolus correctement. Les sorties (tableaux,
figures, CSV) sont réécrites. Durée observée sur une machine de bureau :
environ une minute.

Dépendances : nbformat, nbclient, et le noyau Jupyter `python3` (ipykernel).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "scitweets_classification.ipynb"


def main() -> int:
    if not NOTEBOOK.exists():
        print(f"Notebook introuvable : {NOTEBOOK}")
        return 1
    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
    )
    debut = time.time()
    try:
        client.execute()
    except Exception as exc:  # pragma: no cover - signalé à l'utilisateur
        print(f"Échec de l'exécution du notebook : {exc}")
        return 1
    nbformat.write(nb, NOTEBOOK)
    print(f"Notebook exécuté et sauvegardé en {time.time() - debut:.1f} s : {NOTEBOOK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
