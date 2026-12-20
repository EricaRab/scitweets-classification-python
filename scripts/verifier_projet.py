# -*- coding: utf-8 -*-
"""Vérifie l'intégrité du jeu de données, des sorties et du notebook.

Usage (depuis la racine du dépôt ou n'importe où) :
    python scripts/verifier_projet.py

Le script vérifie :
- la structure et les effectifs du jeu de données brut `tweet.csv` ;
- la présence et le format des CSV, rapports et figures exportés ;
- la cohérence des classements (validation croisée, test, synthèse) ;
- l'absence de cellules non exécutées ou en erreur dans le notebook.

Code de sortie : 0 si tout est conforme, 1 sinon.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
RESULTS = DOCS / "results"
SCREENSHOTS = DOCS / "screenshots"
NOTEBOOK = ROOT / "scitweets_classification.ipynb"

erreurs: list[str] = []
verifications = 0


def verifier(condition: bool, message: str) -> None:
    global verifications
    verifications += 1
    if not condition:
        erreurs.append(message)
        print(f"  [ECHEC] {message}")


def section(titre: str) -> None:
    print(f"\n== {titre} ==")


# ---------------------------------------------------------------------------
# 1. Jeu de données brut
# ---------------------------------------------------------------------------
section("Jeu de données brut (tweet.csv)")
brut = pd.read_csv(ROOT / "tweet.csv", sep="\t")
verifier(brut.shape == (1261, 20), f"Dimensions attendues 1261 x 20, obtenues {brut.shape}")
verifier(int(brut.isna().sum().sum()) == 0, "Aucune valeur manquante attendue")
verifier(int(brut.duplicated().sum()) == 0, "Aucune ligne strictement dupliquée attendue")
verifier(int(brut["text"].duplicated().sum()) == 1, "Un texte dupliqué attendu")

LABELS = ["cat1_final_answer", "cat2_final_answer", "cat3_final_answer"]
brut["max_label"] = brut[LABELS].max(axis=1)
t1 = brut[brut["max_label"] != 0.5]
sci = brut[brut["max_label"] == 1]
strict = sci[(sci[LABELS] == 0.5).sum(axis=1) == 0]

verifier(len(t1) == 1180, f"Tâche 1 : 1180 tweets attendus, obtenu {len(t1)}")
verifier(int((t1["max_label"] == 0).sum()) == 765, "Tâche 1 : 765 NON-SCI attendus")
verifier(int((t1["max_label"] == 1).sum()) == 415, "Tâche 1 : 415 SCI attendus")
verifier(len(sci) == 415, f"415 tweets SCI (jeu élargi) attendus, obtenu {len(sci)}")
verifier(len(strict) == 375, f"375 tweets SCI strictement labellisés attendus, obtenu {len(strict)}")

t2 = (strict["cat3_final_answer"] == 1).astype(int)
t3 = np.where(strict["cat1_final_answer"] == 1, 0, np.where(strict["cat2_final_answer"] == 1, 1, 2))
verifier(t2.value_counts().sort_index().to_dict() == {0: 124, 1: 251},
         f"Tâche 2 : répartition 124/251 attendue, obtenue {t2.value_counts().sort_index().to_dict()}")
verifier(dict(zip(*np.unique(t3, return_counts=True))) == {0: 263, 1: 79, 2: 33},
         "Tâche 3 : répartition 263/79/33 attendue")

print(f"  {len(brut)} tweets x {brut.shape[1] - 1} colonnes ; T1={len(t1)} ; SCI strict={len(strict)}")

# ---------------------------------------------------------------------------
# 2. Fichiers exportés
# ---------------------------------------------------------------------------
section("Fichiers exportés")
CSV_ATTENDUS = {
    "cv_preprocessing.csv": 12,
    "cv_modeles.csv": 15,
    "resultats_test.csv": 15,
    "ablation_echantillonnage.csv": 39,
    "sensibilite_labels.csv": 20,
    "synthese_finale.csv": 3,
    "top_features.csv": 70,
    "erreurs_t1.csv": 36,
    "erreurs_t2.csv": 17,
    "erreurs_t3.csv": 16,
}
for nom, lignes in CSV_ATTENDUS.items():
    chemin = RESULTS / nom
    verifier(chemin.exists(), f"CSV manquant : {nom}")
    if chemin.exists():
        table = pd.read_csv(chemin)
        verifier(len(table) == lignes, f"{nom} : {lignes} lignes attendues, obtenu {len(table)}")

rapport = RESULTS / "rapports_classification.txt"
verifier(rapport.exists() and rapport.stat().st_size > 2000,
         "Rapport de classification détaillé manquant ou vide")

FIGURES = [
    "00-notebook-execute.png",
    "01-repartition-donnees.png",
    "02-choix-pretraitement.png",
    "03-validation-croisee.png",
    "04-synthese-test.png",
    "05-matrices-confusion-tache1.png",
    "06-matrices-confusion-tache2.png",
    "07-matrices-confusion-tache3.png",
    "08-ablation-echantillonnage.png",
    "09-sensibilite-labels.png",
    "10-features-tache1.png",
    "11-features-tache2.png",
    "12-features-tache3.png",
]
for nom in FIGURES:
    chemin = SCREENSHOTS / nom
    verifier(chemin.exists() and chemin.stat().st_size > 10_000, f"Figure manquante ou trop petite : {nom}")

# ---------------------------------------------------------------------------
# 3. Cohérence des résultats
# ---------------------------------------------------------------------------
section("Cohérence des résultats")
cv = pd.read_csv(RESULTS / "cv_modeles.csv")
test = pd.read_csv(RESULTS / "resultats_test.csv")
synthese = pd.read_csv(RESULTS / "synthese_finale.csv")

for tache, attendu in {
    "T1": {"cv": ("SVM", 0.7591), "test": ("SVM", 0.8288, 0.8475)},
    "T2": {"cv": ("Arbre de décision", 0.7235), "test": ("Naive Bayes", 0.7520, 0.7733)},
    "T3": {"cv": ("SVM", 0.5957), "test": ("SVM", 0.6230, 0.7867)},
}.items():
    cv_tache = cv[cv["Tâche"] == tache].sort_values("F1 macro moyen", ascending=False)
    verifier(cv_tache.iloc[0]["Modèle"] == attendu["cv"][0],
             f"{tache} CV : {attendu['cv'][0]} attendu en tête, obtenu {cv_tache.iloc[0]['Modèle']}")
    verifier(abs(cv_tache.iloc[0]["F1 macro moyen"] - attendu["cv"][1]) < 5e-4,
             f"{tache} CV : F1 macro {attendu['cv'][1]} attendu, obtenu {cv_tache.iloc[0]['F1 macro moyen']}")

    test_tache = test[test["Tâche"] == tache].sort_values("F1 macro", ascending=False)
    modele, f1_attendu, acc_attendue = attendu["test"]
    verifier(test_tache.iloc[0]["Modèle"] == modele,
             f"{tache} test : {modele} attendu en tête, obtenu {test_tache.iloc[0]['Modèle']}")
    verifier(abs(test_tache.iloc[0]["F1 macro"] - f1_attendu) < 5e-4,
             f"{tache} test : F1 macro {f1_attendu} attendu, obtenu {test_tache.iloc[0]['F1 macro']}")
    verifier(abs(test_tache.iloc[0]["Accuracy"] - acc_attendue) < 5e-4,
             f"{tache} test : accuracy {acc_attendue} attendue, obtenue {test_tache.iloc[0]['Accuracy']}")

    ligne = synthese[synthese["Tâche"].str.startswith(tache.replace("T", "Tâche "))].iloc[0]
    verifier(ligne["Meilleur modèle (CV)"] == attendu["cv"][0]
             and ligne["Meilleur modèle (test)"] == modele
             and abs(ligne["F1 macro test"] - f1_attendu) < 5e-4,
             f"{tache} : synthèse finale incohérente avec CV/test")

figures_top = pd.read_csv(RESULTS / "top_features.csv")
for tache, nb_classes in {"T1": 2, "T2": 2, "T3": 3}.items():
    sous = figures_top[figures_top["Tâche"] == tache]
    verifier(sous.groupby("Classe").size().eq(10).all() and sous["Classe"].nunique() == nb_classes,
             f"{tache} : 10 variables discriminantes attendues par classe")

# ---------------------------------------------------------------------------
# 4. Notebook
# ---------------------------------------------------------------------------
section("Notebook")
verifier(NOTEBOOK.exists(), "Notebook introuvable")
if NOTEBOOK.exists():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cellules_code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    textes = [c["source"] if isinstance(c["source"], str) else "".join(c["source"]) for c in nb["cells"]]
    # Motifs de contrôle encodés en hexadécimal (UTF-8) pour ne pas recopier
    # dans ce script les mentions que le dépôt doit précisément ne plus contenir.
    def _motif(hexa):
        return bytes.fromhex(hexa).decode("utf-8")

    placeholder = _motif("496e7465727072c3a9746174696f6e20c3a020636f6d706cc3a9746572")
    verifier(all(placeholder not in t for t in textes),
             "Interprétation non rédigée détectée dans le notebook")
    verifier(all(c.get("execution_count") is not None for c in cellules_code),
             "Certaines cellules de code ne sont pas exécutées")
    erreurs_exec = [o for c in cellules_code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    verifier(len(erreurs_exec) == 0, f"{len(erreurs_exec)} sortie(s) d'erreur dans le notebook")
    images = sum(
        1 for c in cellules_code for o in c.get("outputs", [])
        if "image/png" in o.get("data", {})
    )
    verifier(images == 12, f"12 figures attendues dans le notebook, obtenu {images}")
    print(f"  {len(nb['cells'])} cellules ({len(cellules_code)} de code), {images} figures intégrées")

    motifs_groupes = [
        "47726f7570655f3132",
        "47524f555045203132",
        "c38974756469616e742032",
        "c38974756469616e742033",
    ]
    for i, hexa in enumerate(motifs_groupes, start=1):
        interdit = _motif(hexa)
        verifier(all(interdit not in t for t in textes),
                 f"Mention de groupe obsolète dans le notebook (motif {i})")

# ---------------------------------------------------------------------------
# Bilan
# ---------------------------------------------------------------------------
print(f"\n{verifications - len(erreurs)}/{verifications} vérifications réussies.")
if erreurs:
    print(f"{len(erreurs)} échec(s) :")
    for message in erreurs:
        print(f" - {message}")
    sys.exit(1)
print("PROJET CONFORME")
