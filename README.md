**🇫🇷 Français** | [🇬🇧 English](README_EN.md)

# SciTweets — Classification d'assertions X/Twitter selon leur rapport à la science

> Projet de Machine Learning appliqué au traitement automatique de textes : classification supervisée de 1 261 tweets annotés par des experts en trois tâches — **SCI vs NON-SCI**, **CLAIM/REF vs CONTEXT** et **CLAIM vs REF vs CONTEXT** — à partir d'une représentation **TF-IDF**, de **cinq classifieurs** (Naive Bayes, arbre de décision, Random Forest, SVM linéaire, KNN), d'une **validation croisée répétée 5×5**, d'un **upsampling** des classes minoritaires et d'**études d'ablation** complètes.

<p align="center">
  <img src="docs/screenshots/04-synthese-test.png" alt="F1 macro des cinq modèles sur le jeu de test pour les trois tâches" width="900">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-notebook%20ex%C3%A9cut%C3%A9-F37626?logo=jupyter&logoColor=white">
  <img alt="Métrique" src="https://img.shields.io/badge/m%C3%A9trique-F1%20macro-2563eb">
  <img alt="Licence" src="https://img.shields.io/badge/licence-MIT-blue">
</p>

---

## Sommaire

- [Contexte du projet](#contexte-du-projet)
- [Aperçu des résultats](#aperçu-des-résultats)
- [Données et traitement des labels](#données-et-traitement-des-labels)
- [Protocole expérimental](#protocole-expérimental)
- [Résultats détaillés](#résultats-détaillés)
- [Analyses : ablations et sensibilité](#analyses-ablations-et-sensibilité)
- [Bonus : variables discriminantes](#bonus--variables-discriminantes)
- [Analyse des erreurs](#analyse-des-erreurs)
- [Livrables](#livrables)
- [Installation et reproduction](#installation-et-reproduction)
- [Structure du dépôt](#structure-du-dépôt)
- [Limites et perspectives](#limites-et-perspectives)
- [Références](#références)
- [Auteur et licence](#auteur-et-licence)

---

## Contexte du projet

Le jeu de données **SciTweets** (Hafid *et al.*, CIKM 2022) contient 1 261 tweets annotés par des experts selon la hiérarchie du discours scientifique. Trois tâches de classification supervisée sont étudiées :

| Tâche | Question | Univers | Classes |
| --- | --- | --- | --- |
| **Tâche 1** | Le tweet relève-t-il du discours scientifique ? | 1 180 tweets | `NON-SCI`, `SCI` |
| **Tâche 2** | Parmi les tweets scientifiques, est-ce un contenu de contexte ou une affirmation/référence ? | 375 tweets SCI stricts | `CLAIM/REF`, `CONTEXT` |
| **Tâche 3** | Parmi les tweets scientifiques, est-ce une affirmation, une référence ou un contexte ? | 375 tweets SCI stricts | `CLAIM`, `REF`, `CONTEXT` |

Le projet ne se limite pas à entraîner des modèles : il justifie chaque choix (prétraitement, gestion du déséquilibre, sélection du modèle) par une validation croisée sur le train, réserve le test à une évaluation finale unique, et analyse les raisons des performances obtenues (erreurs, ablations, coefficients des variables).

---

## Aperçu des résultats

**Sélection en validation croisée répétée 5×5 sur le train** (F1 macro moyen ± écart-type sur 25 plis, avec upsampling) :

| Tâche | Meilleur modèle en CV | F1 macro CV | Prétraitement retenu | Meilleur modèle sur le test | F1 macro test | Accuracy test |
| --- | --- | ---: | --- | --- | ---: | ---: |
| Tâche 1 | **SVM** | 0,759 ± 0,028 | 1-grammes, sans stop words | **SVM** | **0,829** | 0,847 |
| Tâche 2 | **Arbre de décision** | 0,724 ± 0,070 | 1-grammes, sans stop words | **Naive Bayes** | **0,752** | 0,773 |
| Tâche 3 | **SVM** | 0,596 ± 0,073 | 1-grammes, stop words EN retirés | **SVM** | **0,623** | 0,787 |

À retenir :

- **Tâche 1** : le SVM linéaire domine en validation croisée comme sur le test ; il est le choix le plus solide du projet.
- **Tâche 2** : le classement en validation croisée (Arbre de décision) n'est pas confirmé sur le test (Naive Bayes). Avec 300 tweets d'entraînement et 75 de test, aucun modèle ne domine clairement.
- **Tâche 3** : le SVM est premier dans les deux évaluations, mais son accuracy (0,787) masque la difficulté sur `REF` (F1 0,462) et `CONTEXT` (F1 0,500) : la classe majoritaire `CLAIM` (52 tweets de test sur 75) porte le score.
- **Métrique** : le F1 macro est indispensable. En Tâche 1, Random Forest atteint 0,826 d'accuracy pour seulement 0,687 de F1 sur `SCI`.
- **Déséquilibre** : l'upsampling est décisif pour Naive Bayes (+0,18 à +0,27 de F1 macro) mais peut dégrader KNN ; les poids de classes sont une alternative crédible pour le SVM et les arbres.

| Choix du prétraitement TF-IDF (CV 5×5) | Comparaison des modèles (CV 5×5) |
| :---: | :---: |
| ![Choix du prétraitement](docs/screenshots/02-choix-pretraitement.png) | ![Validation croisée](docs/screenshots/03-validation-croisee.png) |
| **Répartition des labels** | **Matrices de confusion (Tâche 3)** |
| ![Répartition](docs/screenshots/01-repartition-donnees.png) | ![Matrices de confusion T3](docs/screenshots/07-matrices-confusion-tache3.png) |

---

## Données et traitement des labels

- **Fichier** : `tweet.csv` (tabulation, UTF-8), 1 261 lignes × 20 colonnes, 0 valeur manquante, 0 ligne strictement dupliquée, 1 texte dupliqué ; longueur médiane des textes : 126 caractères. Le fichier est conservé **intact**.
- **Labels finaux** : `cat1_final_answer` (CLAIM), `cat2_final_answer` (REF), `cat3_final_answer` (CONTEXT) valent `0`, `0.5` (incertain) ou `1`.
- **Tâche 1** : un tweet est SCI si le maximum des trois labels vaut 1, NON-SCI s'il vaut 0. Les **81 tweets ambigus** (maximum 0,5) sont exclus → **1 180 tweets** (765 NON-SCI, 415 SCI).
- **Tâches 2 et 3** : les **40 tweets SCI comportant au moins un label à 0,5** sont également exclus du protocole principal → **375 tweets strictement labellisés** (T2 : 124 CLAIM/REF, 251 CONTEXT ; T3 : 263 CLAIM, 79 REF, 33 CONTEXT).
- **Cibles T2** : `CONTEXT` si `cat3 == 1`, sinon `CLAIM/REF`.
- **Cibles T3** : priorité `CLAIM > REF > CONTEXT` (`cat1 == 1` → CLAIM ; sinon `cat2 == 1` → REF ; sinon CONTEXT).
- **Nettoyage léger et identique partout** : URL → `URL`, mentions → `USER`, espaces normalisés, minuscules ; ponctuation, hashtags et émojis conservés.

---

## Protocole expérimental

1. **Découpage stratifié 80/20** (`random_state=42`) : T1 → 944 train / 236 test ; T2 et T3 → 300 train / 75 test.
2. **TF-IDF** (`max_features=5000`) ajusté sur le train **brut**, avant tout rééchantillonnage, puis appliqué au test. Dans chaque pli de validation croisée, le vectoriseur est réajusté sur le pli d'entraînement.
3. **Upsampling** des seules classes minoritaires (avec remplacement, `RandomState(42)`) jusqu'à l'effectif majoritaire, sur le train uniquement ; la classe majoritaire n'est jamais dupliquée ni sous-échantillonnée.
4. **Choix du prétraitement** : grille `(1,1)` vs `(1,2)` × stop words `None` vs `"english"`, évaluée par validation croisée répétée **5×5** (25 plis) avec le SVM linéaire comme référence. Résultat : `1-grammes sans stop words` pour T1 et T2, `1-grammes avec stop words retirés` pour T3.
5. **Comparaison des modèles** : Naive Bayes multinomial, arbre de décision, Random Forest (100 arbres), SVM linéaire, KNN (k = 5), toujours en validation croisée répétée 5×5 sur le train avec upsampling dans chaque pli.
6. **Sélection** : F1 macro moyen, puis accuracy moyenne en départage. **Le test n'est utilisé qu'une seule fois**, à la fin, pour évaluer les cinq modèles réentraînés sur tout le train.
7. **Analyses complémentaires** : ablations du rééchantillonnage (sans rééchantillonnage / upsampling / `class_weight="balanced"`), sensibilité au filtrage des labels incertains (375 vs 415 tweets SCI), analyse des erreurs, coefficients SVM pour les variables discriminantes.

---

## Résultats détaillés

### Validation croisée répétée 5×5 (train)

| Tâche | Modèle | Accuracy moyenne | F1 macro moyen ± écart-type |
| --- | --- | ---: | ---: |
| T1 | **SVM** | **0,786** | **0,759 ± 0,028** |
| T1 | Naive Bayes | 0,767 | 0,752 ± 0,028 |
| T1 | Random Forest | 0,759 | 0,707 ± 0,032 |
| T1 | Arbre de décision | 0,705 | 0,675 ± 0,037 |
| T1 | KNN | 0,673 | 0,658 ± 0,033 |
| T2 | **Arbre de décision** | 0,771 | **0,724 ± 0,070** |
| T2 | Random Forest | 0,774 | 0,690 ± 0,070 |
| T2 | Naive Bayes | 0,683 | 0,647 ± 0,047 |
| T2 | SVM | 0,739 | 0,645 ± 0,055 |
| T2 | KNN | 0,623 | 0,589 ± 0,051 |
| T3 | **SVM** | **0,775** | **0,596 ± 0,073** |
| T3 | Naive Bayes | 0,683 | 0,568 ± 0,068 |
| T3 | KNN | 0,555 | 0,487 ± 0,068 |
| T3 | Random Forest | 0,705 | 0,469 ± 0,045 |
| T3 | Arbre de décision | 0,594 | 0,443 ± 0,060 |

### Évaluation finale sur le jeu de test

| Tâche | Modèle | Accuracy | Précision macro | Rappel macro | **F1 macro** | F1 par classe |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| T1 | **SVM** | 0,847 | 0,838 | 0,822 | **0,829** | NON-SCI 0,885 ; SCI 0,772 |
| T1 | Naive Bayes | 0,822 | 0,809 | 0,794 | 0,800 | NON-SCI 0,866 ; SCI 0,734 |
| T1 | Random Forest | 0,826 | 0,868 | 0,761 | 0,783 | NON-SCI 0,880 ; SCI 0,687 |
| T1 | KNN | 0,712 | 0,686 | 0,690 | 0,687 | NON-SCI 0,775 ; SCI 0,600 |
| T1 | Arbre de décision | 0,725 | 0,699 | 0,669 | 0,676 | NON-SCI 0,801 ; SCI 0,552 |
| T2 | **Naive Bayes** | 0,773 | 0,747 | 0,760 | **0,752** | CLAIM/REF 0,679 ; CONTEXT 0,825 |
| T2 | KNN | 0,720 | 0,700 | 0,720 | 0,703 | CLAIM/REF 0,632 ; CONTEXT 0,774 |
| T2 | Random Forest | 0,760 | 0,784 | 0,660 | 0,671 | CLAIM/REF 0,500 ; CONTEXT 0,842 |
| T2 | SVM | 0,733 | 0,703 | 0,660 | 0,669 | CLAIM/REF 0,524 ; CONTEXT 0,815 |
| T2 | Arbre de décision | 0,680 | 0,629 | 0,610 | 0,614 | CLAIM/REF 0,455 ; CONTEXT 0,774 |
| T3 | **SVM** | 0,787 | 0,640 | 0,630 | **0,623** | CLAIM 0,907 ; REF 0,462 ; CONTEXT 0,500 |
| T3 | Naive Bayes | 0,613 | 0,555 | 0,670 | 0,528 | CLAIM 0,759 ; REF 0,414 ; CONTEXT 0,412 |
| T3 | Arbre de décision | 0,653 | 0,501 | 0,497 | 0,497 | CLAIM 0,784 ; REF 0,400 ; CONTEXT 0,308 |
| T3 | Random Forest | 0,613 | 0,359 | 0,396 | 0,371 | CLAIM 0,772 ; REF 0,342 ; CONTEXT 0,000 |
| T3 | KNN | 0,400 | 0,436 | 0,417 | 0,349 | CLAIM 0,548 ; REF 0,292 ; CONTEXT 0,207 |

Les tableaux complets (précision, rappel, F1 par classe et support) sont dans `docs/results/rapports_classification.txt` et `docs/results/resultats_test.csv`.

---

## Analyses : ablations et sensibilité

### Effet du rééchantillonnage (F1 macro sur le test)

| Tâche | Modèle | Sans rééchantillonnage | Upsampling | Poids de classes |
| --- | --- | ---: | ---: | ---: |
| T1 | Naive Bayes | 0,618 | **0,800** | — |
| T1 | Arbre de décision | 0,646 | 0,677 | **0,694** |
| T1 | Random Forest | 0,719 | 0,783 | **0,795** |
| T1 | SVM | **0,836** | 0,829 | 0,806 |
| T1 | KNN | **0,720** | 0,687 | — |
| T2 | Naive Bayes | 0,481 | **0,752** | — |
| T2 | Arbre de décision | **0,651** | 0,614 | 0,632 |
| T2 | Random Forest | 0,635 | **0,671** | 0,646 |
| T2 | SVM | 0,671 | 0,669 | **0,702** |
| T2 | KNN | 0,659 | **0,703** | — |
| T3 | Naive Bayes | 0,273 | **0,528** | — |
| T3 | Arbre de décision | 0,359 | **0,497** | 0,356 |
| T3 | Random Forest | 0,361 | 0,371 | 0,355 |
| T3 | SVM | 0,550 | 0,623 | **0,631** |
| T3 | KNN | **0,524** | 0,349 | — |

- **Naive Bayes** dépend massivement du rééchantillonnage (+0,18 à +0,27 de F1 macro) : sans lui, il sous-estime les classes rares.
- **KNN** est dégradé par l'upsampling (T1 : 0,720 → 0,687 ; T3 : 0,524 → 0,349) : les doublons créent des voisins identiques dans un espace TF-IDF creux.
- Les **poids de classes** sont une alternative crédible pour le SVM (T2, T3), Random Forest et l'Arbre de décision (T1).

Figure : `docs/screenshots/08-ablation-echantillonnage.png`.

### Sensibilité aux labels incertains (Tâches 2 et 3)

| Tâche | Modèle | Strict — 375 | Élargi — 415 |
| --- | --- | ---: | ---: |
| T2 | Naive Bayes | **0,752** | **0,759** |
| T2 | KNN | 0,703 | 0,623 |
| T2 | Random Forest | 0,671 | 0,707 |
| T2 | SVM | 0,669 | 0,681 |
| T2 | Arbre de décision | 0,614 | 0,726 |
| T3 | SVM | **0,623** | 0,501 |
| T3 | Naive Bayes | 0,528 | **0,578** |
| T3 | Arbre de décision | 0,497 | 0,476 |
| T3 | Random Forest | 0,371 | 0,435 |
| T3 | KNN | 0,349 | 0,421 |

En T2, Naive Bayes reste le meilleur dans les deux versions. En T3, le classement s'inverse (SVM en strict, Naive Bayes en élargi) : la conclusion dépend du filtrage et reste fragile. Le jeu strict est méthodologiquement préférable (on n'apprend pas sur des labels incertains), au prix d'effectifs plus faibles.

Figure : `docs/screenshots/09-sensibilite-labels.png`.

---

## Bonus : variables discriminantes

Un SVM linéaire est réentraîné par tâche (configuration retenue + upsampling) et les coefficients les plus positifs de chaque classe sont extraits (top 10) :

| Tâche | Classe | Top 10 |
| --- | --- | --- |
| T1 | NON-SCI | stop, support, reports, magic, lower, want, please, functioning, political, week |
| T1 | SCI | health, url, study, research, climate, can, cancer, of, forever, promoted |
| T2 | CLAIM/REF | increase, more, sex, stop, leads, color, stronger, can, pain, people |
| T2 | CONTEXT | url, study, research, in, user, why, science, this, eurekamag, use |
| T3 | CLAIM | increase, people, cause, world, infection, stress, medical, men, women, coronavirus |
| T3 | REF | url, eurekamag, read, vitro, scientist, analysis, discuss, discover, article, quote |
| T3 | CONTEXT | science, support, implications, brexit, user, conference, wash, sciences, breaking, iteams |

- **T1** capte des thèmes et marqueurs documentaires (`health`, `study`, `research`, `climate`, `cancer`, `url`) ; **T2** distingue les marqueurs de source (`url`, `study`, `eurekamag`) des verbes de constat (`increase`, `leads`, `stronger`).
- **T3** montre trois signatures : constat et santé (CLAIM), sources et références (REF), institution/événement/science (CONTEXT).
- `url` est transversal : il aide à détecter SCI en T1, oriente vers CONTEXT en T2, et caractérise aussi REF en T3. Un terme n'est donc pas discriminant « en soi » : son rôle dépend de la tâche. Ces coefficients sont des **associations statistiques**, pas des relations causales.

CSV : `docs/results/top_features.csv` · Figures : `docs/screenshots/10-features-tache1.png` à `12-features-tache3.png`.

---

## Analyse des erreurs

| Tâche | Modèle analysé | Erreurs / test | Confusions |
| --- | --- | ---: | --- |
| T1 | SVM | 36 / 236 | 22 SCI → NON-SCI ; 14 NON-SCI → SCI |
| T2 | Naive Bayes | 17 / 75 | 10 CONTEXT → CLAIM/REF ; 7 CLAIM/REF → CONTEXT |
| T3 | SVM | 16 / 75 | 6 REF → CLAIM ; 4 REF → CONTEXT ; 2 CLAIM → REF ; 2 CONTEXT → REF ; 1 CLAIM → CONTEXT ; 1 CONTEXT → CLAIM |

- **T1** : le rappel SCI (0,735) est inférieur à la précision SCI (0,813). Les tweets scientifiques au vocabulaire peu typique ou mêlé à l'actualité sont manqués ; à l'inverse, des tweets de société contenant `support`, `project`, `leads`, `health`, `cancer` ou `url` sont prédits SCI.
- **T2** : la frontière lexicale est poreuse entre constats et contexte ; `CLAIM/REF` regroupe deux notions hétérogènes.
- **T3** : `REF` est la classe la plus difficile (rappel 0,375, F1 0,462) ; elle se confond avec CLAIM (référence formulée comme une assertion) et CONTEXT (ressemblance avec une mention de recherche).

Fichiers : `docs/results/erreurs_t1.csv`, `erreurs_t2.csv`, `erreurs_t3.csv`.

---

## Livrables

| Livrable | Fichier |
| --- | --- |
| Notebook exécuté (source de vérité) | [`scitweets_classification.ipynb`](scitweets_classification.ipynb) |
| Notebook en PDF | [`docs/scitweets_classification.pdf`](docs/scitweets_classification.pdf) |
| Rapport de projet (≤ 5 pages hors couverture/sommaire) | [`docs/RAPPORT_PROJET.pdf`](docs/RAPPORT_PROJET.pdf) |
| Documentation technique complète | [`docs/DOCUMENTATION_TECHNIQUE.md`](docs/DOCUMENTATION_TECHNIQUE.md) |
| Résultats CSV et rapports | [`docs/results/`](docs/results/) |
| Figures PNG | [`docs/screenshots/`](docs/screenshots/) |

---

## Installation et reproduction

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt

# Réexécuter le notebook en place (~50 s) : régénère sorties, figures et CSV
python scripts/executer_notebook.py

# Vérifier l'intégrité du dataset, des sorties et du notebook (75 contrôles)
python scripts/verifier_projet.py
```

Alternative Jupyter :

```bash
jupyter nbconvert --to notebook --execute --inplace scitweets_classification.ipynb
```

**Environnement de référence** : Python 3.13.14, numpy 2.2.6, pandas 2.2.3, scipy 1.15.3, scikit-learn 1.6.1, matplotlib 3.9.2, seaborn 0.13.2, nbformat 5.10.4, nbclient 0.10.2. Toutes les graines sont fixées à `42` ; les résultats sont reproductibles à versions de bibliothèques identiques.

---

## Structure du dépôt

```text
scitweets-classification-python/
├── LICENSE · README.md · README_EN.md · requirements.txt · .gitignore
├── tweet.csv                         # dataset brut inchangé
├── scitweets_classification.ipynb    # notebook exécuté (14 cellules de code, 12 figures)
├── docs/
│   ├── DOCUMENTATION_TECHNIQUE.md
│   ├── RAPPORT_PROJET.pdf
│   ├── scitweets_classification.pdf
│   ├── results/                      # 10 CSV + rapports_classification.txt
│   └── screenshots/                  # 13 PNG (01 à 12 + capture du notebook)
└── scripts/
    ├── verifier_projet.py            # 75 contrôles d'intégrité et de cohérence
    └── executer_notebook.py          # réexécution reproductible du notebook
```

---

## Limites et perspectives

- **Puissance statistique** : un seul découpage train/test ; 75 tweets de test en T2/T3 (16 REF, 7 CONTEXT en T3). Les conclusions sur ces deux tâches sont fragiles.
- **Représentation sac-de-mots** : TF-IDF ignore l'ordre, la négation, l'ironie et le sens des émojis ; les annotations `compoundclaim` et `ironic` ne sont pas exploitées comme variables.
- **Multi-label simplifié** : la règle de priorité CLAIM > REF > CONTEXT ramène chaque tweet à une seule classe et crée des frontières artificielles.
- **Perspectives** : validation croisée imbriquée répétée, intervalles bootstrap, test de McNemar, réglage des hyperparamètres, pondération des classes, plongements de mots ou modèle préentraîné, apprentissage multi-label conjoint.

---

## Références

- S. Hafid, S. Schellhammer, S. Bringay, K. Todorov, S. Dietze. *SciTweets — A Dataset and Annotation Framework for Detecting Scientific Online Discourse*. CIKM 2022, pp. 3988–3992.
- F. Pedregosa *et al.* *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011.

---

## Auteur et licence

- **Auteur** : RABENARIVO Erica
- **Contexte** : Projet académique — Master Informatique (Machine Learning), Université de Montpellier (2025–2026)
- **Licence** : [MIT](LICENSE) — Copyright (c) 2026 RABENARIVO Erica
- **Dataset** : SciTweets (Hafid *et al.*, 2022), distribué à des fins de recherche académique ; voir `tweet.csv`.

[🇬🇧 English version](README_EN.md)
