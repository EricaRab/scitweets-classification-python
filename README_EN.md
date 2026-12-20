[🇫🇷 Français](README.md) | **🇬🇧 English**

# SciTweets — Classifying X/Twitter assertions by their relation to science

> Machine Learning project applied to natural language processing: supervised classification of 1,261 expert-annotated tweets across three tasks — **SCI vs NON-SCI**, **CLAIM/REF vs CONTEXT**, and **CLAIM vs REF vs CONTEXT** — using **TF-IDF** features, **five classifiers** (Naive Bayes, decision tree, Random Forest, linear SVM, KNN), **repeated 5×5 cross-validation**, **minority-class upsampling**, and full **ablation studies**.

<p align="center">
  <img src="docs/screenshots/04-synthese-test.png" alt="Macro F1 of the five models on the test set for the three tasks" width="900">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Jupyter" src="https://img.shields.io/badge/Jupyter-executed%20notebook-F37626?logo=jupyter&logoColor=white">
  <img alt="Metric" src="https://img.shields.io/badge/metric-macro%20F1-2563eb">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
</p>

---

## Table of contents

- [Project context](#project-context)
- [Results at a glance](#results-at-a-glance)
- [Data and label construction](#data-and-label-construction)
- [Experimental protocol](#experimental-protocol)
- [Detailed results](#detailed-results)
- [Analyses: ablations and sensitivity](#analyses-ablations-and-sensitivity)
- [Bonus: discriminative features](#bonus-discriminative-features)
- [Error analysis](#error-analysis)
- [Deliverables](#deliverables)
- [Installation and reproduction](#installation-and-reproduction)
- [Repository structure](#repository-structure)
- [Limitations and perspectives](#limitations-and-perspectives)
- [References](#references)
- [Author and license](#author-and-license)

---

## Project context

The **SciTweets** dataset (Hafid *et al.*, CIKM 2022) contains 1,261 tweets annotated by experts according to the scientific discourse hierarchy. Three supervised classification tasks are studied:

| Task | Question | Scope | Classes |
| --- | --- | --- | --- |
| **Task 1** | Is the tweet scientific? | 1,180 tweets | `NON-SCI`, `SCI` |
| **Task 2** | Among scientific tweets, is it context or a claim/reference? | 375 strictly labelled SCI tweets | `CLAIM/REF`, `CONTEXT` |
| **Task 3** | Among scientific tweets, is it a claim, a reference or context? | 375 strictly labelled SCI tweets | `CLAIM`, `REF`, `CONTEXT` |

The project goes beyond fitting models: every choice (preprocessing, class imbalance handling, model selection) is justified through cross-validation on the training set, the test set is held out for a single final evaluation, and the reasons behind the observed performance are analysed (errors, ablations, feature coefficients).

---

## Results at a glance

**Model selection with repeated 5×5 cross-validation on the training set** (mean macro F1 ± standard deviation over 25 folds, with upsampling):

| Task | Best CV model | CV macro F1 | Selected preprocessing | Best test model | Test macro F1 | Test accuracy |
| --- | --- | ---: | --- | --- | ---: | ---: |
| Task 1 | **SVM** | 0.759 ± 0.028 | 1-grams, no stop words | **SVM** | **0.829** | 0.847 |
| Task 2 | **Decision tree** | 0.724 ± 0.070 | 1-grams, no stop words | **Naive Bayes** | **0.752** | 0.773 |
| Task 3 | **SVM** | 0.596 ± 0.073 | 1-grams, English stop words removed | **SVM** | **0.623** | 0.787 |

Key takeaways:

- **Task 1**: the linear SVM leads both in cross-validation and on the test set; it is the most robust choice of the project.
- **Task 2**: the cross-validation ranking (decision tree) is not confirmed on the test set (Naive Bayes). With 300 training tweets and 75 test tweets, no model clearly dominates.
- **Task 3**: the SVM ranks first in both evaluations, but its accuracy (0.787) hides poor performance on `REF` (F1 0.462) and `CONTEXT` (F1 0.500): the majority class `CLAIM` (52 of 75 test tweets) drives the score.
- **Metric**: macro F1 is essential. In Task 1, Random Forest reaches 0.826 accuracy with only 0.687 F1 on `SCI`.
- **Class imbalance**: upsampling is decisive for Naive Bayes (+0.18 to +0.27 macro F1) but can hurt KNN; class weights are a credible alternative for the SVM and tree models.

| TF-IDF preprocessing choice (5×5 CV) | Model comparison (5×5 CV) |
| :---: | :---: |
| ![Preprocessing choice](docs/screenshots/02-choix-pretraitement.png) | ![Cross-validation](docs/screenshots/03-validation-croisee.png) |
| **Label distribution** | **Confusion matrices (Task 3)** |
| ![Label distribution](docs/screenshots/01-repartition-donnees.png) | ![Task 3 confusion matrices](docs/screenshots/07-matrices-confusion-tache3.png) |

---

## Data and label construction

- **File**: `tweet.csv` (tab-separated, UTF-8), 1,261 rows × 20 columns, 0 missing values, 0 strictly duplicated rows, 1 duplicated text; median text length: 126 characters. The file is kept **unchanged**.
- **Final labels**: `cat1_final_answer` (CLAIM), `cat2_final_answer` (REF), `cat3_final_answer` (CONTEXT) take values `0`, `0.5` (uncertain) or `1`.
- **Task 1**: a tweet is SCI if the maximum of the three labels is 1, NON-SCI if it is 0. The **81 ambiguous tweets** (maximum 0.5) are excluded → **1,180 tweets** (765 NON-SCI, 415 SCI).
- **Tasks 2 and 3**: the **40 SCI tweets with at least one 0.5 sub-label** are also excluded from the main protocol → **375 strictly labelled tweets** (Task 2: 124 CLAIM/REF, 251 CONTEXT; Task 3: 263 CLAIM, 79 REF, 33 CONTEXT).
- **Task 2 targets**: `CONTEXT` if `cat3 == 1`, otherwise `CLAIM/REF`.
- **Task 3 targets**: priority `CLAIM > REF > CONTEXT` (`cat1 == 1` → CLAIM; otherwise `cat2 == 1` → REF; otherwise CONTEXT).
- **Light, identical cleaning everywhere**: URL → `URL`, mentions → `USER`, whitespace normalised, lowercasing; punctuation, hashtags and emojis are kept.

---

## Experimental protocol

1. **Stratified 80/20 split** (`random_state=42`): Task 1 → 944 train / 236 test; Tasks 2 and 3 → 300 train / 75 test.
2. **TF-IDF** (`max_features=5000`) fitted on the **raw training set**, before any resampling, then applied to test data. In each cross-validation fold, the vectorizer is refitted on the training fold only.
3. **Upsampling** of minority classes only (with replacement, `RandomState(42)`) up to the majority count, on the training set only; the majority class is never duplicated or undersampled.
4. **Preprocessing selection**: grid `(1,1)` vs `(1,2)` × stop words `None` vs `"english"`, assessed with repeated **5×5 cross-validation** (25 folds) using the linear SVM as reference. Result: `1-grams without stop-word removal` for Tasks 1 and 2, `1-grams with English stop words removed` for Task 3.
5. **Model comparison**: multinomial Naive Bayes, decision tree, Random Forest (100 trees), linear SVM, KNN (k = 5), always with repeated 5×5 cross-validation on the training set and upsampling inside each fold.
6. **Selection**: mean macro F1, then mean accuracy as tie-breaker. **The test set is used only once**, at the end, to evaluate the five models retrained on the full training set.
7. **Additional analyses**: sampling ablations (no resampling / upsampling / `class_weight="balanced"`), sensitivity to uncertain labels (375 vs 415 SCI tweets), error analysis, SVM coefficients for discriminative features.

---

## Detailed results

### Repeated 5×5 cross-validation (training set)

| Task | Model | Mean accuracy | Mean macro F1 ± std |
| --- | --- | ---: | ---: |
| Task 1 | **SVM** | **0.786** | **0.759 ± 0.028** |
| Task 1 | Naive Bayes | 0.767 | 0.752 ± 0.028 |
| Task 1 | Random Forest | 0.759 | 0.707 ± 0.032 |
| Task 1 | Decision tree | 0.705 | 0.675 ± 0.037 |
| Task 1 | KNN | 0.673 | 0.658 ± 0.033 |
| Task 2 | **Decision tree** | 0.771 | **0.724 ± 0.070** |
| Task 2 | Random Forest | 0.774 | 0.690 ± 0.070 |
| Task 2 | Naive Bayes | 0.683 | 0.647 ± 0.047 |
| Task 2 | SVM | 0.739 | 0.645 ± 0.055 |
| Task 2 | KNN | 0.623 | 0.589 ± 0.051 |
| Task 3 | **SVM** | **0.775** | **0.596 ± 0.073** |
| Task 3 | Naive Bayes | 0.683 | 0.568 ± 0.068 |
| Task 3 | KNN | 0.555 | 0.487 ± 0.068 |
| Task 3 | Random Forest | 0.705 | 0.469 ± 0.045 |
| Task 3 | Decision tree | 0.594 | 0.443 ± 0.060 |

### Final evaluation on the test set

| Task | Model | Accuracy | Macro precision | Macro recall | **Macro F1** | F1 by class |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Task 1 | **SVM** | 0.847 | 0.838 | 0.822 | **0.829** | NON-SCI 0.885; SCI 0.772 |
| Task 1 | Naive Bayes | 0.822 | 0.809 | 0.794 | 0.800 | NON-SCI 0.866; SCI 0.734 |
| Task 1 | Random Forest | 0.826 | 0.868 | 0.761 | 0.783 | NON-SCI 0.880; SCI 0.687 |
| Task 1 | KNN | 0.712 | 0.686 | 0.690 | 0.687 | NON-SCI 0.775; SCI 0.600 |
| Task 1 | Decision tree | 0.725 | 0.699 | 0.669 | 0.676 | NON-SCI 0.801; SCI 0.552 |
| Task 2 | **Naive Bayes** | 0.773 | 0.747 | 0.760 | **0.752** | CLAIM/REF 0.679; CONTEXT 0.825 |
| Task 2 | KNN | 0.720 | 0.700 | 0.720 | 0.703 | CLAIM/REF 0.632; CONTEXT 0.774 |
| Task 2 | Random Forest | 0.760 | 0.784 | 0.660 | 0.671 | CLAIM/REF 0.500; CONTEXT 0.842 |
| Task 2 | SVM | 0.733 | 0.703 | 0.660 | 0.669 | CLAIM/REF 0.524; CONTEXT 0.815 |
| Task 2 | Decision tree | 0.680 | 0.629 | 0.610 | 0.614 | CLAIM/REF 0.455; CONTEXT 0.774 |
| Task 3 | **SVM** | 0.787 | 0.640 | 0.630 | **0.623** | CLAIM 0.907; REF 0.462; CONTEXT 0.500 |
| Task 3 | Naive Bayes | 0.613 | 0.555 | 0.670 | 0.528 | CLAIM 0.759; REF 0.414; CONTEXT 0.412 |
| Task 3 | Decision tree | 0.653 | 0.501 | 0.497 | 0.497 | CLAIM 0.784; REF 0.400; CONTEXT 0.308 |
| Task 3 | Random Forest | 0.613 | 0.359 | 0.396 | 0.371 | CLAIM 0.772; REF 0.342; CONTEXT 0.000 |
| Task 3 | KNN | 0.400 | 0.436 | 0.417 | 0.349 | CLAIM 0.548; REF 0.292; CONTEXT 0.207 |

Full tables (precision, recall, F1 by class and support) are in `docs/results/rapports_classification.txt` and `docs/results/resultats_test.csv`.

---

## Analyses: ablations and sensitivity

### Effect of resampling (test macro F1)

| Task | Model | No resampling | Upsampling | Class weights |
| --- | --- | ---: | ---: | ---: |
| Task 1 | Naive Bayes | 0.618 | **0.800** | — |
| Task 1 | Decision tree | 0.646 | 0.677 | **0.694** |
| Task 1 | Random Forest | 0.719 | 0.783 | **0.795** |
| Task 1 | SVM | **0.836** | 0.829 | 0.806 |
| Task 1 | KNN | **0.720** | 0.687 | — |
| Task 2 | Naive Bayes | 0.481 | **0.752** | — |
| Task 2 | Decision tree | **0.651** | 0.614 | 0.632 |
| Task 2 | Random Forest | 0.635 | **0.671** | 0.646 |
| Task 2 | SVM | 0.671 | 0.669 | **0.702** |
| Task 2 | KNN | 0.659 | **0.703** | — |
| Task 3 | Naive Bayes | 0.273 | **0.528** | — |
| Task 3 | Decision tree | 0.359 | **0.497** | 0.356 |
| Task 3 | Random Forest | 0.361 | 0.371 | 0.355 |
| Task 3 | SVM | 0.550 | 0.623 | **0.631** |
| Task 3 | KNN | **0.524** | 0.349 | — |

- **Naive Bayes** heavily depends on resampling (+0.18 to +0.27 macro F1): without it, it underestimates minority classes.
- **KNN** is hurt by upsampling (Task 1: 0.720 → 0.687; Task 3: 0.524 → 0.349): duplicated examples create identical neighbours in a sparse TF-IDF space.
- **Class weights** are a credible alternative for the SVM (Tasks 2, 3), Random Forest and the decision tree (Task 1).

Figure: `docs/screenshots/08-ablation-echantillonnage.png`.

### Sensitivity to uncertain labels (Tasks 2 and 3)

| Task | Model | Strict — 375 | Enlarged — 415 |
| --- | --- | ---: | ---: |
| Task 2 | Naive Bayes | **0.752** | **0.759** |
| Task 2 | KNN | 0.703 | 0.623 |
| Task 2 | Random Forest | 0.671 | 0.707 |
| Task 2 | SVM | 0.669 | 0.681 |
| Task 2 | Decision tree | 0.614 | 0.726 |
| Task 3 | SVM | **0.623** | 0.501 |
| Task 3 | Naive Bayes | 0.528 | **0.578** |
| Task 3 | Decision tree | 0.497 | 0.476 |
| Task 3 | Random Forest | 0.371 | 0.435 |
| Task 3 | KNN | 0.349 | 0.421 |

In Task 2, Naive Bayes remains the best model in both versions. In Task 3, the ranking flips (SVM on the strict set, Naive Bayes on the enlarged set): the conclusion depends on label filtering and remains fragile. The strict set is methodologically preferable (no training on uncertain labels), at the cost of smaller sample sizes.

Figure: `docs/screenshots/09-sensibilite-labels.png`.

---

## Bonus: discriminative features

A linear SVM is retrained per task (selected configuration + upsampling) and the highest positive coefficients of each class are extracted (top 10):

| Task | Class | Top 10 |
| --- | --- | --- |
| Task 1 | NON-SCI | stop, support, reports, magic, lower, want, please, functioning, political, week |
| Task 1 | SCI | health, url, study, research, climate, can, cancer, of, forever, promoted |
| Task 2 | CLAIM/REF | increase, more, sex, stop, leads, color, stronger, can, pain, people |
| Task 2 | CONTEXT | url, study, research, in, user, why, science, this, eurekamag, use |
| Task 3 | CLAIM | increase, people, cause, world, infection, stress, medical, men, women, coronavirus |
| Task 3 | REF | url, eurekamag, read, vitro, scientist, analysis, discuss, discover, article, quote |
| Task 3 | CONTEXT | science, support, implications, brexit, user, conference, wash, sciences, breaking, iteams |

- **Task 1** captures scientific topics and documentary markers (`health`, `study`, `research`, `climate`, `cancer`, `url`); **Task 2** separates source markers (`url`, `study`, `eurekamag`) from assertive verbs (`increase`, `leads`, `stronger`).
- **Task 3** reveals three signatures: assertions and health (CLAIM), sources and references (REF), institutions/events/science (CONTEXT).
- `url` is cross-cutting: it helps detect SCI in Task 1, points to CONTEXT in Task 2, and also characterises REF in Task 3. A term is therefore not discriminative "in itself": its role depends on the task. These coefficients are **statistical associations**, not causal relationships.

CSV: `docs/results/top_features.csv` · Figures: `docs/screenshots/10-features-tache1.png` to `12-features-tache3.png`.

---

## Error analysis

| Task | Analysed model | Errors / test | Confusions |
| --- | --- | ---: | --- |
| Task 1 | SVM | 36 / 236 | 22 SCI → NON-SCI; 14 NON-SCI → SCI |
| Task 2 | Naive Bayes | 17 / 75 | 10 CONTEXT → CLAIM/REF; 7 CLAIM/REF → CONTEXT |
| Task 3 | SVM | 16 / 75 | 6 REF → CLAIM; 4 REF → CONTEXT; 2 CLAIM → REF; 2 CONTEXT → REF; 1 CLAIM → CONTEXT; 1 CONTEXT → CLAIM |

- **Task 1**: SCI recall (0.735) is lower than SCI precision (0.813). Scientific tweets with atypical vocabulary or mixed with news are missed; conversely, general-interest tweets containing `support`, `project`, `leads`, `health`, `cancer` or `url` are predicted SCI.
- **Task 2**: the lexical boundary between claims and context is porous; `CLAIM/REF` merges two heterogeneous notions.
- **Task 3**: `REF` is the hardest class (recall 0.375, F1 0.462); it is confused with CLAIM (reference phrased as an assertion) and CONTEXT (resembling a research mention).

Files: `docs/results/erreurs_t1.csv`, `erreurs_t2.csv`, `erreurs_t3.csv`.

---

## Deliverables

| Deliverable | File |
| --- | --- |
| Executed notebook (source of truth) | [`scitweets_classification.ipynb`](scitweets_classification.ipynb) |
| Notebook PDF | [`docs/scitweets_classification.pdf`](docs/scitweets_classification.pdf) |
| Project report (≤ 5 pages excluding cover/table of contents) | [`docs/RAPPORT_PROJET.pdf`](docs/RAPPORT_PROJET.pdf) |
| Full technical documentation (French) | [`docs/DOCUMENTATION_TECHNIQUE.md`](docs/DOCUMENTATION_TECHNIQUE.md) |
| CSV results and reports | [`docs/results/`](docs/results/) |
| PNG figures | [`docs/screenshots/`](docs/screenshots/) |

---

## Installation and reproduction

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Re-execute the notebook in place (~50 s): regenerates outputs, figures and CSV
python scripts/executer_notebook.py

# Check dataset integrity, outputs and notebook (75 checks)
python scripts/verifier_projet.py
```

Alternative with Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace scitweets_classification.ipynb
```

**Reference environment**: Python 3.13.14, numpy 2.2.6, pandas 2.2.3, scipy 1.15.3, scikit-learn 1.6.1, matplotlib 3.9.2, seaborn 0.13.2, nbformat 5.10.4, nbclient 0.10.2. All random seeds are fixed to `42`; results are reproducible with identical library versions.

---

## Repository structure

```text
scitweets-classification-python/
├── LICENSE · README.md · README_EN.md · requirements.txt · .gitignore
├── tweet.csv                         # unchanged raw dataset
├── scitweets_classification.ipynb    # executed notebook (14 code cells, 12 figures)
├── docs/
│   ├── DOCUMENTATION_TECHNIQUE.md
│   ├── RAPPORT_PROJET.pdf
│   ├── scitweets_classification.pdf
│   ├── results/                      # 10 CSV + rapports_classification.txt
│   └── screenshots/                  # 13 PNG (01 to 12 + notebook screenshot)
└── scripts/
    ├── verifier_projet.py            # 75 integrity and consistency checks
    └── executer_notebook.py          # reproducible re-execution of the notebook
```

---

## Limitations and perspectives

- **Statistical power**: a single train/test split; 75 test tweets in Tasks 2 and 3 (16 REF, 7 CONTEXT in Task 3). Conclusions on these two tasks are fragile.
- **Bag-of-words representation**: TF-IDF ignores word order, negation, irony and emoji semantics; `compoundclaim` and `ironic` annotations are not used as features.
- **Simplified multi-label setting**: the priority rule CLAIM > REF > CONTEXT maps each tweet to a single class and creates artificial boundaries.
- **Perspectives**: repeated nested cross-validation, bootstrap confidence intervals, McNemar test, hyperparameter tuning, class weighting, word embeddings or pretrained models, joint multi-label learning.

## References

- S. Hafid, S. Schellhammer, S. Bringay, K. Todorov, S. Dietze. *SciTweets — A Dataset and Annotation Framework for Detecting Scientific Online Discourse*. CIKM 2022, pp. 3988–3992.
- F. Pedregosa *et al.* *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011.

---

## Author and license

- **Author**: RABENARIVO Erica
- **Context**: Academic project — Master's in Computer Science (Machine Learning), University of Montpellier (2025–2026)
- **License**: [MIT](LICENSE) — Copyright (c) 2026 RABENARIVO Erica
- **Dataset**: SciTweets (Hafid *et al.*, 2022), distributed for academic research purposes; see `tweet.csv`.

[🇫🇷 French version](README.md)
