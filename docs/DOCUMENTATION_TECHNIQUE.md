# Documentation technique — SciTweets

> Classification d'assertions X/Twitter selon leur rapport à la science  
> Auteur : **RABENARIVO Erica**  
> Contexte : Projet académique — Master Informatique (Machine Learning), Université de Montpellier (2025–2026)  
> Dépôt : `scitweets-classification-python`

Ce document décrit le jeu de données, le protocole expérimental, les choix méthodologiques, les résultats chiffrés, les fichiers produits et la procédure de reproduction. Le notebook `scitweets_classification.ipynb` reste la source de vérité : toutes les valeurs ci-dessous en sont issues.

---

## 1. Objectif et vue d'ensemble

Le jeu de données **SciTweets** (Hafid et al., CIKM 2022) contient des tweets annotés par des experts selon une hiérarchie liée au discours scientifique. Trois tâches de classification supervisée sont étudiées :

| Tâche | Cible | Univers | Classes |
| --- | --- | --- | --- |
| **T1** | SCI vs NON-SCI | 1 180 tweets | `NON-SCI`, `SCI` |
| **T2** | CLAIM/REF vs CONTEXT | 375 tweets SCI stricts | `CLAIM/REF`, `CONTEXT` |
| **T3** | CLAIM vs REF vs CONTEXT | 375 tweets SCI stricts | `CLAIM`, `REF`, `CONTEXT` |

Le projet compare cinq familles de modèles classiques sur une représentation TF-IDF : Naive Bayes multinomial, arbre de décision, Random Forest, SVM linéaire (`LinearSVC`) et KNN (k = 5). La métrique principale est le **F1 macro** (poids égal à chaque classe), l'**accuracy** servant de critère secondaire de départage.

Le travail met l'accent sur l'analyse : choix du prétraitement en validation croisée, comparaison des modèles, analyse des erreurs, études d'ablation sur le rééchantillonnage, sensibilité au filtrage des annotations incertaines et extraction des variables discriminantes (bonus).

---

## 2. Données

### 2.1 Fichier brut

- Fichier : `tweet.csv` (séparateur tabulation, encodage UTF-8), conservé **intact** dans le dépôt.
- Dimensions : **1 261 tweets × 20 colonnes**, aucune valeur manquante, aucune ligne strictement dupliquée, 1 texte dupliqué.
- Longueur des textes : médiane 126 caractères, moyenne 138,1, maximum 777.
- Colonnes annotées : `cat1_final_answer` (CLAIM), `cat2_final_answer` (REF), `cat3_final_answer` (CONTEXT), `compoundclaim_final_answer`, `ironic_final_answer` ; chaque label final vaut `0`, `0.5` (incertain) ou `1`.
- Les colonnes `cat1_mean_answer`, `cat2_mean_answer`, etc. contiennent les moyennes des annotateurs ; elles ne sont pas utilisées comme variables d'entrée.

### 2.2 Traitement des annotations incertaines et construction des cibles

1. Un tweet est **SCI** si `max(cat1, cat2, cat3) == 1`, **ambigu** si ce maximum vaut `0.5`, **NON-SCI** s'il vaut `0`. Les **81 tweets ambigus** (`max == 0.5`) sont exclus de la Tâche 1.
2. Un tweet SCI est **strictement labellisé** si aucune des trois sous-catégories ne vaut `0.5`. Les **40 tweets SCI comportant au moins un `0.5`** sont exclus des Tâches 2 et 3 du protocole principal.
3. Règles de cibles :
   - **T1** : `1` si SCI, `0` sinon ;
   - **T2** : `1` (CONTEXT) si `cat3 == 1`, `0` (CLAIM/REF) sinon ;
   - **T3** : `0` (CLAIM) si `cat1 == 1`, sinon `1` (REF) si `cat2 == 1`, sinon `2` (CONTEXT). La règle de priorité est donc **CLAIM > REF > CONTEXT**.

### 2.3 Effectifs retenus

| Étape | Effectif |
| --- | ---: |
| Tweets bruts | 1 261 |
| Tweets ambigus (max = 0,5) exclus de T1 | 81 |
| Tâche 1 — NON-SCI | 765 |
| Tâche 1 — SCI | 415 |
| **Tâche 1 — total retenu** | **1 180** |
| Tweets SCI avec au moins un 0,5 exclus de T2/T3 | 40 |
| **Tâches 2 et 3 — SCI strictement labellisés** | **375** |
| Tâche 2 — CLAIM/REF | 124 |
| Tâche 2 — CONTEXT | 251 |
| Tâche 3 — CLAIM | 263 |
| Tâche 3 — REF | 79 |
| Tâche 3 — CONTEXT | 33 |

### 2.4 Nettoyage textuel

Nettoyage volontairement léger, identique pour toutes les tâches :

1. remplacement des URL (`http...`) par le jeton `URL` ;
2. remplacement des mentions (`@...`) par le jeton `USER` ;
3. normalisation des espaces et suppression des espaces de début/fin ;
4. passage en minuscules.

La ponctuation, les hashtags, les émojis et les chiffres sont conservés : sur des tweets courts, ils peuvent porter une information de ton ou de contexte. Aucune lemmatisation ni suppression d'émojis n'est appliquée.

---

## 3. Protocole expérimental et prévention des fuites

- **Graine unique** : `RANDOM_STATE = 42` pour le découpage, la validation croisée, l'upsampling et les modèles aléatoires.
- **Découpage** : `train_test_split` stratifié, 80 % train / 20 % test, une seule fois par tâche.

| Tâche | Train | Test | Répartition train | Répartition test |
| --- | ---: | ---: | --- | --- |
| T1 | 944 | 236 | 612 NON-SCI / 332 SCI | 153 NON-SCI / 83 SCI |
| T2 | 300 | 75 | 99 CLAIM/REF / 201 CONTEXT | 25 CLAIM/REF / 50 CONTEXT |
| T3 | 300 | 75 | 211 CLAIM / 63 REF / 26 CONTEXT | 52 CLAIM / 16 REF / 7 CONTEXT |

- **TF-IDF** : `TfidfVectorizer(max_features=5000)`, ajusté **uniquement sur le train brut** (`fit_transform` sur le train avant tout rééchantillonnage), puis simple `transform` sur le test et sur les plis de validation.
- **Upsampling** : seules les classes minoritaires sont rééchantillonnées avec remplacement jusqu'à l'effectif de la classe majoritaire (`np.random.RandomState(42)`), uniquement sur le train. La classe majoritaire n'est jamais dupliquée ni sous-échantillonnée.
- **Validation croisée** : `RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)` soit 25 plis, **sur le train uniquement**. À chaque pli, le TF-IDF est réajusté sur le pli d'entraînement (aucune fuite). Le test n'intervient jamais dans les choix de prétraitement ou de modèle.
- **Sélection** : pour chaque tâche, tri décroissant par F1 macro moyen puis accuracy moyenne.
- **Évaluation finale** : les cinq modèles sont réentraînés sur tout le train (TF-IDF ajusté sur le train complet, puis upsampling) et évalués une seule fois sur le test.

---

## 4. Choix du prétraitement TF-IDF

Grille de 4 configurations (`max_features=5000`) évaluées par validation croisée 5×5 avec le SVM linéaire comme modèle de référence (upsampling dans chaque pli) :

- `1-grammes, sans stop words` : `ngram_range=(1, 1)`, `stop_words=None` ;
- `1-grammes, stop words EN retirés` : `ngram_range=(1, 1)`, `stop_words="english"` ;
- `1+2-grammes, sans stop words` : `ngram_range=(1, 2)`, `stop_words=None` ;
- `1+2-grammes, stop words EN retirés` : `ngram_range=(1, 2)`, `stop_words="english"`.

Résultats complets (`docs/results/cv_preprocessing.csv`) — F1 macro moyen ± écart-type sur 25 plis :

| Tâche | Configuration | F1 macro | Accuracy |
| --- | --- | ---: | ---: |
| T1 | **1-grammes, sans stop words** | **0,7591 ± 0,0277** | 0,7864 |
| T1 | 1-grammes, stop words EN retirés | 0,7557 ± 0,0276 | 0,7867 |
| T1 | 1+2-grammes, sans stop words | 0,7547 ± 0,0311 | 0,7826 |
| T1 | 1+2-grammes, stop words EN retirés | 0,7476 ± 0,0262 | 0,7786 |
| T2 | **1-grammes, sans stop words** | **0,6453 ± 0,0546** | 0,7387 |
| T2 | 1-grammes, stop words EN retirés | 0,6372 ± 0,0617 | 0,7367 |
| T2 | 1+2-grammes, sans stop words | 0,5801 ± 0,0511 | 0,7133 |
| T2 | 1+2-grammes, stop words EN retirés | 0,5771 ± 0,0707 | 0,7200 |
| T3 | **1-grammes, stop words EN retirés** | **0,5957 ± 0,0734** | 0,7747 |
| T3 | 1+2-grammes, stop words EN retirés | 0,5798 ± 0,0761 | 0,7673 |
| T3 | 1-grammes, sans stop words | 0,5710 ± 0,1032 | 0,7660 |
| T3 | 1+2-grammes, sans stop words | 0,5310 ± 0,1020 | 0,7513 |

**Configurations retenues** : `1-grammes, sans stop words` pour T1 et T2 ; `1-grammes, stop words EN retirés` pour T3. Les bigrammes n'apportent aucun gain (vocabulaire plus rare, tweets courts). Les stop words ne pénalisent pas T1/T2 mais leur retrait améliore nettement T3 (0,596 contre 0,571, écart-type réduit de 0,103 à 0,073).

---

## 5. Modèles et résultats

### 5.1 Configuration des modèles

| Modèle | Implémentation scikit-learn | Paramètres |
| --- | --- | --- |
| Naive Bayes | `MultinomialNB()` | lissage `alpha=1.0` (défaut) |
| Arbre de décision | `DecisionTreeClassifier(random_state=42)` | critère Gini, défauts |
| Random Forest | `RandomForestClassifier(random_state=42)` | 100 arbres, défauts |
| SVM | `LinearSVC(random_state=42)` | pénalité L2, `C=1.0` |
| KNN | `KNeighborsClassifier()` | `n_neighbors=5`, distance euclidienne |

### 5.2 Validation croisée répétée (5×5) sur le train

| Tâche | Classement par F1 macro moyen (écart-type) | Accuracy du premier |
| --- | --- | ---: |
| T1 | **SVM 0,7591 (0,0277)** ; Naive Bayes 0,7517 (0,0278) ; Random Forest 0,7067 (0,0315) ; Arbre de décision 0,6748 (0,0366) ; KNN 0,6582 (0,0333) | 0,7864 |
| T2 | **Arbre de décision 0,7235 (0,0695)** ; Random Forest 0,6895 (0,0703) ; Naive Bayes 0,6472 (0,0466) ; SVM 0,6453 (0,0546) ; KNN 0,5887 (0,0514) | 0,7707 |
| T3 | **SVM 0,5957 (0,0734)** ; Naive Bayes 0,5675 (0,0676) ; KNN 0,4867 (0,0679) ; Random Forest 0,4686 (0,0448) ; Arbre de décision 0,4425 (0,0603) | 0,7747 |

### 5.3 Évaluation finale sur le jeu de test

| Tâche | Modèle | Accuracy | Précision macro | Rappel macro | **F1 macro** | F1 par classe |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| T1 | **SVM** | 0,8475 | 0,8383 | 0,8217 | **0,8288** | NON-SCI 0,8854 ; SCI 0,7722 |
| T1 | Naive Bayes | 0,8220 | 0,8090 | 0,7938 | 0,8002 | NON-SCI 0,8662 ; SCI 0,7342 |
| T1 | Random Forest | 0,8263 | 0,8677 | 0,7613 | 0,7834 | NON-SCI 0,8798 ; SCI 0,6870 |
| T1 | KNN | 0,7119 | 0,6857 | 0,6896 | 0,6874 | NON-SCI 0,7748 ; SCI 0,6000 |
| T1 | Arbre de décision | 0,7246 | 0,6990 | 0,6691 | 0,6765 | NON-SCI 0,8012 ; SCI 0,5517 |
| T2 | **Naive Bayes** | 0,7733 | 0,7470 | 0,7600 | **0,7520** | CLAIM/REF 0,6792 ; CONTEXT 0,8247 |
| T2 | KNN | 0,7200 | 0,6999 | 0,7200 | 0,7029 | CLAIM/REF 0,6316 ; CONTEXT 0,7742 |
| T2 | Random Forest | 0,7600 | 0,7841 | 0,6600 | 0,6711 | CLAIM/REF 0,5000 ; CONTEXT 0,8421 |
| T2 | SVM | 0,7333 | 0,7028 | 0,6600 | 0,6693 | CLAIM/REF 0,5238 ; CONTEXT 0,8148 |
| T2 | Arbre de décision | 0,6800 | 0,6292 | 0,6100 | 0,6141 | CLAIM/REF 0,4545 ; CONTEXT 0,7736 |
| T3 | **SVM** | 0,7867 | 0,6398 | 0,6296 | **0,6230** | CLAIM 0,9074 ; REF 0,4615 ; CONTEXT 0,5000 |
| T3 | Naive Bayes | 0,6133 | 0,5546 | 0,6699 | 0,5281 | CLAIM 0,7586 ; REF 0,4138 ; CONTEXT 0,4118 |
| T3 | Arbre de décision | 0,6533 | 0,5006 | 0,4975 | 0,4973 | CLAIM 0,7843 ; REF 0,4000 ; CONTEXT 0,3077 |
| T3 | Random Forest | 0,6133 | 0,3586 | 0,3958 | 0,3712 | CLAIM 0,7723 ; REF 0,3415 ; CONTEXT 0,0000 |
| T3 | KNN | 0,4000 | 0,4358 | 0,4169 | 0,3488 | CLAIM 0,5479 ; REF 0,2917 ; CONTEXT 0,2069 |

### 5.4 Lecture des résultats

- **T1** : le SVM est premier en validation croisée comme sur le test ; il est le choix robuste. Naive Bayes est proche en CV mais recule sur le test. Random Forest illustre le piège de l'accuracy (0,826) avec un F1 SCI de seulement 0,687.
- **T2** : le classement est instable. L'Arbre de décision gagne en CV (0,724) mais chute à 0,614 sur le test, où Naive Bayes l'emporte (0,752). Avec 300 tweets d'entraînement et 75 de test (dont 25 CLAIM/REF), les écarts-types CV (~0,05–0,07) sont du même ordre que les écarts entre modèles : aucun gagnant ne peut être désigné de façon robuste.
- **T3** : le SVM est premier en CV et sur le test, mais l'accuracy (0,787) masque la difficulté sur REF (F1 0,462) et CONTEXT (F1 0,500) : la classe majoritaire CLAIM porte le score. Les effectifs de test (16 REF, 7 CONTEXT) rendent les estimations fragiles.

### 5.5 Matrices de confusion (jeu de test)

Figures : `docs/screenshots/05-matrices-confusion-tache1.png`, `06-matrices-confusion-tache2.png`, `07-matrices-confusion-tache3.png`.

---

## 6. Analyse des erreurs

Erreurs complètes exportées dans `docs/results/erreurs_t1.csv`, `erreurs_t2.csv`, `erreurs_t3.csv` (texte nettoyé, classe réelle, classe prédite).

| Tâche | Modèle analysé | Erreurs / test | Détail des confusions |
| --- | --- | ---: | --- |
| T1 | SVM | 36 / 236 | 22 SCI → NON-SCI ; 14 NON-SCI → SCI |
| T2 | Naive Bayes | 17 / 75 | 10 CONTEXT → CLAIM/REF ; 7 CLAIM/REF → CONTEXT |
| T3 | SVM | 16 / 75 | 6 REF → CLAIM ; 4 REF → CONTEXT ; 2 CLAIM → REF ; 2 CONTEXT → REF ; 1 CLAIM → CONTEXT ; 1 CONTEXT → CLAIM |

- **T1** : le rappel SCI (0,735) est inférieur à la précision SCI (0,813) ; le modèle manque des tweets scientifiques au vocabulaire peu typique ou mêlé à l'actualité, et sur-prédit SCI sur des tweets de société contenant des mots comme `support`, `project`, `leads`, `health`, `cancer` ou `url`.
- **T2** : les confusions sont quasi symétriques. Le regroupement `CLAIM/REF` mélange deux notions et la frontière lexicale est poreuse avec des tweets CONTEXT qui énoncent un résultat ou une comparaison.
- **T3** : REF est la classe la plus mal reconnue (rappel 0,375, F1 0,462). Elle se confond avec CLAIM lorsqu'une référence est formulée comme une assertion et avec CONTEXT lorsqu'elle ressemble à une mention de recherche ou de ressource. Une seule erreur sur CONTEXT déplace son F1 d'environ 0,07.

---

## 7. Études d'ablation

### 7.1 Effet du rééchantillonnage (`ablation_echantillonnage.csv`)

Trois stratégies comparées sur le test, à configuration TF-IDF et graine identiques : sans rééchantillonnage, upsampling (stratégie principale), poids de classes `class_weight="balanced"` (uniquement pour les modèles compatibles : Arbre de décision, Random Forest, SVM).

| Tâche | Modèle | Sans rééchantillonnage | Upsampling | Poids de classes |
| --- | --- | ---: | ---: | ---: |
| T1 | Naive Bayes | 0,6177 | 0,8002 | — |
| T1 | Arbre de décision | 0,6456 | 0,6765 | 0,6936 |
| T1 | Random Forest | 0,7185 | 0,7834 | 0,7952 |
| T1 | SVM | 0,8362 | 0,8288 | 0,8059 |
| T1 | KNN | 0,7196 | 0,6874 | — |
| T2 | Naive Bayes | 0,4806 | 0,7520 | — |
| T2 | Arbre de décision | 0,6514 | 0,6141 | 0,6324 |
| T2 | Random Forest | 0,6345 | 0,6711 | 0,6460 |
| T2 | SVM | 0,6711 | 0,6693 | 0,7024 |
| T2 | KNN | 0,6591 | 0,7029 | — |
| T3 | Naive Bayes | 0,2730 | 0,5281 | — |
| T3 | Arbre de décision | 0,3586 | 0,4973 | 0,3558 |
| T3 | Random Forest | 0,3610 | 0,3712 | 0,3551 |
| T3 | SVM | 0,5500 | 0,6230 | 0,6313 |
| T3 | KNN | 0,5244 | 0,3488 | — |

Enseignements : l'upsampling est décisif pour Naive Bayes (+0,18 à +0,27) et utile au SVM en T3, mais il dégrade KNN (doublons dans un espace creux) et certains arbres. Les poids de classes sont une alternative crédible pour Random Forest et l'Arbre de décision en T1, le SVM en T2/T3. Aucune stratégie n'est universellement optimale.

### 7.2 Sensibilité aux annotations incertaines (`sensibilite_labels.csv`)

Pour T2 et T3, le protocole est rejoué en conservant les 40 tweets SCI partiellement incertains (jeu **élargi** de 415 tweets, split stratifié de 332/83) contre le jeu **strict** de 375 tweets (split 300/75). Une sous-catégorie à 0,5 est alors traitée comme non positive (`!= 1`).

| Tâche | Modèle | Strict — 375 (F1 macro) | Élargi — 415 (F1 macro) |
| --- | --- | ---: | ---: |
| T2 | Naive Bayes | **0,7520** | **0,7594** |
| T2 | KNN | 0,7029 | 0,6227 |
| T2 | Random Forest | 0,6711 | 0,7069 |
| T2 | SVM | 0,6693 | 0,6813 |
| T2 | Arbre de décision | 0,6141 | 0,7255 |
| T3 | SVM | **0,6230** | 0,5007 |
| T3 | Naive Bayes | 0,5281 | **0,5779** |
| T3 | Arbre de décision | 0,4973 | 0,4758 |
| T3 | Random Forest | 0,3712 | 0,4347 |
| T3 | KNN | 0,3488 | 0,4205 |

En T2, Naive Bayes reste le meilleur dans les deux versions ; l'Arbre de décision progresse sur le jeu élargi, mais le test change aussi de composition (83 tweets) et l'attribution au seul label est impossible. En T3, le classement s'inverse (SVM en strict, Naive Bayes en élargi) : la conclusion sur cette tâche dépend du filtrage et reste fragile. Le jeu strict demeure méthodologiquement préférable (ne pas apprendre sur des labels incertains), au prix d'une puissance statistique plus faible.

---

## 8. Bonus : variables discriminantes

Méthode : un `LinearSVC(random_state=42)` est réentraîné sur le train de chaque tâche avec la configuration TF-IDF retenue et l'upsampling. Les coefficients de la frontière sont extraits :

- T1 et T2 (binaire) : coefficients positifs orientés vers la classe positive (`SCI`, `CONTEXT`), coefficients négatifs vers l'autre classe (tri décroissant de `-coef`).
- T3 (multi-classes) : `LinearSVC` utilise un schéma *un contre tous* ; les coefficients de chaque classe sont triés décroissants.
- Top 10 exporté dans `docs/results/top_features.csv` et figures `10-features-tache1.png`, `11-features-tache2.png`, `12-features-tache3.png`.

| Tâche | Classe | Top 10 (par coefficient décroissant) |
| --- | --- | --- |
| T1 | NON-SCI | stop, support, reports, magic, lower, want, please, functioning, political, week |
| T1 | SCI | health, url, study, research, climate, can, cancer, of, forever, promoted |
| T2 | CLAIM/REF | increase, more, sex, stop, leads, color, stronger, can, pain, people |
| T2 | CONTEXT | url, study, research, in, user, why, science, this, eurekamag, use |
| T3 | CLAIM | increase, people, cause, world, infection, stress, medical, men, women, coronavirus |
| T3 | REF | url, eurekamag, read, vitro, scientist, analysis, discuss, discover, article, quote |
| T3 | CONTEXT | science, support, implications, brexit, user, conference, wash, sciences, breaking, iteams |

**Interprétation.** En T1, les mots SCI sont des thèmes ou marqueurs documentaires (`health`, `url`, `study`, `research`, `climate`, `cancer`) ; les mots NON-SCI relèvent du quotidien, des demandes et du vocabulaire général (`stop`, `support`, `reports`, `please`). En T2, CONTEXT s'appuie sur les marqueurs de source et de recherche (`url`, `study`, `research`, `science`, `eurekamag`), tandis que CLAIM/REF est dominé par des verbes et adjectifs de constat ou de comparaison (`increase`, `more`, `leads`, `stronger`, `pain`). En T3, les trois classes ont des signatures distinctes : constat et santé pour CLAIM, sources et références pour REF, institution/événement/science pour CONTEXT. `url` est transversal : il aide à détecter SCI en T1 et oriente vers CONTEXT en T2, mais REF s'appuie aussi sur les sources en T3 — un même terme n'est donc pas discriminant « en soi », son rôle dépend de la tâche. Ces coefficients traduisent des **associations statistiques** apprises sur ce corpus, pas des relations causales.

---

## 9. Arborescence du dépôt

```text
scitweets-classification-python/
├── LICENSE
├── README.md
├── README_EN.md
├── requirements.txt
├── tweet.csv                         # dataset brut inchangé (1 261 × 20)
├── scitweets_classification.ipynb    # notebook exécuté (source de vérité)
├── docs/
│   ├── DOCUMENTATION_TECHNIQUE.md    # ce document
│   ├── RAPPORT_PROJET.pdf            # rapport de projet (≤ 5 pages hors couverture/sommaire)
│   ├── scitweets_classification.pdf  # export PDF du notebook exécuté
│   ├── results/                      # CSV et rapports exportés par le notebook
│   │   ├── cv_preprocessing.csv
│   │   ├── cv_modeles.csv
│   │   ├── resultats_test.csv
│   │   ├── rapports_classification.txt
│   │   ├── ablation_echantillonnage.csv
│   │   ├── sensibilite_labels.csv
│   │   ├── synthese_finale.csv
│   │   ├── top_features.csv
│   │   └── erreurs_t1.csv, erreurs_t2.csv, erreurs_t3.csv
│   └── screenshots/                  # 13 figures PNG (01 à 12 + capture d'exécution)
└── scripts/
    ├── verifier_projet.py            # contrôles d'intégrité et de cohérence
    └── executer_notebook.py          # réexécution du notebook en place
```

---

## 10. Reproduction

### 10.1 Environnement de référence

- Python 3.13.14
- numpy 2.2.6, pandas 2.2.3, scipy 1.15.3, scikit-learn 1.6.1, matplotlib 3.9.2, seaborn 0.13.2
- Pour l'exécution : nbformat 5.10.4, nbclient 0.10.2, ipykernel 6.29.5

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

### 10.2 Commandes

```bash
# 1. Réexécuter le notebook en place (sorties, figures et CSV régénérés)
python scripts/executer_notebook.py

# 2. Vérifier l'intégrité des données, la cohérence des résultats et le notebook
python scripts/verifier_projet.py
```

Alternative Jupyter :

```bash
jupyter nbconvert --to notebook --execute --inplace scitweets_classification.ipynb
```

Durée d'exécution observée : environ 50 secondes sur un ordinateur de bureau. La réexécution produit les mêmes valeurs (graines fixées) à versions de bibliothèques identiques.

### 10.3 Export PDF du notebook

Le PDF `docs/scitweets_classification.pdf` a été obtenu en convertissant le notebook exécuté en HTML (mise en forme A4, figures intégrées en base64) puis en l'imprimant avec Chrome en mode sans en-tête. Toute nouvelle exécution doit être suivie d'un nouvel export pour garder le PDF synchronisé avec le `.ipynb`.

---

## 11. Limites et perspectives

- **Puissance statistique** : un seul découpage train/test ; les tests T2 et T3 ne comptent que 75 tweets (16 REF, 7 CONTEXT en T3). Une erreur déplace fortement le F1 ; les classements T2/T3 ne sont pas robustes.
- **Représentation sac-de-mots** : TF-IDF ignore l'ordre, la négation, l'ironie et le sens des émojis. Les colonnes `compoundclaim` et `ironic` ne sont pas exploitées comme features.
- **Multi-label simplifié** : la règle de priorité CLAIM > REF > CONTEXT ramène chaque tweet à une seule classe et crée des frontières artificielles (notamment pour REF, classe « carrefour »).
- **Labels incertains** : le jeu strict de 375 tweets est plus rigoureux mais réduit les effectifs ; le jeu élargi inverse le classement de T3.
- **Perspectives** : validation croisée imbriquée répétée et intervalles bootstrap, tests statistiques appariés (McNemar), réglage des hyperparamètres (`C`, profondeur, `k`), pondération des classes, n-grammes de caractères, plongements de mots ou modèle préentraîné, apprentissage multi-label conjoint des trois sous-catégories.

---

## 12. Références

- S. Hafid, S. Schellhammer, S. Bringay, K. Todorov, S. Dietze. *SciTweets — A Dataset and Annotation Framework for Detecting Scientific Online Discourse*. CIKM 2022, pp. 3988–3992.
- F. Pedregosa et al. *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011.
