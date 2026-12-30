# CreditRisk-Analyzer

CreditRisk-Analyzer est un projet de Machine Learning pour prédire le risque de défaut de remboursement sur le dataset Home Credit Default Risk.

Le projet suit une approche de classification binaire :

```text
TARGET = 0 -> client considéré comme remboursant
TARGET = 1 -> client considéré comme faisant défaut
```

## Etat actuel du projet

- EDA réalisée dans `01_exploration.ipynb`.
- Preprocessing orchestré dans `02_pre_processing.ipynb`.
- Modélisation réalisée dans `03_modelisation.ipynb`.
- Modèle final choisi : XGBoost.
- Validation finale sur une séparation 80 % / 20 % stratifiée.
- Cross-validation 5 folds sur `train_fold`.
- Soumission Kaggle générée : `data/processed/submission_xgboost.csv`.
- Modèle final sauvegardé : `models/xgboost_final.joblib`.
- Colonnes, seuils et metadata sauvegardés dans `models/`.

## Dataset

Le projet utilise les fichiers principaux Home Credit :

```text
application_train.csv : 307511 lignes, 122 colonnes
application_test.csv  : 48744 lignes, 121 colonnes
```

La cible est fortement déséquilibrée :

```text
TARGET = 0 : 91.927 %
TARGET = 1 : 8.073 %
```

Les tables auxiliaires `bureau`, `previous_application`, `installments`, `POS_CASH` et `credit_card_balance` sont présentes dans le workspace, mais elles ne sont pas utilisées dans le modèle actuel.

## Workflow

### 1. Exploration

`notebooks/01_exploration.ipynb` contient :

- analyse de forme ;
- doublons et unicité ;
- types de variables ;
- valeurs manquantes ;
- distribution de la cible ;
- distributions numériques ;
- catégories rares ;
- relations cible/features ;
- corrélations ;
- sentinelles ;
- décisions EDA.

### 2. Preprocessing

`notebooks/02_pre_processing.ipynb` charge les données brutes, crée un split stratifié 80 % / 20 %, puis appelle la fonction locale `run_preprocessing()`.

Ordre du preprocessing :

```text
imputation
 -> traitement des outliers
 -> décisions AVG/MEDI/MODE
 -> suppression quasi constante
 -> RobustScaler
 -> encodage catégoriel
```

Traitements principaux :

- `DAYS_EMPLOYED=365243` -> NaN + flag `DAYS_EMPLOYED_NA`.
- `CODE_GENDER=XNA` -> NaN puis `"Missing"`.
- `OWN_CAR_AGE` :
  - pas de voiture -> 0 ;
  - voiture avec âge manquant -> médiane des clients possédant une voiture dans le train.
- `AMT_REQ_CREDIT_BUREAU_*` -> NaN remplacé par 0 + indicator global.
- `EXT_SOURCE_1` -> médiane + indicator `_MISSING`.
- autres numériques -> médiane du train.
- catégorielles -> `"Missing"`.
- `CNT_FAM_MEMBERS` -> clip à 10.
- `CNT_CHILDREN` -> clip à 10.
- `OWN_CAR_AGE` -> clip à 60.
- montants et compteurs sociaux -> clip au quantile 99.9 % du train.
- familles `_AVG/_MEDI/_MODE` -> garder `_AVG`, supprimer `_MEDI/_MODE` appariées.
- colonnes `_MODE` uniques/catégorielles conservées.
- variables quasi constantes supprimées.
- `RobustScaler` fit uniquement sur train.
- encodage fit uniquement sur train.

### 3. Modélisation

`notebooks/03_modelisation.ipynb` charge les CSV prétraités, reconstruit X/y, puis compare :

- DummyClassifier ;
- LogisticRegression ;
- RandomForest ;
- LightGBM ;
- XGBoost.

La baseline Dummy prédit toujours la classe majoritaire.

## Cross-validation

La CV utilise `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sur `train_fold`.

Résultats moyens :

| Modèle | ROC-AUC moyen | PR-AUC moyen | ROC-AUC std | PR-AUC std |
|---|---:|---:|---:|---:|
| XGBoost | 0.755628 | 0.240564 | 0.000711 | 0.004750 |
| LightGBM | 0.754314 | 0.238669 | 0.001095 | 0.004238 |
| LogisticRegression | 0.747580 | 0.224407 | 0.002647 | 0.005287 |
| RandomForest | 0.743200 | 0.217088 | 0.002064 | 0.004134 |

XGBoost gagne tous les folds PR-AUC, mais la différence avec LightGBM est très faible :

```text
XGBoost PR-AUC - LightGBM PR-AUC = 0.001895
```

XGBoost est choisi comme modèle principal.

## Validation finale XGBoost

XGBoost est entraîné sur tout `train_fold`, puis évalué sur `validation_fold`.

```text
ROC-AUC validation : 0.7604496678917336
PR-AUC validation  : 0.2509680630873797
```

### Seuil standard 0.5

```text
TN = 41899
FP = 14639
FN = 1785
TP = 3180
```

Résultat :

```text
precision classe 1 : 0.1785
recall classe 1    : 0.6405
F1 classe 1        : 0.2791
accuracy           : 0.73
```

### Seuil F1 optimal

```text
seuil = 0.6700925230979919
F1    = 0.31679636835230757
```

```text
TN = 51121
FP = 5417
FN = 3011
TP = 1954
```

Résultat :

```text
precision classe 1 : 0.265
recall classe 1    : 0.3936
F1 classe 1        : 0.3168
accuracy           : 0.86
```

Le seuil 0.5 détecte plus de défauts.

Le seuil F1 0.6701 refuse moins de bons clients mais manque plus de défauts.

## Politique de seuil

Le modèle XGBoost est unique. Les seuils représentent différentes politiques de décision.

`models/thresholds.json` contient :

```json
{
  "standard_0_5": 0.5,
  "balanced_f1": 0.6700925230979919,
  "cost_fn_5_fp_1": 0.67,
  "default": "balanced_f1"
}
```

Interprétation :

- `standard_0_5` : règle standard, recall défaut élevé.
- `balanced_f1` : seuil F1 optimal sur la validation.
- `cost_fn_5_fp_1` : seuil coût avec `FN=5`, `FP=1`.
- `default` : politique utilisée par défaut.

Le seuil coût 0.67 vient d’une grille de seuils sur la validation avec :

```text
coût FN = 5
coût FP = 1
```

Ce rapport de coût est une hypothèse métier, pas une valeur bancaire réelle.

## Modèle sauvegardé

Le dossier `models/` contient :

```text
xgboost_final.joblib
feature_columns.json
thresholds.json
model_metadata.json
```

Le modèle final est entraîné sur tout `application_train_preprocessed.csv`.

Le modèle attend une matrice de 215 features déjà prétraitées.

`feature_columns.json` contient l’ordre exact des colonnes.

Le modèle ne reçoit pas directement une ligne brute de `application_test.csv`.

Pour une application Streamlit avec données brutes, il faut sauvegarder et réutiliser le preprocessing fitted :

- médianes d’imputation ;
- médiane `OWN_CAR_AGE` ;
- bornes quantiles ;
- RobustScaler ;
- encoders catégoriels ;
- colonnes one-hot finales.

## Soumission Kaggle

`data/processed/submission_xgboost.csv` contient :

```text
48744 lignes
SK_ID_CURR
TARGET
```

`TARGET` contient les probabilités XGBoost.

Sortie observée :

```text
minimum probabilité : 0.0022557375
maximum probabilité : 0.95465547
```

Avec le seuil F1 0.6700925230979919 :

```text
classés 0 : 42688
classés 1 : 6056
```

La soumission Kaggle utilise les probabilités, pas les prédictions 0/1.

## Application Streamlit

L’application est dans :

```text
app/streamlit_app.py
```

Elle charge :

- `models/xgboost_final.joblib`
- `models/feature_columns.json`
- `models/thresholds.json`
- `models/model_metadata.json`
- `data/processed/application_test_preprocessed.csv`

Fonctionnalités :

- sélection d’un client `SK_ID_CURR` ;
- choix de politique de seuil ;
- ajustement de variables prétraitées clés ;
- prédiction XGBoost ;
- décision accepter/refuser ;
- explication SHAP des contributions ;
- affichage des metadata du modèle.

L’application utilise une matrice prétraitée issue de `application_test.csv`.

Elle ne reçoit pas encore une ligne raw directement. Pour une application avec données raw, il faudra sauvegarder le preprocessing fitted.

Lancer l’application :

```bash
streamlit run app/streamlit_app.py
```

## Structure du projet

```text
CreditRisk-Analyzer/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── models/
│   ├── xgboost_final.joblib
│   ├── feature_columns.json
│   ├── thresholds.json
│   └── model_metadata.json
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_pre_processing.ipynb
│   ├── 03_modelisation.ipynb
│   └── notes.md
├── src/
│   ├── __init__.py
│   └── features_processing.py
├── .gitignore
└── README.md
```

## Installation

Créer un environnement Python puis installer les dépendances principales :

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost lightgbm joblib matplotlib seaborn
```

Pour Streamlit et SHAP :

```bash
pip install streamlit shap
```

Ou installer tout depuis le manifest :

```bash
pip install -r requirements.txt
```

Le projet utilise actuellement Python 3.13 dans le `.venv`.

## Exécution

1. Exécuter `notebooks/01_exploration.ipynb`.
2. Exécuter `notebooks/02_pre_processing.ipynb`.
3. Exécuter `notebooks/03_modelisation.ipynb`.
4. Comparer les modèles.
5. Exécuter la section XGBoost final.
6. Charger `submission_xgboost.csv` pour Kaggle.
7. Lancer `streamlit run app/streamlit_app.py`.

## Charger le modèle

```python
import json
import joblib

model = joblib.load("../models/xgboost_final.joblib")

with open("../models/feature_columns.json", encoding="utf-8") as f:
    feature_columns = json.load(f)

with open("../models/thresholds.json", encoding="utf-8") as f:
    thresholds = json.load(f)

threshold = thresholds["balanced_f1"]
```

Le DataFrame fourni au modèle doit contenir exactement les colonnes de `feature_columns.json`, dans le même ordre.

## Limites actuelles

- Pas de feature engineering métier dans le modèle actuel.
- Pas de calibration des probabilités.
- Pas de test final indépendant avec labels.
- `application_test.csv` est unlabeled.
- Le preprocessing fitted n’est pas encore sauvegardé sous forme de pipeline complet.
- Le modèle attend une matrice prétraitée, pas une ligne raw.
- Les coûts métier sont hypothétiques.
- La CV 5 folds compare ROC-AUC/PR-AUC, pas les seuils.
- Le seuil F1 est choisi sur la validation 20 %.
- La validation a été utilisée plusieurs fois pour analyser les modèles et les seuils.

## Prochaines améliorations

- Ajouter feature engineering métier.
- Sauvegarder le preprocessing fitted.
- Ajouter calibration des probabilités.
- Tester plusieurs coûts métier.
- Ajouter une validation finale indépendante.
- Ajouter preprocessing fitted pour l’application raw.
- Ajouter `train.py`.
