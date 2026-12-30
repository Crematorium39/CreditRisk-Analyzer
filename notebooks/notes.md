# Exploratory Data Analysis
## Objectif
- Comprendre du mieux possible nos données
- Developper une première strategie de modélisation

## Checklist de base
### Analyse de la forme :
- **Target**: TARGET
- **Lignes et colonnes**: 307511 lignes et 122 colonnes
- **Types de variables** :
    - Le dataset contient plusieurs variables normalisées.
        - REGION_POPULATION_RELATIVE
        - Index 44 - 91
    - Types : float(65), int(41), str(16)
    - Nous avons plus de variables quantitatives que qualitatives. Cela ne cause pas de problème dans le cas d'une classification
- **Valeurs manquantes** :
    - Il y'a assez de valeurs manquantes surtout dans les colonnes du milieu du dataset.
    - Groupe home : Identification d'un groupe de variables qui representent les informations sur les maisons et appartements des clients. Toutes ces variables sont des valeurs statistiques normalisées. %NaN --> 40% à 70%. Ce groupe contient des variables continues et certaines categorielles.
    - OWN_CAR_AGE avec plus de 65% de NaN. C'est une variable assez isolée. **DECISION : conserver. FLAG_OWN_CAR=N → OWN_CAR_AGE=0. FLAG_OWN_CAR=Y + âge manquant → médiane des âges des clients possédant une voiture dans le train. Pas de missing indicator dédié, car FLAG_OWN_CAR conserve déjà la distinction principale.**
    - OCCUPATION_TYPE avec 31% de NaN
    - EXT_SOURCE_1 avec 56% de NaN
    - AMT_REQ* avec exactement 13% de NaN. Ce sont les nombres de requettes de renseignement sur les clients un temps donné avant la demande (1h, 1mois, 3mois, 1an etc.)
- **Unicite du dataset** : Les ID sont uniques et les lignes aussi.

### Analyse de fond :
- **Visualisation de la target** :
C'est un dataset très désequilibré. 92% de clients clean et 8% de clients a problème.
- **Signification des variables** :
    - Un groupe de variables normalisées(Indices d'appartements).
    - Variables continues non standardisées pour la plupart. Valeurs majoritairement positives.
    - Variables qualitatives : categoriels normalisés(0, 1), categoriels standards(Y/N, chaines_char, etc.) très diversifiés.
- **Variances des features**
    - certaines variables ne varient pas ou très faiblement. **DECISION : Supprimer les variables continues dont le coefiscient de variation est inferieur à 0.01 et supprimer les discètes une valeur reprensente plus de 99%**
    - d'autres contiennent des outliers qui font exploser le coeficient de variation.
- **Relations target/variables** :
    - target / home : Corrélation linéaire brute faible (|r| < 0.05). ***À réévaluer après agrégation (mean/sum par client) et avec un modèle non linéaire (feature importance).***
    - target / categoriel : Certaines valeurs varient mais ne s'eloignent pas trop de la normale.
        - Sexe et target : Environ 6% des femmes ne remboursent pas et 10% des hommes.
    
- **Analyse des correlations** :
    - On remarque 3 groupes principaux de variables numeriques : les MODE, AVG et MEDI. Elles sont fortement correlées entre elles mais cela est trompeur parce qu'elles messurent toutes la meme choses mais sous differentes formes. **DECISION : pour les 14 familles numériques appariées, garder _AVG uniquement et supprimer _MEDI/_MODE. Les taux de NaN sont égaux entre les trois familles et les corrélations sont entre 0.96 et 0.998. Conserver les colonnes _MODE uniques/catégorielles sans équivalent _AVG/_MEDI : FONDKAPREMONT_MODE, HOUSETYPE_MODE, TOTALAREA_MODE, WALLSMATERIAL_MODE, EMERGENCYSTATE_MODE.**
    - La correlation entre les variables FLAG_EMP_PHONE et CNT_FAM_MEMBERS qui sont independantes resultent de la presence d'outliers au niveau de CNT_FAM_MEMBERS. Il faudra prendre une decision de leur traitement. **DECISION : Faux positif (outliers). Garder les deux. Clipper CNT_FAM_MEMBERS à 10.**

- **Sentinelles du dataset** :
    - L'analyse montre la presence de valeurs sentinelles dans la colonne DAYS_EMPLOYED qui reprensente le temps d'anciennete(retraites etc.) **DECISION : Remplacer 365243 par NaN + flag DAYS_EMPLOYED_NA. Imputation médiane du train ensuite.**

- **Décisions de prétraitement finalisées** :
    - Imputation numérique : médiane du train, sauf règles métier.
    - Imputation catégorielle : `"Missing"`.
    - `EXT_SOURCE_1` : médiane du train + indicator `EXT_SOURCE_1_MISSING`.
    - `AMT_REQ_CREDIT_BUREAU_*` : NaN → 0 + indicator global `AMT_REQ_CREDIT_BUREAU_MISSING_ANY`.
    - `OWN_CAR_AGE` : règle métier décrite ci-dessus.
    - `CNT_FAM_MEMBERS` : clip à 10.
    - Variables quasi constantes : suppression avec `remove_useless_features()`, décisions apprises sur le train puis appliquées au test.
    - Corrélations fortes des familles maison : suppression `_MEDI`/`_MODE` appariées avec `features_decisions()`.
    