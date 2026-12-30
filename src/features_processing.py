from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, RobustScaler
import numpy as np
import pandas as pd
from typing import overload

class FeaturesProcessing:

    def __init__(self) -> None:
        pass

    
    @staticmethod
    # Suppression de la colonne ID
    def remove_id_col(df):
        return df.drop('SK_ID_CURR', axis=1)


    @staticmethod
    # Traitement des sentinelles
    def sentinel_processing(df):
        df = df.copy()
        # DAYS_EMPLOYED COLUMN
        # 1. Creation d'un indicateur binaire avant le remplacement de la valeur
        df['DAYS_EMPLOYED_NA'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)

        # 2.Remplacer la valeur sentinelle par NaN afin de ne pas polluer les calculs.
        df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)

        # CODE_GENDER COLUMN
        df['CODE_GENDER'] = df['CODE_GENDER'].replace('XNA', np.nan)

        return df

    
    @staticmethod
    # Remplacer les catégories très peu fréquentes par une catégorie générique
    def regroup_rare_categories(df, threshold=1.0):
        df = df.copy()
        categorical_cols = df.select_dtypes(include=["object", "str"]).columns
        # Colonnes à EXCLURE du regroupement (traitement spécifique)
        EXCLUDE_FROM_REGROUP = [
            'CODE_GENDER',          # XNA → NaN (sentinel)
            'NAME_EDUCATION_TYPE',  # ordinale, Academic degree à garder
            'NAME_FAMILY_STATUS',   # Unknown = info, pas à fusionner
            'NAME_INCOME_TYPE',     # Unemployed/Student/... = signal fort, à garder
            'OCCUPATION_TYPE',      # IT/HR = signal différent, à garder (optionnel)
            'EMERGENCYSTATE_MODE',  # binaire, Yes = modalité légitime
        ]

        cat_cols_to_regroup = [col for col in categorical_cols if col not in EXCLUDE_FROM_REGROUP]

        for col in cat_cols_to_regroup:
            # Calcul du pourcentage pour chaque catégorie
            values_percentage = (df[col].value_counts() / len(df)) * 100

            # Ne récupérer que les NOMS (.index) des catégories < 1 %
            rare_categories = values_percentage[values_percentage < threshold].index

            # Remplacer directement dans df par « Other »
            df[col] = df[col].replace(rare_categories, "Other")

        return df


    @staticmethod
    # Supprimer les variables présentant une très faible variation
    @overload
    def remove_useless_features(
        df: pd.DataFrame,
        test: None = None,
        null_threshold: float = 0.90,
        discrete_threshold: float = 0.995,
        float_var_threshold: float = 0.01,
    ) -> pd.DataFrame:
        ...

    @staticmethod
    @overload
    def remove_useless_features(
        df: pd.DataFrame,
        test: pd.DataFrame,
        null_threshold: float = 0.90,
        discrete_threshold: float = 0.995,
        float_var_threshold: float = 0.01,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...

    @staticmethod
    def remove_useless_features(
        df,
        test=None,
        null_threshold=0.90,
        discrete_threshold=0.995,
        float_var_threshold=0.01,
    ):
        df_clean = df.copy()
        test_clean = test.copy() if test is not None else None

        # TARGET est exclu de toute analyse de suppression.
        features = [col for col in df_clean.columns if col != "TARGET"]

        # 1. Colonnes présentant un nombre excessif de valeurs manquantes (> 90 % de NaN) sur l'ENSEMBLE du jeu de données
        too_many_nulls = [
            col for col in features if df_clean[col].isnull().mean() > null_threshold
        ]

        # Nous supprimons d’ores et déjà ces colonnes vides afin d’éviter que `MinMaxScaler` ne provoque une erreur par la suite.
        remaining_features = [col for col in features if col not in too_many_nulls]

        # 2. Colonnes discrètes quasi constantes (object, string, integer) (> 99.5%)
        discrete_cols = (
            df_clean[remaining_features]
            .select_dtypes(include=["object", "string", "integer"])
            .columns
        )
        quasi_const_discrete = [
            col
            for col in discrete_cols
            if not df_clean[col].dropna().empty and
            df_clean[col].value_counts(normalize=True).iloc[0] > discrete_threshold
        ]

        # 3. Colonnes continues (nombres à virgule flottante) présentant une variance proche de zéro (< 0,001 après mise à l’échelle)
        float_cols = df_clean[remaining_features].select_dtypes(include="floating")
        quasi_const_floats = []

        if not float_cols.empty:
            scaler = MinMaxScaler()
            scaled_floats = scaler.fit_transform(float_cols)

            selector = VarianceThreshold(threshold=float_var_threshold)
            selector.fit(scaled_floats)

            quasi_const_floats = float_cols.columns[~selector.get_support()].tolist()

        # 4. Fusion et suppression
        cols_to_drop = list(
            set(too_many_nulls + quasi_const_discrete + quasi_const_floats)
        )

        print(f"--- Résumé du nettoyage ---")
        print(f"• Trop de NaN (> {null_threshold*100:.0f}%) : {len(too_many_nulls)}")
        print(f"• Discretes, quasi-constantes : {len(quasi_const_discrete)}")
        print(f"• Continues quasi-constantes : {len(quasi_const_floats)}")
        print(f"Nombre total de colonnes supprimées : {len(cols_to_drop)}")
        print("Liste :", cols_to_drop)

        df_clean = df_clean.drop(columns=cols_to_drop)
        if test_clean is not None:
            missing_from_test = [
                col for col in cols_to_drop if col not in test_clean.columns
            ]
            if missing_from_test:
                raise ValueError(
                    "Les colonnes suivantes sont absentes du test : "
                    + ", ".join(missing_from_test)
                )
            test_clean = test_clean.drop(columns=cols_to_drop)
            return df_clean, test_clean
        return df_clean

    @staticmethod
    @overload
    def features_decisions(
        train: pd.DataFrame,
        test: None = None,
    ) -> pd.DataFrame:
        ...

    @staticmethod
    @overload
    def features_decisions(
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...

    @staticmethod
    def features_decisions(train, test=None):
        """
        Applique les décisions EDA :
        - garde AVG et supprime MEDI/MODE pour les familles numériques appariées.
        - conserve les colonnes MODE uniques/catégorielles sans équivalent AVG.
        """
        train = train.copy()
        test = test.copy() if test is not None else None

        avg_cols = [
            col for col in train.columns
            if col.endswith("_AVG")
        ]
        redundant_cols = []
        for avg_col in avg_cols:
            base = avg_col[:-4]
            medi_col = f"{base}_MEDI"
            mode_col = f"{base}_MODE"
            if medi_col in train.columns and mode_col in train.columns:
                redundant_cols.extend([medi_col, mode_col])

        if test is not None:
            missing_from_test = [
                col for col in redundant_cols if col not in test.columns
            ]
            if missing_from_test:
                raise ValueError(
                    "Les colonnes suivantes sont absentes du test : "
                    + ", ".join(missing_from_test)
                )

        train = train.drop(columns=redundant_cols)
        if test is not None:
            test = test.drop(columns=redundant_cols)

        if test is not None:
            return train, test
        return train

    @staticmethod
    @overload
    def features_outliers(
        train: pd.DataFrame,
        test: None = None,
    ) -> pd.DataFrame:
        ...

    @staticmethod
    @overload
    def features_outliers(
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...

    @staticmethod
    def features_outliers(train, test=None):
        """
        Traite les outliers avec des règles métier et des quantiles du train.
        - Les clips quantiles sont fit uniquement sur train.
        - Le test utilise les bornes calculées sur train.
        """
        train = train.copy()
        test = test.copy() if test is not None else None

        upper_clips = {
            "CNT_FAM_MEMBERS": 10,
            "CNT_CHILDREN": 10,
            "OWN_CAR_AGE": 60,
        }
        quantile_cols = [
            "AMT_INCOME_TOTAL",
            "AMT_CREDIT",
            "AMT_ANNUITY",
            "AMT_GOODS_PRICE",
            "OBS_30_CNT_SOCIAL_CIRCLE",
            "OBS_60_CNT_SOCIAL_CIRCLE",
            "DEF_30_CNT_SOCIAL_CIRCLE",
            "DEF_60_CNT_SOCIAL_CIRCLE",
        ]

        for col, upper in upper_clips.items():
            if col in train.columns:
                train[col] = train[col].clip(upper=upper)
                if test is not None:
                    if col not in test.columns:
                        raise ValueError(f"{col} est absent du test.")
                    test[col] = test[col].clip(upper=upper)

        for col in quantile_cols:
            if col not in train.columns:
                continue
            upper = train[col].quantile(0.999)
            if pd.isna(upper):
                raise ValueError(
                    f"Impossible de calculer le quantile 99.9 % de {col}."
                )
            train[col] = train[col].clip(upper=upper)
            if test is not None:
                if col not in test.columns:
                    raise ValueError(f"{col} est absent du test.")
                test[col] = test[col].clip(upper=upper)

        if test is not None:
            return train, test
        return train


    @staticmethod
    @overload
    def features_encoding(
        train: pd.DataFrame,
        test: None = None,
    ) -> pd.DataFrame:
        ...

    @staticmethod
    @overload
    def features_encoding(
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...

    @staticmethod
    def features_encoding(train, test=None):
        """
        Encode les variables catégorielles.
        - Fit sur train uniquement (évite la fuite).
        - Retourne train encodé (+ test encodé si fourni).
        """
        train = train.copy()
        test  = test.copy() if test is not None else None

        # 1. Identifier les catégorielles
        cat_cols = train.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        # 2. Colonnes constantes → drop
        constant_cols = [c for c in cat_cols if train[c].nunique() <= 1]
        cat_cols = [c for c in cat_cols if c not in constant_cols]
        if constant_cols:
            print(f"Drop colonnes constantes : {constant_cols}")
            train = train.drop(columns=constant_cols)
            if test is not None:
                test = test.drop(columns=constant_cols)

        # 3. Séparer binaires / ordinales / nominales
        binary_cols  = [c for c in cat_cols if train[c].nunique() <= 2]
        ordinal_cols = ['NAME_EDUCATION_TYPE'] if 'NAME_EDUCATION_TYPE' in cat_cols else []
        nominal_cols = [c for c in cat_cols if c not in binary_cols + ordinal_cols]

        # 4. Binaires → mapping manuel 0/1 (aucun ordre imposé)
        for col in binary_cols:
            mapping = {cat: i for i, cat in enumerate(sorted(train[col].dropna().unique()))}
            train[col] = train[col].map(mapping).astype('float')
            if test is not None:
                test[col] = test[col].map(mapping).astype('float')

        # 5. Ordinales → OrdinalEncoder avec ordre explicite
        if ordinal_cols:
            education_order = [
                'Lower secondary',
                'Secondary / secondary special',
                'Incomplete higher',
                'Higher education',
                'Academic degree',
            ]
            ord_enc = OrdinalEncoder(
                categories=[education_order],
                handle_unknown='use_encoded_value',
                unknown_value=-1,
            )
            train[ordinal_cols] = ord_enc.fit_transform(train[ordinal_cols])
            if test is not None:
                test[ordinal_cols] = ord_enc.transform(test[ordinal_cols])

        # 6. Nominales → OneHotEncoder + concat
        if nominal_cols:
            ohe = OneHotEncoder(
                sparse_output=False,
                handle_unknown='ignore',
                drop='first',
            )
            ohe.fit(train[nominal_cols])
            feature_names = ohe.get_feature_names_out(nominal_cols).tolist()

            def _apply_ohe(df):
                arr = ohe.transform(df[nominal_cols])
                encoded = pd.DataFrame(
                    np.asarray(arr, dtype=float),
                    columns=feature_names,
                    index=df.index,
                )
                return pd.concat([df.drop(columns=nominal_cols), encoded], axis=1)

            train = _apply_ohe(train)
            if test is not None:
                test = _apply_ohe(test)

        if test is not None:
            return train, test
        return train

    @staticmethod
    @overload
    def features_imputation(
        train: pd.DataFrame,
        test: None = None,
    ) -> pd.DataFrame:
        ...

    @staticmethod
    @overload
    def features_imputation(
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...

    @staticmethod
    def features_imputation(train, test=None):
        """
        Impute les valeurs manquantes avec des règles métier et statistiques.
        - Fit uniquement sur train (évite la fuite de données).
        - Retourne train imputé (+ test imputé si fourni).
        - Applique aussi les sentinelles DAYS_EMPLOYED / CODE_GENDER.
        """
        train = train.copy()
        test = test.copy() if test is not None else None

        train = FeaturesProcessing.sentinel_processing(train)
        if test is not None:
            test = FeaturesProcessing.sentinel_processing(test)

        required_test_cols = [
            col for col in train.columns if col != "TARGET"
        ]
        if test is not None:
            missing_from_test = [
                col for col in required_test_cols if col not in test.columns
            ]
            if missing_from_test:
                raise ValueError(
                    "Les colonnes suivantes sont absentes du test : "
                    + ", ".join(missing_from_test)
                )

        amr_cols = [
            col
            for col in train.columns
            if col.startswith("AMT_REQ_CREDIT_BUREAU_")
        ]
        if amr_cols:
            indicator = "AMT_REQ_CREDIT_BUREAU_MISSING_ANY"
            train[indicator] = train[amr_cols].isna().any(axis=1).astype(int)
            if test is not None:
                test[indicator] = test[amr_cols].isna().any(axis=1).astype(int)

        if "EXT_SOURCE_1" in train.columns:
            indicator = "EXT_SOURCE_1_MISSING"
            train[indicator] = train["EXT_SOURCE_1"].isna().astype(int)
            if test is not None:
                test[indicator] = test["EXT_SOURCE_1"].isna().astype(int)

        numeric_cols = train.select_dtypes(include="number").columns.tolist()
        excluded_numeric = {
            "SK_ID_CURR",
            "TARGET",
            "OWN_CAR_AGE",
            "DAYS_EMPLOYED",
            *amr_cols,
        }
        numeric_to_indicate = [
            col
            for col in numeric_cols
            if col not in excluded_numeric
            and train[col].isna().any()
            and train[col].isna().mean() > 0.01
        ]
        for col in numeric_to_indicate:
            indicator = f"{col}_MISSING"
            train[indicator] = train[col].isna().astype(int)
            if test is not None:
                test[indicator] = test[col].isna().astype(int)

        if "OWN_CAR_AGE" in train.columns:
            if "FLAG_OWN_CAR" not in train.columns:
                raise ValueError(
                    "FLAG_OWN_CAR est requis pour traiter OWN_CAR_AGE."
                )

            car_age_median = train.loc[
                (train["FLAG_OWN_CAR"] == "Y")
                & train["OWN_CAR_AGE"].notna(),
                "OWN_CAR_AGE",
            ].median()
            if pd.isna(car_age_median):
                raise ValueError(
                    "Impossible de calculer la médiane de OWN_CAR_AGE "
                    "pour les clients possédant une voiture."
                )

            for df in ([train] + ([test] if test is not None else [])):
                no_car = df["FLAG_OWN_CAR"] == "N"
                df.loc[no_car, "OWN_CAR_AGE"] = 0

                missing_age = df["OWN_CAR_AGE"].isna()
                df.loc[missing_age, "OWN_CAR_AGE"] = car_age_median

        for col in amr_cols:
            train[col] = train[col].fillna(0)
            if test is not None:
                test[col] = test[col].fillna(0)

        numeric_medians = {}
        numeric_to_impute = [
            col
            for col in numeric_cols
            if col not in excluded_numeric
            and col not in {"SK_ID_CURR", "TARGET"}
        ]
        numeric_to_impute.extend(["DAYS_EMPLOYED"])
        numeric_to_impute = list(dict.fromkeys(numeric_to_impute))

        for col in numeric_to_impute:
            if col not in train.columns:
                continue
            median = train[col].median()
            if pd.isna(median):
                raise ValueError(
                    f"Impossible d'imputer {col} : toutes les valeurs "
                    "du train sont manquantes."
                )
            numeric_medians[col] = median
            train[col] = train[col].fillna(median)
            if test is not None:
                test[col] = test[col].fillna(median)

        categorical_cols = train.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()
        for col in categorical_cols:
            train[col] = train[col].fillna("Missing")
            if test is not None:
                test[col] = test[col].fillna("Missing")

        if test is not None:
            return train, test
        return train

    @staticmethod
    @overload
    def features_normalisation(
        train: pd.DataFrame,
        test: None = None,
    ) -> pd.DataFrame:
        ...

    @staticmethod
    @overload
    def features_normalisation(
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...

    @staticmethod
    def features_normalisation(train, test=None):
        """
        Normalise les variables numériques non binaires avec RobustScaler.
        - Fit uniquement sur train (évite la fuite de données).
        - Retourne train normalisé (+ test normalisé si fourni).
        - Les flags, one-hot, variables ordinales et TARGET restent inchangés.
        """
        train = train.copy()
        test = test.copy() if test is not None else None

        excluded_cols = {
            "SK_ID_CURR",
            "TARGET",
            "NAME_EDUCATION_TYPE",
            "REGION_RATING_CLIENT",
            "REGION_RATING_CLIENT_W_CITY",
            "HOUR_APPR_PROCESS_START",
        }

        numeric_cols = train.select_dtypes(include="number").columns.tolist()
        numeric_cols = [col for col in numeric_cols if col not in excluded_cols]

        binary_cols = [
            col
            for col in numeric_cols
            if train[col].dropna().nunique() <= 2
        ]
        scale_cols = [col for col in numeric_cols if col not in binary_cols]

        if not scale_cols:
            if test is not None:
                return train, test
            return train

        missing_from_test = (
            [col for col in scale_cols if col not in test.columns]
            if test is not None
            else []
        )
        if missing_from_test:
            raise ValueError(
                "Les colonnes suivantes sont absentes du test : "
                + ", ".join(missing_from_test)
            )

        scaler = RobustScaler(
            with_centering=True,
            with_scaling=True,
            quantile_range=(25.0, 75.0),
        )
        scaler.fit(train[scale_cols])

        train_scaled = pd.DataFrame(
            scaler.transform(train[scale_cols]),
            columns=scale_cols,
            index=train.index,
        )
        train[scale_cols] = train_scaled
        if test is not None:
            test_scaled = pd.DataFrame(
                scaler.transform(test[scale_cols]),
                columns=scale_cols,
                index=test.index,
            )
            test[scale_cols] = test_scaled

        if test is not None:
            return train, test
        return train

        