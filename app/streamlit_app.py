from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "xgboost_final.joblib")


@st.cache_data
def load_feature_columns():
    with open(MODELS_DIR / "feature_columns.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_thresholds():
    with open(MODELS_DIR / "thresholds.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_metadata():
    with open(MODELS_DIR / "model_metadata.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_test_data():
    return pd.read_csv(PROCESSED_DIR / "application_test_preprocessed.csv")


def extract_class1_shap_values(explainer, row):
    values = np.asarray(explainer.shap_values(row))
    if values.ndim == 3:
        return values[0, :, 1]
    if values.ndim == 2:
        return values[0]
    return values


def build_shap_chart(feature_names, shap_values, top_n=10):
    contributions = pd.DataFrame({
        "feature": feature_names,
        "shap": shap_values,
    })
    contributions["abs_shap"] = contributions["shap"].abs()
    top = contributions.sort_values("abs_shap", ascending=False).head(top_n)
    top = top.sort_values("shap")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = np.where(top["shap"].values >= 0, "#d62728", "#1f77b4")
    ax.barh(top["feature"], top["shap"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution SHAP")
    ax.set_title("Top contributions vers la probabilité de défaut")
    fig.tight_layout()
    return fig, top


st.set_page_config(
    page_title="CreditRisk-Analyzer",
    page_icon="🏦",
    layout="wide",
)

st.title("CreditRisk-Analyzer")
st.caption(
    "Score de défaut XGBoost avec politique de seuil configurable et explication SHAP."
)

model = load_model()
feature_columns = load_feature_columns()
thresholds = load_thresholds()
metadata = load_metadata()
test_data = load_test_data()

st.sidebar.header("Politique de décision")
policy = st.sidebar.selectbox(
    "Choisir une politique",
    options=[
        "standard_0_5",
        "balanced_f1",
        "cost_fn_5_fp_1",
    ],
    index=["standard_0_5", "balanced_f1", "cost_fn_5_fp_1"].index(
        thresholds["default"]
    ),
)
threshold = float(thresholds[policy])
st.sidebar.metric("Seuil utilisé", f"{threshold:.4f}")

policy_description = {
    "standard_0_5": "Règle standard : probabilité >= 0.5 -> défaut.",
    "balanced_f1": "Seuil F1 optimal choisi sur la validation.",
    "cost_fn_5_fp_1": "Seuil coût avec FN=5 et FP=1.",
}
st.sidebar.caption(policy_description[policy])

st.sidebar.header("Client")
selected_id = st.sidebar.selectbox(
    "SK_ID_CURR",
    test_data["SK_ID_CURR"].astype(int).tolist(),
)

base_row = test_data.loc[
    test_data["SK_ID_CURR"].astype(int) == selected_id
].iloc[0].copy()

st.sidebar.header("Variables ajustables")
st.sidebar.caption(
    "Les valeurs affichées sont les valeurs prétraitées utilisées par le modèle."
)

editable_features = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "CNT_CHILDREN",
    "CNT_FAM_MEMBERS",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]

edited_row = base_row.copy()
for feature in editable_features:
    if feature not in test_data.columns:
        continue
    current = float(base_row[feature])
    values = test_data[feature].dropna()
    minimum = float(values.min())
    maximum = float(values.max())
    if minimum == maximum:
        continue
    edited_row[feature] = st.sidebar.slider(
        feature,
        min_value=minimum,
        max_value=maximum,
        value=float(np.clip(current, minimum, maximum)),
        step=(maximum - minimum) / 1000,
    )

model_row = edited_row.drop(labels=["SK_ID_CURR"]).to_frame().T
model_row = model_row[feature_columns]

probability = float(model.predict_proba(model_row)[0, 1])
prediction = int(probability >= threshold)

col1, col2, col3 = st.columns(3)
col1.metric("Probabilité de défaut", f"{probability:.2%}")
col2.metric("Seuil", f"{threshold:.4f}")
col3.metric(
    "Décision",
    "Défaut" if prediction == 1 else "Bon client",
)

if prediction == 1:
    st.error("Le client est classé à risque selon la politique choisie.")
else:
    st.success("Le client est classé bon selon la politique choisie.")

st.subheader("Explication SHAP")
st.caption(
    "Les contributions rouges augmentent la probabilité de défaut. "
    "Les contributions bleues la diminuent."
)

with st.spinner("Calcul de l’explication SHAP..."):
    explainer = shap.TreeExplainer(model)
    shap_values = extract_class1_shap_values(explainer, model_row)
    fig, top = build_shap_chart(feature_columns, shap_values)
    st.pyplot(fig)

st.dataframe(
    top.sort_values("abs_shap", ascending=False)[["feature", "shap"]],
    use_container_width=True,
)

with st.expander("Informations du modèle"):
    st.json(metadata)
    st.write("Nombre de features :", len(feature_columns))
    st.write("Client sélectionné :", selected_id)

st.caption(
    "Cette application utilise une matrice prétraitée issue de application_test. "
    "Elle ne reçoit pas une ligne raw directement."
)
