from __future__ import annotations

import pathlib
import re
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import auc, mean_absolute_error, mean_squared_error, r2_score, roc_curve
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

import streamlit as st

warnings.filterwarnings("ignore")

TRAIT_NAMES = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Emotional_Stability"]
TARGET_COL = "Happiness in life"

# Human readable names for cluster archetypes
CLUSTER_LABELS = {
    0: "Cluster 0: Vibrant Socializers (High Extraversion & Agreeableness)",
    1: "Cluster 1: Analytical Thinkers (High Conscientiousness, Low Extraversion)",
    2: "Cluster 2: Sensitive Introspectives (Lower Emotional Stability)",
    3: "Cluster 3: Balanced Pragmatists (Moderate across all Big 5 traits)",
}


def find_project_root() -> pathlib.Path:
    """Find root directory containing responses_data.csv."""
    current = pathlib.Path(__file__).resolve().parent
    if (current / "responses_data.csv").exists():
        return current
    if (current.parent / "responses_data.csv").exists():
        return current.parent
    return current


@st.cache_data(show_spinner=False)
def load_and_preprocess_data(csv_path: str | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Load responses_data.csv, clean data, impute missing values, and engineer Big Five traits.
    Returns: (df_raw_cleaned, df_model, likert_cols, personality_block)
    """
    if csv_path is None:
        csv_path = str(find_project_root() / "responses_data.csv")

    df = pd.read_csv(csv_path)

    # Standardize column names
    df.columns = [str(c).strip() for c in df.columns]
    df.columns = [re.sub(r"\s+", " ", c) for c in df.columns]

    if "ID" not in df.columns:
        df["ID"] = np.arange(len(df))

    # Remove duplicate rows
    df = df.drop_duplicates().copy()

    # Numeric coercion for standard demographic columns
    for col in ["Age", "Height", "Weight", "Number of siblings"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalize categorical columns
    cat_cols_to_clean = [
        "Gender", "Education", "Smoking", "Alcohol", "Village - town",
        "House - block of flats", "Left - right handed", "Punctuality", "Lying", "Internet usage"
    ]
    for col in cat_cols_to_clean:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().str.lower()

    # Outlier corrections
    if "Height" in df.columns:
        df.loc[(df["Height"] < 120) | (df["Height"] > 230), "Height"] = np.nan
    if "Weight" in df.columns:
        df.loc[(df["Weight"] < 35) | (df["Weight"] > 200), "Weight"] = np.nan
    if "Age" in df.columns:
        df.loc[(df["Age"] < 14) | (df["Age"] > 60), "Age"] = np.nan

    # Age Binning
    if "Age" in df.columns:
        df["age_bin"] = pd.cut(df["Age"], bins=[0, 18, 24, 30, 40, 60], labels=["<=18", "19-24", "25-30", "31-40", "41-60"])

    # Fill Height/Weight by Gender & age_bin group mean
    if "Gender" in df.columns and "Age" in df.columns:
        if df["Gender"].isna().any():
            df["Gender"] = df["Gender"].fillna(df["Gender"].mode().iloc[0])

        for val_col in ["Height", "Weight"]:
            if val_col in df.columns:
                g_mean = df.groupby(["Gender", "age_bin"])[val_col].transform("mean")
                global_mean = df[val_col].mean()
                df[val_col] = df[val_col].fillna(g_mean).fillna(global_mean)

    # Detect Likert scale columns (1-5 rating)
    likert_cols: List[str] = []
    for c in df.columns:
        if c in ["ID", "Age", "Height", "Weight", "Number of siblings", "age_bin"]:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].dropna()
            if len(s) > 0 and ((s >= 1) & (s <= 5)).mean() >= 0.95:
                likert_cols.append(c)

    for c in likert_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").clip(1, 5)

    # Fill categorical missing values with mode
    str_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if "age_bin" in str_cols:
        str_cols.remove("age_bin")
    for c in str_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode().iloc[0])

    # KNN Imputation for numeric columns
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    num_cols_for_impute = [c for c in num_cols if c != "ID"]

    imputer = KNNImputer(n_neighbors=25, weights="distance")
    df[num_cols_for_impute] = imputer.fit_transform(df[num_cols_for_impute])

    for c in likert_cols:
        df[c] = np.round(df[c]).astype(int)

    # Feature Engineering: PCA for Big Five traits
    cols = list(df.columns)
    personality_block = cols[76:133] if len(cols) > 133 else cols[50:100]
    personality_block = [c for c in personality_block if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    if len(personality_block) >= 10:
        scaler_traits = StandardScaler()
        Z = scaler_traits.fit_transform(df[personality_block].values)
        pca = PCA(n_components=5, random_state=42)
        traits = pca.fit_transform(Z)
        for i, name in enumerate(TRAIT_NAMES):
            df[name] = traits[:, i]
    else:
        for name in TRAIT_NAMES:
            df[name] = 0.0

    # Consistency & Index Metrics
    df["Likert_Mean"] = df[likert_cols].mean(axis=1)
    df["Likert_Var"] = df[likert_cols].var(axis=1)
    df["Likert_Consistency"] = 1.0 / (1.0 + df["Likert_Var"])
    df["Introversion_Extroversion_Index"] = df["Extraversion"]

    if "Height" in df.columns and "Weight" in df.columns:
        df["BMI"] = df["Weight"] / ((df["Height"] / 100.0) ** 2)

    # One-hot encoding for model dataframe
    low_card_cols: List[str] = []
    cat_all = str_cols + (["age_bin"] if "age_bin" in df.columns else [])
    for c in cat_all:
        if c in df.columns and df[c].nunique(dropna=True) <= 20:
            low_card_cols.append(c)

    df_model = df.copy()
    if low_card_cols:
        df_model = pd.get_dummies(df_model, columns=low_card_cols, drop_first=True)

    return df, df_model, likert_cols, personality_block


@st.cache_resource(show_spinner=False)
def train_clustering_and_models(_df_model: pd.DataFrame) -> Dict[str, Any]:
    """
    Run KMeans clustering, train regression models, classification models,
    and extract metrics & feature importances.
    """
    df_model = _df_model.copy()

    # 1. Clustering
    cluster_features = [c for c in TRAIT_NAMES + ["Likert_Mean", "Likert_Consistency"] if c in df_model.columns]
    X_cluster = df_model[cluster_features].values
    scaler_cluster = StandardScaler()
    X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_cluster_scaled)

    # PCA 3D projection for clustering visualizer
    pca_3d = PCA(n_components=3, random_state=42)
    pca_3d_coords = pca_3d.fit_transform(X_cluster_scaled)

    df_model["Personality_Cluster"] = cluster_labels
    df_model["PCA1"] = pca_3d_coords[:, 0]
    df_model["PCA2"] = pca_3d_coords[:, 1]
    df_model["PCA3"] = pca_3d_coords[:, 2]

    # 2. Regression for Happiness
    base_inputs = TRAIT_NAMES + ["Age", "Height", "Weight", "BMI", "Likert_Mean", "Likert_Consistency"]
    base_inputs = [c for c in base_inputs if c in df_model.columns]

    demo_cols = [c for c in df_model.columns if any(c.startswith(prefix) for prefix in [
        "Gender_", "Education_", "Smoking_", "Alcohol_", "Village - town_", "House - block of flats_", "age_bin_"
    ])]
    input_cols = list(dict.fromkeys(base_inputs + demo_cols))

    X = df_model[input_cols].copy()
    y = df_model[TARGET_COL].astype(float)

    # Train / Test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    scaler_reg = StandardScaler()
    X_train_scaled = scaler_reg.fit_transform(X_train)
    X_test_scaled = scaler_reg.transform(X_test)

    reg_models_spec = [
        ("LinearRegression", LinearRegression(), True),
        ("KNNRegressor", KNeighborsRegressor(n_neighbors=15), True),
        ("RandomForest", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1), False),
        ("XGBoost", XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, random_state=42
        ), False),
    ]

    reg_results = []
    trained_reg_models = {}

    for name, model, needs_scaled in reg_models_spec:
        if needs_scaled:
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        reg_results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        trained_reg_models[name] = (model, needs_scaled)

    reg_df = pd.DataFrame(reg_results).sort_values("MAE")
    best_reg_name = reg_df.iloc[0]["Model"]

    # 3. Feature Importance (XGBoost & RandomForest)
    rf_model = trained_reg_models["RandomForest"][0]
    xgb_model = trained_reg_models["XGBoost"][0]

    fi_df = pd.DataFrame({
        "Feature": input_cols,
        "RandomForest": rf_model.feature_importances_,
        "XGBoost": xgb_model.feature_importances_,
    }).sort_values("XGBoost", ascending=False)

    # 4. Classification for High Happiness (>=4)
    y_bin = (df_model[TARGET_COL] >= 4).astype(int)
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_bin, test_size=0.25, random_state=42, stratify=y_bin
    )

    clf_models = [
        ("RandomForestClassifier", RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)),
        ("XGBoostClassifier", XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss"
        )),
    ]

    roc_data = {}
    best_auc = -1.0
    best_clf_name = ""

    for cname, clf in clf_models:
        clf.fit(X_train_c, y_train_c)
        prob = clf.predict_proba(X_test_c)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_c, prob)
        roc_auc = float(auc(fpr, tpr))
        roc_data[cname] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}
        if roc_auc > best_auc:
            best_auc = roc_auc
            best_clf_name = cname

    return {
        "df_model": df_model,
        "kmeans": kmeans,
        "scaler_cluster": scaler_cluster,
        "cluster_features": cluster_features,
        "pca_3d": pca_3d,
        "reg_results_df": reg_df,
        "trained_reg_models": trained_reg_models,
        "scaler_reg": scaler_reg,
        "input_cols": input_cols,
        "best_reg_name": best_reg_name,
        "feature_importances": fi_df,
        "roc_data": roc_data,
        "best_clf_name": best_clf_name,
        "best_auc": best_auc,
        "X_test": X_test,
        "y_test": y_test,
    }


def recommend_top_interests(
    df_raw: pd.DataFrame,
    df_model: pd.DataFrame,
    person_traits: Dict[str, float],
    top_k: int = 5
) -> List[Tuple[str, float]]:
    """
    Recommend top interests based on nearest neighbors in Big Five trait space.
    """
    all_cols = list(df_raw.columns)
    interest_cols = all_cols[31:63] if len(all_cols) > 63 else all_cols[20:45]
    interest_cols = [c for c in interest_cols if c in df_raw.columns and pd.api.types.is_numeric_dtype(df_raw[c])]

    if not interest_cols:
        return []

    traits_mat = df_model[TRAIT_NAMES].values
    user_vec = np.array([person_traits.get(t, 0.0) for t in TRAIT_NAMES])

    # Euclidean distance in 5D trait space
    distances = np.sqrt(((traits_mat - user_vec) ** 2).sum(axis=1))
    nn_indices = np.argsort(distances)[:50]

    mean_ratings = df_raw.iloc[nn_indices][interest_cols].mean().sort_values(ascending=False)
    top_items = mean_ratings.head(top_k)

    return [(item, round(float(score), 2)) for item, score in top_items.items()]


def predict_custom_user(
    user_inputs: Dict[str, Any],
    artifacts: Dict[str, Any],
    model_name: str = "best"
) -> Tuple[float, int, str]:
    """
    Predict happiness score & cluster assignment for user input dict.
    Returns: (predicted_happiness, cluster_id, cluster_label)
    """
    input_cols = artifacts["input_cols"]
    trained_reg_models = artifacts["trained_reg_models"]
    best_reg_name = artifacts["best_reg_name"]
    scaler_reg = artifacts["scaler_reg"]
    kmeans = artifacts["kmeans"]
    scaler_cluster = artifacts["scaler_cluster"]
    cluster_features = artifacts["cluster_features"]

    # Choose model
    chosen_model_name = best_reg_name if model_name == "best" or model_name not in trained_reg_models else model_name

    # Construct single-row DataFrame
    temp_reg = pd.DataFrame([user_inputs])
    for col in input_cols:
        if col not in temp_reg.columns:
            temp_reg[col] = 0.0
    temp_reg = temp_reg[input_cols]

    model, needs_scaled = trained_reg_models[chosen_model_name]
    if needs_scaled:
        temp_s = scaler_reg.transform(temp_reg)
        pred_h = float(model.predict(temp_s)[0])
    else:
        pred_h = float(model.predict(temp_reg)[0])

    pred_h = float(np.clip(pred_h, 1.0, 5.0))

    # Cluster prediction
    cfeat = {k: user_inputs.get(k, 0.0) for k in cluster_features}
    temp_c = pd.DataFrame([cfeat])[cluster_features]
    temp_c_scaled = scaler_cluster.transform(temp_c)
    cluster_id = int(kmeans.predict(temp_c_scaled)[0])
    cluster_label = CLUSTER_LABELS.get(cluster_id, f"Cluster {cluster_id}")

    return pred_h, cluster_id, cluster_label


def compute_quiz_traits(quiz_answers: Dict[str, int]) -> Dict[str, float]:
    """
    Compute Big Five trait z-scores from 10 Likert quiz answers (scale 1-5).
    quiz_answers keys:
    - O1, O2 (Openness)
    - C1, C2 (Conscientiousness)
    - E1, E2 (Extraversion)
    - A1, A2 (Agreeableness)
    - ES1, ES2 (Emotional Stability)
    """
    o_score = (quiz_answers.get("O1", 3) + quiz_answers.get("O2", 3)) / 2.0
    c_score = (quiz_answers.get("C1", 3) + quiz_answers.get("C2", 3)) / 2.0
    e_score = (quiz_answers.get("E1", 3) + quiz_answers.get("E2", 3)) / 2.0
    a_score = (quiz_answers.get("A1", 3) + quiz_answers.get("A2", 3)) / 2.0
    es_score = (quiz_answers.get("ES1", 3) + quiz_answers.get("ES2", 3)) / 2.0

    # Scale 1..5 -> ~ -3.0..+3.0 range centered at 3
    return {
        "Openness": round((o_score - 3.0) * 1.5, 2),
        "Conscientiousness": round((c_score - 3.0) * 1.5, 2),
        "Extraversion": round((e_score - 3.0) * 1.5, 2),
        "Agreeableness": round((a_score - 3.0) * 1.5, 2),
        "Emotional_Stability": round((es_score - 3.0) * 1.5, 2),
    }


def generate_sensitivity_curve(
    user_inputs: Dict[str, Any],
    trait_name: str,
    artifacts: Dict[str, Any],
    model_name: str = "best"
) -> pd.DataFrame:
    """
    Generate sensitivity curve data by varying a specific trait from -3.0 to +3.0.
    """
    trait_vals = np.linspace(-3.0, 3.0, 31)
    results = []
    base = dict(user_inputs)

    for v in trait_vals:
        base[trait_name] = float(v)
        pred_h, _, _ = predict_custom_user(base, artifacts, model_name=model_name)
        results.append({"Trait Value": round(float(v), 2), "Predicted Happiness": round(pred_h, 3)})

    return pd.DataFrame(results)

