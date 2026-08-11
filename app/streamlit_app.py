from __future__ import annotations

import contextlib
import io
import os
import pathlib
import runpy
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add parent directory to sys.path if needed
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pipeline import (
    CLUSTER_LABELS,
    TARGET_COL,
    TRAIT_NAMES,
    compute_quiz_traits,
    generate_sensitivity_curve,
    load_and_preprocess_data,
    predict_custom_user,
    recommend_top_interests,
    train_clustering_and_models,
)

# Set page layout & title
st.set_page_config(
    page_title="Data-Driven Personality Insights",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean & Professional CSS Styling
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 16px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    .metric-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .metric-sub {
        font-size: 0.78rem;
        font-weight: 500;
        color: #38bdf8;
        margin-top: 2px;
    }

    /* Clean Hero Section */
    .hero-container {
        padding: 1.2rem 1.6rem;
        background: linear-gradient(135deg, #0f172a, #1e293b);
        border: 1px solid #334155;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .hero-title span {
        color: #38bdf8;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        line-height: 1.5;
    }

    /* Badge Pills */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(56, 189, 248, 0.12);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        margin-right: 6px;
        margin-top: 4px;
    }
    .badge-purple {
        background-color: rgba(168, 85, 247, 0.12);
        color: #c084fc;
        border-color: rgba(168, 85, 247, 0.3);
    }
    .badge-green {
        background-color: rgba(34, 197, 94, 0.12);
        color: #4ade80;
        border-color: rgba(34, 197, 94, 0.3);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def run_legacy_script() -> tuple[str, list]:
    """Execute original DDPI.py script and return captured output and figures."""
    import matplotlib
    import matplotlib.pyplot as plt

    legacy_script = PROJECT_ROOT / "DDPI.py"
    if not legacy_script.exists():
        raise FileNotFoundError(f"Legacy script not found: {legacy_script}")

    os.environ["MPLBACKEND"] = "Agg"
    matplotlib.use("Agg", force=True)
    plt.show = lambda *args, **kwargs: None

    buffer = io.StringIO()
    original_cwd = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        with contextlib.redirect_stdout(buffer):
            runpy.run_path(str(legacy_script), run_name="__main__")
    finally:
        os.chdir(original_cwd)

    figures = [plt.figure(num) for num in plt.get_fignums()]
    return buffer.getvalue(), figures


def render_metric_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def initialize_quiz_state():
    """Ensure session state variables exist cleanly before any widget is instantiated."""
    defaults = {
        "quiz_O1": 4, "quiz_O2": 4,
        "quiz_C1": 4, "quiz_C2": 4,
        "quiz_E1": 3, "quiz_E2": 4,
        "quiz_A1": 4, "quiz_A2": 4,
        "quiz_ES1": 3, "quiz_ES2": 4,
        "user_openness": 0.5,
        "user_conscientiousness": 0.8,
        "user_extraversion": 0.2,
        "user_agreeableness": 0.6,
        "user_emotional_stability": 0.1,
        "quiz_submitted": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def on_quiz_submit():
    """Callback function executed on quiz submission BEFORE widget rendering to prevent StreamlitAPIException."""
    answers = {
        "O1": st.session_state.get("quiz_O1", 4), "O2": st.session_state.get("quiz_O2", 4),
        "C1": st.session_state.get("quiz_C1", 4), "C2": st.session_state.get("quiz_C2", 4),
        "E1": st.session_state.get("quiz_E1", 3), "E2": st.session_state.get("quiz_E2", 4),
        "A1": st.session_state.get("quiz_A1", 4), "A2": st.session_state.get("quiz_A2", 4),
        "ES1": st.session_state.get("quiz_ES1", 3), "ES2": st.session_state.get("quiz_ES2", 4),
    }
    computed = compute_quiz_traits(answers)
    st.session_state["user_openness"] = float(computed["Openness"])
    st.session_state["user_conscientiousness"] = float(computed["Conscientiousness"])
    st.session_state["user_extraversion"] = float(computed["Extraversion"])
    st.session_state["user_agreeableness"] = float(computed["Agreeableness"])
    st.session_state["user_emotional_stability"] = float(computed["Emotional_Stability"])
    st.session_state["quiz_submitted"] = True


def main() -> None:
    initialize_quiz_state()

    # Sidebar Navigation & Branding
    st.sidebar.image("https://img.icons8.com/isometric/96/brain.png", width=50)
    st.sidebar.title("DDPI Analytics")
    st.sidebar.markdown("---")

    mode = st.sidebar.radio(
        "Navigation Mode",
        ["Modern Interactive Dashboard", "Legacy Execution Wrapper"],
        index=0,
    )

    if mode == "Legacy Execution Wrapper":
        st.title("Data-Driven Personality Insights (Legacy Runner)")
        st.write("Execute original `DDPI.py` logic directly and view legacy Matplotlib outputs.")
        if st.button("Run Legacy Script", type="primary"):
            with st.spinner("Executing DDPI.py..."):
                stdout_text, figures = run_legacy_script()
            st.success("Analysis completed.")
            st.subheader("Console Logs")
            st.text_area("Stdout Output", stdout_text, height=300)
            if figures:
                st.subheader("Generated Figures")
                for fig in figures:
                    st.pyplot(fig, clear_figure=False, use_container_width=True)
        return

    # Modern Dashboard Mode: Load Data & Train Models
    with st.spinner("Loading personality analytics pipeline..."):
        df_raw, df_model, likert_cols, personality_block = load_and_preprocess_data()
        artifacts = train_clustering_and_models(df_model)

    df_clustered = artifacts["df_model"]

    # Global Sidebar Filters
    st.sidebar.subheader("🎯 Filter Controls")

    # Age Filter
    min_age, max_age = int(df_raw["Age"].min()), int(df_raw["Age"].max())
    age_filter = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))

    # Gender Filter
    genders = sorted([str(g) for g in df_raw["Gender"].unique() if pd.notna(g)])
    selected_genders = st.sidebar.multiselect("Gender", options=genders, default=genders)

    # Education Filter
    if "Education" in df_raw.columns:
        edu_options = sorted([str(e) for e in df_raw["Education"].unique() if pd.notna(e)])
        selected_edu = st.sidebar.multiselect("Education Level", options=edu_options, default=edu_options)
    else:
        selected_edu = []

    # Residence Filter
    if "Village - town" in df_raw.columns:
        residence_opts = sorted([str(r) for r in df_raw["Village - town"].unique() if pd.notna(r)])
        selected_residence = st.sidebar.multiselect("Residence", options=residence_opts, default=residence_opts)
    else:
        selected_residence = []

    # Apply Filters
    mask = (df_raw["Age"] >= age_filter[0]) & (df_raw["Age"] <= age_filter[1])
    if selected_genders:
        mask = mask & (df_raw["Gender"].isin(selected_genders))
    if selected_edu:
        mask = mask & (df_raw["Education"].isin(selected_edu))
    if selected_residence:
        mask = mask & (df_raw["Village - town"].isin(selected_residence))

    filtered_df = df_raw[mask]
    filtered_clustered = df_clustered.loc[filtered_df.index]

    pct_active = (len(filtered_df) / len(df_raw)) * 100
    st.sidebar.markdown("---")
    st.sidebar.caption(f"📊 Active View: **{len(filtered_df):,}** of {len(df_raw):,} rows ({pct_active:.1f}%)")

    # Hero Header Section
    st.markdown(
        """
        <div class="hero-container">
            <div class="hero-title">🧠 Data-Driven <span>Personality Insights</span></div>
            <div class="hero-subtitle">
                An interactive analytics dashboard exploring human personality archetypes, machine learning life-satisfaction predictors, and personalized interest recommendations.
                <br/>
                <span class="badge">PCA Big Five</span>
                <span class="badge badge-purple">K-Means Archetypes</span>
                <span class="badge badge-green">XGBoost & Random Forest</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Executive Metric Cards (5 Columns)
    mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
    with mcol1:
        render_metric_card("Participants", f"{len(filtered_df):,}", f"Total: {len(df_raw):,}")
    with mcol2:
        render_metric_card("Survey Items", f"{len(df_raw.columns)}", f"{len(personality_block)} Big 5 questions")
    with mcol3:
        avg_hap = filtered_df[TARGET_COL].mean() if TARGET_COL in filtered_df.columns else 0.0
        render_metric_card("Avg Happiness", f"{avg_hap:.2f} / 5.0", "Life Satisfaction Scale")
    with mcol4:
        avg_cons = df_clustered["Likert_Consistency"].mean() * 100
        render_metric_card("Reliability", f"{avg_cons:.1f}%", "Response Consistency")
    with mcol5:
        best_auc = artifacts.get("best_auc", 0.0)
        render_metric_card("Best Model AUC", f"{best_auc:.3f}", f"{artifacts['best_clf_name']}")

    st.write("")

    # Main Navigation Tabs (5 Clean Tabs)
    tab_overview, tab_clusters, tab_ml, tab_predict, tab_quiz = st.tabs([
        "📊 Executive Overview",
        "🧩 Personality Clusters",
        "🤖 ML Models & Drivers",
        "🔮 Interactive Predictor",
        "📝 Quick Personality Quiz",
    ])

    # -------------------------------------------------------------
    # TAB 1: EXECUTIVE OVERVIEW
    # -------------------------------------------------------------
    with tab_overview:
        st.subheader("Demographic & Trait Summary")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            fig_gender = px.pie(
                filtered_df,
                names="Gender",
                title="Gender Distribution",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig_gender.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=270)
            st.plotly_chart(fig_gender, use_container_width=True)

        with c2:
            fig_age = px.histogram(
                filtered_df,
                x="Age",
                nbins=18,
                title="Age Profile",
                color_discrete_sequence=["#38bdf8"],
            )
            fig_age.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=270)
            st.plotly_chart(fig_age, use_container_width=True)

        with c3:
            if "Education" in filtered_df.columns:
                edu_counts = filtered_df["Education"].value_counts().reset_index()
                fig_edu = px.bar(
                    edu_counts,
                    x="Education",
                    y="count",
                    title="Education Level",
                    color="Education",
                    color_discrete_sequence=px.colors.qualitative.Set3,
                )
                fig_edu.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=270, showlegend=False)
                st.plotly_chart(fig_edu, use_container_width=True)

        with c4:
            if "Village - town" in filtered_df.columns:
                res_counts = filtered_df["Village - town"].value_counts().reset_index()
                fig_res = px.pie(
                    res_counts,
                    names="Village - town",
                    values="count",
                    title="Residence Type",
                    hole=0.45,
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_res.update_layout(margin=dict(t=40, b=10, l=10, r=10), height=270)
                st.plotly_chart(fig_res, use_container_width=True)

        st.markdown("---")
        st.subheader("Interactive Dataset Explorer")

        scol1, scol2 = st.columns([3, 1])
        with scol1:
            st.caption(f"Showing **{len(filtered_df)}** records matching active sidebar filters.")
        with scol2:
            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export Data (CSV)",
                data=csv_data,
                file_name="filtered_personality_data.csv",
                mime="text/csv",
            )

        st.dataframe(filtered_df, use_container_width=True, height=300)

    # -------------------------------------------------------------
    # TAB 2: PERSONALITY CLUSTERS & TRAITS
    # -------------------------------------------------------------
    with tab_clusters:
        st.subheader("Personality Archetype Clusters (K-Means)")
        st.write("Participants segmented into 4 distinct personality clusters using standard PCA trait projections.")

        scol1, scol2 = st.columns([3, 2])

        with scol1:
            st.markdown("#### 3D PCA Trait Cluster Space")
            fig_3d = px.scatter_3d(
                filtered_clustered,
                x="PCA1",
                y="PCA2",
                z="PCA3",
                color=filtered_clustered["Personality_Cluster"].astype(str),
                hover_data=["ID", TARGET_COL] + TRAIT_NAMES,
                labels={"color": "Cluster ID"},
                title="3D PCA Trait Cluster Projections",
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            centroids = filtered_clustered.groupby("Personality_Cluster")[["PCA1", "PCA2", "PCA3"]].mean().reset_index()
            fig_3d.add_trace(go.Scatter3d(
                x=centroids["PCA1"],
                y=centroids["PCA2"],
                z=centroids["PCA3"],
                mode="markers+text",
                marker=dict(size=10, color="white", symbol="diamond"),
                text=[f"C{c}" for c in centroids["Personality_Cluster"]],
                textposition="top center",
                name="Centroids",
            ))
            fig_3d.update_layout(height=480, margin=dict(l=0, r=0, b=0, t=30))
            st.plotly_chart(fig_3d, use_container_width=True)

        with scol2:
            st.markdown("#### Trait Means per Archetype")
            cluster_means = filtered_clustered.groupby("Personality_Cluster")[TRAIT_NAMES].mean().reset_index()
            cluster_means_melted = cluster_means.melt(id_vars="Personality_Cluster", var_name="Trait", value_name="Mean Score")
            cluster_means_melted["Personality_Cluster"] = cluster_means_melted["Personality_Cluster"].astype(str)

            fig_cluster_bar = px.bar(
                cluster_means_melted,
                x="Trait",
                y="Mean Score",
                color="Personality_Cluster",
                barmode="group",
                title="Mean Big Five Scores by Archetype",
                color_discrete_sequence=px.colors.qualitative.Vivid,
            )
            fig_cluster_bar.update_layout(height=480)
            st.plotly_chart(fig_cluster_bar, use_container_width=True)

        st.markdown("#### Cluster Archetype Descriptions")
        cd1, cd2 = st.columns(2)
        with cd1:
            st.info(f"**Cluster 0**: {CLUSTER_LABELS[0]}")
            st.warning(f"**Cluster 1**: {CLUSTER_LABELS[1]}")
        with cd2:
            st.success(f"**Cluster 2**: {CLUSTER_LABELS[2]}")
            st.error(f"**Cluster 3**: {CLUSTER_LABELS[3]}")

    # -------------------------------------------------------------
    # TAB 3: ML MODELS & DRIVERS
    # -------------------------------------------------------------
    with tab_ml:
        st.subheader("Model Benchmarks & Performance Analytics")

        mcol_left, mcol_right = st.columns(2)

        with mcol_left:
            st.markdown("#### Life Satisfaction Regression Benchmarks")
            reg_df = artifacts["reg_results_df"]

            fig_reg = px.bar(
                reg_df,
                x="Model",
                y="MAE",
                text="MAE",
                color="Model",
                title="Regression Error Comparison (Lower MAE is better)",
                color_discrete_sequence=px.colors.qualitative.Prism,
            )
            fig_reg.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_reg.update_layout(height=360, showlegend=False)
            st.plotly_chart(fig_reg, use_container_width=True)

            st.dataframe(reg_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}"}), use_container_width=True)

        with mcol_right:
            st.markdown("#### High Life Satisfaction Binary ROC Curve")
            roc_data = artifacts["roc_data"]

            fig_roc = go.Figure()
            for name, data in roc_data.items():
                fig_roc.add_trace(go.Scatter(
                    x=data["fpr"],
                    y=data["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {data['auc']:.3f})",
                ))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Random Guess"))
            fig_roc.update_layout(
                title=f"ROC Curve (>=4 Score) - Best: {artifacts['best_clf_name']}",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=440,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        st.markdown("---")
        st.subheader("Predictive Drivers (Feature Importance)")

        fi_df = artifacts["feature_importances"].head(15)
        fig_fi = px.bar(
            fi_df,
            x="XGBoost",
            y="Feature",
            orientation="h",
            title="Top 15 Features Driving Life Satisfaction (XGBoost Importance)",
            color="XGBoost",
            color_continuous_scale="Blugrn",
        )
        fig_fi.update_layout(height=420, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_fi, use_container_width=True)

    # -------------------------------------------------------------
    # TAB 4: INTERACTIVE PREDICTOR & RECOMMENDER
    # -------------------------------------------------------------
    with tab_predict:
        st.subheader("🔮 Dynamic Predictor & Sensitivity Simulator")
        st.write("Configure your profile or use quiz scores to obtain real-time happiness predictions, personality cluster assignments, sensitivity plots, and AI interest recommendations.")

        if st.session_state.get("quiz_submitted", False):
            st.success("✅ **Quiz Scores Loaded!** Your sliders below have been updated automatically from your quiz results.")

        pcol1, pcol2 = st.columns([1, 1])

        with pcol1:
            st.markdown("#### 1. Input Demographic & Trait Profile")

            # Model Selection
            model_options = ["best"] + list(artifacts["trained_reg_models"].keys())
            chosen_model = st.selectbox(
                "Prediction Model Algorithm",
                model_options,
                format_func=lambda x: f"🌟 Recommended Best ({artifacts['best_reg_name']})" if x == "best" else f"Algorithm: {x}"
            )

            in_age = st.slider("Age", 15, 60, 22)
            in_gender = st.selectbox("Gender", ["female", "male"])
            in_height = st.slider("Height (cm)", 140, 210, 172)
            in_weight = st.slider("Weight (kg)", 40, 130, 68)

            st.markdown("**Big Five Trait Profile (-3.0 to +3.0 z-scores)**")

            # Sliders reading initial value from session state
            in_open = st.slider("Openness (Curiosity & Creativity)", -3.0, 3.0, float(st.session_state["user_openness"]), step=0.1, key="user_openness")
            in_cons = st.slider("Conscientiousness (Organization & Discipline)", -3.0, 3.0, float(st.session_state["user_conscientiousness"]), step=0.1, key="user_conscientiousness")
            in_extra = st.slider("Extraversion (Sociability & Energy)", -3.0, 3.0, float(st.session_state["user_extraversion"]), step=0.1, key="user_extraversion")
            in_agree = st.slider("Agreeableness (Compassion & Cooperation)", -3.0, 3.0, float(st.session_state["user_agreeableness"]), step=0.1, key="user_agreeableness")
            in_emot = st.slider("Emotional Stability (Calmness & Resilience)", -3.0, 3.0, float(st.session_state["user_emotional_stability"]), step=0.1, key="user_emotional_stability")

            bmi = in_weight / ((in_height / 100.0) ** 2)
            user_inputs = {
                "Age": in_age,
                "Height": in_height,
                "Weight": in_weight,
                "BMI": bmi,
                "Openness": in_open,
                "Conscientiousness": in_cons,
                "Extraversion": in_extra,
                "Agreeableness": in_agree,
                "Emotional_Stability": in_emot,
                "Likert_Mean": 3.5,
                "Likert_Consistency": 0.8,
                f"Gender_{in_gender}": 1.0,
            }

            person_traits = {
                "Openness": in_open,
                "Conscientiousness": in_cons,
                "Extraversion": in_extra,
                "Agreeableness": in_agree,
                "Emotional_Stability": in_emot,
            }

        with pcol2:
            st.markdown("#### 2. Live Predictions & Archetype Match")

            pred_hap, cid, clabel = predict_custom_user(user_inputs, artifacts, model_name=chosen_model)

            # Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_hap,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": f"Predicted Happiness ({chosen_model.upper()})", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [1, 5], "tickwidth": 1},
                    "bar": {"color": "#6366f1"},
                    "steps": [
                        {"range": [1, 2.5], "color": "#f87171"},
                        {"range": [2.5, 3.8], "color": "#fbbf24"},
                        {"range": [3.8, 5.0], "color": "#34d399"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 4},
                        "thickness": 0.75,
                        "value": pred_hap,
                    },
                },
            ))
            fig_gauge.update_layout(height=230, margin=dict(t=40, b=10, l=30, r=30))
            st.plotly_chart(fig_gauge, use_container_width=True)

            st.markdown(f"### Archetype Match: Cluster {cid}")
            st.info(f"**Profile Match**: {clabel}")

            # Trait Radar Comparison
            st.markdown("#### Trait Radar Overlay vs Archetype Average")
            cluster_means_row = df_clustered[df_clustered["Personality_Cluster"] == cid][TRAIT_NAMES].mean()

            fig_compare_radar = go.Figure()
            cat_list = TRAIT_NAMES + [TRAIT_NAMES[0]]
            user_vals = [person_traits[t] for t in TRAIT_NAMES] + [person_traits[TRAIT_NAMES[0]]]
            cluster_vals = [cluster_means_row[t] for t in TRAIT_NAMES] + [cluster_means_row[TRAIT_NAMES[0]]]

            fig_compare_radar.add_trace(go.Scatterpolar(
                r=user_vals, theta=cat_list, fill="toself", name="Your Profile", line=dict(color="#38bdf8", width=3)
            ))
            fig_compare_radar.add_trace(go.Scatterpolar(
                r=cluster_vals, theta=cat_list, fill="toself", name=f"Cluster {cid} Mean", line=dict(color="#c084fc", dash="dash")
            ))
            fig_compare_radar.update_layout(height=300, polar=dict(radialaxis=dict(visible=True, range=[-3, 3])), margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig_compare_radar, use_container_width=True)

        st.markdown("---")
        sc1, sc2 = st.columns([1, 1])

        with sc1:
            st.markdown("#### ⚡ Trait Sensitivity 'What-If' Simulator")
            target_trait = st.selectbox("Select Trait to Simulate", TRAIT_NAMES, index=2)

            sens_df = generate_sensitivity_curve(user_inputs, target_trait, artifacts, model_name=chosen_model)

            fig_sens = px.line(
                sens_df,
                x="Trait Value",
                y="Predicted Happiness",
                title=f"Impact of {target_trait} on Predicted Happiness",
                markers=True,
                color_discrete_sequence=["#10b981"],
            )
            fig_sens.add_vline(x=person_traits[target_trait], line_dash="dash", line_color="#38bdf8", annotation_text="Current Score")
            fig_sens.update_layout(height=330)
            st.plotly_chart(fig_sens, use_container_width=True)

        with sc2:
            st.markdown("#### 🎯 AI Recommended Top Interests")
            top_k_val = st.slider("Number of Recommendations", 3, 10, 5)
            top_recs = recommend_top_interests(df_raw, df_clustered, person_traits, top_k=top_k_val)

            for rank, (interest, score) in enumerate(top_recs, 1):
                st.write(f"**{rank}. {interest}** (Match Rating: {score:.2f} / 5.0)")
                st.progress(min(float(score) / 5.0, 1.0))

            # Downloadable Summary Report
            st.markdown("#### 📄 Export Profile Report")
            report_md = f"""# Data-Driven Personality Profile Report

## Executive Summary
- **Predicted Life Satisfaction Score**: {pred_hap:.2f} / 5.0 (Model: {chosen_model})
- **Assigned Archetype Cluster**: Cluster {cid} ({clabel})

## Big Five Trait Breakdown (Z-Scores)
- **Openness**: {in_open:+.2f}
- **Conscientiousness**: {in_cons:+.2f}
- **Extraversion**: {in_extra:+.2f}
- **Agreeableness**: {in_agree:+.2f}
- **Emotional Stability**: {in_emot:+.2f}

## Recommended Top Interests
"""
            for rank, (interest, score) in enumerate(top_recs, 1):
                report_md += f"{rank}. **{interest}** - Match Rating: {score:.2f} / 5.0\n"

            st.download_button(
                label="📥 Download Personality Report",
                data=report_md.encode("utf-8"),
                file_name="My_Personality_Profile_Report.md",
                mime="text/markdown",
            )

    # -------------------------------------------------------------
    # TAB 5: QUICK PERSONALITY QUIZ
    # -------------------------------------------------------------
    with tab_quiz:
        st.subheader("📝 Quick 10-Question Personality Assessment")
        st.write("Answer these quick questions to calculate your Big Five profile automatically and view instant predictions!")

        qcol1, qcol2 = st.columns(2)

        with qcol1:
            st.markdown("#### 🎨 Openness & Intellect")
            st.slider("1. I am full of creative ideas and enjoy novelty.", 1, 5, key="quiz_O1")
            st.slider("2. I enjoy complex abstract problems.", 1, 5, key="quiz_O2")

            st.markdown("#### 📋 Conscientiousness & Organization")
            st.slider("3. I am always prepared and detail-oriented.", 1, 5, key="quiz_C1")
            st.slider("4. I complete tasks thoroughly without procrastinating.", 1, 5, key="quiz_C2")

            st.markdown("#### ⚡ Extraversion & Social Energy")
            st.slider("5. I feel energized when socializing and leading.", 1, 5, key="quiz_E1")
            st.slider("6. I express my thoughts easily around people.", 1, 5, key="quiz_E2")

        with qcol2:
            st.markdown("#### 🤝 Agreeableness & Empathy")
            st.slider("7. I am deeply interested in others' well-being.", 1, 5, key="quiz_A1")
            st.slider("8. I prefer cooperation and trusting people.", 1, 5, key="quiz_A2")

            st.markdown("#### 🧘 Emotional Stability & Resilience")
            st.slider("9. I handle stressful situations calmly.", 1, 5, key="quiz_ES1")
            st.slider("10. My mood stays consistent and rarely anxious.", 1, 5, key="quiz_ES2")

        st.markdown("---")
        # Note: on_click callback runs BEFORE script rerun & widget rendering to prevent StreamlitAPIException!
        st.button("🚀 Calculate My Personality Profile", type="primary", on_click=on_quiz_submit)

        # Render Instant Predictions Directly Inside Quiz Tab
        if st.session_state.get("quiz_submitted", False):
            st.markdown("---")
            st.markdown("### 🎯 Your Real-Time Personality Predictions & Results")
            st.success("✅ **Assessment Complete!** Your answers have been processed by the machine learning pipeline.")

            quiz_user_inputs = {
                "Age": 22, "Height": 172, "Weight": 68, "BMI": 23.0,
                "Openness": float(st.session_state["user_openness"]),
                "Conscientiousness": float(st.session_state["user_conscientiousness"]),
                "Extraversion": float(st.session_state["user_extraversion"]),
                "Agreeableness": float(st.session_state["user_agreeableness"]),
                "Emotional_Stability": float(st.session_state["user_emotional_stability"]),
                "Likert_Mean": 3.5, "Likert_Consistency": 0.8,
                "Gender_female": 1.0,
            }
            quiz_person_traits = {
                "Openness": float(st.session_state["user_openness"]),
                "Conscientiousness": float(st.session_state["user_conscientiousness"]),
                "Extraversion": float(st.session_state["user_extraversion"]),
                "Agreeableness": float(st.session_state["user_agreeableness"]),
                "Emotional_Stability": float(st.session_state["user_emotional_stability"]),
            }

            q_pred_h, q_cid, q_clabel = predict_custom_user(quiz_user_inputs, artifacts, model_name="best")
            q_top_recs = recommend_top_interests(df_raw, df_clustered, quiz_person_traits, top_k=5)

            # Display 5 Calculated Trait Metrics
            tc1, tc2, tc3, tc4, tc5 = st.columns(5)
            with tc1:
                st.metric("Openness", f"{quiz_person_traits['Openness']:+.2f}")
            with tc2:
                st.metric("Conscientiousness", f"{quiz_person_traits['Conscientiousness']:+.2f}")
            with tc3:
                st.metric("Extraversion", f"{quiz_person_traits['Extraversion']:+.2f}")
            with tc4:
                st.metric("Agreeableness", f"{quiz_person_traits['Agreeableness']:+.2f}")
            with tc5:
                st.metric("Emotional Stability", f"{quiz_person_traits['Emotional_Stability']:+.2f}")

            st.write("")
            res_col1, res_col2 = st.columns(2)

            with res_col1:
                fig_quiz_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=q_pred_h,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Predicted Happiness Score (1-5 Scale)", "font": {"size": 16}},
                    gauge={
                        "axis": {"range": [1, 5], "tickwidth": 1},
                        "bar": {"color": "#6366f1"},
                        "steps": [
                            {"range": [1, 2.5], "color": "#f87171"},
                            {"range": [2.5, 3.8], "color": "#fbbf24"},
                            {"range": [3.8, 5.0], "color": "#34d399"},
                        ],
                        "threshold": {
                            "line": {"color": "white", "width": 4},
                            "thickness": 0.75,
                            "value": q_pred_h,
                        },
                    },
                ))
                fig_quiz_gauge.update_layout(height=230, margin=dict(t=40, b=10, l=30, r=30))
                st.plotly_chart(fig_quiz_gauge, use_container_width=True)

                st.markdown(f"#### Archetype Match: Cluster {q_cid}")
                st.info(f"**{q_clabel}**")

            with res_col2:
                st.markdown("#### 🎯 AI Recommended Top 5 Interests")
                for rank, (interest, score) in enumerate(q_top_recs, 1):
                    st.write(f"**{rank}. {interest}** (Match: {score:.2f} / 5.0)")
                    st.progress(min(float(score) / 5.0, 1.0))


if __name__ == "__main__":
    main()

