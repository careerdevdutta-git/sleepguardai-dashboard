from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.io_utils import load_image_safe, load_json_safe, render_provenance_bar
from src.ui_theme import render_kpi_card, style_plotly_fig
from src.validation import (
    VALID_DEMENTIA_GROUPS,
    load_and_validate_csv,
    render_validation_messages,
)

GROUP_COLORS = {"AD": "#2563EB", "FTD": "#7C3AED", "CN": "#0D9488"}


def render_dementia_page(dementia_dir: Path, assets_dir: Path) -> None:
    st.markdown("### Dementia-Associated EEG (OpenNeuro ds004504)")
    meta, meta_err = load_json_safe(dementia_dir / "run_metadata.json")
    render_provenance_bar(meta, meta_err)

    st.warning(
        "Exploratory resting-state eyes-closed EEG group classification (AD / FTD / CN) only. "
        "Model probabilities are conditional on the fitted dataset and model - never an early diagnosis, "
        "prognosis, or individual clinical dementia-risk score."
    )

    pred_res = load_and_validate_csv(
        path=dementia_dir / "dementia_predictions.csv",
        required_cols=["subject_id", "predicted_group", "model_version"],
        key_cols=["subject_id"],
        allowed_labels={"predicted_group": VALID_DEMENTIA_GROUPS},
        probability_cols=["probability_AD", "probability_FTD", "probability_CN"],
    )
    metrics_res = load_and_validate_csv(
        path=dementia_dir / "model_metrics.csv",
        required_cols=["model_name", "metric", "mean", "sd", "evaluation_protocol", "n_participants"],
        numeric_cols=["mean", "sd", "n_participants"],
    )
    xai_res = load_and_validate_csv(
        path=dementia_dir / "permutation_importance.csv",
        required_cols=["feature", "importance_mean"],
        numeric_cols=["importance_mean", "importance_sd"],
    )

    tab_perf, tab_sub, tab_xai = st.tabs(
        ["Model Performance & Confusion Matrix", "Participant-Level Output", "Explainability (XAI)"]
    )

    with tab_perf:
        render_validation_messages(metrics_res)
        if metrics_res.is_valid:
            mdf = metrics_res.df
            macro_f1 = mdf[mdf["metric"].str.lower().str.contains("macro_f1|macro-f1")]
            bal_acc = mdf[mdf["metric"].str.lower().str.contains("balanced_accuracy|balanced accuracy")]
            proto = str(mdf["evaluation_protocol"].iloc[0])

            c1, c2, c3 = st.columns(3)
            with c1:
                val = f"{macro_f1.iloc[0]['mean']:.3f} +/- {macro_f1.iloc[0]['sd']:.3f}" if not macro_f1.empty else "Not reported"
                render_kpi_card("Subject-Level CV Macro-F1", val, proto, "#2563EB", "#EFF6FF", "#1D4ED8")
            with c2:
                val = f"{bal_acc.iloc[0]['mean']:.3f} +/- {bal_acc.iloc[0]['sd']:.3f}" if not bal_acc.empty else "Not reported"
                render_kpi_card("Balanced Accuracy", val, "Cross-validated mean +/- SD", "#0F766E", "#F0FDFA", "#0F766E")
            with c3:
                render_kpi_card("Participants Evaluated", f"{int(mdf['n_participants'].iloc[0])}", "OpenNeuro ds004504 cohort", "#7C3AED", "#F5F3FF", "#6D28D9")

            col_m1, col_m2 = st.columns([3, 2])
            with col_m1:
                with st.container(border=True):
                    fig_metrics = px.bar(
                        mdf,
                        x="metric",
                        y="mean",
                        error_y="sd",
                        color="model_name",
                        barmode="group",
                        range_y=[0, 1.05],
                        color_discrete_sequence=["#1E3A8A", "#0F766E"],
                        title="Cross-Validation Model Metrics (Mean +/- SD)",
                        labels={"mean": "Score", "metric": "Evaluation Metric", "model_name": "Model"},
                    )
                    st.plotly_chart(style_plotly_fig(fig_metrics, height=340), width="stretch")
            with col_m2:
                with st.container(border=True):
                    st.markdown("<p class='sg-section-title'>Confusion Matrix</p>", unsafe_allow_html=True)
                    cm_img = load_image_safe(assets_dir / "confusion_matrix_demo.png")
                    if cm_img is not None:
                        st.image(cm_img, caption="Subject-level CV confusion matrix exported by Student 2 pipeline.")
                    else:
                        st.info("No saved confusion matrix image found at `assets/confusion_matrix_demo.png`.")

            with st.expander("View Full Model Metrics Table"):
                st.dataframe(mdf, width="stretch", hide_index=True)

    with tab_sub:
        render_validation_messages(pred_res)
        if pred_res.is_valid:
            pred = pred_res.df
            if meta is None:
                st.warning("Model provenance (`run_metadata.json`) is missing; verify model version before interpreting outputs.")

            sid = st.selectbox("Select de-identified research record", pred["subject_id"].astype(str).tolist())
            row = pred[pred["subject_id"].astype(str) == sid].iloc[0]

            c1, c2 = st.columns(2)
            with c1:
                render_kpi_card("Predicted Group", str(row["predicted_group"]), "Exploratory research output only", "#2563EB", "#EFF6FF", "#1D4ED8")
            with c2:
                render_kpi_card("Model Version", str(row["model_version"]), "Provenance identifier", "#0F766E", "#F0FDFA", "#0F766E")

            prob_cols = ["probability_AD", "probability_FTD", "probability_CN"]
            if all(c in pred.columns for c in prob_cols):
                chart_df = pd.DataFrame(
                    {
                        "Group": ["AD", "FTD", "CN"],
                        "Model Probability": [float(row[c]) for c in prob_cols],
                    }
                )
                with st.container(border=True):
                    fig_prob = px.bar(
                        chart_df,
                        x="Group",
                        y="Model Probability",
                        color="Group",
                        color_discrete_map=GROUP_COLORS,
                        range_y=[0, 1.08],
                        text="Model Probability",
                        title=f"Model Output Probabilities for {sid} (Not Clinical Risk)",
                    )
                    fig_prob.update_traces(texttemplate="%{text:.2f}", textposition="outside")
                    st.plotly_chart(style_plotly_fig(fig_prob, height=320, show_legend=False), width="stretch")
            else:
                st.info("Verified class-probability outputs are not available.")

            with st.expander("View All Participant Predictions Table"):
                st.dataframe(pred, width="stretch", hide_index=True)

    with tab_xai:
        st.info(
            "Interpretability notice: Permutation importance and SHAP rankings describe **model associations "
            "and decision behavior** on this cohort. They do **not** prove causal biological biomarkers."
        )
        render_validation_messages(xai_res)
        if xai_res.is_valid:
            xdf = xai_res.df.sort_values("importance_mean", ascending=True).tail(15)
            err_col = "importance_sd" if "importance_sd" in xdf.columns else None
            with st.container(border=True):
                fig_xai = px.bar(
                    xdf,
                    x="importance_mean",
                    y="feature",
                    error_x=err_col,
                    orientation="h",
                    color_discrete_sequence=["#0F766E"],
                    title="Top Feature Permutation Importance (Model Association Only)",
                    labels={"importance_mean": "Mean Importance Decrease", "feature": "EEG Feature"},
                )
                st.plotly_chart(style_plotly_fig(fig_xai, height=360, show_legend=False), width="stretch")

        with st.container(border=True):
            st.markdown("<p class='sg-section-title'>Saved SHAP Summary Visual</p>", unsafe_allow_html=True)
            shap_img = load_image_safe(assets_dir / "shap_summary_demo.png")
            if shap_img is not None:
                st.image(shap_img, caption="Pre-exported SHAP summary figure (model behavior association, not causation).")
            else:
                st.info("No saved SHAP summary image found at `assets/shap_summary_demo.png`.")
