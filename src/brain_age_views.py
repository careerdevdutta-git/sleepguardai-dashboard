from pathlib import Path
import pandas as pd
import streamlit as st

from src.io_utils import load_json_safe
from src.ui_theme import render_kpi_card
from src.validation import load_and_validate_csv, render_validation_messages


def render_brain_age_page(brain_age_dir: Path) -> None:
    st.markdown("### Brain-Age Estimation (Experimental)")

    results_path = brain_age_dir / "brain_age_results.csv"
    meta_path = brain_age_dir / "model_metadata.json"

    meta, _ = load_json_safe(meta_path)
    is_validated = bool(meta and meta.get("validation_complete") is True)

    if not results_path.exists() or not is_validated:
        st.info(
            "**Not available - separate age-regression model required.**\n\n"
            "Neither the Sleep-EDF pipeline nor the OpenNeuro ds004504 dementia classifier defines "
            "or validates an age-regression model. Brain age is **never** derived from AD / FTD / CN labels."
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Chronological Age", "—", "Awaiting age-labelled data", "#64748B", "#F1F5F9", "#475569")
        with c2:
            render_kpi_card("Estimated Brain Age", "—", "Model unavailable", "#0891B2", "#ECFEFF", "#0E7490")
        with c3:
            render_kpi_card("Brain-Age Gap", "—", "Estimated minus chronological", "#0F766E", "#F0FDFA", "#0F766E")

        with st.container(border=True):
            st.markdown("<p class='sg-section-title'>Required Prerequisites Before Activation</p>", unsafe_allow_html=True)
            reqs = pd.DataFrame(
                [
                    ("Age-labelled cohort", "Verified chronological age metadata, licence, and inclusion criteria."),
                    ("Regression model", "Dedicated regression model trained on age targets with saved preprocessing."),
                    ("Validation", "Participant-independent MAE, RMSE, correlation, and age-bias calibration."),
                    ("Brain-age gap", "Estimated minus chronological age reported with uncertainty intervals."),
                    ("UI status", "Research-only; records outside the validated domain marked unavailable."),
                ],
                columns=["Requirement", "Before Showing a Result"],
            )
            st.dataframe(reqs, width="stretch", hide_index=True)
        return

    res = load_and_validate_csv(
        path=results_path,
        required_cols=[
            "subject_id",
            "chronological_age",
            "estimated_brain_age",
            "brain_age_gap",
            "uncertainty",
            "model_version",
            "quality_status",
        ],
        numeric_cols=["chronological_age", "estimated_brain_age", "brain_age_gap", "uncertainty"],
        key_cols=["subject_id"],
    )
    render_validation_messages(res)
    if not res.is_valid:
        return

    df = res.df
    sid = st.selectbox("Select de-identified subject ID", df["subject_id"].astype(str).tolist())
    row = df[df["subject_id"].astype(str) == sid].iloc[0]

    if str(row["quality_status"]).lower() != "in_domain":
        st.warning(f"Subject `{sid}` is outside the validated model domain (`{row['quality_status']}`). Estimate withheld.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Chronological Age", f"{row['chronological_age']:.1f} yrs", "Ground-truth metadata", "#2563EB", "#EFF6FF", "#1D4ED8")
    with c2:
        render_kpi_card("Estimated Brain Age", f"{row['estimated_brain_age']:.1f} yrs", "Regression estimate", "#0891B2", "#ECFEFF", "#0E7490")
    with c3:
        render_kpi_card("Brain-Age Gap", f"{row['brain_age_gap']:+.1f} yrs", "Est. minus chronological", "#7C3AED", "#F5F3FF", "#6D28D9")
    with c4:
        render_kpi_card("Uncertainty", f"+/-{row['uncertainty']:.1f} yrs", f"Model {row['model_version']}", "#0F766E", "#F0FDFA", "#0F766E")
