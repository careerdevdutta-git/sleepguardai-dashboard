from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.io_utils import load_brain_age_metadata_and_metrics, render_provenance_bar
from src.ui_theme import render_kpi_card, style_plotly_fig
from src.validation import load_and_validate_csv, render_validation_messages


def _render_locked_placeholder() -> None:
    """Fallback view displayed when no validated Brain-Age outputs exist."""
    st.info(
        "**Not available - separate age-regression model required.**\n\n"
        "Neither the Sleep-EDF staging pipeline nor the OpenNeuro ds004504 dementia classifier defines "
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


def render_brain_age_page(brain_age_dir: Path) -> None:
    st.markdown("### Brain-Age Estimation (Experimental)")

    preds_path = brain_age_dir / "brain_age_predictions.csv"
    feat_path = brain_age_dir / "brain_age_feature_importance.csv"
    meta, metrics = load_brain_age_metadata_and_metrics(brain_age_dir)

    if not preds_path.exists() or not metrics:
        _render_locked_placeholder()
        return

    render_provenance_bar(meta)

    res = load_and_validate_csv(
        path=preds_path,
        required_cols=[
            "subject_id",
            "record_id",
            "sex",
            "chronological_age",
            "predicted_age_raw",
            "predicted_age_corrected",
            "brain_age_gap",
            "gap_ci_low",
            "gap_ci_high",
            "in_domain",
        ],
        numeric_cols=[
            "chronological_age",
            "predicted_age_raw",
            "predicted_age_corrected",
            "brain_age_gap",
            "gap_ci_low",
            "gap_ci_high",
        ],
        key_cols=["record_id"],
    )
    render_validation_messages(res)
    if not res.is_valid:
        return

    df = res.df.copy()
    df["record_label"] = (
        df["record_id"].astype(str)
        + "  |  "
        + df["subject_id"].astype(str)
        + " ("
        + df["chronological_age"].map(lambda v: f"{v:.0f} yrs")
        + ", "
        + df["sex"].astype(str)
        + ")"
    )

    sel_col, info_col = st.columns([1.3, 1.7])
    with sel_col:
        selected_label = st.selectbox(
            "Select de-identified Sleep-EDF overnight recording",
            df["record_label"].tolist(),
        )
    row = df[df["record_label"] == selected_label].iloc[0]

    with info_col:
        se_txt = (
            f"{row['sleep_efficiency_pct']:.1f}%"
            if "sleep_efficiency_pct" in df.columns and pd.notna(row["sleep_efficiency_pct"])
            else "N/A"
        )
        n3_txt = (
            f"{row['pct_n3']:.1f}%"
            if "pct_n3" in df.columns and pd.notna(row["pct_n3"])
            else "N/A"
        )
        st.info(
            f"**Recording `{row['record_id']}`** (`{row['subject_id']}`, Sex: `{row['sex']}`) · "
            f"Sleep Efficiency: **{se_txt}** · N3 Slow-Wave Sleep: **{n3_txt}** · "
            f"Raw CV Estimate: **{row['predicted_age_raw']:.1f} yrs**"
        )

    in_domain = str(row["in_domain"]).strip().lower() in {"true", "1", "yes", "in_domain"}
    if not in_domain:
        st.warning(
            f"Recording `{row['record_id']}` falls outside the validated cohort age domain "
            f"({metrics['age_min']:.0f}–{metrics['age_max']:.0f} yrs). Estimate withheld."
        )
        return

    ci_half = float(metrics.get("ci_95_half_width", (row["gap_ci_high"] - row["gap_ci_low"]) / 2.0))
    gap_val = float(row["brain_age_gap"])
    if gap_val > 5.0:
        gap_accent, gap_bg, gap_fg = "#DC2626", "#FEF2F2", "#B91C1C"
    elif gap_val < -5.0:
        gap_accent, gap_bg, gap_fg = "#16A34A", "#F0FDF4", "#15803D"
    else:
        gap_accent, gap_bg, gap_fg = "#7C3AED", "#F5F3FF", "#6D28D9"

    # Row 1: Subject-level KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Chronological Age",
            f"{row['chronological_age']:.1f} yrs",
            "EDF header ground truth",
            "#2563EB",
            "#EFF6FF",
            "#1D4ED8",
        )
    with c2:
        render_kpi_card(
            "Estimated Brain Age",
            f"{row['predicted_age_corrected']:.1f} yrs",
            f"Bias-corrected (raw {row['predicted_age_raw']:.1f})",
            "#0891B2",
            "#ECFEFF",
            "#0E7490",
        )
    with c3:
        render_kpi_card(
            "Brain-Age Gap (BAG)",
            f"{gap_val:+.1f} yrs",
            f"95% CI [{row['gap_ci_low']:+.1f}, {row['gap_ci_high']:+.1f}]",
            gap_accent,
            gap_bg,
            gap_fg,
        )
    with c4:
        render_kpi_card(
            "Model CV Uncertainty",
            f"+/-{ci_half:.1f} yrs",
            f"Raw MAE {metrics['mae_raw']:.1f} yrs · r={metrics['pearson_r_raw']:.2f}",
            "#0F766E",
            "#F0FDFA",
            "#0F766E",
        )

    # Row 2: Scatter diagnostics (Predicted vs Chronological & Bias-Corrected BAG vs Age)
    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            age_lo = min(float(df["chronological_age"].min()), float(df["predicted_age_raw"].min())) - 4
            age_hi = max(float(df["chronological_age"].max()), float(df["predicted_age_raw"].max())) + 4

            fig_scatter = go.Figure()
            fig_scatter.add_trace(
                go.Scatter(
                    x=[age_lo, age_hi],
                    y=[age_lo, age_hi],
                    mode="lines",
                    name="Identity (y = x)",
                    line=dict(color="#94A3B8", dash="dash", width=1.5),
                    hoverinfo="skip",
                )
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=df["chronological_age"],
                    y=df["predicted_age_raw"],
                    mode="markers",
                    name="Cohort (OOF CV)",
                    text=df["record_id"],
                    marker=dict(size=8, color="#2563EB", opacity=0.72),
                    hovertemplate=(
                        "<b>%{text}</b><br>Chronological: %{x:.1f} yrs<br>"
                        "Raw Predicted: %{y:.1f} yrs<extra></extra>"
                    ),
                )
            )
            fig_scatter.add_trace(
                go.Scatter(
                    x=[row["chronological_age"]],
                    y=[row["predicted_age_raw"]],
                    mode="markers",
                    name=f"Selected ({row['record_id']})",
                    marker=dict(
                        size=13,
                        color="#DC2626",
                        symbol="diamond",
                        line=dict(color="#FFFFFF", width=2),
                    ),
                    hovertemplate=(
                        f"<b>{row['record_id']}</b><br>"
                        "Chronological: %{x:.1f} yrs<br>"
                        "Raw Predicted: %{y:.1f} yrs<extra></extra>"
                    ),
                )
            )
            fig_scatter.update_layout(
                title="Out-of-Fold Predicted vs. Chronological Age (Raw)",
                xaxis_title="Chronological Age (Years)",
                yaxis_title="Predicted Brain Age (Years)",
            )
            fig_scatter = style_plotly_fig(fig_scatter, height=370, show_legend=True)
            fig_scatter.update_layout(
                margin=dict(t=85, b=45, l=55, r=20),
                title=dict(y=0.96, yref="container", x=0.02, xanchor="left"),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    font=dict(size=11),
                ),
            )
            st.plotly_chart(fig_scatter, width="stretch")

    with g2:
        with st.container(border=True):
            x_min = float(df["chronological_age"].min()) - 2
            x_max = float(df["chronological_age"].max()) + 2

            fig_bag = go.Figure()
            fig_bag.add_hrect(
                y0=-ci_half,
                y1=ci_half,
                fillcolor="rgba(15, 118, 110, 0.08)",
                line_width=0,
                annotation_text="95% CV Residual Band",
                annotation_position="top right",
            )
            fig_bag.add_hline(y=0.0, line_dash="dash", line_color="#64748B", line_width=1.4)
            fig_bag.add_trace(
                go.Scatter(
                    x=df["chronological_age"],
                    y=df["brain_age_gap"],
                    mode="markers",
                    name="Cohort BAG",
                    text=df["record_id"],
                    marker=dict(size=8, color="#0891B2", opacity=0.75),
                    hovertemplate=(
                        "<b>%{text}</b><br>Chronological: %{x:.1f} yrs<br>"
                        "Bias-Corrected BAG: %{y:+.1f} yrs<extra></extra>"
                    ),
                )
            )
            fig_bag.add_trace(
                go.Scatter(
                    x=[row["chronological_age"]],
                    y=[row["brain_age_gap"]],
                    mode="markers",
                    name=f"Selected ({row['record_id']})",
                    marker=dict(
                        size=13,
                        color="#DC2626",
                        symbol="diamond",
                        line=dict(color="#FFFFFF", width=2),
                    ),
                    hovertemplate=(
                        f"<b>{row['record_id']}</b><br>"
                        "Chronological: %{x:.1f} yrs<br>"
                        "Bias-Corrected BAG: %{y:+.1f} yrs<extra></extra>"
                    ),
                )
            )
            fig_bag.update_layout(
                title=f"Bias-Corrected Brain-Age Gap vs. Age (r = {metrics['bag_age_correlation']:+.2f})",
                xaxis_title="Chronological Age (Years)",
                yaxis_title="Brain-Age Gap (Years)",
            )
            fig_bag.update_xaxes(range=[x_min, x_max])
            fig_bag = style_plotly_fig(fig_bag, height=370, show_legend=True)
            fig_bag.update_layout(
                margin=dict(t=85, b=45, l=55, r=20),
                title=dict(y=0.96, yref="container", x=0.02, xanchor="left"),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    font=dict(size=11),
                ),
            )
            st.plotly_chart(fig_bag, width="stretch")

    # Row 3: Feature importance drivers & participant-independent validation summary
    f1, f2 = st.columns([1.25, 1.0])
    with f1:
        with st.container(border=True):
            if feat_path.exists():
                feat_res = load_and_validate_csv(
                    path=feat_path,
                    required_cols=["feature_label", "standardized_coef", "abs_coef", "direction"],
                    numeric_cols=["standardized_coef", "abs_coef"],
                )
                if feat_res.is_valid and not feat_res.df.empty:
                    top_df = feat_res.df.head(10).iloc[::-1]
                    colors = [
                        "#DC2626" if c >= 0 else "#2563EB"
                        for c in top_df["standardized_coef"]
                    ]
                    fig_imp = go.Figure(
                        go.Bar(
                            x=top_df["standardized_coef"],
                            y=top_df["feature_label"],
                            orientation="h",
                            marker_color=colors,
                            hovertemplate="<b>%{y}</b><br>Std. Ridge Weight: %{x:+.3f}<extra></extra>",
                        )
                    )
                    fig_imp.add_vline(x=0.0, line_color="#475569", line_width=1.2)
                    fig_imp.update_layout(
                        title="Top 10 Sleep EEG Biomarker Drivers (Standardized Ridge Weights)",
                        xaxis_title="Standardized Weight (Blue = Younger | Red = Older Brain Age)",
                        yaxis_title="",
                    )
                    st.plotly_chart(style_plotly_fig(fig_imp, height=340, show_legend=False), width="stretch")
                else:
                    st.info("Feature importance table could not be validated.")
            else:
                st.info("Feature importance file (`brain_age_feature_importance.csv`) not found.")

    with f2:
        with st.container(border=True):
            st.markdown("<p class='sg-section-title'>Participant-Independent CV Validation</p>", unsafe_allow_html=True)
            val_table = pd.DataFrame(
                [
                    ("Cohort & Protocol", f"{metrics['n_subjects']} subjects ({metrics['n_recordings']} nights) · {metrics['cv_folds']}-fold GroupKFold"),
                    ("Validated Age Domain", f"{metrics['age_min']:.0f} – {metrics['age_max']:.0f} years (healthy adults)"),
                    ("Raw Out-of-Fold MAE / RMSE", f"{metrics['mae_raw']:.2f} yrs / {metrics['rmse_raw']:.2f} yrs"),
                    ("Raw Correlation (Pearson r / R²)", f"r = {metrics['pearson_r_raw']:.3f}  (R² = {metrics['r2_raw']:.3f})"),
                    ("Bias-Corrected BAG MAE / SD", f"{metrics['mae_bias_corrected_gap']:.2f} yrs / ±{metrics['residual_std']:.2f} yrs"),
                    ("95% Uncertainty Half-Width", f"±{metrics['ci_95_half_width']:.2f} yrs"),
                    ("Post-Calibration BAG–Age r", f"{metrics['bag_age_correlation']:+.3f} (target ≈ 0.00)"),
                ],
                columns=["Validation Metric", "Observed Result"],
            )
            st.dataframe(val_table, width="stretch", hide_index=True)
            st.caption(
                "Trained strictly on PhysioNet Sleep-EDF Expanded (ODC-By 1.0) overnight EEG. "
                "Never derived from OpenNeuro ds004504 dementia labels. Research prototype only."
            )

    with st.expander("Inspect Cohort Predictions Table & Download CSV"):
        display_cols = [
            c
            for c in [
                "subject_id",
                "record_id",
                "sex",
                "chronological_age",
                "predicted_age_raw",
                "predicted_age_corrected",
                "brain_age_gap",
                "gap_ci_low",
                "gap_ci_high",
                "sleep_efficiency_pct",
                "pct_n3",
            ]
            if c in df.columns
        ]
        st.dataframe(df[display_cols], width="stretch", hide_index=True)
        st.download_button(
            label="Download brain_age_predictions.csv",
            data=df[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="brain_age_predictions.csv",
            mime="text/csv",
        )
