from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.io_utils import load_image_safe, load_json_safe, render_provenance_bar
from src.ui_theme import (
    BAND_PALETTE,
    build_hypnogram_fig,
    render_kpi_card,
    style_plotly_fig,
)
from src.validation import (
    SLEEP_STAGE_ORDER,
    VALID_SLEEP_STAGES,
    load_and_validate_csv,
    render_validation_messages,
)

BAND_COLS = ["delta_power", "theta_power", "alpha_power", "sigma_power", "beta_power"]
STAGE_COLORS = {
    "Wake": "#F59E0B",
    "N1": "#93C5FD",
    "N2": "#3B82F6",
    "N3": "#1E3A8A",
    "REM": "#8B5CF6",
}


def _load_sleep_features(sleep_dir: Path):
    return load_and_validate_csv(
        path=sleep_dir / "sleep_eeg_features.csv",
        required_cols=["subject_id", "epoch", "quality_score", "low_quality"],
        numeric_cols=["epoch", "quality_score"] + BAND_COLS,
        key_cols=["subject_id", "epoch"],
        allowed_labels={"stage": VALID_SLEEP_STAGES},
    )


def render_sleep_analysis_page(sleep_dir: Path, assets_dir: Path) -> None:
    st.markdown("### Sleep Analysis (Sleep-EDF Expanded)")
    meta, meta_err = load_json_safe(sleep_dir / "run_metadata.json")
    render_provenance_bar(meta, meta_err)

    st.info(
        "Scope note: Sleep-EDF contains overnight PSG EEG segmented into 30-second epochs. "
        "Sleep-stage outputs are not a sleep-disorder diagnosis and do not measure dementia risk."
    )

    feat_res = _load_sleep_features(sleep_dir)
    render_validation_messages(feat_res)
    if not feat_res.is_valid:
        return

    df_all = feat_res.df.copy()
    subjects = sorted(df_all["subject_id"].astype(str).unique())
    selected_sub = st.selectbox("Select de-identified subject ID", subjects, key="sleep_subject")
    df = df_all[df_all["subject_id"].astype(str) == selected_sub].sort_values("epoch").copy()
    df["time_hours"] = (df["epoch"] * 30.0) / 3600.0

    total_epochs = len(df)
    low_q_pct = (df["low_quality"].astype(bool).mean() * 100.0) if total_epochs else 0.0
    valid_epochs = int((~df["low_quality"].astype(bool)).sum())
    mean_q = df["quality_score"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Valid Epochs", f"{valid_epochs} / {total_epochs}", "30-second windows", "#2563EB", "#EFF6FF", "#1D4ED8")
    with c2:
        render_kpi_card("Recording Duration", f"{(total_epochs * 30) / 3600:.2f} hrs", f"Subject {selected_sub}", "#16A34A", "#F0FDF4", "#15803D")
    with c3:
        render_kpi_card("Mean Quality Score", f"{mean_q:.2f}", "Heuristic (0-1)", "#7C3AED", "#F5F3FF", "#6D28D9")
    with c4:
        render_kpi_card("Flagged Epochs", f"{low_q_pct:.1f}%", "Low-quality screen", "#EA580C", "#FFF7ED", "#C2410C")

    if "stage" in df.columns and df["stage"].notna().any():
        df["stage"] = pd.Categorical(df["stage"], categories=SLEEP_STAGE_ORDER, ordered=True)

        with st.container(border=True):
            fig_timeline = build_hypnogram_fig(
                df,
                title=f"Verified Expert Hypnogram Sequence - {selected_sub}",
                stage_col="stage",
                line_color="#1E3A8A",
                height=330,
            )
            st.plotly_chart(fig_timeline, width="stretch")

        counts = (
            df["stage"]
            .value_counts()
            .reindex(SLEEP_STAGE_ORDER, fill_value=0)
            .rename_axis("Stage")
            .reset_index(name="Epochs")
        )
        counts["Duration (min)"] = counts["Epochs"] * 0.5
        counts["Percentage (%)"] = (counts["Epochs"] / total_epochs * 100.0).round(2)

        col_chart, col_tbl = st.columns([2, 1])
        with col_chart:
            with st.container(border=True):
                fig_bar = px.bar(
                    counts,
                    x="Stage",
                    y="Duration (min)",
                    color="Stage",
                    color_discrete_map=STAGE_COLORS,
                    text="Percentage (%)",
                    title="Sleep-Stage Duration (Minutes) & Percentage",
                )
                fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_bar.update_yaxes(range=[0, counts["Duration (min)"].max() * 1.18])
                st.plotly_chart(style_plotly_fig(fig_bar, height=320, show_legend=False), width="stretch")
        with col_tbl:
            with st.container(border=True):
                st.markdown("<p class='sg-section-title'>Stage Summary Table</p>", unsafe_allow_html=True)
                st.dataframe(counts, width="stretch", hide_index=True)
    else:
        st.info("Verified `stage` annotations are not present in `sleep_eeg_features.csv`.")

    pred_path = sleep_dir / "sleep_stage_predictions.csv"
    if pred_path.exists():
        pred_res = load_and_validate_csv(
            path=pred_path,
            required_cols=["subject_id", "epoch", "predicted_stage"],
            numeric_cols=["epoch"],
            key_cols=["subject_id", "epoch"],
            allowed_labels={"predicted_stage": VALID_SLEEP_STAGES},
        )
        render_validation_messages(pred_res)
        if pred_res.is_valid:
            pdf = pred_res.df[pred_res.df["subject_id"].astype(str) == selected_sub].sort_values("epoch").copy()
            if not pdf.empty:
                pdf["time_hours"] = (pdf["epoch"] * 30.0) / 3600.0
                with st.container(border=True):
                    fig_pred = build_hypnogram_fig(
                        pdf,
                        title=f"Model-Predicted Sleep-Stage Sequence (Not Expert Hypnogram) - {selected_sub}",
                        stage_col="predicted_stage",
                        line_color="#0F766E",
                        height=300,
                    )
                    st.plotly_chart(fig_pred, width="stretch")

    with st.expander("Inspect Validated Feature Table (First 100 Epochs)"):
        st.dataframe(df.head(100), width="stretch", hide_index=True)


def render_eeg_signals_page(sleep_dir: Path, assets_dir: Path) -> None:
    st.markdown("### EEG Signal Quality & Spectral Biomarkers")
    meta, meta_err = load_json_safe(sleep_dir / "run_metadata.json")
    render_provenance_bar(meta, meta_err)

    feat_res = _load_sleep_features(sleep_dir)
    qual_res = load_and_validate_csv(
        path=sleep_dir / "quality_scores.csv",
        required_cols=[
            "subject_id",
            "epoch",
            "quality_score",
            "low_quality",
            "peak_abs_uV",
            "std_uV",
            "flat_fraction",
        ],
        numeric_cols=["epoch", "quality_score", "peak_abs_uV", "std_uV", "flat_fraction"],
        key_cols=["subject_id", "epoch"],
    )

    render_validation_messages(feat_res)
    render_validation_messages(qual_res)
    if not feat_res.is_valid:
        return

    df_all = feat_res.df
    subjects = sorted(df_all["subject_id"].astype(str).unique())
    selected_sub = st.selectbox("Select de-identified subject ID", subjects, key="eeg_sig_subject")
    df_feat = df_all[df_all["subject_id"].astype(str) == selected_sub].sort_values("epoch").copy()
    df_feat["time_hours"] = (df_feat["epoch"] * 30.0) / 3600.0

    available_bands = [c for c in BAND_COLS if c in df_feat.columns]
    if available_bands:
        with st.container(border=True):
            st.markdown("<p class='sg-section-title'>Spectral Band-Power Trends Across Overnight Recording</p>", unsafe_allow_html=True)
            selected_bands = st.multiselect(
                "Select frequency bands to display (normalized relative power units)",
                available_bands,
                default=available_bands,
            )
            if selected_bands:
                color_map = {b: BAND_PALETTE.get(b.replace("_power", "").title(), "#0F766E") for b in selected_bands}
                fig_bands = px.line(
                    df_feat,
                    x="time_hours",
                    y=selected_bands,
                    color_discrete_map=color_map,
                    labels={"time_hours": "Time (Hours)", "value": "Band Power (a.u.)", "variable": "Band"},
                    title=f"EEG Band-Power Dynamics by 30-Second Epoch - {selected_sub}",
                )
                st.plotly_chart(style_plotly_fig(fig_bands, height=340), width="stretch")

        summary = pd.DataFrame(
            {
                "Band": [b.replace("_power", "").title() for b in available_bands],
                "Mean Power": [df_feat[b].mean() for b in available_bands],
                "SD": [df_feat[b].std() for b in available_bands],
            }
        )
        col_l, col_r = st.columns(2)
        with col_l:
            with st.container(border=True):
                fig_mean_bands = px.bar(
                    summary,
                    x="Band",
                    y="Mean Power",
                    error_y="SD",
                    color="Band",
                    color_discrete_map=BAND_PALETTE,
                    title="Overnight Mean +/- SD EEG Band Power",
                    labels={"Mean Power": "Normalized Power"},
                )
                st.plotly_chart(style_plotly_fig(fig_mean_bands, height=320, show_legend=False), width="stretch")
        with col_r:
            with st.container(border=True):
                fig_q = px.histogram(
                    df_feat,
                    x="quality_score",
                    nbins=20,
                    color_discrete_sequence=["#0F766E"],
                    labels={"quality_score": "Heuristic Quality Score (0-1)"},
                    title=f"Epoch Quality Screening Distribution - {selected_sub}",
                )
                st.plotly_chart(style_plotly_fig(fig_q, height=320, show_legend=False), width="stretch")

    st.caption("Heuristic screening metrics only - not a clinically validated signal-quality index.")

    if qual_res.is_valid:
        qdf = qual_res.df[qual_res.df["subject_id"].astype(str) == selected_sub].copy()
        flagged = qdf[qdf["low_quality"].astype(bool)]
        with st.container(border=True):
            st.markdown(f"<p class='sg-section-title'>Flagged Low-Quality Epochs ({len(flagged)} epochs)</p>", unsafe_allow_html=True)
            if flagged.empty:
                st.success("No epochs flagged as low quality for this subject.")
            else:
                st.dataframe(flagged.head(100), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown("<p class='sg-section-title'>Saved Pipeline PSD / EEG Figure</p>", unsafe_allow_html=True)
        psd_img = load_image_safe(assets_dir / "psd_overview_demo.png")
        if psd_img is not None:
            st.image(psd_img, caption="Pre-exported Power Spectral Density (PSD) plot from the Sleep EEG pipeline.")
        else:
            st.info("No static PSD figure found in `assets/psd_overview_demo.png`.")
