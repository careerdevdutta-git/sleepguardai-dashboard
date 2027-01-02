from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.brain_age_views import render_brain_age_page
from src.dementia_views import render_dementia_page
from src.io_utils import (
    get_status_label,
    load_brain_age_metadata_and_metrics,
    load_json_safe,
)
from src.report_utils import render_reports_page
from src.sleep_views import BAND_COLS, render_eeg_signals_page, render_sleep_analysis_page
from src.ui_theme import (
    BAND_PALETTE,
    build_hypnogram_fig,
    inject_custom_css,
    render_app_header,
    render_footer_disclaimer,
    render_kpi_card,
    render_sidebar_brand,
    render_sidebar_footer,
    style_plotly_fig,
)
from src.validation import VALID_DEMENTIA_GROUPS, VALID_SLEEP_STAGES, load_and_validate_csv

ROOT = Path(__file__).parent
INPUTS = ROOT / "inputs"
SLEEP_DIR = INPUTS / "sleep_eeg"
DEMENTIA_DIR = INPUTS / "dementia_eeg"
BRAIN_AGE_DIR = INPUTS / "brain_age"
ASSETS_DIR = ROOT / "assets"
EXPORTS_DIR = ROOT / "outputs" / "exports"

st.set_page_config(
    page_title="SleepGuardAI | Research Dashboard",
    page_icon="🧠",
    layout="wide",
)

inject_custom_css()

sleep_meta, _ = load_json_safe(SLEEP_DIR / "run_metadata.json")
dementia_meta, _ = load_json_safe(DEMENTIA_DIR / "run_metadata.json")
brain_age_meta, brain_age_metrics = load_brain_age_metadata_and_metrics(BRAIN_AGE_DIR)
overall_status = get_status_label(sleep_meta or dementia_meta or brain_age_meta)

NAV_ITEMS = [
    ("Overview", ":material/dashboard:"),
    ("Sleep Analysis", ":material/bedtime:"),
    ("EEG Signals", ":material/monitoring:"),
    ("Dementia-Associated EEG", ":material/neurology:"),
    ("Brain Age (Experimental)", ":material/science:"),
    ("Reports", ":material/description:"),
    ("About", ":material/info:"),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"


def _select_page(target_page: str) -> None:
    st.session_state["active_page"] = target_page


render_sidebar_brand()
for idx, (label, icon) in enumerate(NAV_ITEMS):
    is_active = st.session_state["active_page"] == label
    st.sidebar.button(
        label,
        key=f"nav_{idx}",
        icon=icon,
        type="primary" if is_active else "tertiary",
        width="stretch",
        on_click=_select_page,
        args=(label,),
    )
render_sidebar_footer()

page = st.session_state["active_page"]
render_app_header(overall_status)


def render_overview() -> None:
    sleep_res = load_and_validate_csv(
        SLEEP_DIR / "sleep_eeg_features.csv",
        required_cols=["subject_id", "epoch", "quality_score", "low_quality"],
        numeric_cols=["epoch", "quality_score"] + BAND_COLS,
        allowed_labels={"stage": VALID_SLEEP_STAGES},
    )
    dementia_res = load_and_validate_csv(
        DEMENTIA_DIR / "dementia_predictions.csv",
        required_cols=["subject_id", "predicted_group", "model_version"],
        allowed_labels={"predicted_group": VALID_DEMENTIA_GROUPS},
    )
    metrics_res = load_and_validate_csv(
        DEMENTIA_DIR / "model_metrics.csv",
        required_cols=["model_name", "metric", "mean", "sd", "evaluation_protocol", "n_participants"],
        numeric_cols=["mean", "sd", "n_participants"],
    )
    brain_age_res = load_and_validate_csv(
        BRAIN_AGE_DIR / "brain_age_predictions.csv",
        required_cols=["subject_id", "record_id", "chronological_age", "predicted_age_corrected", "brain_age_gap"],
        numeric_cols=["chronological_age", "predicted_age_corrected", "brain_age_gap"],
        key_cols=["record_id"],
    )

    # Row 1: 4 Figure-1-style top-accent KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if sleep_res.is_valid:
            n_rec = sleep_res.df["subject_id"].nunique()
            n_sub = (
                sleep_res.df["participant_id"].nunique()
                if "participant_id" in sleep_res.df.columns
                else n_rec
            )
            sub_txt = (
                f"{n_sub} subj · {n_rec} nights (30s)"
                if n_sub != n_rec
                else f"{n_sub} subjects (30s epochs)"
            )
            render_kpi_card("Sleep EEG Epochs", f"{len(sleep_res.df):,}", sub_txt, "#2563EB", "#EFF6FF", "#1D4ED8")
        else:
            render_kpi_card("Sleep EEG Epochs", "Awaiting data", "Sleep-EDF input missing", "#2563EB", "#F1F5F9", "#475569")
    with c2:
        if sleep_res.is_valid:
            render_kpi_card("EEG Signal Quality", f"{sleep_res.df['quality_score'].mean():.2f}", "Heuristic score (0-1)", "#16A34A", "#F0FDF4", "#15803D")
        else:
            render_kpi_card("EEG Signal Quality", "Awaiting data", "Quality table missing", "#16A34A", "#F1F5F9", "#475569")
    with c3:
        if dementia_res.is_valid and metrics_res.is_valid:
            macro_row = metrics_res.df[metrics_res.df["metric"].str.lower().str.contains("macro")]
            f1_txt = f"{macro_row.iloc[0]['mean']:.2f}" if not macro_row.empty else "Loaded"
            render_kpi_card("Dementia CV Macro-F1", f1_txt, f"{len(dementia_res.df)} records (separate task)", "#7C3AED", "#F5F3FF", "#6D28D9")
        else:
            render_kpi_card("Dementia EEG Model", "Awaiting data", "OpenNeuro input missing", "#7C3AED", "#F1F5F9", "#475569")
    with c4:
        if brain_age_res.is_valid and brain_age_metrics:
            render_kpi_card(
                "Brain-Age CV MAE",
                f"{brain_age_metrics['mae_raw']:.1f} yrs",
                f"{brain_age_metrics['n_subjects']} subj · r={brain_age_metrics['pearson_r_raw']:.2f}",
                "#0891B2",
                "#ECFEFF",
                "#0E7490",
            )
        else:
            render_kpi_card("Brain-Age Gap", "Unavailable", "Model required", "#0891B2", "#ECFEFF", "#0E7490")

    # Row 2: Live preview charts (Sleep-EDF dataset only)
    p1, p2 = st.columns([1.2, 1.0])
    with p1:
        with st.container(border=True):
            if sleep_res.is_valid and "stage" in sleep_res.df.columns and sleep_res.df["stage"].notna().any():
                first_sub = sorted(sleep_res.df["subject_id"].astype(str).unique())[0]
                sdf = sleep_res.df[sleep_res.df["subject_id"].astype(str) == first_sub].sort_values("epoch").copy()
                sdf["time_hours"] = (sdf["epoch"] * 30.0) / 3600.0
                fig_hyp = build_hypnogram_fig(
                    sdf,
                    title=f"Overnight Sleep Timeline ({first_sub})",
                    stage_col="stage",
                    line_color="#1E3A8A",
                    height=290,
                )
                st.plotly_chart(fig_hyp, width="stretch")
            else:
                st.markdown("<p class='sg-section-title'>Overnight Sleep Timeline</p>", unsafe_allow_html=True)
                st.info("Awaiting validated Sleep-EDF stage data.")

    with p2:
        with st.container(border=True):
            avail_bands = [b for b in BAND_COLS if sleep_res.is_valid and b in sleep_res.df.columns]
            if avail_bands:
                summary = pd.DataFrame(
                    {
                        "Band": [b.replace("_power", "").title() for b in avail_bands],
                        "Mean Power": [sleep_res.df[b].mean() for b in avail_bands],
                        "SD": [sleep_res.df[b].std() for b in avail_bands],
                    }
                )
                fig_b = px.bar(
                    summary,
                    x="Band",
                    y="Mean Power",
                    error_y="SD",
                    color="Band",
                    color_discrete_map=BAND_PALETTE,
                    title="Sleep Biomarker Trends (Mean +/- SD)",
                    labels={"Mean Power": "Normalized Power"},
                )
                st.plotly_chart(style_plotly_fig(fig_b, height=290, show_legend=False), width="stretch")
            else:
                st.markdown("<p class='sg-section-title'>Sleep Biomarker Trends</p>", unsafe_allow_html=True)
                st.info("Awaiting validated spectral band-power features.")

    # Row 3: Separate module status panels (never combined into a single risk score)
    b1, b2 = st.columns([1.2, 1.0])
    with b1:
        with st.container(border=True):
            st.markdown("<p class='sg-section-title'>Dementia-Associated EEG Model Output (OpenNeuro ds004504)</p>", unsafe_allow_html=True)
            if dementia_res.is_valid:
                grp_counts = dementia_res.df["predicted_group"].value_counts().to_dict()
                chip_txt = "Demo only" if "demo" in overall_status.lower() else "Research only"
                rows_html = (
                    "<div class='sg-row'><span><strong>AD</strong> &nbsp;(Alzheimer&rsquo;s Disease)</span>"
                    f"<span class='sg-chip'>{grp_counts.get('AD', 0)} records &middot; {chip_txt}</span></div>"
                    "<div class='sg-row'><span><strong>FTD</strong> &nbsp;(Frontotemporal Dementia)</span>"
                    f"<span class='sg-chip'>{grp_counts.get('FTD', 0)} records &middot; {chip_txt}</span></div>"
                    "<div class='sg-row'><span><strong>CN</strong> &nbsp;(Healthy Control)</span>"
                    f"<span class='sg-chip'>{grp_counts.get('CN', 0)} records &middot; {chip_txt}</span></div>"
                )
                st.markdown(rows_html, unsafe_allow_html=True)
            else:
                st.info("Awaiting validated OpenNeuro ds004504 outputs.")
            st.caption("Separate resting-state task &mdash; never combined with Sleep-EDF outputs into a clinical risk score.")

    with b2:
        with st.container(border=True):
            st.markdown("<p class='sg-section-title'>Brain-Age Estimation (Experimental)</p>", unsafe_allow_html=True)
            if brain_age_res.is_valid and brain_age_metrics:
                ba_html = (
                    "<div class='sg-row'><span>Cohort (Sleep-EDF)</span>"
                    f"<strong>{brain_age_metrics['n_subjects']} subj &middot; {brain_age_metrics['n_recordings']} nights</strong></div>"
                    "<div class='sg-row'><span>CV MAE / Pearson r</span>"
                    f"<strong>{brain_age_metrics['mae_raw']:.2f} yrs / r = {brain_age_metrics['pearson_r_raw']:.2f}</strong></div>"
                    "<div class='sg-row'><span>Validated Domain</span>"
                    f"<span class='sg-chip'>{brain_age_metrics['age_min']:.0f}&ndash;{brain_age_metrics['age_max']:.0f} yrs &middot; Research only</span></div>"
                )
                st.markdown(ba_html, unsafe_allow_html=True)
                st.caption("Participant-independent 5-fold GroupKFold RidgeCV &mdash; never derived from dementia labels.")
            else:
                ba_html = (
                    "<div class='sg-row'><span>Chronological Age</span><strong>&mdash;</strong></div>"
                    "<div class='sg-row'><span>Estimated Brain Age</span><strong>&mdash;</strong></div>"
                    "<div class='sg-row'><span>Status</span>"
                    "<span class='sg-chip'>Requires separately validated model</span></div>"
                )
                st.markdown(ba_html, unsafe_allow_html=True)
                st.caption("Brain age is never derived from the AD / FTD / CN group classifier.")

    with st.expander("Inspect Raw Pipeline Provenance Metadata (JSON)"):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown("**Sleep EEG (`sleep_eeg/run_metadata.json`)**")
            if sleep_meta:
                st.json(sleep_meta)
            else:
                st.warning("Missing `inputs/sleep_eeg/run_metadata.json`.")
        with col_b:
            st.markdown("**Dementia EEG (`dementia_eeg/run_metadata.json`)**")
            if dementia_meta:
                st.json(dementia_meta)
            else:
                st.warning("Missing `inputs/dementia_eeg/run_metadata.json`.")
        with col_c:
            st.markdown("**Brain Age (`brain_age/run_metadata.json`)**")
            if brain_age_meta:
                st.json(brain_age_meta)
            else:
                st.info("No `inputs/brain_age/run_metadata.json` generated yet.")


def render_about() -> None:
    st.markdown("### About SleepGuardAI")
    with st.container(border=True):
        st.markdown(
            """
            **SleepGuardAI** is a local browser-based Python research dashboard developed under the
            **COIR (MedTech), KIIT Deemed to be University** B.Tech Internship (2026-2027).

            ### Independent Modules
            - **Sleep EEG (Sleep-EDF Expanded):** 30-second overnight PSG epochs, heuristic signal-quality screening,
              spectral band powers, verified sleep-stage annotations, and baseline sleep-stage classification.
            - **Dementia-Associated EEG (OpenNeuro ds004504):** Resting-state eyes-closed EEG participant-level
              features, subject-level AD / FTD / CN classification metrics, and explainable ML (permutation importance / SHAP).
            - **Brain-Age Estimation (Experimental):** Dedicated participant-independent RidgeCV age-regression model
              trained strictly on Sleep-EDF Expanded healthy-adult overnight EEG with fold-safe linear age-bias
              calibration and 95% CV uncertainty intervals (locked automatically if model outputs are absent).

            ### Ethics, Privacy & Responsible Use
            - Uses de-identified research IDs (`subject_id` / `record_id`) only - zero personally identifiable information (PII).
            - Never combines Sleep-EDF and OpenNeuro outputs into a clinical risk score.
            - **Persistent disclaimer:** Research prototype only. Not for diagnosis, treatment decisions or emergency use.
            """
        )


if page == "Overview":
    render_overview()
elif page == "Sleep Analysis":
    render_sleep_analysis_page(SLEEP_DIR, ASSETS_DIR)
elif page == "EEG Signals":
    render_eeg_signals_page(SLEEP_DIR, ASSETS_DIR)
elif page == "Dementia-Associated EEG":
    render_dementia_page(DEMENTIA_DIR, ASSETS_DIR)
elif page == "Brain Age (Experimental)":
    render_brain_age_page(BRAIN_AGE_DIR)
elif page == "Reports":
    render_reports_page(INPUTS, EXPORTS_DIR)
elif page == "About":
    render_about()

render_footer_disclaimer()
