from datetime import datetime, timezone
from pathlib import Path
import streamlit as st

from src.io_utils import load_json_safe
from src.validation import VALID_DEMENTIA_GROUPS, VALID_SLEEP_STAGES, load_and_validate_csv


def build_session_report_md(
    sleep_meta: dict | None,
    dementia_meta: dict | None,
    sleep_rows: int,
    dementia_rows: int,
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def _fmt(meta: dict | None, key: str) -> str:
        return str(meta.get(key, "Not available")) if meta else "Not available"

    return f"""# SleepGuardAI Research Session Report

**Generated:** {timestamp}
**Notice:** Research prototype only. Not for diagnosis, treatment decisions or emergency use.

---

## 1. Sleep EEG Module (Sleep-EDF Expanded)
- **Status:** {_fmt(sleep_meta, "data_status")}
- **Dataset / Version:** {_fmt(sleep_meta, "dataset")} ({_fmt(sleep_meta, "dataset_version")})
- **Run ID:** `{_fmt(sleep_meta, "run_id")}`
- **Pipeline / Model Version:** `{_fmt(sleep_meta, "pipeline_version")}` / `{_fmt(sleep_meta, "model_version")}`
- **Validation Protocol:** {_fmt(sleep_meta, "validation_protocol")}
- **Validated Epochs Loaded:** {sleep_rows}

## 2. Dementia-Associated EEG Module (OpenNeuro ds004504)
- **Status:** {_fmt(dementia_meta, "data_status")}
- **Dataset / Version:** {_fmt(dementia_meta, "dataset")} ({_fmt(dementia_meta, "dataset_version")})
- **Run ID:** `{_fmt(dementia_meta, "run_id")}`
- **Pipeline / Model Version:** `{_fmt(dementia_meta, "pipeline_version")}` / `{_fmt(dementia_meta, "model_version")}`
- **Validation Protocol:** {_fmt(dementia_meta, "validation_protocol")}
- **Validated Participant Records Loaded:** {dementia_rows}

## 3. Brain-Age Module (Experimental)
- **Status:** Model unavailable - requires separately trained and participant-independently validated age-regression model.

---

## 4. Scientific Separation & Ethical Guardrail
Sleep-EDF overnight EEG outputs and OpenNeuro ds004504 resting-state EEG outputs originate from completely separate cohorts and prediction tasks. They are presented side by side solely as a software integration layer and must not be combined into a single dementia-risk score or clinical diagnosis.
"""


def render_reports_page(inputs_dir: Path, exports_dir: Path) -> None:
    st.markdown("### Reports & Approved Exports")
    st.caption("Downloads are enabled only after schema validation and provenance checks pass.")

    sleep_dir = inputs_dir / "sleep_eeg"
    dementia_dir = inputs_dir / "dementia_eeg"

    sleep_meta, _ = load_json_safe(sleep_dir / "run_metadata.json")
    dementia_meta, _ = load_json_safe(dementia_dir / "run_metadata.json")

    sleep_res = load_and_validate_csv(
        sleep_dir / "sleep_eeg_features.csv",
        required_cols=["subject_id", "epoch", "quality_score", "low_quality"],
        numeric_cols=["epoch", "quality_score"],
        allowed_labels={"stage": VALID_SLEEP_STAGES},
    )
    dementia_res = load_and_validate_csv(
        dementia_dir / "dementia_predictions.csv",
        required_cols=["subject_id", "predicted_group", "model_version"],
        allowed_labels={"predicted_group": VALID_DEMENTIA_GROUPS},
    )
    metrics_res = load_and_validate_csv(
        dementia_dir / "model_metrics.csv",
        required_cols=["model_name", "metric", "mean", "sd", "evaluation_protocol", "n_participants"],
        numeric_cols=["mean", "sd", "n_participants"],
    )

    with st.container(border=True):
        st.markdown("<p class='sg-section-title'>1. Download Session Provenance Report</p>", unsafe_allow_html=True)
        report_md = build_session_report_md(
            sleep_meta=sleep_meta,
            dementia_meta=dementia_meta,
            sleep_rows=len(sleep_res.df) if sleep_res.is_valid else 0,
            dementia_rows=len(dementia_res.df) if dementia_res.is_valid else 0,
        )
        with st.expander("Preview Session Report"):
            st.markdown(report_md)

        st.download_button(
            label="Download Session Report (.md)",
            data=report_md.encode("utf-8"),
            file_name="sleepguardai_session_report.md",
            mime="text/markdown",
        )

    with st.container(border=True):
        st.markdown("<p class='sg-section-title'>2. Download Validated CSV Tables</p>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            if sleep_res.is_valid:
                st.download_button(
                    "Sleep EEG Features (.csv)",
                    data=sleep_res.df.to_csv(index=False).encode("utf-8"),
                    file_name="validated_sleep_eeg_features.csv",
                    mime="text/csv",
                )
            else:
                st.warning("Sleep EEG CSV unavailable / invalid.")

        with col2:
            if dementia_res.is_valid:
                st.download_button(
                    "Dementia Predictions (.csv)",
                    data=dementia_res.df.to_csv(index=False).encode("utf-8"),
                    file_name="validated_dementia_predictions.csv",
                    mime="text/csv",
                )
            else:
                st.warning("Dementia Predictions CSV unavailable / invalid.")

        with col3:
            if metrics_res.is_valid:
                st.download_button(
                    "Dementia CV Metrics (.csv)",
                    data=metrics_res.df.to_csv(index=False).encode("utf-8"),
                    file_name="validated_model_metrics.csv",
                    mime="text/csv",
                )
            else:
                st.warning("Model Metrics CSV unavailable / invalid.")
