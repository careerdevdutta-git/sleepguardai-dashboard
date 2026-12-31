import html
import json
from pathlib import Path
from typing import Any

from PIL import Image
import streamlit as st

REQUIRED_METADATA_FIELDS = [
    "project",
    "dataset",
    "dataset_version",
    "run_id",
    "created_at",
    "pipeline_version",
    "model_version",
    "label_definition",
    "validation_protocol",
]


def load_json_safe(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Safely load a JSON file. Returns (data, error_message)."""
    if not path.exists():
        return None, f"Metadata file missing: `{path.name}`"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, f"Invalid JSON structure in `{path.name}` (expected object)."
        return data, None
    except Exception as exc:
        return None, f"Failed to parse `{path.name}`: {exc}"


def load_image_safe(path: Path) -> Image.Image | None:
    """Safely open a saved static figure (PNG/JPG) via Pillow."""
    if not path.exists():
        return None
    try:
        return Image.open(path)
    except Exception:
        return None


def get_status_label(metadata: dict[str, Any] | None) -> str:
    """Return an explicit UI status badge label."""
    if metadata is None:
        return "Validation incomplete"
    return str(metadata.get("data_status", "Research data"))


def normalize_brain_age_metadata(
    raw_meta: dict[str, Any] | None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Map Brain-Age run_metadata.json into the standard dashboard provenance schema."""
    if not raw_meta:
        return None
    mode = str((metrics or {}).get("mode", "sleep_edf"))
    return {
        "project": raw_meta.get("project", "SleepGuardAI"),
        "data_status": raw_meta.get("data_status", "Real Sleep-EDF · Research only"),
        "dataset": raw_meta.get("dataset", "PhysioNet Sleep-EDF Expanded (Sleep Cassette)"),
        "dataset_version": raw_meta.get("dataset_version", "v1.0.0"),
        "run_id": raw_meta.get("run_id", f"brain-age-{mode}"),
        "created_at": raw_meta.get("created_at", raw_meta.get("generated_utc", "N/A")),
        "pipeline_version": raw_meta.get("pipeline_version", "sleep-eeg-brain-age-v1"),
        "model_version": raw_meta.get("model_version", raw_meta.get("model_family", "RidgeCV")),
        "label_definition": raw_meta.get(
            "label_definition",
            "Chronological age (years) from EDF patient header; healthy adults",
        ),
        "validation_protocol": raw_meta.get(
            "validation_protocol",
            raw_meta.get("cv_strategy", "5-fold GroupKFold by subject_id"),
        ),
        **raw_meta,
    }


def load_brain_age_metadata_and_metrics(
    brain_age_dir: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load normalized Brain-Age metadata and CV metrics if present."""
    raw_meta, _ = load_json_safe(brain_age_dir / "run_metadata.json")
    metrics, _ = load_json_safe(brain_age_dir / "brain_age_metrics.json")
    norm_meta = normalize_brain_age_metadata(raw_meta, metrics)
    return norm_meta, metrics


def render_provenance_bar(metadata: dict[str, Any] | None, error: str | None = None) -> None:
    """Display compact horizontal provenance strip near page top."""
    if error:
        st.warning(error)
        return
    if not metadata:
        st.info("Provenance metadata not loaded (`run_metadata.json`). Status: **Validation incomplete**")
        return

    missing_keys = [k for k in REQUIRED_METADATA_FIELDS if k not in metadata]
    if missing_keys:
        st.warning(f"Metadata is missing recommended fields: {missing_keys}")

    status = html.escape(get_status_label(metadata))
    dataset = html.escape(str(metadata.get("dataset", "N/A")))
    dver = html.escape(str(metadata.get("dataset_version", "N/A")))
    run_id = html.escape(str(metadata.get("run_id", "N/A")))
    created = html.escape(str(metadata.get("created_at", "N/A")))
    pver = html.escape(str(metadata.get("pipeline_version", "N/A")))
    mver = html.escape(str(metadata.get("model_version", "N/A")))

    prov_html = (
        "<div class='sg-prov'>"
        f"<span><strong>Status:</strong> {status}</span>"
        f"<span><strong>Dataset:</strong> {dataset} ({dver})</span>"
        f"<span><strong>Run ID:</strong> <code>{run_id}</code></span>"
        f"<span><strong>Date:</strong> {created}</span>"
        f"<span><strong>Pipeline / Model:</strong> <code>{pver}</code> / <code>{mver}</code></span>"
        "</div>"
    )
    st.markdown(prov_html, unsafe_allow_html=True)
