from pathlib import Path
import pandas as pd
from src.validation import VALID_DEMENTIA_GROUPS, VALID_SLEEP_STAGES, load_and_validate_csv


def test_missing_file_returns_error(tmp_path: Path):
    res = load_and_validate_csv(tmp_path / "does_not_exist.csv", required_cols=["subject_id"])
    assert not res.is_valid
    assert "Missing required file" in res.errors[0]


def test_empty_table_returns_error(tmp_path: Path):
    p = tmp_path / "empty.csv"
    pd.DataFrame(columns=["subject_id", "epoch"]).to_csv(p, index=False)
    res = load_and_validate_csv(p, required_cols=["subject_id", "epoch"])
    assert not res.is_valid
    assert "0 data rows" in res.errors[0]


def test_missing_required_column_returns_error(tmp_path: Path):
    p = tmp_path / "bad_cols.csv"
    pd.DataFrame({"subject_id": ["s1"], "epoch": [0]}).to_csv(p, index=False)
    res = load_and_validate_csv(p, required_cols=["subject_id", "epoch", "quality_score"])
    assert not res.is_valid
    assert "quality_score" in res.errors[0]


def test_non_numeric_column_rejected(tmp_path: Path):
    p = tmp_path / "bad_dtype.csv"
    pd.DataFrame({"subject_id": ["s1"], "epoch": [0], "quality_score": ["high"]}).to_csv(p, index=False)
    res = load_and_validate_csv(
        p,
        required_cols=["subject_id", "epoch", "quality_score"],
        numeric_cols=["epoch", "quality_score"],
    )
    assert not res.is_valid
    assert "must be numeric" in res.errors[0]


def test_invalid_sleep_stage_label_rejected(tmp_path: Path):
    p = tmp_path / "bad_stage.csv"
    pd.DataFrame({"subject_id": ["s1"], "epoch": [0], "stage": ["Stage9"]}).to_csv(p, index=False)
    res = load_and_validate_csv(
        p,
        required_cols=["subject_id", "epoch", "stage"],
        allowed_labels={"stage": VALID_SLEEP_STAGES},
    )
    assert not res.is_valid
    assert "unsupported labels" in res.errors[0]


def test_duplicate_keys_emit_warning_and_valid_dementia_passes(tmp_path: Path):
    p = tmp_path / "dementia.csv"
    pd.DataFrame(
        {
            "subject_id": ["sub-001", "sub-001"],
            "predicted_group": ["AD", "AD"],
            "probability_AD": [0.8, 0.8],
            "model_version": ["v1", "v1"],
        }
    ).to_csv(p, index=False)
    res = load_and_validate_csv(
        p,
        required_cols=["subject_id", "predicted_group", "model_version"],
        key_cols=["subject_id"],
        allowed_labels={"predicted_group": VALID_DEMENTIA_GROUPS},
        probability_cols=["probability_AD"],
    )
    assert res.is_valid
    assert any("duplicate rows" in w for w in res.warnings)
