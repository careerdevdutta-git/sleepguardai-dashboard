from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd
import streamlit as st

SLEEP_STAGE_ORDER = ["Wake", "N1", "N2", "N3", "REM"]
VALID_SLEEP_STAGES = set(SLEEP_STAGE_ORDER)
VALID_DEMENTIA_GROUPS = {"AD", "FTD", "CN"}


@dataclass
class ValidationResult:
    df: pd.DataFrame | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.df is not None and len(self.errors) == 0


def load_and_validate_csv(
    path: Path,
    required_cols: list[str],
    numeric_cols: list[str] | None = None,
    key_cols: list[str] | None = None,
    allowed_labels: dict[str, set[str]] | None = None,
    probability_cols: list[str] | None = None,
) -> ValidationResult:
    """Load and validate a CSV table against explicit schema rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        return ValidationResult(None, [f"Missing required file: `{path.name}`"], warnings)

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return ValidationResult(None, [f"File `{path.name}` is empty (no columns or rows)."], warnings)
    except Exception as exc:
        return ValidationResult(None, [f"Unable to read `{path.name}`: {exc}"], warnings)

    if df.empty:
        return ValidationResult(None, [f"File `{path.name}` contains 0 data rows."], warnings)

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        errors.append(f"`{path.name}` is missing required columns: {missing}")
        return ValidationResult(None, errors, warnings)

    if numeric_cols:
        for col in numeric_cols:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"Column `{col}` in `{path.name}` must be numeric (got `{df[col].dtype}`).")

    if probability_cols:
        for col in probability_cols:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                out_of_range = df[col].dropna().lt(0).any() or df[col].dropna().gt(1).any()
                if out_of_range:
                    errors.append(f"Probability column `{col}` in `{path.name}` contains values outside [0, 1].")

    if key_cols and all(k in df.columns for k in key_cols):
        dup_count = int(df.duplicated(subset=key_cols).sum())
        if dup_count > 0:
            warnings.append(f"`{path.name}` has {dup_count} duplicate rows on key columns {key_cols}.")

    check_cols = list(dict.fromkeys(required_cols + (numeric_cols or [])))
    present_check_cols = [c for c in check_cols if c in df.columns]
    null_counts = df[present_check_cols].isna().sum()
    cols_with_nulls = {k: int(v) for k, v in null_counts.items() if v > 0}
    if cols_with_nulls:
        warnings.append(f"`{path.name}` contains missing values: {cols_with_nulls}")

    if allowed_labels:
        for col, valid_set in allowed_labels.items():
            if col in df.columns:
                observed = set(df[col].dropna().astype(str).unique())
                invalid = sorted(observed - valid_set)
                if invalid:
                    errors.append(
                        f"Column `{col}` in `{path.name}` contains unsupported labels {invalid}. "
                        f"Allowed: {sorted(valid_set)}"
                    )

    if errors:
        return ValidationResult(None, errors, warnings)

    return ValidationResult(df=df, errors=errors, warnings=warnings)


def render_validation_messages(result: ValidationResult) -> None:
    """Render validation errors and warnings clearly in the Streamlit UI."""
    for err in result.errors:
        st.error(err)
    for warn in result.warnings:
        st.warning(warn)
