"""Train a participant-independent Sleep EEG Brain-Age model on Sleep-EDF Expanded
and export lightweight CSV/JSON outputs to inputs/brain_age/ for SleepGuardAI.

Usage:
    python scripts/train_brain_age.py --mode fast   # 20 age-spread subjects (~3-5 min)
    python scripts/train_brain_age.py --mode full   # All 78 healthy subjects (~10-15 min)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Compatibility helper for NumPy 1.x (trapz) and NumPy 2.x (trapezoid)
_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "inputs" / "brain_age"
MODEL_DIR = PROJECT_ROOT / "models"

# Sleep-EDF Cassette valid subject indices (0..82 excluding missing IDs)
MISSING_SUBJECTS = {39, 68, 69, 78, 79}
ALL_SUBJECT_IDS = [i for i in range(83) if i not in MISSING_SUBJECTS]

# 20 subjects spanning ages ~25 to 100 for fast end-to-end validation
FAST_SUBJECT_IDS = [
    0, 2, 5, 8, 12, 16, 20, 24, 28, 32,
    36, 42, 46, 50, 54, 58, 62, 66, 72, 76,
]
# 12 age-spread subjects (1 night each) for slower connections
QUICK_SUBJECT_IDS = [0, 5, 12, 20, 28, 36, 42, 50, 58, 66, 72, 76]


STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,  # Merge R&K S3 + S4 into AASM N3
    "Sleep stage R": 4,
}

SLEEP_STAGE_NAMES = {
    "Sleep stage 1",
    "Sleep stage 2",
    "Sleep stage 3",
    "Sleep stage 4",
    "Sleep stage R",
}

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}

FEATURE_LABELS = {
    "sleep_efficiency_pct": "Sleep Efficiency (%)",
    "tst_min": "Total Sleep Time (min)",
    "waso_min": "Wake After Sleep Onset (min)",
    "sol_min": "Sleep Onset Latency (min)",
    "pct_w": "Wake Percentage (%)",
    "pct_n1": "N1 Light Sleep (%)",
    "pct_n2": "N2 Sleep (%)",
    "pct_n3": "N3 Slow-Wave Sleep (%)",
    "pct_rem": "REM Sleep (%)",
    "transitions_per_hr": "Stage Transitions / hr",
    "n3_to_n2_ratio": "N3 / N2 Duration Ratio",
    "rem_to_nrem_ratio": "REM / NREM Duration Ratio",
    "fpz_n3_delta_rel": "Fpz-Cz N3 Relative Delta Power",
    "fpz_n3_delta_log": "Fpz-Cz N3 Log Delta Power",
    "fpz_n3_beta_rel": "Fpz-Cz N3 Relative Beta Power",
    "fpz_n3_delta_beta_ratio": "Fpz-Cz N3 Delta/Beta Ratio",
    "fpz_n2_delta_rel": "Fpz-Cz N2 Relative Delta Power",
    "fpz_n2_theta_rel": "Fpz-Cz N2 Relative Theta Power",
    "fpz_n2_alpha_rel": "Fpz-Cz N2 Relative Alpha Power",
    "fpz_n2_sigma_rel": "Fpz-Cz N2 Relative Sigma (Spindle) Power",
    "fpz_n2_sigma_log": "Fpz-Cz N2 Log Sigma Power",
    "fpz_n2_beta_rel": "Fpz-Cz N2 Relative Beta Power",
    "fpz_n2_slowing_ratio": "Fpz-Cz N2 (Delta+Theta)/(Alpha+Beta)",
    "fpz_rem_theta_rel": "Fpz-Cz REM Relative Theta Power",
    "fpz_rem_alpha_rel": "Fpz-Cz REM Relative Alpha Power",
    "fpz_rem_beta_rel": "Fpz-Cz REM Relative Beta Power",
    "fpz_rem_theta_alpha_ratio": "Fpz-Cz REM Theta/Alpha Ratio",
    "fpz_nrem_delta_log": "Fpz-Cz NREM Log Delta Power",
    "fpz_nrem_sigma_log": "Fpz-Cz NREM Log Sigma Power",
    "fpz_nrem_beta_log": "Fpz-Cz NREM Log Beta Power",
    "pz_n3_delta_rel": "Pz-Oz N3 Relative Delta Power",
    "pz_n2_sigma_rel": "Pz-Oz N2 Relative Sigma Power",
    "pz_w_alpha_rel": "Pz-Oz Wake Relative Alpha Power",
    "pz_rem_theta_rel": "Pz-Oz REM Relative Theta Power",
    "fpz_nrem_spec_entropy": "Fpz-Cz NREM Spectral Entropy",
}


def parse_edf_demographics(edf_path: Path) -> tuple[float | None, str]:
    """Read anonymized age (years) and sex directly from the 80-byte EDF patient header."""
    with open(edf_path, "rb") as f:
        f.seek(8)
        patient_field = f.read(80).decode("latin-1", errors="ignore").strip()

    age_match = re.search(r"(\d+(?:\.\d+)?)\s*yr", patient_field, re.IGNORECASE)
    age = float(age_match.group(1)) if age_match else None

    low = patient_field.lower()
    if "female" in low:
        sex = "F"
    elif "male" in low:
        sex = "M"
    else:
        tokens = patient_field.split()
        sex = tokens[1] if len(tokens) > 1 and tokens[1] in {"M", "F"} else "Unknown"
    return age, sex


def compute_band_metrics(
    psd: np.ndarray, freqs: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Compute per-epoch relative power, log absolute power, and spectral entropy."""
    total_mask = (freqs >= 0.5) & (freqs <= 30.0)
    total_power = _TRAPZ(psd[:, total_mask], freqs[total_mask], axis=-1) + 1e-12

    rel_power: dict[str, np.ndarray] = {}
    log_power: dict[str, np.ndarray] = {}
    for name, (fmin, fmax) in BANDS.items():
        mask = (freqs >= fmin) & (freqs < fmax)
        bp = _TRAPZ(psd[:, mask], freqs[mask], axis=-1)
        rel_power[name] = bp / total_power
        log_power[name] = np.log10(bp + 1e-12)

    # Normalized spectral entropy over 0.5-30 Hz
    p_norm = psd[:, total_mask] / (np.sum(psd[:, total_mask], axis=-1, keepdims=True) + 1e-12)
    spec_entropy = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=-1) / np.log2(p_norm.shape[-1])
    return rel_power, log_power, spec_entropy


def safe_median(arr: np.ndarray, mask: np.ndarray) -> float:
    vals = arr[mask]
    if vals.size == 0:
        return float("nan")
    return float(np.nanmedian(vals))


def extract_recording_features(psg_path: Path, hyp_path: Path) -> dict[str, Any] | None:
    """Extract macro-architecture and stage-specific spectral EEG features for one night."""
    age, sex = parse_edf_demographics(psg_path)
    if age is None:
        age, sex = parse_edf_demographics(hyp_path)
    if age is None:
        return None

    record_id = psg_path.name.replace("-PSG.edf", "")
    # SC4ssNEO -> subject_id = SC4ss (keeps Night 1 & Night 2 grouped together)
    subject_id = record_id[:5]

    raw = mne.io.read_raw_edf(
        psg_path,
        include=["EEG Fpz-Cz", "EEG Pz-Oz"],
        preload=True,
        verbose="ERROR",
    )
    if "EEG Fpz-Cz" not in raw.ch_names or "EEG Pz-Oz" not in raw.ch_names:
        return None

    raw.filter(0.5, 35.0, fir_design="firwin", verbose="ERROR")
    annot = mne.read_annotations(hyp_path)

    # Standard Sleep-EDF windowing: 30 min before first sleep to 30 min after last sleep
    sleep_indices = [i for i, d in enumerate(annot.description) if d in SLEEP_STAGE_NAMES]
    if len(sleep_indices) < 20:
        return None

    first_sleep_onset = float(annot.onset[sleep_indices[0]])
    last_idx = sleep_indices[-1]
    last_sleep_end = float(annot.onset[last_idx] + annot.duration[last_idx])

    crop_start = max(0.0, first_sleep_onset - 1800.0)
    crop_end = min(float(raw.times[-1]), last_sleep_end + 1800.0)
    if crop_end - crop_start < 1800.0:
        return None

    annot.crop(crop_start, crop_end)
    raw.set_annotations(annot, emit_warning=False)

    present_desc = set(raw.annotations.description)
    present_map = {k: v for k, v in STAGE_MAP.items() if k in present_desc}
    if not present_map:
        return None

    events, _ = mne.events_from_annotations(
        raw, event_id=present_map, chunk_duration=30.0, verbose="ERROR"
    )
    if len(events) < 60:
        return None

    sfreq = float(raw.info["sfreq"])
    present_codes = set(events[:, 2].tolist())
    epoch_event_id = {
        name: code
        for name, code in [("W", 0), ("N1", 1), ("N2", 2), ("N3", 3), ("REM", 4)]
        if code in present_codes
    }
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=epoch_event_id,
        tmin=0.0,
        tmax=30.0 - 1.0 / sfreq,
        baseline=None,
        preload=True,
        verbose="ERROR",
    )
    if len(epochs) < 60:
        return None

    stages = epochs.events[:, 2]
    n_epochs = len(stages)
    total_time_min = n_epochs * 0.5

    is_sleep = stages > 0
    sleep_positions = np.where(is_sleep)[0]
    if sleep_positions.size < 20:
        return None

    first_sleep_ep = int(sleep_positions[0])
    last_sleep_ep = int(sleep_positions[-1])
    tst_min = float(np.sum(is_sleep) * 0.5)
    sol_min = float(first_sleep_ep * 0.5)
    waso_min = float(np.sum(stages[first_sleep_ep : last_sleep_ep + 1] == 0) * 0.5)
    sleep_efficiency_pct = float(100.0 * tst_min / max(total_time_min, 1e-6))

    counts = {code: int(np.sum(stages == code)) for code in range(5)}
    pct_w = 100.0 * counts[0] / n_epochs
    pct_n1 = 100.0 * counts[1] / n_epochs
    pct_n2 = 100.0 * counts[2] / n_epochs
    pct_n3 = 100.0 * counts[3] / n_epochs
    pct_rem = 100.0 * counts[4] / n_epochs

    transitions = int(np.sum(stages[1:] != stages[:-1]))
    transitions_per_hr = float(transitions / max(total_time_min / 60.0, 1e-6))
    n3_to_n2_ratio = float(counts[3] / max(counts[2], 1))
    nrem_count = counts[1] + counts[2] + counts[3]
    rem_to_nrem_ratio = float(counts[4] / max(nrem_count, 1))

    # Convert Volts -> microvolts and reject high-amplitude movement artifact epochs
    data_uv = epochs.get_data() * 1e6  # shape: (n_epochs, 2, n_samples)
    ch_names = epochs.ch_names
    fpz_idx = ch_names.index("EEG Fpz-Cz")
    pz_idx = ch_names.index("EEG Pz-Oz")

    ptp = np.ptp(data_uv, axis=-1).max(axis=-1)
    clean_mask = ptp < 500.0
    if np.sum(clean_mask) < 30:
        clean_mask = np.ones(n_epochs, dtype=bool)

    freqs, psd_all = welch(
        data_uv, fs=sfreq, nperseg=int(sfreq * 4), noverlap=int(sfreq * 2), axis=-1
    )
    fpz_rel, fpz_log, fpz_ent = compute_band_metrics(psd_all[:, fpz_idx, :], freqs)
    pz_rel, _, _ = compute_band_metrics(psd_all[:, pz_idx, :], freqs)

    m_w = clean_mask & (stages == 0)
    m_n2 = clean_mask & (stages == 2)
    m_n3 = clean_mask & (stages == 3)
    m_rem = clean_mask & (stages == 4)
    m_nrem = clean_mask & np.isin(stages, [1, 2, 3])

    fpz_n3_delta_rel = safe_median(fpz_rel["delta"], m_n3)
    fpz_n3_beta_rel = safe_median(fpz_rel["beta"], m_n3)
    fpz_n2_delta_rel = safe_median(fpz_rel["delta"], m_n2)
    fpz_n2_theta_rel = safe_median(fpz_rel["theta"], m_n2)
    fpz_n2_alpha_rel = safe_median(fpz_rel["alpha"], m_n2)
    fpz_n2_beta_rel = safe_median(fpz_rel["beta"], m_n2)
    fpz_rem_theta_rel = safe_median(fpz_rel["theta"], m_rem)
    fpz_rem_alpha_rel = safe_median(fpz_rel["alpha"], m_rem)

    row: dict[str, Any] = {
        "subject_id": subject_id,
        "record_id": record_id,
        "sex": sex,
        "chronological_age": age,
        "n_epochs_scored": n_epochs,
        "n_epochs_clean": int(np.sum(clean_mask)),
        # Macro-architecture
        "sleep_efficiency_pct": sleep_efficiency_pct,
        "tst_min": tst_min,
        "waso_min": waso_min,
        "sol_min": sol_min,
        "pct_w": pct_w,
        "pct_n1": pct_n1,
        "pct_n2": pct_n2,
        "pct_n3": pct_n3,
        "pct_rem": pct_rem,
        "transitions_per_hr": transitions_per_hr,
        "n3_to_n2_ratio": n3_to_n2_ratio,
        "rem_to_nrem_ratio": rem_to_nrem_ratio,
        # Fpz-Cz spectral biomarkers
        "fpz_n3_delta_rel": fpz_n3_delta_rel,
        "fpz_n3_delta_log": safe_median(fpz_log["delta"], m_n3),
        "fpz_n3_beta_rel": fpz_n3_beta_rel,
        "fpz_n3_delta_beta_ratio": (
            fpz_n3_delta_rel / (fpz_n3_beta_rel + 1e-6)
            if np.isfinite(fpz_n3_delta_rel) and np.isfinite(fpz_n3_beta_rel)
            else float("nan")
        ),
        "fpz_n2_delta_rel": fpz_n2_delta_rel,
        "fpz_n2_theta_rel": fpz_n2_theta_rel,
        "fpz_n2_alpha_rel": fpz_n2_alpha_rel,
        "fpz_n2_sigma_rel": safe_median(fpz_rel["sigma"], m_n2),
        "fpz_n2_sigma_log": safe_median(fpz_log["sigma"], m_n2),
        "fpz_n2_beta_rel": fpz_n2_beta_rel,
        "fpz_n2_slowing_ratio": (
            (fpz_n2_delta_rel + fpz_n2_theta_rel)
            / (fpz_n2_alpha_rel + fpz_n2_beta_rel + 1e-6)
            if np.isfinite(fpz_n2_delta_rel) and np.isfinite(fpz_n2_beta_rel)
            else float("nan")
        ),
        "fpz_rem_theta_rel": fpz_rem_theta_rel,
        "fpz_rem_alpha_rel": fpz_rem_alpha_rel,
        "fpz_rem_beta_rel": safe_median(fpz_rel["beta"], m_rem),
        "fpz_rem_theta_alpha_ratio": (
            fpz_rem_theta_rel / (fpz_rem_alpha_rel + 1e-6)
            if np.isfinite(fpz_rem_theta_rel) and np.isfinite(fpz_rem_alpha_rel)
            else float("nan")
        ),
        "fpz_nrem_delta_log": safe_median(fpz_log["delta"], m_nrem),
        "fpz_nrem_sigma_log": safe_median(fpz_log["sigma"], m_nrem),
        "fpz_nrem_beta_log": safe_median(fpz_log["beta"], m_nrem),
        "fpz_nrem_spec_entropy": safe_median(fpz_ent, m_nrem),
        # Pz-Oz spectral biomarkers
        "pz_n3_delta_rel": safe_median(pz_rel["delta"], m_n3),
        "pz_n2_sigma_rel": safe_median(pz_rel["sigma"], m_n2),
        "pz_w_alpha_rel": safe_median(pz_rel["alpha"], m_w),
        "pz_rem_theta_rel": safe_median(pz_rel["theta"], m_rem),
    }
    return row


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-1, 4, 50))),
        ]
    )


def train_and_export(mode: str) -> None:
    if mode == "quick":
        subject_ids = QUICK_SUBJECT_IDS
        recordings = [1]
    elif mode == "fast":
        subject_ids = FAST_SUBJECT_IDS
        recordings = [1, 2]
    else:
        subject_ids = ALL_SUBJECT_IDS
        recordings = [1, 2]

    print(
        f"[1/4] Fetching Sleep-EDF Expanded recordings "
        f"({mode} mode: {len(subject_ids)} subjects, recording={recordings})..."
    )

    file_pairs: list[tuple[Path, Path]] = []
    for idx, sid in enumerate(subject_ids, start=1):
        pairs = []
        for attempt in range(1, 4):
            try:
                pairs = mne.datasets.sleep_physionet.age.fetch_data(
                    subjects=[sid], recording=recordings, on_missing="ignore"
                )
                break
            except Exception as exc:
                if attempt < 3:
                    print(f"      Subject {sid:02d} attempt {attempt}/3 failed ({exc}); retrying in 5s...")
                    time.sleep(5)
                else:
                    print(f"      Skipped subject {sid:02d} after 3 attempts: {exc}")
        for psg, hyp in pairs:
            file_pairs.append((Path(psg), Path(hyp)))
        if pairs:
            print(f"      Fetched subject {sid:02d} ({idx}/{len(subject_ids)}) -> {len(pairs)} night(s)")

    print(f"\n[2/4] Extracting sleep EEG features from {len(file_pairs)} recordings...")
    rows: list[dict[str, Any]] = []
    for i, (psg_path, hyp_path) in enumerate(file_pairs, start=1):
        try:
            feats = extract_recording_features(psg_path, hyp_path)
            if feats is not None:
                rows.append(feats)
                print(
                    f"      [{i:03d}/{len(file_pairs):03d}] {feats['record_id']} "
                    f"(age={feats['chronological_age']:.0f}, sex={feats['sex']}, "
                    f"SE={feats['sleep_efficiency_pct']:.1f}%)"
                )
        except Exception as exc:
            print(f"      [{i:03d}/{len(file_pairs):03d}] Skipped {psg_path.name}: {exc}")

    df = pd.DataFrame(rows)
    if df.empty or df["subject_id"].nunique() < 5:
        raise RuntimeError("Not enough valid recordings extracted to run 5-fold subject-grouped CV.")

    feature_cols = list(FEATURE_LABELS.keys())
    X = df[feature_cols].copy()
    y = df["chronological_age"].to_numpy(dtype=float)
    groups = df["subject_id"].to_numpy()

    print(
        f"\n[3/4] Running participant-independent 5-fold GroupKFold CV "
        f"({df['subject_id'].nunique()} subjects, {len(df)} recordings)..."
    )
    n_splits = min(5, df["subject_id"].nunique())
    gkf = GroupKFold(n_splits=n_splits)

    oof_raw = np.zeros(len(df), dtype=float)
    oof_bag_corr = np.zeros(len(df), dtype=float)
    oof_pred_corr = np.zeros(len(df), dtype=float)
    fold_slopes: list[float] = []
    fold_intercepts: list[float] = []
    fold_alphas: list[float] = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups), start=1):
        pipe = build_pipeline()
        pipe.fit(X.iloc[train_idx], y[train_idx])

        pred_train = pipe.predict(X.iloc[train_idx])
        pred_test = pipe.predict(X.iloc[test_idx])

        # Fold-safe linear age-bias calibration learned strictly on training fold
        slope, intercept = np.polyfit(y[train_idx], pred_train, deg=1)
        bag_test_corr = pred_test - (slope * y[test_idx] + intercept)
        pred_test_corr = y[test_idx] + bag_test_corr

        oof_raw[test_idx] = pred_test
        oof_bag_corr[test_idx] = bag_test_corr
        oof_pred_corr[test_idx] = pred_test_corr

        fold_slopes.append(float(slope))
        fold_intercepts.append(float(intercept))
        fold_alphas.append(float(pipe.named_steps["ridge"].alpha_))

    mae_raw = float(mean_absolute_error(y, oof_raw))
    rmse_raw = float(np.sqrt(mean_squared_error(y, oof_raw)))
    r_raw = float(pearsonr(y, oof_raw).statistic)
    r2_raw = float(r2_score(y, oof_raw))

    # Bias-corrected residual dispersion & verification that BAG is uncorrelated with age
    residual_std = float(np.std(oof_bag_corr, ddof=1))
    mae_bag_corr = float(np.mean(np.abs(oof_bag_corr)))
    rmse_bag_corr = float(np.sqrt(np.mean(oof_bag_corr ** 2)))
    bag_age_r = float(pearsonr(y, oof_bag_corr).statistic)
    ci_half_width = 1.96 * residual_std

    # Fit final pipeline on full cohort for standardized feature weights & saved artifact
    final_pipe = build_pipeline()
    final_pipe.fit(X, y)
    coefs = final_pipe.named_steps["ridge"].coef_

    feat_imp = pd.DataFrame(
        {
            "feature": feature_cols,
            "feature_label": [FEATURE_LABELS[c] for c in feature_cols],
            "standardized_coef": np.round(coefs, 4),
            "abs_coef": np.round(np.abs(coefs), 4),
            "direction": [
                "Higher with older brain age" if c >= 0 else "Lower with older brain age"
                for c in coefs
            ],
        }
    ).sort_values("abs_coef", ascending=False, ignore_index=True)

    age_min = float(np.min(y))
    age_max = float(np.max(y))

    preds_df = pd.DataFrame(
        {
            "subject_id": df["subject_id"],
            "record_id": df["record_id"],
            "sex": df["sex"],
            "chronological_age": np.round(y, 1),
            "predicted_age_raw": np.round(oof_raw, 2),
            "predicted_age_corrected": np.round(oof_pred_corr, 2),
            "brain_age_gap": np.round(oof_bag_corr, 2),
            "gap_ci_low": np.round(oof_bag_corr - ci_half_width, 2),
            "gap_ci_high": np.round(oof_bag_corr + ci_half_width, 2),
            "sleep_efficiency_pct": np.round(df["sleep_efficiency_pct"], 1),
            "pct_n3": np.round(df["pct_n3"], 1),
            "in_domain": True,
        }
    ).sort_values(["chronological_age", "record_id"], ignore_index=True)

    metrics = {
        "mode": mode,
        "n_subjects": int(df["subject_id"].nunique()),
        "n_recordings": int(len(df)),
        "cv_folds": int(n_splits),
        "age_min": age_min,
        "age_max": age_max,
        "mae_raw": round(mae_raw, 2),
        "rmse_raw": round(rmse_raw, 2),
        "pearson_r_raw": round(r_raw, 3),
        "r2_raw": round(r2_raw, 3),
        "mae_bias_corrected_gap": round(mae_bag_corr, 2),
        "rmse_bias_corrected_gap": round(rmse_bag_corr, 2),
        "residual_std": round(residual_std, 2),
        "ci_95_half_width": round(ci_half_width, 2),
        "bag_age_correlation": round(bag_age_r, 3),
        "bias_slope_mean": round(float(np.mean(fold_slopes)), 4),
        "bias_intercept_mean": round(float(np.mean(fold_intercepts)), 3),
        "ridge_alpha_median": round(float(np.median(fold_alphas)), 3),
    }

    metadata = {
        "module": "brain_age_eeg",
        "status": "experimental_research_only",
        "dataset": "PhysioNet Sleep-EDF Database Expanded v1.0.0 (Sleep Cassette)",
        "license": "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
        "model_family": "Standardized RidgeCV Regression (with Median Imputation)",
        "cv_strategy": f"{n_splits}-fold GroupKFold grouped by subject_id (participant-independent)",
        "age_bias_calibration": "Linear fold-safe correction fitted strictly inside each training fold",
        "channels_used": ["EEG Fpz-Cz", "EEG Pz-Oz"],
        "n_features": len(feature_cols),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": (
            "Research prototype only. Brain-age estimates are derived strictly from Sleep-EDF "
            "healthy-adult overnight EEG and never from dementia labels. Not for clinical use."
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    preds_df.to_csv(OUTPUT_DIR / "brain_age_predictions.csv", index=False)
    feat_imp.to_csv(OUTPUT_DIR / "brain_age_feature_importance.csv", index=False)
    (OUTPUT_DIR / "brain_age_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    joblib.dump(
        {"pipeline": final_pipe, "feature_cols": feature_cols, "metrics": metrics},
        MODEL_DIR / "brain_age_ridge.joblib",
    )

    print("\n[4/4] Done! Exported outputs to inputs/brain_age/:")
    print(f"      Subjects: {metrics['n_subjects']} | Recordings: {metrics['n_recordings']} "
          f"| Age range: {age_min:.0f}-{age_max:.0f} yrs")
    print(f"      Raw CV MAE: {mae_raw:.2f} yrs | RMSE: {rmse_raw:.2f} yrs | Pearson r: {r_raw:.3f}")
    print(f"      Bias-corrected BAG SD: +/-{residual_std:.2f} yrs (95% CI: +/-{ci_half_width:.2f} yrs, "
          f"BAG-age r={bag_age_r:.3f})")
    print("      Top 5 EEG age drivers:")
    for _, r in feat_imp.head(5).iterrows():
        print(f"        - {r['feature_label']}: {r['standardized_coef']:+.3f} ({r['direction']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SleepGuardAI Brain-Age EEG model.")
    parser.add_argument(
        "--mode",
        choices=["quick", "fast", "full"],
        default="quick",
        help="quick = 12 subjects (1 night); fast = 20 subjects; full = all 78 subjects.",
    )
    args = parser.parse_args()
    train_and_export(args.mode)

