from datetime import date
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
SLEEP_DIR = ROOT / "inputs" / "sleep_eeg"
DEMENTIA_DIR = ROOT / "inputs" / "dementia_eeg"
BRAIN_AGE_DIR = ROOT / "inputs" / "brain_age"
ASSETS_DIR = ROOT / "assets"

for d in [SLEEP_DIR, DEMENTIA_DIR, BRAIN_AGE_DIR, ASSETS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

STAGES = np.array(["Wake", "N1", "N2", "N3", "REM"])
STAGE_TO_IDX = {s: i for i, s in enumerate(STAGES)}
BASE_PROFILES = np.array(
    [
        [0.12, 0.15, 0.35, 0.10, 0.28],  # Wake
        [0.20, 0.32, 0.20, 0.12, 0.16],  # N1
        [0.28, 0.22, 0.14, 0.24, 0.12],  # N2
        [0.58, 0.18, 0.08, 0.10, 0.06],  # N3
        [0.16, 0.30, 0.18, 0.14, 0.22],  # REM
    ],
    dtype=float,
)


def _allocate_counts(total: int, weights: list[float]) -> list[int]:
    """Split an integer count across bins using largest-remainder rounding."""
    if total <= 0:
        return [0] * len(weights)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    raw = w * total
    counts = np.floor(raw).astype(int)
    rem = total - int(counts.sum())
    if rem > 0:
        for idx in np.argsort(-(raw - counts))[:rem]:
            counts[idx] += 1
    return counts.tolist()


def _build_night_hypnogram(
    se_pct: float,
    n3_pct: float,
    n_epochs: int = 960,
) -> list[str]:
    """Build a 960-epoch (8h) ultradian hypnogram aligned to a night's SE% and N3%."""
    se = float(np.clip(se_pct, 25.0, 98.0))
    n3_share = float(np.clip(n3_pct, 0.0, 45.0))

    n_sleep = int(np.clip(round(n_epochs * (se / 100.0)), 240, n_epochs - 20))
    n_wake = n_epochs - n_sleep

    n_n3 = int(round(n_sleep * (n3_share / 100.0)))
    n_n1 = int(round(n_sleep * float(np.clip(rng.normal(0.09, 0.02), 0.04, 0.18))))
    n_rem = int(round(n_sleep * float(np.clip(rng.normal(0.20, 0.03), 0.10, 0.28))))

    max_non_n2 = n_sleep - 20
    if n_n3 + n_n1 + n_rem > max_non_n2:
        overflow = (n_n3 + n_n1 + n_rem) - max_non_n2
        rem_cut = min(n_rem // 2, overflow // 2)
        n_rem -= rem_cut
        overflow -= rem_cut
        n1_cut = min(n_n1 // 2, overflow)
        n_n1 -= n1_cut
        overflow -= n1_cut
        n_n3 = max(0, n_n3 - overflow)

    n_n2 = n_sleep - (n_n3 + n_n1 + n_rem)

    # 5 ultradian cycles: Wake at onset + inter-cycle WASO + morning; front-loaded N3; back-loaded REM
    wake_parts = _allocate_counts(n_wake, [0.22, 0.12, 0.14, 0.14, 0.14, 0.24])
    n1_c = _allocate_counts(n_n1, [0.26, 0.20, 0.18, 0.18, 0.18])
    n2_c = _allocate_counts(n_n2, [0.16, 0.20, 0.22, 0.22, 0.20])
    n3_c = _allocate_counts(n_n3, [0.42, 0.30, 0.16, 0.08, 0.04])
    rem_c = _allocate_counts(n_rem, [0.08, 0.15, 0.22, 0.27, 0.28])

    seq: list[str] = ["Wake"] * wake_parts[0]
    for c in range(5):
        n2_desc = n2_c[c] // 2
        n2_asc = n2_c[c] - n2_desc
        seq.extend(["N1"] * n1_c[c])
        seq.extend(["N2"] * n2_desc)
        seq.extend(["N3"] * n3_c[c])
        seq.extend(["N2"] * n2_asc)
        seq.extend(["REM"] * rem_c[c])
        seq.extend(["Wake"] * wake_parts[c + 1])

    assert len(seq) == n_epochs, f"Expected {n_epochs} epochs, got {len(seq)}"
    return seq


def _load_brain_age_roster() -> pd.DataFrame:
    """Load the 78-subject / 153-night roster from inputs/brain_age/ if available."""
    preds_path = BRAIN_AGE_DIR / "brain_age_predictions.csv"
    if preds_path.exists():
        roster = pd.read_csv(preds_path).sort_values("record_id", ignore_index=True)
        return roster[["subject_id", "record_id", "chronological_age", "sleep_efficiency_pct", "pct_n3"]]

    # Fallback if Brain-Age outputs have not been generated yet
    fallback_rows = []
    for i in range(78):
        sid = f"SC4{i:02d}"
        age = float(25 + (i * 70) / 77)
        n_nights = 1 if i in {36, 52, 77} else 2
        for night in range(1, n_nights + 1):
            fallback_rows.append(
                {
                    "subject_id": sid,
                    "record_id": f"{sid}{night}E0",
                    "chronological_age": round(age, 1),
                    "sleep_efficiency_pct": round(float(np.clip(86 - 0.25 * (age - 25), 55, 92)), 1),
                    "pct_n3": round(float(np.clip(24 - 0.18 * (age - 25), 5, 30)), 1),
                }
            )
    return pd.DataFrame(fallback_rows)


def generate_sleep_demo() -> None:
    """Generate synchronized synthetic 30s epoch data for all 78 subjects (153 nights)."""
    roster = _load_brain_age_roster()
    n_subjects = int(roster["subject_id"].nunique())
    n_nights = int(len(roster))
    n_epochs = 960
    epochs_arr = np.arange(n_epochs, dtype=int)

    feat_frames, qual_frames, pred_frames = [], [], []

    for rec in roster.itertuples(index=False):
        rec_id = str(rec.record_id)
        part_id = str(rec.subject_id)
        age = float(rec.chronological_age)
        se_pct = float(rec.sleep_efficiency_pct) if pd.notna(rec.sleep_efficiency_pct) else 80.0
        n3_pct = float(rec.pct_n3) if pd.notna(rec.pct_n3) else 18.0

        stages_seq = _build_night_hypnogram(se_pct=se_pct, n3_pct=n3_pct, n_epochs=n_epochs)
        stage_idx = np.fromiter((STAGE_TO_IDX[s] for s in stages_seq), dtype=int, count=n_epochs)

        # Subtle physiological age shift: slightly lower N3 delta and higher beta with age
        age_norm = float(np.clip((age - 25.0) / 70.0, 0.0, 1.0))
        profiles = BASE_PROFILES.copy()
        profiles[STAGE_TO_IDX["N3"], 0] = max(0.38, profiles[STAGE_TO_IDX["N3"], 0] - 0.08 * age_norm)
        profiles[:, 4] += 0.03 * age_norm
        profiles /= profiles.sum(axis=1, keepdims=True)

        powers = np.clip(profiles[stage_idx] + rng.normal(0.0, 0.03, size=(n_epochs, 5)), 0.01, 1.0)
        powers /= powers.sum(axis=1, keepdims=True)

        q_score = np.clip(rng.normal(0.86, 0.10, size=n_epochs), 0.15, 1.0)
        low_q = q_score < 0.60

        peak_uv = np.where(low_q, rng.uniform(180, 420, size=n_epochs), rng.uniform(25, 110, size=n_epochs))
        std_uv = np.where(low_q, rng.uniform(45, 95, size=n_epochs), rng.uniform(8, 30, size=n_epochs))
        flat_frac = np.where(low_q, rng.uniform(0.15, 0.45, size=n_epochs), rng.uniform(0.0, 0.03, size=n_epochs))

        keep_mask = rng.random(n_epochs) < 0.85
        rand_stages = STAGES[rng.integers(0, len(STAGES), size=n_epochs)]
        pred_stages = np.where(keep_mask, np.array(stages_seq), rand_stages)

        feat_frames.append(
            pd.DataFrame(
                {
                    "subject_id": rec_id,
                    "participant_id": part_id,
                    "epoch": epochs_arr,
                    "quality_score": np.round(q_score, 4),
                    "low_quality": low_q,
                    "stage": stages_seq,
                    "delta_power": np.round(powers[:, 0], 4),
                    "theta_power": np.round(powers[:, 1], 4),
                    "alpha_power": np.round(powers[:, 2], 4),
                    "sigma_power": np.round(powers[:, 3], 4),
                    "beta_power": np.round(powers[:, 4], 4),
                }
            )
        )
        qual_frames.append(
            pd.DataFrame(
                {
                    "subject_id": rec_id,
                    "epoch": epochs_arr,
                    "quality_score": np.round(q_score, 4),
                    "low_quality": low_q,
                    "peak_abs_uV": np.round(peak_uv, 2),
                    "std_uV": np.round(std_uv, 2),
                    "flat_fraction": np.round(flat_frac, 4),
                }
            )
        )
        pred_frames.append(
            pd.DataFrame(
                {
                    "subject_id": rec_id,
                    "epoch": epochs_arr,
                    "predicted_stage": pred_stages,
                }
            )
        )

    pd.concat(feat_frames, ignore_index=True).to_csv(SLEEP_DIR / "sleep_eeg_features.csv", index=False)
    pd.concat(qual_frames, ignore_index=True).to_csv(SLEEP_DIR / "quality_scores.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(SLEEP_DIR / "sleep_stage_predictions.csv", index=False)

    today = date.today().isoformat()
    sleep_meta = {
        "data_status": "Demo data",
        "project": "SleepGuardAI - Student 1 Sleep EEG (Synchronized 78-Subject Demo)",
        "dataset": f"Sleep-EDF Expanded ({n_subjects} subjects / {n_nights} nights, Synthetic Epoch Demo)",
        "dataset_version": "demo-v2.0",
        "run_id": f"SLEEP-DEMO-{n_subjects}S-{n_nights}N",
        "created_at": today,
        "pipeline_version": "sleep-pipe-v0.2",
        "model_version": "rf-sleep-baseline-v0.1",
        "label_definition": "AASM 5-class (Wake, N1, N2, N3, REM) aligned to 30s epochs",
        "validation_protocol": f"Subject-wise 5-fold CV ({n_subjects} subjects, {n_nights} nights - synthetic demo)",
    }
    with open(SLEEP_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(sleep_meta, f, indent=2)

    print(f"Sleep EEG demo generated: {n_subjects} subjects, {n_nights} nights ({n_nights * n_epochs:,} epochs).")


def generate_dementia_demo() -> None:
    """Create synchronized 78-subject synthetic OpenNeuro ds004504 outputs (separate IDs)."""
    # Proportional to real ds004504 (36 AD / 23 FTD / 29 CN = 88) -> 32 AD / 20 FTD / 26 CN = 78
    groups = ["AD"] * 32 + ["FTD"] * 20 + ["CN"] * 26
    rng.shuffle(groups)

    pred_rows = []
    for i, grp in enumerate(groups, start=1):
        alpha_vec = {"AD": [5.2, 1.4, 1.0], "FTD": [1.5, 4.8, 1.2], "CN": [1.0, 1.2, 5.5]}[grp]
        probs = rng.dirichlet(alpha_vec)
        pred_grp = ["AD", "FTD", "CN"][int(np.argmax(probs))]
        pred_rows.append(
            {
                "subject_id": f"sub-{i:03d}_DEMO",
                "predicted_group": pred_grp,
                "probability_AD": round(float(probs[0]), 4),
                "probability_FTD": round(float(probs[1]), 4),
                "probability_CN": round(float(probs[2]), 4),
                "model_version": "xgb-ds004504-demo-v0.2",
            }
        )
    pd.DataFrame(pred_rows).to_csv(DEMENTIA_DIR / "dementia_predictions.csv", index=False)

    metrics = pd.DataFrame(
        [
            ("RandomForest", "macro_f1", 0.74, 0.06, "5-fold Stratified Subject CV", 78),
            ("RandomForest", "balanced_accuracy", 0.76, 0.05, "5-fold Stratified Subject CV", 78),
            ("RandomForest", "f1_AD", 0.79, 0.05, "5-fold Stratified Subject CV", 78),
            ("RandomForest", "f1_FTD", 0.66, 0.08, "5-fold Stratified Subject CV", 78),
            ("RandomForest", "f1_CN", 0.78, 0.05, "5-fold Stratified Subject CV", 78),
            ("XGBoost", "macro_f1", 0.77, 0.05, "5-fold Stratified Subject CV", 78),
            ("XGBoost", "balanced_accuracy", 0.79, 0.04, "5-fold Stratified Subject CV", 78),
            ("XGBoost", "f1_AD", 0.82, 0.04, "5-fold Stratified Subject CV", 78),
            ("XGBoost", "f1_FTD", 0.69, 0.07, "5-fold Stratified Subject CV", 78),
            ("XGBoost", "f1_CN", 0.81, 0.05, "5-fold Stratified Subject CV", 78),
        ],
        columns=["model_name", "metric", "mean", "sd", "evaluation_protocol", "n_participants"],
    )
    metrics.to_csv(DEMENTIA_DIR / "model_metrics.csv", index=False)

    perm = pd.DataFrame(
        [
            ("theta_alpha_ratio_posterior", 0.092, 0.015),
            ("relative_alpha_occipital", 0.081, 0.014),
            ("relative_theta_temporal", 0.074, 0.012),
            ("spectral_entropy_frontal", 0.058, 0.011),
            ("peak_alpha_frequency_Hz", 0.051, 0.009),
            ("hjorth_mobility_parietal", 0.039, 0.008),
            ("relative_delta_frontal", 0.033, 0.007),
            ("beta_theta_ratio_central", 0.025, 0.006),
        ],
        columns=["feature", "importance_mean", "importance_sd"],
    )
    perm.to_csv(DEMENTIA_DIR / "permutation_importance.csv", index=False)

    today = date.today().isoformat()
    dementia_meta = {
        "data_status": "Demo data",
        "project": "SleepGuardAI - Student 2 Dementia EEG (Synchronized 78-Subject Demo)",
        "dataset": "OpenNeuro ds004504 (78-Subject Synthetic Schema Demo)",
        "dataset_version": "demo-v2.0",
        "run_id": "DEM-DEMO-78S",
        "created_at": today,
        "pipeline_version": "dementia-pipe-v0.2",
        "model_version": "xgb-ds004504-demo-v0.2",
        "label_definition": "AD (32) / FTD (20) / CN (26) resting-state eyes-closed EEG (separate cohort)",
        "validation_protocol": "5-fold Stratified Subject-Level CV (78 subjects - synthetic demo)",
    }
    with open(DEMENTIA_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(dementia_meta, f, indent=2)

    print("Dementia EEG demo generated: 78 separate subjects (32 AD / 20 FTD / 26 CN).")


def generate_demo_figures() -> None:
    """Create static demo PNG plots in assets/ for PSD, 78-subject Confusion Matrix, and SHAP."""
    freqs = np.linspace(0.5, 35, 300)
    psd_n3 = 18 * np.exp(-0.45 * freqs) + 1.5
    psd_wake = 5 * np.exp(-0.18 * freqs) + 6 * np.exp(-0.5 * ((freqs - 10.0) / 1.2) ** 2) + 0.8
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.semilogy(freqs, psd_wake, label="Wake (Alpha peak ~10 Hz)", color="#2563EB")
    ax.semilogy(freqs, psd_n3, label="N3 (High Delta 0.5-4 Hz)", color="#0F766E")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (uV^2/Hz) - Demo")
    ax.set_title("Synthetic Demo EEG Power Spectral Density")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "psd_overview_demo.png", dpi=140)
    plt.close(fig)

    # Sums to 78 subjects (32 AD, 20 FTD, 26 CN)
    cm = np.array([[26, 4, 2], [4, 14, 2], [2, 2, 22]])
    labels = ["AD", "FTD", "CN"]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted Group")
    ax.set_ylabel("Reference Group")
    ax.set_title("Subject-Level CV Confusion Matrix (n=78, Demo)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "confusion_matrix_demo.png", dpi=140)
    plt.close(fig)

    features = [
        "theta_alpha_ratio_posterior",
        "relative_alpha_occipital",
        "relative_theta_temporal",
        "spectral_entropy_frontal",
        "peak_alpha_frequency_Hz",
    ][::-1]
    vals = [0.42, 0.36, 0.31, 0.24, 0.19][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.barh(features, vals, color="#0F766E")
    ax.set_xlabel("Mean |SHAP value| (Model Output Impact - Demo)")
    ax.set_title("SHAP Global Feature Association (Not Causal Biomarkers)")
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "shap_summary_demo.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    generate_sleep_demo()
    generate_dementia_demo()
    generate_demo_figures()
    print("Synchronized 78-subject demo datasets and figures created successfully.")
    print("Note: inputs/brain_age/ preserved intact (real 78-subject / 153-night Sleep-EDF outputs).")
