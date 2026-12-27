from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
SLEEP_DIR = ROOT / "inputs" / "sleep_eeg"
DEMENTIA_DIR = ROOT / "inputs" / "dementia_eeg"
BRAIN_AGE_DIR = ROOT / "inputs" / "brain_age"
ASSETS_DIR = ROOT / "assets"

for d in [SLEEP_DIR, DEMENTIA_DIR, BRAIN_AGE_DIR, ASSETS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


def generate_sleep_demo() -> None:
    """Create realistic synthetic overnight 30-second epoch sleep data (2 subjects, 8h = 960 epochs)."""
    stage_cycle = (
        ["Wake"] * 25
        + ["N1"] * 15
        + ["N2"] * 45
        + ["N3"] * 50
        + ["N2"] * 25
        + ["REM"] * 32
    )
    full_pattern = (stage_cycle * 5)[:960]

    feat_rows, qual_rows, pred_rows = [], [], []
    stages_list = ["Wake", "N1", "N2", "N3", "REM"]
    band_profiles = {
        "Wake": (0.12, 0.15, 0.35, 0.10, 0.28),
        "N1":   (0.20, 0.32, 0.20, 0.12, 0.16),
        "N2":   (0.28, 0.22, 0.14, 0.24, 0.12),
        "N3":   (0.58, 0.18, 0.08, 0.10, 0.06),
        "REM":  (0.16, 0.30, 0.18, 0.14, 0.22),
    }

    for sub in ["SC4001E0_DEMO", "SC4002E0_DEMO"]:
        for epoch, stage in enumerate(full_pattern):
            q_score = float(np.clip(rng.normal(0.86, 0.10), 0.15, 1.0))
            low_q = q_score < 0.60
            base = band_profiles[stage]
            powers = np.clip(np.array(base) + rng.normal(0, 0.03, size=5), 0.01, 1.0)
            powers = powers / powers.sum()

            feat_rows.append(
                {
                    "subject_id": sub,
                    "epoch": epoch,
                    "quality_score": round(q_score, 4),
                    "low_quality": low_q,
                    "stage": stage,
                    "delta_power": round(float(powers[0]), 4),
                    "theta_power": round(float(powers[1]), 4),
                    "alpha_power": round(float(powers[2]), 4),
                    "sigma_power": round(float(powers[3]), 4),
                    "beta_power": round(float(powers[4]), 4),
                }
            )
            qual_rows.append(
                {
                    "subject_id": sub,
                    "epoch": epoch,
                    "quality_score": round(q_score, 4),
                    "low_quality": low_q,
                    "peak_abs_uV": round(float(rng.uniform(180, 420) if low_q else rng.uniform(25, 110)), 2),
                    "std_uV": round(float(rng.uniform(45, 95) if low_q else rng.uniform(8, 30)), 2),
                    "flat_fraction": round(float(rng.uniform(0.15, 0.45) if low_q else rng.uniform(0.0, 0.03)), 4),
                }
            )
            pred_stage = stage if rng.random() < 0.85 else str(rng.choice(stages_list))
            pred_rows.append({"subject_id": sub, "epoch": epoch, "predicted_stage": pred_stage})

    pd.DataFrame(feat_rows).to_csv(SLEEP_DIR / "sleep_eeg_features.csv", index=False)
    pd.DataFrame(qual_rows).to_csv(SLEEP_DIR / "quality_scores.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(SLEEP_DIR / "sleep_stage_predictions.csv", index=False)

    sleep_meta = {
        "data_status": "Demo data",
        "project": "SleepGuardAI - Student 1 Sleep EEG (Synthetic Demo)",
        "dataset": "Sleep-EDF Expanded (Synthetic Schema Demo)",
        "dataset_version": "demo-v1.0",
        "run_id": "SLEEP-DEMO-20261223",
        "created_at": "2026-12-23",
        "pipeline_version": "sleep-pipe-v0.1",
        "model_version": "rf-sleep-baseline-v0.1",
        "label_definition": "AASM 5-class (Wake, N1, N2, N3, REM) aligned to 30s epochs",
        "validation_protocol": "Subject-wise 5-fold CV (synthetic demo placeholder)",
    }
    with open(SLEEP_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(sleep_meta, f, indent=2)


def generate_dementia_demo() -> None:
    """Create realistic synthetic OpenNeuro ds004504 schema outputs."""
    pred_rows = []
    groups = ["AD"] * 4 + ["FTD"] * 4 + ["CN"] * 4
    for i, grp in enumerate(groups, start=1):
        alpha_vec = {"AD": [5.0, 1.5, 1.0], "FTD": [1.5, 5.0, 1.2], "CN": [1.0, 1.2, 5.5]}[grp]
        probs = rng.dirichlet(alpha_vec)
        pred_grp = ["AD", "FTD", "CN"][int(np.argmax(probs))]
        pred_rows.append(
            {
                "subject_id": f"sub-{i:03d}_DEMO",
                "predicted_group": pred_grp,
                "probability_AD": round(float(probs[0]), 4),
                "probability_FTD": round(float(probs[1]), 4),
                "probability_CN": round(float(probs[2]), 4),
                "model_version": "xgb-ds004504-demo-v0.1",
            }
        )
    pd.DataFrame(pred_rows).to_csv(DEMENTIA_DIR / "dementia_predictions.csv", index=False)

    metrics = pd.DataFrame(
        [
            ("RandomForest", "macro_f1", 0.74, 0.06, "5-fold Stratified Subject CV", 88),
            ("RandomForest", "balanced_accuracy", 0.76, 0.05, "5-fold Stratified Subject CV", 88),
            ("RandomForest", "f1_AD", 0.79, 0.05, "5-fold Stratified Subject CV", 88),
            ("RandomForest", "f1_FTD", 0.66, 0.08, "5-fold Stratified Subject CV", 88),
            ("RandomForest", "f1_CN", 0.78, 0.05, "5-fold Stratified Subject CV", 88),
            ("XGBoost", "macro_f1", 0.77, 0.05, "5-fold Stratified Subject CV", 88),
            ("XGBoost", "balanced_accuracy", 0.79, 0.04, "5-fold Stratified Subject CV", 88),
            ("XGBoost", "f1_AD", 0.82, 0.04, "5-fold Stratified Subject CV", 88),
            ("XGBoost", "f1_FTD", 0.69, 0.07, "5-fold Stratified Subject CV", 88),
            ("XGBoost", "f1_CN", 0.81, 0.05, "5-fold Stratified Subject CV", 88),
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

    dementia_meta = {
        "data_status": "Demo data",
        "project": "SleepGuardAI - Student 2 Dementia EEG (Synthetic Demo)",
        "dataset": "OpenNeuro ds004504 (Synthetic Schema Demo)",
        "dataset_version": "demo-v1.0",
        "run_id": "DEM-DEMO-20261223",
        "created_at": "2026-12-23",
        "pipeline_version": "dementia-pipe-v0.1",
        "model_version": "xgb-ds004504-demo-v0.1",
        "label_definition": "AD (36) / FTD (23) / CN (29) resting-state eyes-closed EEG",
        "validation_protocol": "5-fold Stratified Subject-Level CV (synthetic demo placeholder)",
    }
    with open(DEMENTIA_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(dementia_meta, f, indent=2)


def generate_demo_figures() -> None:
    """Create static demo PNG plots in assets/ for PSD, Confusion Matrix, and SHAP."""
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

    cm = np.array([[30, 4, 2], [5, 15, 3], [2, 2, 25]])
    labels = ["AD", "FTD", "CN"]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted Group")
    ax.set_ylabel("Reference Group")
    ax.set_title("Subject-Level CV Confusion Matrix (Demo)")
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
    print("Synthetic demo datasets and figures created successfully.")
    print("Note: inputs/brain_age/ intentionally left empty to verify unavailable state.")
