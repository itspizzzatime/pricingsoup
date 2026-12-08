"""Vectorized Stage 1 simplified-issue underwriting and RA 10173 compliance helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _resolve_config_file(filename: str, config_dir: str | Path | None = None) -> Path:
    """Locate a JSON config file in config/, parent config/, or current directory."""
    if config_dir is not None:
        path = Path(config_dir) / filename
        if path.exists():
            return path
        raise FileNotFoundError(f"Could not find {filename} in {config_dir}")

    candidates = [
        Path.cwd() / "config",
        Path.cwd().parent / "config",
        Path(__file__).resolve().parent.parent / "config",
        Path(__file__).resolve().parent,
        Path.cwd(),
    ]
    for folder in candidates:
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {filename}. Keep it in ./config/ or pass config_dir explicitly."
    )


def load_underwriting_rules(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load Stage 1 underwriting rules from underwriting_rules.json."""
    cfg_file = _resolve_config_file("underwriting_rules.json", config_dir)
    with open(cfg_file, encoding="utf-8") as f:
        return json.load(f)


def _map_strict(series: pd.Series, mapping: dict[str, int], col_name: str) -> np.ndarray:
    """Map categorical strings to integer scores and fail fast on unrecognized values."""
    mapped = series.map(mapping)
    if mapped.isna().any():
        bad = sorted(series[mapped.isna()].astype(str).unique())
        raise ValueError(f"Unrecognized {col_name} values: {bad}")
    return mapped.to_numpy(dtype=int)


def run_compliance_gate(
    df_raw: pd.DataFrame,
    admin_csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply RA 10173 consent gating and preserve literal 'None' health categories.

    Reads ONLY Policy_ID, Under_18_Guardian_Consent, and DPA_Automated_Scoring_Consent
    from df_admin.csv so PII columns are never loaded into memory or exported.
    """
    report: dict[str, Any] = {
        "input_rows": len(df_raw),
        "none_condition_count": int((df_raw["Primary_Medical_Condition"] == "None").sum()),
        "null_condition_count": int(df_raw["Primary_Medical_Condition"].isna().sum()),
    }

    if report["null_condition_count"] > 0:
        raise ValueError(
            "Found NaN in Primary_Medical_Condition. Reload df_raw.csv with keep_default_na=False."
        )

    if admin_csv_path is None:
        raise ValueError("Administrative consent data is required; refusing to bypass the consent gate.")
    if not Path(admin_csv_path).is_file():
        raise FileNotFoundError(f"Administrative consent file not found: {admin_csv_path}")

    consent_cols = [
        "Policy_ID",
        "Under_18_Guardian_Consent",
        "DPA_Automated_Scoring_Consent",
    ]
    df_consent = pd.read_csv(admin_csv_path, usecols=consent_cols, keep_default_na=False)
    merged = df_raw[["Policy_ID", "Age"]].merge(df_consent, on="Policy_ID", how="left", validate="one_to_one")

    dpa_ok = merged["DPA_Automated_Scoring_Consent"] == "Yes"
    minor_ok = (merged["Age"] >= 18) | (merged["Under_18_Guardian_Consent"] == "Yes")
    compliant_mask = (dpa_ok & minor_ok).to_numpy()

    report["compliance_gate_applied"] = True
    report["dpa_failed"] = int((~dpa_ok).sum())
    report["minor_consent_failed"] = int((~minor_ok).sum())
    report["excluded_noncompliant"] = int((~compliant_mask).sum())
    report["eligible_rows"] = int(compliant_mask.sum())

    return df_raw.loc[compliant_mask].reset_index(drop=True), report


def _score_conditions_vectorized(
    cond_arr: np.ndarray,
    is_remission: np.ndarray,
    is_uncontrolled: np.ndarray,
    rec_2_5_or_gt5: np.ndarray,
    rec_gt5: np.ndarray,
    cond_rules: dict[str, dict[str, int]],
) -> np.ndarray:
    """Apply JSON condition score tables in a single vectorized NumPy pass."""
    s_cond = np.full(len(cond_arr), -1, dtype=int)

    for cond_name, rule in cond_rules.items():
        mask = cond_arr == cond_name
        if not np.any(mask):
            continue

        scores = np.full(mask.sum(), int(rule["default"]), dtype=int)
        rem_m = is_remission[mask]
        unc_m = is_uncontrolled[mask]
        rec2_m = rec_2_5_or_gt5[mask]
        rec5_m = rec_gt5[mask]

        # Apply condition-specific overrides in priority order
        if "uncontrolled" in rule:
            scores = np.where(unc_m, int(rule["uncontrolled"]), scores)
        if "remission" in rule:
            scores = np.where(rem_m, int(rule["remission"]), scores)
        if "remission_or_2plus_yrs" in rule:
            scores = np.where(rem_m | rec2_m, int(rule["remission_or_2plus_yrs"]), scores)
        if "remission_gt5_yrs" in rule:
            scores = np.where(rem_m & rec5_m, int(rule["remission_gt5_yrs"]), scores)

        s_cond[mask] = scores

    if np.any(s_cond < 0):
        raise ValueError("Some rows were not assigned a valid condition score.")
    return s_cond


def run_stage1_underwriting(
    df_in: pd.DataFrame,
    config_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Vectorized Stage 1 underwriting: returns underwriting scores, states, and MLR covariates."""
    rules = load_underwriting_rules(config_dir)
    valid_conditions = set(rules["valid_conditions"])
    linked_bmi_conditions = set(rules["linked_bmi_conditions"])
    bmi_cfg = rules["bmi_scoring"]
    life_maps = rules["lifestyle_maps"]
    comp_cfg = rules["composite_scoring"]
    state_label_map = {int(k): v for k, v in comp_cfg["state_labels"].items()}

    cond = df_in["Primary_Medical_Condition"].astype(str)
    unknown = set(cond.unique()) - valid_conditions
    if unknown:
        raise ValueError(f"Unrecognized Primary_Medical_Condition: {sorted(unknown)}")

    status = df_in["Condition_Control_Status"].astype(str)
    rec_norm = (
        df_in["Years_Since_Treatment_or_Remission"]
        .astype(str)
        .str.replace("\u2013", "-", regex=False)
        .str.replace("–", "-", regex=False)
    )

    cond_arr = cond.to_numpy()
    is_uncontrolled = (status == "Uncontrolled / Active / With Complications").to_numpy()
    is_remission = (status == "Full Remission").to_numpy()
    rec_2_5_or_gt5 = rec_norm.isin(["2-5 Years", ">5 Years"]).to_numpy()
    rec_gt5 = (rec_norm == ">5 Years").to_numpy()

    s_cond = _score_conditions_vectorized(
        cond_arr,
        is_remission,
        is_uncontrolled,
        rec_2_5_or_gt5,
        rec_gt5,
        rules["condition_scores"],
    )

    bmi = df_in["Weight_kg"].to_numpy(dtype=float) / (
        (df_in["Height_cm"].to_numpy(dtype=float) / 100.0) ** 2
    )
    bmi_conditions = [bmi < bound for bound in bmi_cfg["upper_bounds"]]
    s_bmi_raw = np.select(
        bmi_conditions,
        bmi_cfg["scores"],
        default=bmi_cfg["default_score"],
    ).astype(int)

    s_tob = _map_strict(df_in["Tobacco_or_Vape_Use"], life_maps["tobacco_score"], "Tobacco_or_Vape_Use")
    s_alc = _map_strict(df_in["Alcohol_Use"], life_maps["alcohol_score"], "Alcohol_Use")
    s_narc = _map_strict(
        df_in["Non_Prescribed_Narcotics_Use"],
        life_maps["narcotics_score"],
        "Non_Prescribed_Narcotics_Use",
    )

    # Guardrail 1: standalone BMI cap when no other risk factor exceeds 1
    other_max = np.maximum.reduce([s_cond, s_tob, s_alc, s_narc])
    s_bmi = np.where(other_max == 1, np.minimum(s_bmi_raw, bmi_cfg["standalone_bmi_cap"]), s_bmi_raw)

    # Guardrail 2: reduced BMI secondary weight for linked metabolic/respiratory conditions
    w_default = float(bmi_cfg["default_secondary_weight"])
    w_bmi = np.where(
        cond.isin(linked_bmi_conditions).to_numpy(),
        float(bmi_cfg["linked_bmi_weight"]),
        w_default,
    )

    n = len(df_in)
    scores = np.column_stack([s_cond, s_narc, s_alc, s_tob, s_bmi]).astype(float)
    weights = np.column_stack(
        [
            np.full(n, w_default),
            np.full(n, w_default),
            np.full(n, w_default),
            np.full(n, w_default),
            w_bmi,
        ]
    )

    row_idx = np.arange(n)
    max_idx = np.argmax(scores, axis=1)
    s_max = scores[row_idx, max_idx]
    is_secondary = scores > 1.0
    is_secondary[row_idx, max_idx] = False
    secondary_sum = np.sum(np.where(is_secondary, weights * scores, 0.0), axis=1)
    s_med = np.minimum(float(comp_cfg["max_s_med"]), np.round(s_max + secondary_sum, 4))

    bounds = comp_cfg["state_upper_bounds"]
    state_code = np.select(
        [s_med < bounds[0], s_med < bounds[1], s_med < bounds[2]],
        [1, 2, 3],
        default=4,
    ).astype(int)
    state_label = pd.Series(state_code, index=df_in.index).map(state_label_map).to_numpy()

    if "Biometric_Source" in df_in.columns:
        bio_verify_flag = (df_in["Biometric_Source"].to_numpy() == "Self-Reported") & (
            (bmi >= float(bmi_cfg["audit_flag_max_bmi"]))
            | (bmi < float(bmi_cfg["audit_flag_min_bmi"]))
        )
    else:
        bio_verify_flag = np.zeros(n, dtype=bool)

    return pd.DataFrame(
        {
            "BMI": np.round(bmi, 2),
            "s_cond": s_cond,
            "s_tob": s_tob,
            "s_alc": s_alc,
            "s_narc": s_narc,
            "s_bmi": s_bmi,
            "S_med": s_med,
            "Initial_State_Code": state_code,
            "Initial_State_S0": state_label,
            "Biometric_Verify_Flag": bio_verify_flag,
            "Sex_Female": (df_in["Sex"].to_numpy() == "Female").astype(int),
            "MaintMed_Flag": (df_in["Maintenance_Medication"].to_numpy() == "Yes").astype(int),
            "Tob_Code": _map_strict(
                df_in["Tobacco_or_Vape_Use"], life_maps["tobacco_code"], "Tobacco_or_Vape_Use"
            ),
            "Insurable_Eligible": np.isin(state_code, comp_cfg["insurable_states"]),
        },
        index=df_in.index,
    )
