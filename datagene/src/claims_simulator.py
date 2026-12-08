"""Vectorized actuarial frequency-severity simulator for gross pre-COB student claims."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from src.underwriting import _resolve_config_file, run_stage1_underwriting
except ModuleNotFoundError:
    from underwriting import _resolve_config_file, run_stage1_underwriting


ADDED_CLAIM_COLS = [
    "Sim_OP_Visits_12m",
    "Sim_Hosp_Events_12m",
    "Sim_Total_Claims_12m",
    "Annual_Outpatient_Claim_PHP",
    "Annual_Pharmacy_Claim_PHP",
    "Annual_Inpatient_Claim_PHP",
    "Annual_Gross_Claim_PHP",
    "Monthly_Gross_Claim_PHP",
]

STATE_ORDER = ["Low (R1)", "Moderate (R2)", "High (R3)", "Critical (R4)"]


def load_claims_params(config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load actuarial frequency-severity parameters from claims_params.json."""
    cfg_file = _resolve_config_file("claims_params.json", config_dir)
    with open(cfg_file, encoding="utf-8") as f:
        return json.load(f)


def draw_gamma_sum_vec(
    counts: np.ndarray,
    mean_vals: np.ndarray,
    cv: float | np.ndarray,
    rng_obj: np.random.Generator,
) -> np.ndarray:
    """Vectorized compound Poisson-Gamma severity draw (sum of `counts` i.i.d. Gammas)."""
    counts_arr = np.asarray(counts, dtype=float)
    mean_arr = np.asarray(mean_vals, dtype=float)
    cv_arr = np.broadcast_to(np.asarray(cv, dtype=float), counts_arr.shape)
    out = np.zeros(counts_arr.shape, dtype=float)
    pos = (counts_arr > 0) & (mean_arr > 0)
    if np.any(pos):
        shape = 1.0 / (cv_arr[pos] ** 2)
        scale = mean_arr[pos] / shape
        out[pos] = rng_obj.gamma(shape=shape * counts_arr[pos], scale=scale)
    return out


def simulate_gross_claims(
    df_underwritten: pd.DataFrame,
    seed: int | None = None,
    config_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Simulate 12-month gross pre-COB, pre-AV claims across OP, Pharmacy, and Inpatient/ER."""
    cfg = load_claims_params(config_dir)
    rng = np.random.default_rng(cfg["default_seed"] if seed is None else seed)
    stoploss_cap = float(cfg["annual_stoploss_cap_php"])

    state_params = {int(k): v for k, v in cfg["state_claim_params"].items()}
    params_tbl = pd.DataFrame.from_dict(state_params, orient="index").loc[[1, 2, 3, 4]]
    loadings = cfg["covariate_loadings"]

    k_idx = df_underwritten["Initial_State_Code"].to_numpy(dtype=int) - 1
    age_c = np.maximum(0.0, df_underwritten["Age"].to_numpy(dtype=float) - float(loadings["age_baseline"]))
    female = df_underwritten["Sex_Female"].to_numpy(dtype=float)
    bmi_val = df_underwritten["BMI"].to_numpy(dtype=float)
    bmi_excess = np.maximum(0.0, bmi_val - float(loadings["bmi_normal_upper"])) + np.maximum(
        0.0, float(loadings["bmi_normal_lower"]) - bmi_val
    )
    s_med_excess = df_underwritten["S_med"].to_numpy(dtype=float) - 1.0
    op_prior = df_underwritten["Prior_1Yr_Outpatient_Consults"].to_numpy(dtype=float)
    hosp_prior = df_underwritten["Prior_2Yr_Hospitalizations"].to_numpy(dtype=float)
    maint_med = df_underwritten["MaintMed_Flag"].to_numpy(dtype=float)
    tob = df_underwritten["Tob_Code"].to_numpy(dtype=float)

    # 1. Outpatient & Diagnostics
    op_f = loadings["outpatient_freq"]
    op_s = loadings["outpatient_sev"]
    lam_op = (
        params_tbl["op_base_rate"].to_numpy()[k_idx]
        + op_f["op_prior"] * op_prior
        + op_f["s_med_excess"] * s_med_excess
        + op_f["age_c"] * age_c
        + op_f["female"] * female
        + op_f["bmi_excess"] * bmi_excess
        + op_f["tob"] * tob
    )
    op_unit_eff = params_tbl["op_unit_mean"].to_numpy()[k_idx] * (
        1.0
        + op_s["age_c"] * age_c
        + op_s["s_med_excess"] * s_med_excess
        + op_s["bmi_excess"] * bmi_excess
    )
    n_op = rng.poisson(lam_op)
    op_claim = draw_gamma_sum_vec(n_op, op_unit_eff, params_tbl["op_unit_cv"].to_numpy()[k_idx], rng)

    # 2. Maintenance & Acute Pharmacy
    rx_l = loadings["pharmacy"]
    maint_annual_mean = (
        12.0
        * params_tbl["maint_monthly_mean"].to_numpy()[k_idx]
        * (1.0 + rx_l["maint_s_med_excess"] * s_med_excess + rx_l["maint_age_c"] * age_c)
        * maint_med
    )
    maint_claim = draw_gamma_sum_vec((maint_med > 0).astype(int), maint_annual_mean, rx_l["maint_cv"], rng)
    acute_rx_claim = draw_gamma_sum_vec(
        n_op, params_tbl["rx_acute_mean"].to_numpy()[k_idx], rx_l["acute_rx_cv"], rng
    )
    rx_claim = maint_claim + acute_rx_claim

    # 3. Inpatient & ER Events
    hp_f = loadings["inpatient_freq"]
    hp_s = loadings["inpatient_sev"]
    lam_hosp = (
        params_tbl["hosp_base_rate"].to_numpy()[k_idx]
        + hp_f["hosp_prior"] * hosp_prior
        + hp_f["s_med_excess"] * s_med_excess
        + hp_f["age_c"] * age_c
        + hp_f["bmi_excess"] * bmi_excess
        + hp_f["tob"] * tob
        + hp_f["female"] * female
    )
    hosp_unit_eff = params_tbl["hosp_unit_mean"].to_numpy()[k_idx] * (
        1.0
        + hp_s["age_c"] * age_c
        + hp_s["s_med_excess"] * s_med_excess
        + hp_s["tob"] * tob
    )
    n_hosp = rng.poisson(lam_hosp)
    hosp_claim = draw_gamma_sum_vec(
        n_hosp, hosp_unit_eff, params_tbl["hosp_unit_cv"].to_numpy()[k_idx], rng
    )

    annual_gross = np.minimum(stoploss_cap, op_claim + rx_claim + hosp_claim)
    monthly_gross = annual_gross / 12.0

    out = df_underwritten.copy()
    out["Sim_OP_Visits_12m"] = n_op
    out["Sim_Hosp_Events_12m"] = n_hosp
    out["Sim_Total_Claims_12m"] = n_op + n_hosp + (maint_med > 0).astype(int)
    out["Annual_Outpatient_Claim_PHP"] = np.round(op_claim, 2)
    out["Annual_Pharmacy_Claim_PHP"] = np.round(rx_claim, 2)
    out["Annual_Inpatient_Claim_PHP"] = np.round(hosp_claim, 2)
    out["Annual_Gross_Claim_PHP"] = np.round(annual_gross, 2)
    out["Monthly_Gross_Claim_PHP"] = np.round(monthly_gross, 2)
    return out


def run_underwriting_and_claims_pipeline(
    df_raw: pd.DataFrame,
    seed: int = 2026,
    config_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Single-pass wrapper: runs Stage 1 underwriting and appends simulated gross claims."""
    stage1_df = run_stage1_underwriting(df_raw, config_dir=config_dir)
    combined = pd.concat([df_raw.reset_index(drop=True), stage1_df.reset_index(drop=True)], axis=1)
    return simulate_gross_claims(combined, seed=seed, config_dir=config_dir)


def summarize_claims_by_state(df_claims: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate claim distributions by initial Markov state and verify strict monotonicity."""
    summary = (
        df_claims.groupby("Initial_State_S0", sort=False)
        .agg(
            Students=("Policy_ID", "count"),
            Zero_Claim_Pct=("Annual_Gross_Claim_PHP", lambda s: 100.0 * (s == 0).mean()),
            Mean_Monthly_PHP=("Monthly_Gross_Claim_PHP", "mean"),
            Median_Monthly_PHP=("Monthly_Gross_Claim_PHP", "median"),
            P95_Monthly_PHP=("Monthly_Gross_Claim_PHP", lambda s: np.percentile(s, 95)),
            Mean_Annual_PHP=("Annual_Gross_Claim_PHP", "mean"),
        )
        .reindex(STATE_ORDER)
    )

    means = summary["Mean_Monthly_PHP"].to_numpy()
    is_monotonic = bool(np.all(np.diff(means) > 0))
    r4_r3_ratio = float(
        summary.loc["Critical (R4)", "Mean_Monthly_PHP"]
        / summary.loc["High (R3)", "Mean_Monthly_PHP"]
    )
    diagnostics = {
        "strict_monotonicity_passed": is_monotonic,
        "r4_to_r3_ratio": round(r4_r3_ratio, 2),
        "insurable_eligible_count": int(df_claims["Insurable_Eligible"].sum()),
        "declined_r4_count": int((df_claims["Initial_State_Code"] == 4).sum()),
        "biometric_audit_flagged": int(df_claims["Biometric_Verify_Flag"].sum()),
    }
    return summary, diagnostics
