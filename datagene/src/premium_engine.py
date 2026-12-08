"""Stage 4 gross premium pricing engine, portfolio MLR backtest, and pseudonymized CSV export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from src.csv_safety import spreadsheet_safe_frame
except ModuleNotFoundError:
    from csv_safety import spreadsheet_safe_frame


def map_plan_av(val: Any, av_rules: List[List[Any]], default_av: float) -> float:
    """Map plan tier text to Actuarial Value (AV) using ordered keyword rules."""
    s = str(val).strip().lower()
    for key, av in av_rules:
        if str(key).lower() in s:
            return float(av)
    return float(default_av)


def is_truthy_series(series: pd.Series, truthy_values: List[str]) -> pd.Series:
    """Positive truthy check (prevents 'Not Applicable' from being misclassified as active)."""
    truthy_set = {str(v).strip().lower() for v in truthy_values}
    return series.astype(str).str.strip().str.lower().isin(truthy_set)


def compute_gross_premiums_and_backtest(
    df_ins: pd.DataFrame,
    sim_total_gross_loss: np.ndarray,
    pricing_cfg: Dict[str, Any],
    markov_cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Apply Stage 4 Trend, AV, COB, Rider, and Expense/Risk/Profit loadings to compute student
    gross premiums and backtest the portfolio MLR distribution across all Monte Carlo runs.

    Key fixes over notebook prototype:
    - Uses positive truthy matching for optional riders so 'Not Applicable' is never billed.
    - Supports per-rider pure annual cost mapping in pricing_assumptions.json.
    - Computes Expected_Net_Claim_PHP from unrounded MC expected loss before final rounding
      so student totals reconcile cleanly with portfolio MC means.
    - Sorts tier_state_summary deterministically by Risk State and Plan Tier.
    """
    df_p = df_ins.copy()
    n_students = len(df_p)

    trend_factor = float(pricing_cfg["medical_trend_factor"])
    default_av = float(pricing_cfg["default_av"])
    av_rules = pricing_cfg["plan_tier_av_rules"]
    cob_cfg = pricing_cfg["cob"]
    rider_cfg = pricing_cfg["riders"]
    load_cfg = pricing_cfg["loadings"]
    truthy_vals = list(rider_cfg.get("truthy_values", ["yes", "true", "1", "active"]))

    # 1. Actuarial Value (AV)
    if "Selected_Plan_Tier" in df_p.columns:
        tier_av_map = {
            v: map_plan_av(v, av_rules, default_av) for v in df_p["Selected_Plan_Tier"].unique()
        }
        df_p["AV_Factor"] = df_p["Selected_Plan_Tier"].map(tier_av_map).astype(float)
    else:
        df_p["Selected_Plan_Tier"] = "Standard"
        tier_av_map = {"Standard": default_av}
        df_p["AV_Factor"] = default_av

    # 2. Coordination of Benefits (COB)
    if "PhilHealth_Konsulta_Active" in df_p.columns:
        ph_flag = is_truthy_series(df_p["PhilHealth_Konsulta_Active"], truthy_vals).to_numpy(dtype=bool)
    else:
        ph_flag = np.zeros(n_students, dtype=bool)

    if "Parent_HMO_Dependent" in df_p.columns:
        hmo_flag = is_truthy_series(df_p["Parent_HMO_Dependent"], truthy_vals).to_numpy(dtype=bool)
    else:
        hmo_flag = np.zeros(n_students, dtype=bool)

    ph_disc = float(cob_cfg["philhealth_discount"])
    hmo_disc = float(cob_cfg["parent_hmo_discount"])
    max_disc = float(cob_cfg["max_discount"])

    df_p["COB_Discount"] = np.minimum(
        max_disc,
        ph_disc * ph_flag.astype(float) + hmo_disc * hmo_flag.astype(float),
    )
    df_p["COB_Multiplier"] = 1.0 - df_p["COB_Discount"]
    df_p["COB_Profile"] = np.select(
        condlist=[ph_flag & hmo_flag, hmo_flag & (~ph_flag), ph_flag & (~hmo_flag)],
        choicelist=["Dual COB (Capped)", "Parent HMO Only", "PhilHealth Only"],
        default="No COB (0%)",
    )

    # 3. Optional Riders (strict positive truthy matching — fixes 'Not Applicable' overbilling bug)
    rider_cols = [c for c in df_p.columns if "rider" in c.lower()]
    default_rider_cost = float(rider_cfg["default_annual_pure_php"])
    per_rider_map = {
        k: float(v) for k, v in rider_cfg.get("annual_pure_php_by_column", {}).items()
    }

    active_riders_count = np.zeros(n_students, dtype=int)
    rider_annual_pure = np.zeros(n_students, dtype=float)
    rider_breakdown: Dict[str, int] = {}

    for rc in rider_cols:
        active_mask = is_truthy_series(df_p[rc], truthy_vals).to_numpy(dtype=bool)
        active_riders_count += active_mask.astype(int)
        rider_annual_pure += active_mask.astype(float) * per_rider_map.get(rc, default_rider_cost)
        rider_breakdown[rc] = int(active_mask.sum())

    term_frac = df_p["Term_Months"].to_numpy(dtype=float) / 12.0
    df_p["Active_Rider_Count"] = active_riders_count
    rider_pure_exact = rider_annual_pure * term_frac
    df_p["Rider_Pure_PHP"] = np.round(rider_pure_exact, 2)

    # 4. Trended Net Covered Pure Premium & Gross Premium
    df_p["Trend_Factor"] = trend_factor
    mc_expected_exact = (
        df_p["_MC_Expected_Gross_Loss_Exact"].to_numpy(dtype=float)
        if "_MC_Expected_Gross_Loss_Exact" in df_p.columns
        else df_p["MC_Expected_Gross_Loss_PHP"].to_numpy(dtype=float)
    )
    net_multiplier = (
        df_p["Trend_Factor"].to_numpy(dtype=float)
        * df_p["AV_Factor"].to_numpy(dtype=float)
        * df_p["COB_Multiplier"].to_numpy(dtype=float)
    )

    expected_net_exact = mc_expected_exact * net_multiplier
    pure_prem_exact = expected_net_exact + rider_pure_exact

    risk_margin = float(load_cfg["risk_contingency_margin"])
    fixed_admin_term = float(load_cfg["fixed_admin_annual_php"]) * term_frac
    denom = 1.0 - float(load_cfg["var_expense_ratio"]) - float(load_cfg["profit_margin_ratio"])
    if denom <= 0.0:
        raise ValueError("Expense + profit ratios must sum to < 1.0.")

    gross_prem_exact = (pure_prem_exact * (1.0 + risk_margin) + fixed_admin_term) / denom

    df_p["Expected_Net_Claim_PHP"] = np.round(expected_net_exact, 2)
    df_p["Pure_Premium_PHP"] = np.round(pure_prem_exact, 2)
    df_p["Gross_Premium_PHP"] = np.round(gross_prem_exact, 2)
    df_p["Monthly_Gross_Premium_PHP"] = np.round(
        df_p["Gross_Premium_PHP"] / df_p["Term_Months"], 2
    )
    df_p["Target_Student_MLR_Pct"] = np.where(
        df_p["Gross_Premium_PHP"] > 0.0,
        np.round(100.0 * df_p["Pure_Premium_PHP"] / df_p["Gross_Premium_PHP"], 2),
        np.nan,
    )

    # 5. Portfolio-Level Monte Carlo MLR Backtest
    rider_pure_total = float(rider_pure_exact.sum())
    port_net_claims_dist = sim_total_gross_loss @ net_multiplier + rider_pure_total
    total_gross_premium = float(df_p["Gross_Premium_PHP"].sum())
    port_mlr_dist = 100.0 * (port_net_claims_dist / total_gross_premium)

    p95_net, p99_net = np.percentile(port_net_claims_dist, [95, 99])
    p95_mlr, p99_mlr = np.percentile(port_mlr_dist, [95, 99])
    tvar99_mlr = float(port_mlr_dist[port_mlr_dist >= p99_mlr].mean())

    mc_summary = pd.DataFrame(
        [
            {
                "Insurable_Students": int(n_students),
                "Total_Gross_Premium_PHP": round(total_gross_premium, 2),
                "Expected_Net_Claims_PHP": round(float(port_net_claims_dist.mean()), 2),
                "P95_Net_Claims_PHP": round(float(p95_net), 2),
                "P99_Net_Claims_PHP": round(float(p99_net), 2),
                "Expected_MLR_Pct": round(float(port_mlr_dist.mean()), 2),
                "P95_MLR_Pct": round(float(p95_mlr), 2),
                "P99_MLR_Pct": round(float(p99_mlr), 2),
                "TVaR99_MLR_Pct": round(tvar99_mlr, 2),
                "Prob_MLR_Exceeds_85Pct": round(float(100.0 * (port_mlr_dist > 85.0).mean()), 2),
                "Prob_MLR_Exceeds_100Pct": round(float(100.0 * (port_mlr_dist > 100.0).mean()), 2),
            }
        ]
    )

    # 6. Deterministically ordered Risk State x Plan Tier summary
    state_order = list(markov_cfg["insurable_state_order"])
    tier_order = list(pricing_cfg.get("plan_tier_order", ["Basic", "Standard", "Plus"]))

    tier_state_summary = (
        df_p.groupby(["Initial_State_S0", "Selected_Plan_Tier"], observed=True)
        .agg(
            Students=("Policy_ID", "count"),
            Mean_Monthly_Premium_PHP=("Monthly_Gross_Premium_PHP", "mean"),
            Mean_Term_Premium_PHP=("Gross_Premium_PHP", "mean"),
            Mean_Expected_Net_Claim_PHP=("Expected_Net_Claim_PHP", "mean"),
            _Sum_Pure=("Pure_Premium_PHP", "sum"),
            _Sum_Gross=("Gross_Premium_PHP", "sum"),
        )
        .assign(Implied_MLR_Pct=lambda d: 100.0 * d["_Sum_Pure"] / d["_Sum_Gross"])
        .drop(columns=["_Sum_Pure", "_Sum_Gross"])
        .reset_index()
    )
    tier_state_summary["_state_rank"] = tier_state_summary["Initial_State_S0"].map(
        {s: i for i, s in enumerate(state_order)}
    ).fillna(99)
    tier_state_summary["_tier_rank"] = tier_state_summary["Selected_Plan_Tier"].map(
        {t: i for i, t in enumerate(tier_order)}
    ).fillna(99)
    tier_state_summary = (
        tier_state_summary.sort_values(["_state_rank", "_tier_rank"])
        .drop(columns=["_state_rank", "_tier_rank"])
        .reset_index(drop=True)
    )

    meta = {
        "tier_av_map": tier_av_map,
        "detected_rider_cols": rider_cols,
        "rider_active_counts": rider_breakdown,
    }
    return df_p, mc_summary, tier_state_summary, port_net_claims_dist, port_mlr_dist, meta


def export_pricing_outputs(
    df_mlr_coefs: pd.DataFrame,
    df_priced: pd.DataFrame,
    mc_summary: pd.DataFrame,
    pricing_cfg: Dict[str, Any],
    output_dir: str | Path = ".",
    export_csv: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Path]]:
    """Export Stage 3/4 pricing outputs without direct identifiers or spreadsheet formulas."""
    exp_cfg = pricing_cfg["export"]
    cols = [
        c for c in exp_cfg["student_pricing_columns"]
        if c in df_priced.columns and c != "Policy_ID"
    ]
    df_pricing_export = df_priced[cols].copy()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths = {
        "mlr_coefficients": out_path / exp_cfg["mlr_coefficients_csv"],
        "student_pricing": out_path / exp_cfg["student_pricing_csv"],
        "portfolio_mc_summary": out_path / exp_cfg["portfolio_mc_summary_csv"],
    }

    if export_csv:
        spreadsheet_safe_frame(df_mlr_coefs).to_csv(paths["mlr_coefficients"], index=False)
        spreadsheet_safe_frame(df_pricing_export).to_csv(paths["student_pricing"], index=False)
        spreadsheet_safe_frame(mc_summary).to_csv(paths["portfolio_mc_summary"], index=False)

    return df_pricing_export, paths
