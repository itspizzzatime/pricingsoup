"""Stage 2/3 Vectorized Monte Carlo simulation (Markov state transitions + Gamma claim dispersion)."""

from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def parse_policy_term_months(val: Any, default_months: int = 12) -> int:
    """
    Parse Policy_Term text into integer active policy months.

    Uses word-boundary checks rather than raw substring checks so strings like
    '16 months' or '36 months' are never misparsed as 6 or 3 months.
    """
    s = str(val).strip().lower()
    if any(tok in s for tok in ("sem", "half")):
        return 6
    if "quarter" in s:
        return 3
    if any(tok in s for tok in ("ann", "year", "yr")):
        return 12

    match = re.search(r"\b(\d+)\b", s)
    if match:
        m = int(match.group(1))
        return m if 1 <= m <= 24 else int(default_months)
    return int(default_months)


def run_monte_carlo_simulation(
    df_scored: pd.DataFrame,
    residual_cv_by_state: Dict[int, float],
    markov_cfg: Dict[str, Any],
    seed: int | None = None,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, float]]:
    """
    Run vectorized Markov + stochastic severity Monte Carlo simulation across insurable lives.

    Key fix over notebook prototype:
    - Converts annual residual CV (derived from Monthly_Gross_Claim_PHP = Annual/12) into
      monthly shock CV by multiplying by sqrt(12) when `scale_annual_cv_to_monthly` is enabled,
      so the 12-month simulated aggregate CV matches the empirical annual residual volatility
      instead of shrinking by 1/sqrt(12).
    """
    mc_cfg = markov_cfg["monte_carlo"]
    n_sim = int(mc_cfg["n_sim"])
    default_horizon = int(mc_cfg["default_horizon_months"])
    use_shock = bool(mc_cfg["use_stochastic_severity_shock"])
    scale_to_monthly = bool(mc_cfg.get("scale_annual_cv_to_monthly", True))
    max_monthly_cv = float(mc_cfg.get("max_monthly_shock_cv", 5.0))
    pro_rate_cap = bool(mc_cfg.get("pro_rate_stoploss_by_term", True))
    annual_cap = float(markov_cfg["weibull_diagnostics"]["annual_stoploss_cap_php"])

    p_monthly = np.asarray(mc_cfg["p_monthly"], dtype=float)
    rng = np.random.default_rng(
        int(markov_cfg["random_seed"]) if seed is None else int(seed)
    )

    df_ins = df_scored[df_scored["Insurable_Eligible"].to_numpy(dtype=bool)].copy().reset_index(drop=True)
    n_students = len(df_ins)
    if n_students == 0:
        raise ValueError("No insurable students found (Insurable_Eligible == True).")

    if "Policy_Term" in df_ins.columns:
        term_map = {v: parse_policy_term_months(v, default_horizon) for v in df_ins["Policy_Term"].unique()}
        term_months = df_ins["Policy_Term"].map(term_map).to_numpy(dtype=int)
    else:
        term_months = np.full(n_students, default_horizon, dtype=int)

    df_ins["Term_Months"] = term_months
    max_horizon = int(term_months.max())

    # Matrix of state-specific monthly cost predictions: shape (n_students, 4) -> [R1, R2, R3, R4_proxy]
    cost_matrix = df_ins[
        ["MLR_Pred_R1_PHP", "MLR_Pred_R2_PHP", "MLR_Pred_R3_PHP", "MLR_Proxy_R4_PHP"]
    ].to_numpy(dtype=float)

    # Monthly Gamma shock shape parameters (mean = 1, CV = monthly_shock_cv)
    cv_mult = np.sqrt(12.0) if scale_to_monthly else 1.0
    shock_cv_vec = np.array(
        [min(max_monthly_cv, float(residual_cv_by_state[k]) * cv_mult) for k in (1, 2, 3, 4)],
        dtype=float,
    )
    shock_shape_vec = 1.0 / (shock_cv_vec**2)

    # Precompute cumulative transition thresholds (cols 0..2; col 3 is 1.0)
    p_cdf = np.cumsum(p_monthly, axis=1)
    p_c0, p_c1, p_c2 = p_cdf[:, 0], p_cdf[:, 1], p_cdf[:, 2]

    # Memory-efficient int8 states (0-indexed: 0=R1, 1=R2, 2=R3, 3=R4)
    init_states = df_ins["Initial_State_Code"].to_numpy(dtype=np.int8) - 1
    states = np.broadcast_to(init_states[None, :], (n_sim, n_students)).copy()
    sim_total_gross_loss = np.zeros((n_sim, n_students), dtype=float)
    entered_r4_ever = np.zeros((n_sim, n_students), dtype=bool)

    for m in range(1, max_horizon + 1):
        act_idx = np.flatnonzero(term_months >= m)
        if len(act_idx) == 0:
            break

        s_act = states[:, act_idx]
        base_cost = cost_matrix[act_idx[None, :], s_act]

        if use_shock:
            shapes = shock_shape_vec[s_act]
            month_cost = base_cost * rng.gamma(shape=shapes, scale=1.0 / shapes)
        else:
            month_cost = base_cost

        sim_total_gross_loss[:, act_idx] += month_cost
        entered_r4_ever[:, act_idx] |= s_act == 3

        if m < max_horizon:
            u = rng.random(s_act.shape)
            states[:, act_idx] = (
                (u >= p_c0[s_act]).astype(np.int8)
                + (u >= p_c1[s_act]).astype(np.int8)
                + (u >= p_c2[s_act]).astype(np.int8)
            )

    # Enforce per-student catastrophic stop-loss cap
    if pro_rate_cap:
        term_cap = annual_cap * (term_months / 12.0)
    else:
        term_cap = np.full(n_students, annual_cap, dtype=float)
    np.minimum(sim_total_gross_loss, term_cap[None, :], out=sim_total_gross_loss)

    # Student-level Monte Carlo statistics
    mc_mean_exact = sim_total_gross_loss.mean(axis=0)
    p95_student, p99_student = np.percentile(sim_total_gross_loss, [95, 99], axis=0)

    df_ins["_MC_Expected_Gross_Loss_Exact"] = mc_mean_exact
    df_ins["MC_Expected_Gross_Loss_PHP"] = np.round(mc_mean_exact, 2)
    df_ins["MC_Std_Gross_Loss_PHP"] = np.round(sim_total_gross_loss.std(axis=0, ddof=1), 2)
    df_ins["MC_P95_Gross_Loss_PHP"] = np.round(p95_student, 2)
    df_ins["MC_P99_Gross_Loss_PHP"] = np.round(p99_student, 2)
    df_ins["MC_Prob_Enter_R4_Pct"] = np.round(100.0 * entered_r4_ever.mean(axis=0), 2)

    # Portfolio-level aggregate gross loss distribution
    port_gross_dist = sim_total_gross_loss.sum(axis=1)
    port_p95, port_p99 = np.percentile(port_gross_dist, [95, 99])
    port_tvar99 = float(port_gross_dist[port_gross_dist >= port_p99].mean())

    port_stats = {
        "n_sim": float(n_sim),
        "n_students": float(n_students),
        "gross_loss_mean_php": float(port_gross_dist.mean()),
        "gross_loss_std_php": float(port_gross_dist.std(ddof=1)),
        "gross_loss_p95_php": float(port_p95),
        "gross_loss_p99_php": float(port_p99),
        "gross_loss_tvar99_php": port_tvar99,
        "mean_r4_entry_prob_pct": float(df_ins["MC_Prob_Enter_R4_Pct"].mean()),
    }
    return df_ins, sim_total_gross_loss, port_stats
