"""Stage 1 schema verification, Stage 3 state-specific MLR curves, and Weibull severity diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy import optimize, stats


def load_and_verify_claims(source: str | Path | pd.DataFrame,markov_cfg: Dict[str, Any],) -> pd.DataFrame:
    """Load df_claims.csv (with keep_default_na=False) and verify Stage 1 schema without recomputing."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(Path(source), keep_default_na=False)
        
    for num_col in (
            "BMI",
            "S_med",
            "Monthly_Gross_Claim_PHP",
            "Annual_Gross_Claim_PHP",
            "Annual_Outpatient_Claim_PHP",
            "Annual_Pharmacy_Claim_PHP",
            "Annual_Inpatient_Claim_PHP",
    ):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="raise").astype(float)

    required_cols = markov_cfg["required_stage1_columns"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing Stage 1 underwriting columns in df_claims.csv: {missing}. "
            "Run Stage 2 (underwriting & claims pipeline) first so Stage 1 outputs are exported."
        )

    # Normalize boolean & integer dtypes safely (robust to keep_default_na=False string parsing)
    for bool_col in ("Biometric_Verify_Flag", "Insurable_Eligible"):
        if df[bool_col].dtype == object or pd.api.types.is_string_dtype(df[bool_col]):
            df[bool_col] = (
                df[bool_col].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
            )
        else:
            df[bool_col] = df[bool_col].astype(bool)

    for int_col in ("Initial_State_Code", "Sex_Female", "MaintMed_Flag", "Tob_Code"):
        df[int_col] = pd.to_numeric(df[int_col], errors="raise").astype(int)

    for num_col in ("BMI", "S_med", "Monthly_Gross_Claim_PHP", "Annual_Gross_Claim_PHP"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="raise").astype(float)

    return df


def summarize_stage1_cohort(df: pd.DataFrame, markov_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return summary counts of precomputed Stage 1 underwriting outputs."""
    state_order = markov_cfg["state_order"]
    dist = df["Initial_State_S0"].value_counts().reindex(state_order, fill_value=0)
    return {
        "n_total": int(len(df)),
        "n_insurable": int(df["Insurable_Eligible"].sum()),
        "n_declined_r4": int((df["Initial_State_Code"] == 4).sum()),
        "n_biometric_flagged": int(df["Biometric_Verify_Flag"].sum()),
        "state_distribution": dist,
    }

def fit_negative_binomial_mle(counts: np.ndarray) -> Tuple[float, float, float, float]:
    """Fit Negative Binomial (r, p) via bounded L-BFGS-B MLE with MoM initialization."""
    c = np.asarray(counts, dtype=int)
    mu = float(c.mean())
    var = float(c.var(ddof=1)) if len(c) > 1 else mu
    r_mom = float(np.clip((mu**2) / max(var - mu, 1e-3), 1e-2, 1e4))

    def neg_log_lik(log_r: np.ndarray) -> float:
        r = float(np.exp(log_r[0]))
        p = r / (r + mu)
        ll = float(np.sum(stats.nbinom.logpmf(c, r, p)))
        return -ll if np.isfinite(ll) else 1e30

    res = optimize.minimize(
        neg_log_lik,
        x0=np.array([np.log(r_mom)], dtype=float),
        method="L-BFGS-B",
        bounds=[(-5.0, 10.0)],
    )
    r_hat = float(np.exp(res.x[0])) if res.success else r_mom
    p_hat = r_hat / (r_hat + mu)
    return r_hat, p_hat, mu, var


def fit_negbinom_diagnostics(df: pd.DataFrame, markov_cfg: Dict[str, Any]) -> pd.DataFrame:
    """Fit Negative Binomial claim-count diagnostics by Initial Markov State (S0)."""
    rows = []
    for state_label in markov_cfg["state_order"]:
        sub = df.loc[df["Initial_State_S0"] == state_label, "Sim_Total_Claims_12m"].to_numpy(dtype=int)
        if len(sub) == 0:
            continue
        r_hat, p_hat, mu, var = fit_negative_binomial_mle(sub)
        emp_zero_pct = 100.0 * float((sub == 0).mean())
        nb_zero_pct = 100.0 * float(stats.nbinom.pmf(0, r_hat, p_hat))
        rows.append(
            {
                "State_Label": state_label,
                "N_Students": int(len(sub)),
                "Mean_Claims_12m": round(mu, 3),
                "Var_Claims_12m": round(var, 3),
                "Dispersion_Ratio": round(var / max(mu, 1e-9), 3),
                "NB_Dispersion_r": round(r_hat, 3),
                "NB_Prob_p": round(p_hat, 4),
                "Empirical_Zero_Pct": round(emp_zero_pct, 2),
                "NB_Zero_Pct": round(nb_zero_pct, 2),
            }
        )
    return pd.DataFrame(rows)

def fit_state_mlr_curves(
    df: pd.DataFrame,
    markov_cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[int, float]]:
    """
    Fit state-specific monthly claim curves for R1, R2, and R3 and compute the R4 proxy.
    When configured claim components are available, routine and inpatient OLS predictions are
    fitted separately and combined; otherwise the configured fallback fits total claims.

    Key fixes over notebook prototype:
    - Uses unbiased residual standard error (n - p degrees of freedom) for Residual_CV so
      smaller states (e.g., High R3) do not understate claim volatility.
    - Optionally clamps S_med to each state's clinical score band when scoring counterfactual
      states so out-of-domain linear extrapolation does not invert state costs.
    - Optionally enforces counterfactual monotonicity (R1 <= R2 <= R3) while preserving each
      student's actual in-state OLS prediction untouched.
    """
    df_out = df.copy()
    mlr_cfg = markov_cfg["mlr"]
    features = list(mlr_cfg["features"])
    split_cfg = mlr_cfg.get("component_split", {})
    component_cols = (
        list(split_cfg.get("routine_annual_columns", []))
        + list(split_cfg.get("inpatient_annual_columns", []))
    )
    missing_component_cols = [col for col in component_cols if col not in df_out.columns]
    component_mode = bool(split_cfg.get("enabled", False)) and not missing_component_cols
    if (
        bool(split_cfg.get("enabled", False))
        and missing_component_cols
        and not bool(split_cfg.get("fallback_to_total_if_missing", False))
    ):
        raise ValueError(f"Missing claim component columns required for component MLR: {missing_component_cols}")

    routine_features = list(split_cfg.get("routine_features", features))
    inpatient_features = list(split_cfg.get("inpatient_features", features))
    routine_columns = list(split_cfg.get("routine_annual_columns", []))
    inpatient_columns = list(split_cfg.get("inpatient_annual_columns", []))
    r4_mult = float(mlr_cfg["catastrophic_r4_proxy_mult"])
    min_cost = float(mlr_cfg.get("min_monthly_cost_php", 1.0))
    cv_lo, cv_hi = [float(v) for v in mlr_cfg.get("residual_cv_bounds", [0.15, 2.50])]
    clamp_smed = bool(mlr_cfg.get("clamp_counterfactual_smed", True))
    enforce_mono = bool(mlr_cfg.get("enforce_counterfactual_monotonicity", True))
    smed_bounds = {int(k): (float(v[0]), float(v[1])) for k, v in mlr_cfg["state_smed_bounds"].items()}

    y_all = df_out["Monthly_Gross_Claim_PHP"].to_numpy(dtype=float)
    if component_mode:
        routine_target = (
            df_out[routine_columns].apply(pd.to_numeric, errors="raise").sum(axis=1).to_numpy(dtype=float)
            / 12.0
        )
        inpatient_target = (
            df_out[inpatient_columns].apply(pd.to_numeric, errors="raise").sum(axis=1).to_numpy(dtype=float)
            / 12.0
        )
    ins_eligible = df_out["Insurable_Eligible"].to_numpy(dtype=bool)
    state_codes = df_out["Initial_State_Code"].to_numpy(dtype=int)

    coef_rows = []
    diag_rows = []
    residual_cv_by_state: Dict[int, float] = {}
    raw_preds: Dict[int, np.ndarray] = {}
    routine_preds: Dict[int, np.ndarray] = {}
    inpatient_preds: Dict[int, np.ndarray] = {}

    state_specs = [(1, "Low (R1)"), (2, "Moderate (R2)"), (3, "High (R3)")]

    def _fit_score_component(
        train_df: pd.DataFrame, target: np.ndarray, model_features: list[str], state_code: int
    ) -> Tuple[LinearRegression, np.ndarray]:
        model = LinearRegression(fit_intercept=True)
        model.fit(train_df[model_features].to_numpy(dtype=float), target)
        score_df = df_out[model_features].copy()
        if clamp_smed and "S_med" in score_df.columns and state_code in smed_bounds:
            lo, hi = smed_bounds[state_code]
            score_df["S_med"] = score_df["S_med"].clip(lower=lo, upper=hi)
        prediction = np.maximum(0.0, model.predict(score_df.to_numpy(dtype=float)))
        return model, prediction

    def _metrics(target: np.ndarray, prediction: np.ndarray, n_params: int) -> Dict[str, float]:
        residual = target - prediction
        ss_res = float(np.dot(residual, residual))
        ss_tot = float(np.sum((target - target.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else np.nan
        adj_r2 = (
            1.0 - (1.0 - r2) * (len(target) - 1) / (len(target) - n_params)
            if not np.isnan(r2) and len(target) > n_params
            else np.nan
        )
        return {
            "R_squared": float(r2),
            "Adj_R_squared": float(adj_r2),
            "RMSE_PHP": float(np.sqrt(ss_res / len(target))),
            "Residual_SE_PHP": float(np.sqrt(ss_res / max(len(target) - n_params, 1))),
            "MAE_PHP": float(np.mean(np.abs(residual))),
        }

    for k, label in state_specs:
        mask_k = ins_eligible & (state_codes == k)
        train_df = df_out.loc[mask_k]
        n_train = int(mask_k.sum())
        y_train = y_all[mask_k]

        if component_mode:
            routine_params = len(routine_features) + 1
            inpatient_params = len(inpatient_features) + 1
            n_params = routine_params + inpatient_params
            if n_train <= n_params:
                raise ValueError(
                    f"Insufficient training rows for {label}: {n_train} rows for "
                    f"{n_params} component-model parameters."
                )
            routine_train = routine_target[mask_k]
            inpatient_train = inpatient_target[mask_k]
            routine_model, routine_all = _fit_score_component(
                train_df, routine_train, routine_features, k
            )
            inpatient_model, inpatient_all = _fit_score_component(
                train_df, inpatient_train, inpatient_features, k
            )
            routine_fit = np.maximum(
                0.0, routine_model.predict(train_df[routine_features].to_numpy(dtype=float))
            )
            inpatient_fit = np.maximum(
                0.0, inpatient_model.predict(train_df[inpatient_features].to_numpy(dtype=float))
            )
            y_hat = np.maximum(min_cost, routine_fit + inpatient_fit)
            routine_preds[k] = routine_all
            inpatient_preds[k] = inpatient_all

            routine_metrics = _metrics(routine_train, routine_fit, routine_params)
            inpatient_metrics = _metrics(inpatient_train, inpatient_fit, inpatient_params)
            model_mode = "Component_Wise"

            routine_coef = dict(zip(routine_features, routine_model.coef_))
            inpatient_coef = dict(zip(inpatient_features, inpatient_model.coef_))
            coef_dict: Dict[str, Any] = {
                "State_Code": k,
                "State_Label": label,
                "N_Train": n_train,
                "Intercept": float(routine_model.intercept_ + inpatient_model.intercept_),
                "Routine_Intercept": float(routine_model.intercept_),
                "Inpatient_Intercept": float(inpatient_model.intercept_),
            }
            for feat in features:
                routine_value = float(routine_coef.get(feat, 0.0))
                inpatient_value = float(inpatient_coef.get(feat, 0.0))
                coef_dict[feat] = routine_value + inpatient_value
                coef_dict[f"Routine_{feat}"] = routine_value
                coef_dict[f"Inpatient_{feat}"] = inpatient_value
        else:
            n_params = len(features) + 1
            if n_train <= n_params:
                raise ValueError(
                    f"Insufficient training rows for {label}: {n_train} rows for {n_params} parameters."
                )
            model = LinearRegression(fit_intercept=True)
            model.fit(train_df[features].to_numpy(dtype=float), y_train)
            y_hat = np.maximum(
                min_cost, model.predict(train_df[features].to_numpy(dtype=float))
            )
            score_df = df_out[features].copy()
            if clamp_smed and "S_med" in score_df.columns and k in smed_bounds:
                lo, hi = smed_bounds[k]
                score_df["S_med"] = score_df["S_med"].clip(lower=lo, upper=hi)
            raw_preds[k] = np.maximum(
                min_cost, model.predict(score_df.to_numpy(dtype=float))
            )
            model_mode = "Total_OLS"
            routine_metrics = {}
            inpatient_metrics = {}
            beta_by_feature = dict(zip(features, model.coef_))
            coef_dict = {
                "State_Code": k,
                "State_Label": label,
                "N_Train": n_train,
                "Intercept": float(model.intercept_),
                **{feat: float(beta_by_feature[feat]) for feat in features},
                "Routine_Intercept": np.nan,
                "Inpatient_Intercept": np.nan,
            }
            for feat in features:
                coef_dict[f"Routine_{feat}"] = np.nan
                coef_dict[f"Inpatient_{feat}"] = np.nan

        total_metrics = _metrics(y_train, y_hat, n_params)
        raw_preds[k] = (
            np.maximum(min_cost, routine_preds[k] + inpatient_preds[k])
            if component_mode
            else raw_preds[k]
        )
        resid_cv = float(
            np.clip(
                total_metrics["Residual_SE_PHP"] / max(float(y_train.mean()), 1.0),
                cv_lo,
                cv_hi,
            )
        )
        residual_cv_by_state[k] = resid_cv
        coef_rows.append(coef_dict)

        diag_row: Dict[str, Any] = {
            "State_Label": label,
            "Model_Mode": model_mode,
            "N_Train": n_train,
            "Mean_Actual_PHP": float(y_train.mean()),
            "Mean_Pred_PHP": float(y_hat.mean()),
            "R_squared": total_metrics["R_squared"],
            "Adj_R_squared": total_metrics["Adj_R_squared"],
            "MAE_PHP": total_metrics["MAE_PHP"],
            "RMSE_PHP": total_metrics["RMSE_PHP"],
            "Residual_SE_PHP": total_metrics["Residual_SE_PHP"],
            "Residual_CV": resid_cv,
            "Routine_R_squared": routine_metrics.get("R_squared", np.nan),
            "Routine_Adj_R_squared": routine_metrics.get("Adj_R_squared", np.nan),
            "Routine_RMSE_PHP": routine_metrics.get("RMSE_PHP", np.nan),
            "Inpatient_R_squared": inpatient_metrics.get("R_squared", np.nan),
            "Inpatient_Adj_R_squared": inpatient_metrics.get("Adj_R_squared", np.nan),
            "Inpatient_RMSE_PHP": inpatient_metrics.get("RMSE_PHP", np.nan),
        }
        diag_rows.append(diag_row)

    p1, p2, p3 = raw_preds[1].copy(), raw_preds[2].copy(), raw_preds[3].copy()

    # Enforce cross-state monotonicity on counterfactual states only (leaving in-state OLS intact)
    if enforce_mono:
        is_r1 = state_codes == 1
        is_r2 = state_codes == 2
        is_r3 = state_codes == 3
        is_other = ~(is_r1 | is_r2 | is_r3)

        # R1 students: anchor R1, ensure R2 >= R1, R3 >= R2
        p2[is_r1] = np.maximum(p2[is_r1], p1[is_r1])
        p3[is_r1] = np.maximum(p3[is_r1], p2[is_r1])

        # R2 students: anchor R2, ensure R1 <= R2, R3 >= R2
        p1[is_r2] = np.minimum(p1[is_r2], p2[is_r2])
        p3[is_r2] = np.maximum(p3[is_r2], p2[is_r2])

        # R3 students: anchor R3, ensure R2 <= R3, R1 <= R2
        p2[is_r3] = np.minimum(p2[is_r3], p3[is_r3])
        p1[is_r3] = np.minimum(p1[is_r3], p2[is_r3])

        # R4 / declined students: enforce R1 <= R2 <= R3
        p2[is_other] = np.maximum(p2[is_other], p1[is_other])
        p3[is_other] = np.maximum(p3[is_other], p2[is_other])

    if component_mode:
        df_out["MLR_Routine_Pred_R1_PHP"] = np.round(routine_preds[1], 2)
        df_out["MLR_Routine_Pred_R2_PHP"] = np.round(routine_preds[2], 2)
        df_out["MLR_Routine_Pred_R3_PHP"] = np.round(routine_preds[3], 2)
        df_out["MLR_Inpatient_Pred_R1_PHP"] = np.round(inpatient_preds[1], 2)
        df_out["MLR_Inpatient_Pred_R2_PHP"] = np.round(inpatient_preds[2], 2)
        df_out["MLR_Inpatient_Pred_R3_PHP"] = np.round(inpatient_preds[3], 2)
    df_out["MLR_Pred_R1_PHP"] = np.round(p1, 2)
    df_out["MLR_Pred_R2_PHP"] = np.round(p2, 2)
    df_out["MLR_Pred_R3_PHP"] = np.round(p3, 2)
    df_out["MLR_Proxy_R4_PHP"] = np.round(r4_mult * p3, 2)
    residual_cv_by_state[4] = residual_cv_by_state[3]

    df_mlr_coefs = pd.DataFrame(coef_rows)
    df_mlr_diag = pd.DataFrame(diag_rows)
    return df_out, df_mlr_coefs, df_mlr_diag, residual_cv_by_state


def fit_right_censored_weibull(
    values: np.ndarray,
    cap: float,
    log_k_bounds: Tuple[float, float] = (-2.5, 2.5),
    log_lam_bounds: Tuple[float, float] = (-2.0, 20.0),
) -> Tuple[float, float, bool]:
    """Bounded L-BFGS-B MLE for 2-parameter Weibull (shape=k, scale=lam) right-censored at cap."""
    vals = np.asarray(values, dtype=float)
    vals = vals[vals > 0.0]
    uncens = vals[vals < cap]
    cens = vals[vals >= cap]
    log_uncens = np.log(uncens) if len(uncens) > 0 else np.empty(0)

    try:
        k0, _, lam0 = stats.weibull_min.fit(vals, floc=0)
    except Exception:
        k0, lam0 = 1.0, float(np.mean(vals)) if len(vals) > 0 else cap

    k0 = float(np.clip(k0, np.exp(log_k_bounds[0]) + 1e-3, np.exp(log_k_bounds[1]) - 1e-3))
    lam0 = float(np.clip(lam0, np.exp(log_lam_bounds[0]) + 1e-3, np.exp(log_lam_bounds[1]) - 1e-3))

    def neg_log_lik(params: np.ndarray) -> float:
        log_k, log_lam = float(params[0]), float(params[1])
        k = np.exp(log_k)
        lam = np.exp(log_lam)
        ll = 0.0
        if len(uncens) > 0:
            z = uncens / lam
            ll += (
                len(uncens) * (log_k - log_lam)
                + (k - 1.0) * float(np.sum(log_uncens - log_lam))
                - float(np.sum(z**k))
            )
        if len(cens) > 0:
            # Right-censoring survival term: n_cens * log S(cap) = -n_cens * (cap / lam)^k
            ll -= len(cens) * float((cap / lam) ** k)
        return -ll if np.isfinite(ll) else 1e30

    res = optimize.minimize(
        neg_log_lik,
        x0=np.array([np.log(k0), np.log(lam0)], dtype=float),
        method="L-BFGS-B",
        bounds=[log_k_bounds, log_lam_bounds],
    )
    return float(np.exp(res.x[0])), float(np.exp(res.x[1])), bool(res.success)


def fit_weibull_diagnostics(df: pd.DataFrame, markov_cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Fit two-part hurdle + right-censored Weibull severity diagnostic by risk state.

    When right-censored observations exist at cap, evaluates the KS goodness-of-fit test on
    uncensored positive claims against the exact right-truncated Weibull CDF F(x)/F(cap)
    rather than comparing a point-mass-capped sample to an uncensored continuous CDF.
    """
    w_cfg = markov_cfg["weibull_diagnostics"]
    cap = float(w_cfg["annual_stoploss_cap_php"])
    min_pos = int(w_cfg.get("min_positive_obs", 5))
    log_k_bounds = tuple(float(v) for v in w_cfg.get("log_k_bounds", [-2.5, 2.5]))
    log_lam_bounds = tuple(float(v) for v in w_cfg.get("log_lam_bounds", [-2.0, 20.0]))

    state_annual = {
        lbl: grp["Annual_Gross_Claim_PHP"].to_numpy(dtype=float)
        for lbl, grp in df.groupby("Initial_State_S0", sort=False)
    }

    rows = []
    for state_label in markov_cfg["state_order"]:
        sub = state_annual.get(state_label, np.empty(0))
        if len(sub) == 0:
            continue
        pos = sub[sub > 0.0]
        uncens = pos[pos < cap]
        p_pos = float(len(pos) / len(sub))
        n_cens = int(np.sum(pos >= cap))

        if len(pos) >= min_pos:
            k_hat, lam_hat, converged = fit_right_censored_weibull(
                pos, cap=cap, log_k_bounds=log_k_bounds, log_lam_bounds=log_lam_bounds
            )
            if n_cens > 0 and len(uncens) >= 3:
                f_cap = float(stats.weibull_min.cdf(cap, k_hat, loc=0.0, scale=lam_hat))
                ks_stat, ks_pval = stats.kstest(
                    uncens,
                    lambda x, _k=k_hat, _l=lam_hat, _fc=max(f_cap, 1e-12): np.minimum(
                        1.0, stats.weibull_min.cdf(x, _k, loc=0.0, scale=_l) / _fc
                    ),
                )
                ks_type = "Right-Truncated at Cap"
            else:
                ks_stat, ks_pval = stats.kstest(pos, "weibull_min", args=(k_hat, 0.0, lam_hat))
                ks_type = "Uncensored"

            weib_mean_pos = float(stats.weibull_min.mean(k_hat, loc=0.0, scale=lam_hat))
            weib_p95_pos = float(stats.weibull_min.ppf(0.95, k_hat, loc=0.0, scale=lam_hat))
        else:
            k_hat = lam_hat = ks_stat = ks_pval = weib_mean_pos = weib_p95_pos = np.nan
            converged = False
            ks_type = "Insufficient Data"

        rows.append(
            {
                "State_Label": state_label,
                "N_Students": int(len(sub)),
                "P_Positive_Claim": p_pos,
                "N_Censored_at_Cap": n_cens,
                "Weibull_Shape_k": k_hat,
                "Weibull_Scale_PHP": lam_hat,
                "Empirical_Mean_Annual_PHP": float(sub.mean()),
                "Hurdle_Weibull_Mean_Annual_PHP": (
                    p_pos * weib_mean_pos if not np.isnan(weib_mean_pos) else np.nan
                ),
                "Weibull_Pos_P95_PHP": weib_p95_pos,
                "KS_Stat": float(ks_stat) if not np.isnan(ks_stat) else np.nan,
                "KS_p_value": float(ks_pval) if not np.isnan(ks_pval) else np.nan,
                "KS_Test_Type": ks_type,
                "MLE_Converged": converged,
            }
        )

    return pd.DataFrame(rows)
