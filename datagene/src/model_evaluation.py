"""Stage 3 MLR and end-to-end Stage 1-4 actuarial model evaluation suite."""

from __future__ import annotations

import copy
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .claim_models import fit_state_mlr_curves
from .monte_carlo import run_monte_carlo_simulation


# =============================================================================
# 1. Stage 3 State-Specific MLR Evaluation (R1, R2, R3)
# =============================================================================

def _compute_vif(X_no_const: np.ndarray, feature_names: list[str]) -> dict[str, float]:
    """Compute Variance Inflation Factor (VIF) for each MLR predictor."""
    vifs: dict[str, float] = {}
    n, p = X_no_const.shape
    for j in range(p):
        y_j = X_no_const[:, j]
        X_other = np.column_stack([np.ones(n), np.delete(X_no_const, j, axis=1)])
        beta, *_ = np.linalg.lstsq(X_other, y_j, rcond=None)
        ss_res = float(np.sum((y_j - X_other @ beta) ** 2))
        ss_tot = float(np.sum((y_j - y_j.mean()) ** 2))
        r2_j = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vifs[feature_names[j]] = float(1.0 / max(1.0 - r2_j, 1e-12))
    return vifs


def _breusch_pagan_test(X: np.ndarray, resid: np.ndarray) -> tuple[float, float]:
    """Koenker (studentized) Breusch-Pagan test for residual heteroskedasticity."""
    n, p = X.shape
    e2 = resid ** 2
    beta, *_ = np.linalg.lstsq(X, e2, rcond=None)
    e2_hat = X @ beta
    ss_reg = float(np.sum((e2_hat - e2.mean()) ** 2))
    ss_tot = float(np.sum((e2 - e2.mean()) ** 2))
    r2_aux = ss_reg / ss_tot if ss_tot > 0 else 0.0
    lm_stat = n * r2_aux
    p_val = float(stats.chi2.sf(lm_stat, df=p - 1))
    return float(lm_stat), p_val


def evaluate_mlr_models(
    df_scored: pd.DataFrame,
    markov_cfg: dict[str, Any],
    k_folds: int = 5,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate Stage 3 state-specific MLR models (R1, R2, R3).

    Returns:
        df_mlr_summary: In-sample & K-fold CV accuracy, A/E calibration, F-test,
            Max VIF, Breusch-Pagan p-value, and Jarque-Bera p-value per state.
        df_coef_inference: Per-feature OLS estimates, classical SEs, HC3 robust SEs,
            t-stats, p-values, and 95% confidence intervals.
        df_vif: Variance Inflation Factors by state and feature.
    """
    mlr_cfg = markov_cfg["mlr"]
    features = list(mlr_cfg["features"])
    min_cost = float(mlr_cfg.get("min_monthly_cost_php", 1.0))
    rng = np.random.default_rng(seed)

    ins = df_scored["Insurable_Eligible"].to_numpy(dtype=bool)
    sc = df_scored["Initial_State_Code"].to_numpy(dtype=int)
    y_all = df_scored["Monthly_Gross_Claim_PHP"].to_numpy(dtype=float)

    summary_rows: list[dict[str, Any]] = []
    coef_inf_rows: list[dict[str, Any]] = []
    vif_rows: list[dict[str, Any]] = []

    for k, label in [(1, "Low (R1)"), (2, "Moderate (R2)"), (3, "High (R3)")]:
        mask = ins & (sc == k)
        X_feat = df_scored.loc[mask, features].to_numpy(dtype=float)
        y = y_all[mask]
        n, d = X_feat.shape
        p = d + 1
        X = np.column_stack([np.ones(n), X_feat])

        # 1. Full-sample OLS fit
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat_raw = X @ beta
        y_hat = np.maximum(min_cost, y_hat_raw)
        resid_raw = y - y_hat_raw
        resid = y - y_hat

        ss_res = float(np.dot(resid, resid))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p)
        rmse = float(np.sqrt(ss_res / n))
        mae = float(np.mean(np.abs(resid)))
        wape = 100.0 * float(np.sum(np.abs(resid)) / max(np.sum(np.abs(y)), 1e-9))
        ae_ratio = float(y.sum() / max(y_hat.sum(), 1e-9))

        # 2. Global F-test
        ss_res_raw = float(np.dot(resid_raw, resid_raw))
        ss_reg_raw = max(ss_tot - ss_res_raw, 0.0)
        f_stat = (ss_reg_raw / d) / max(ss_res_raw / (n - p), 1e-12)
        f_pval = float(stats.f.sf(f_stat, d, n - p))

        # 3. Classical SE & HC3 heteroskedasticity-robust SE
        xtx_inv = np.linalg.pinv(X.T @ X)
        s2 = ss_res_raw / (n - p)
        se_ols = np.sqrt(np.maximum(np.diag(s2 * xtx_inv), 0.0))

        h_diag = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
        scale_hc3 = (resid_raw / np.maximum(1.0 - h_diag, 1e-6)) ** 2
        cov_hc3 = xtx_inv @ (X.T @ (X * scale_hc3[:, None])) @ xtx_inv
        se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 0.0))

        t_hc3 = beta / np.maximum(se_hc3, 1e-12)
        p_hc3 = 2.0 * stats.t.sf(np.abs(t_hc3), df=n - p)
        t_crit = float(stats.t.ppf(0.975, df=n - p))

        for j, name in enumerate(["Intercept"] + features):
            coef_inf_rows.append(
                {
                    "State_Label": label,
                    "Feature": name,
                    "Estimate": float(beta[j]),
                    "SE_OLS": float(se_ols[j]),
                    "SE_HC3": float(se_hc3[j]),
                    "t_HC3": float(t_hc3[j]),
                    "p_HC3": float(p_hc3[j]),
                    "CI95_Low": float(beta[j] - t_crit * se_hc3[j]),
                    "CI95_High": float(beta[j] + t_crit * se_hc3[j]),
                    "Sig_5pct": bool(p_hc3[j] < 0.05),
                }
            )

        # 4. Classical Assumption Diagnostics
        vifs = _compute_vif(X_feat, features)
        for feat, val in vifs.items():
            vif_rows.append({"State_Label": label, "Feature": feat, "VIF": val})
        _, bp_pval = _breusch_pagan_test(X, resid_raw)
        _, jb_pval = stats.jarque_bera(resid_raw)

        # 5. Out-of-Sample K-Fold Cross-Validation
        perm = rng.permutation(n)
        folds = np.array_split(perm, k_folds)
        oof_pred = np.zeros(n, dtype=float)
        for f_idx in range(k_folds):
            val_idx = folds[f_idx]
            tr_idx = np.concatenate([folds[j] for j in range(k_folds) if j != f_idx])
            b_cv, *_ = np.linalg.lstsq(X[tr_idx], y[tr_idx], rcond=None)
            oof_pred[val_idx] = np.maximum(min_cost, X[val_idx] @ b_cv)

        cv_resid = y - oof_pred
        cv_ss_res = float(np.dot(cv_resid, cv_resid))
        cv_r2 = 1.0 - cv_ss_res / ss_tot if ss_tot > 0 else np.nan
        cv_rmse = float(np.sqrt(cv_ss_res / n))
        cv_mae = float(np.mean(np.abs(cv_resid)))
        cv_ae = float(y.sum() / max(oof_pred.sum(), 1e-9))

        summary_rows.append(
            {
                "State_Label": label,
                "N": n,
                "InSample_R2": r2,
                "Adj_R2": adj_r2,
                "CV_R2": cv_r2,
                "InSample_RMSE": rmse,
                "CV_RMSE": cv_rmse,
                "CV_MAE": cv_mae,
                "WAPE_Pct": wape,
                "InSample_AE": ae_ratio,
                "CV_AE": cv_ae,
                "F_Stat": float(f_stat),
                "F_pval": f_pval,
                "Max_VIF": max(vifs.values()),
                "BP_pval": bp_pval,
                "JB_pval": float(jb_pval),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(coef_inf_rows), pd.DataFrame(vif_rows)


# =============================================================================
# 2. Overall Actuarial Model Evaluation (Calibration, Lift, MC & Stress Tests)
# =============================================================================

def normalized_gini(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Actuarial Normalized Gini coefficient (Model Gini / Oracle Gini)."""
    def _raw_gini(y_true: np.ndarray, y_score: np.ndarray) -> float:
        order = np.argsort(y_score, kind="mergesort")
        y_sorted = y_true[order]
        cum_y = np.cumsum(y_sorted) / max(float(np.sum(y_sorted)), 1e-12)
        return 1.0 - 2.0 * float(np.sum(cum_y) / len(y_sorted))

    g_model = _raw_gini(actual, predicted)
    g_oracle = _raw_gini(actual, actual)
    return float(g_model / g_oracle) if g_oracle > 0 else np.nan


def evaluate_overall_model(
    df_scored: pd.DataFrame,
    df_priced: pd.DataFrame,
    port_mlr_dist: np.ndarray,
    markov_cfg: dict[str, Any],
    pricing_cfg: dict[str, Any],
) -> dict[str, Any]:
    """End-to-end actuarial validation across Stages 1 -> 2/3 -> 4.

    Evaluates:
      1. Calibration-in-the-Large (A/E) & Risk Discrimination (Normalized Gini + Decile Lift)
      2. Monte Carlo Convergence (Standard Error & Split-Half stability)
      3. Pricing Monotonicity & Coherence Guardrails (State, Tier, COB)
      4. Adversarial Stress-Test Suite vs. Fixed Baseline Collected Premiums
    """
    term_months = df_priced["Term_Months"].to_numpy(dtype=float)
    actual_term_gross = df_priced["Annual_Gross_Claim_PHP"].to_numpy(dtype=float) * (term_months / 12.0)
    mc_exp_gross = df_priced["MC_Expected_Gross_Loss_PHP"].to_numpy(dtype=float)

    # Static in-state MLR prediction over active policy term (pre-Markov migration)
    state_idx = df_priced["Initial_State_Code"].to_numpy(dtype=int) - 1
    mlr_matrix = df_priced[["MLR_Pred_R1_PHP", "MLR_Pred_R2_PHP", "MLR_Pred_R3_PHP"]].to_numpy(dtype=float)
    mlr_term_gross = mlr_matrix[np.arange(len(df_priced)), state_idx] * term_months

    # 1. Discrimination & Decile Lift
    gini_mlr = normalized_gini(actual_term_gross, mlr_term_gross)
    gini_mc = normalized_gini(actual_term_gross, mc_exp_gross)

    lift_df = pd.DataFrame(
        {
            "Actual_Term_Gross_PHP": actual_term_gross,
            "MC_Expected_Gross_PHP": mc_exp_gross,
            "MLR_Static_Gross_PHP": mlr_term_gross,
        }
    )
    lift_df["Decile"] = pd.qcut(
        lift_df["MC_Expected_Gross_PHP"], q=10, labels=range(1, 11), duplicates="drop"
    )
    decile_lift = (
        lift_df.groupby("Decile", observed=True)
        .agg(
            N=("Actual_Term_Gross_PHP", "count"),
            Mean_Actual_PHP=("Actual_Term_Gross_PHP", "mean"),
            Mean_MC_Pred_PHP=("MC_Expected_Gross_PHP", "mean"),
            Sum_Actual=("Actual_Term_Gross_PHP", "sum"),
            Sum_Pred=("MC_Expected_Gross_PHP", "sum"),
        )
        .assign(AE_Ratio=lambda d: d["Sum_Actual"] / d["Sum_Pred"])
        .drop(columns=["Sum_Actual", "Sum_Pred"])
        .reset_index()
    )

    # 2. Monte Carlo Convergence Diagnostics
    n_sim = len(port_mlr_dist)
    half = n_sim // 2
    mc_se_mlr = float(port_mlr_dist.std(ddof=1) / np.sqrt(n_sim))
    split_diff_mean = float(abs(port_mlr_dist[:half].mean() - port_mlr_dist[half:].mean()))
    split_diff_p99 = float(
        abs(np.percentile(port_mlr_dist[:half], 99) - np.percentile(port_mlr_dist[half:], 99))
    )

    # 3. Actuarial Pricing Coherence Checks
    state_means = df_priced.groupby("Initial_State_S0")["Monthly_Gross_Premium_PHP"].mean()
    state_mono_ok = bool(
        state_means["Low (R1)"] < state_means["Moderate (R2)"] < state_means["High (R3)"]
    )
    tier_mono_ok = True
    for st in ("Low (R1)", "Moderate (R2)", "High (R3)"):
        sub = df_priced[df_priced["Initial_State_S0"] == st].groupby("Selected_Plan_Tier")[
            "Monthly_Gross_Premium_PHP"
        ].mean()
        if not (sub["Basic"] < sub["Standard"] < sub["Plus"]):
            tier_mono_ok = False

    # 4. Actuarial Solvency Stress Tests (shocked claims vs. fixed baseline premiums)
    base_trend = float(pricing_cfg["medical_trend_factor"])
    base_r4_mult = float(markov_cfg["mlr"]["catastrophic_r4_proxy_mult"])
    scenarios = [
        ("Baseline", base_trend, 1.0, base_r4_mult),
        ("Medical Inflation (+5% Trend)", base_trend + 0.05, 1.0, base_r4_mult),
        ("Adverse Morbidity (1.5x Upward Markov)", base_trend, 1.5, base_r4_mult),
        ("Catastrophic Severity (R4 = 3.5x R3)", base_trend, 1.0, 3.5),
        ("Combined Adverse Stress", base_trend + 0.05, 1.5, 3.5),
    ]

    base_gross_prem_total = float(df_priced["Gross_Premium_PHP"].sum())
    net_mult = (
        df_priced["AV_Factor"].to_numpy(dtype=float)
        * df_priced["COB_Multiplier"].to_numpy(dtype=float)
    )
    rider_pure_total = float(df_priced["Rider_Pure_PHP"].sum())

    stress_rows: list[dict[str, Any]] = []
    for name, trend_shock, markov_up_mult, r4_mult_shock in scenarios:
        m_cfg = copy.deepcopy(markov_cfg)
        m_cfg["mlr"]["catastrophic_r4_proxy_mult"] = r4_mult_shock
        if markov_up_mult != 1.0:
            P = np.asarray(m_cfg["monte_carlo"]["p_monthly"], dtype=float)
            for i in range(3):
                P[i, i + 1:] *= markov_up_mult
                P[i, i] = max(0.0, 1.0 - P[i, :i].sum() - P[i, i + 1:].sum())
                P[i] /= P[i].sum()
            m_cfg["monte_carlo"]["p_monthly"] = P.tolist()

        df_s_sc, _, _, rcv_sc = fit_state_mlr_curves(df_scored, m_cfg)
        _, sim_sc, _ = run_monte_carlo_simulation(
            df_s_sc, rcv_sc, m_cfg, seed=int(markov_cfg["random_seed"])
        )

        port_net_sc = sim_sc @ (trend_shock * net_mult) + rider_pure_total
        mlr_sc = 100.0 * (port_net_sc / base_gross_prem_total)
        p95, p99 = np.percentile(mlr_sc, [95, 99])
        tvar99 = float(mlr_sc[mlr_sc >= p99].mean())
        stress_rows.append(
            {
                "Scenario": name,
                "Mean_MLR_Pct": float(mlr_sc.mean()),
                "P95_MLR_Pct": float(p95),
                "P99_MLR_Pct": float(p99),
                "TVaR99_MLR_Pct": tvar99,
                "Prob_MLR_gt_85Pct": float(100.0 * (mlr_sc > 85.0).mean()),
                "Prob_MLR_gt_100Pct": float(100.0 * (mlr_sc > 100.0).mean()),
            }
        )

    return {
        "overall_kpis": {
            "Portfolio_AE_vs_MLR": float(actual_term_gross.sum() / mlr_term_gross.sum()),
            "Portfolio_AE_vs_MC": float(actual_term_gross.sum() / mc_exp_gross.sum()),
            "Normalized_Gini_MLR": gini_mlr,
            "Normalized_Gini_MC": gini_mc,
            "MC_SE_Mean_MLR_Pct": mc_se_mlr,
            "MC_SplitHalf_Diff_Mean_MLR_Pct": split_diff_mean,
            "MC_SplitHalf_Diff_P99_MLR_Pct": split_diff_p99,
            "State_Premium_Monotonicity_Passed": state_mono_ok,
            "Tier_Premium_Monotonicity_Passed": tier_mono_ok,
        },
        "decile_lift": decile_lift,
        "stress_tests": pd.DataFrame(stress_rows),
        "actual_term_gross": actual_term_gross,
        "mc_exp_gross": mc_exp_gross,
        "mlr_term_gross": mlr_term_gross,
    }


# =============================================================================
# 3. 2x2 Model Evaluation Diagnostic Dashboard
# =============================================================================

def plot_model_evaluation(
    df_priced: pd.DataFrame,
    eval_results: dict[str, Any],
    figsize: tuple[float, float] = (15, 11),
) -> plt.Figure:
    """Plot 2x2 MLR & Overall Actuarial Model Evaluation diagnostics."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    actual = eval_results["actual_term_gross"]
    pred_mc = eval_results["mc_exp_gross"]
    pred_mlr = eval_results["mlr_term_gross"]
    decile_lift = eval_results["decile_lift"]
    stress = eval_results["stress_tests"]

    # Panel 1: Decile Calibration (Actual vs. MC Expected Gross Loss)
    ax = axes[0, 0]
    x = decile_lift["Decile"].astype(int).to_numpy()
    ax.plot(x, decile_lift["Mean_Actual_PHP"], "o-", lw=2, color="#1f77b4", label="Actual Term Gross Claim")
    ax.plot(x, decile_lift["Mean_MC_Pred_PHP"], "s--", lw=2, color="#d62728", label="MC Expected Gross Loss")
    ax.set_title("1. Decile Lift & Calibration (Actual vs. Predicted)")
    ax.set_xlabel("Predicted Risk Decile (1 = Lowest, 10 = Highest)")
    ax.set_ylabel("Mean Term Gross Claim (PHP)")
    ax.set_xticks(x)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 2: MLR Residuals vs. Fitted Values (Heteroskedasticity Check)
    ax = axes[0, 1]
    resid_mlr = actual - pred_mlr
    colors = {"Low (R1)": "#2ca02c", "Moderate (R2)": "#ff7f0e", "High (R3)": "#d62728"}
    for st, col in colors.items():
        m = (df_priced["Initial_State_S0"] == st).to_numpy()
        ax.scatter(pred_mlr[m], resid_mlr[m], alpha=0.45, s=18, color=col, label=st)
    ax.axhline(0.0, color="black", linestyle="--", lw=1.2)
    ax.set_title("2. Stage 3 MLR Residuals vs. Fitted Term Claims")
    ax.set_xlabel("Fitted Static MLR Term Claim (PHP)")
    ax.set_ylabel("Residual (Actual - Fitted, PHP)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 3: Actuarial Lorenz Curve (Normalized Gini)
    ax = axes[1, 0]
    order = np.argsort(pred_mc, kind="mergesort")
    cum_pop = np.linspace(0.0, 1.0, len(actual) + 1)
    cum_model = np.concatenate([[0.0], np.cumsum(actual[order]) / actual.sum()])
    cum_oracle = np.concatenate([[0.0], np.cumsum(np.sort(actual)) / actual.sum()])
    gini_mc = eval_results["overall_kpis"]["Normalized_Gini_MC"]

    ax.plot(cum_pop, cum_pop, ":", color="gray", label="Random (Equality)")
    ax.plot(cum_pop, cum_model, lw=2.2, color="#1f77b4", label=f"MC Pricing Model (Norm. Gini = {gini_mc:.3f})")
    ax.plot(cum_pop, cum_oracle, "--", lw=1.5, color="#2ca02c", label="Oracle (Perfect Foresight)")
    ax.set_title("3. Actuarial Lorenz Curve (Risk-Ordering Power)")
    ax.set_xlabel("Cumulative Share of Insured Students")
    ax.set_ylabel("Cumulative Share of Actual Claims")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 4: Scenario Stress-Test MLR Comparison
    ax = axes[1, 1]
    y_pos = np.arange(len(stress))
    ax.barh(y_pos + 0.2, stress["Mean_MLR_Pct"], height=0.35, color="#4e79a7", label="Mean MLR (%)")
    ax.barh(y_pos - 0.2, stress["P99_MLR_Pct"], height=0.35, color="#e15759", label="P99 MLR (%)")
    ax.axvline(85.0, color="darkorange", linestyle="--", lw=1.5, label="85% Pricing Ceiling")
    ax.axvline(100.0, color="darkred", linestyle="-", lw=1.5, label="100% Solvency Limit")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(stress["Scenario"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Portfolio Medical Loss Ratio (%)")
    ax.set_title("4. Solvency Stress Tests (vs. Baseline Premiums)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    return fig