"""Stage 3/4 actuarial diagnostic and stress-test visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def plot_actuarial_diagnostics(
    df_priced: pd.DataFrame,
    port_mlr_dist: np.ndarray,
    df_weibull_diag: pd.DataFrame,
    df_all: pd.DataFrame,
    markov_cfg: Dict[str, Any],
    pricing_cfg: Dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Render the 2x2 actuarial diagnostic dashboard with properly ordered tiers and COB groups."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    ins_state_order = list(markov_cfg["insurable_state_order"])
    tier_order = [
        t for t in pricing_cfg.get("plan_tier_order", ["Basic", "Standard", "Plus"])
        if t in df_priced["Selected_Plan_Tier"].unique()
    ]
    n_sim = len(port_mlr_dist)
    p95_mlr, p99_mlr = np.percentile(port_mlr_dist, [95, 99])

    # 1. Portfolio Aggregate MLR Distribution
    ax0 = axes[0, 0]
    sns.histplot(port_mlr_dist, bins=40, kde=True, color="#2F5597", ax=ax0)
    ax0.axvline(port_mlr_dist.mean(), color="#1F4E79", linestyle="-", linewidth=2.0,
                label=f"Mean: {port_mlr_dist.mean():.1f}%")
    ax0.axvline(p95_mlr, color="#D97706", linestyle="--", linewidth=1.8,
                label=f"P95: {p95_mlr:.1f}%")
    ax0.axvline(p99_mlr, color="#DC2626", linestyle="--", linewidth=1.8,
                label=f"P99: {p99_mlr:.1f}%")
    ax0.axvline(100.0, color="black", linestyle=":", linewidth=1.5, label="100% Breakeven")
    ax0.set_title(f"Portfolio Simulated MLR Distribution ({n_sim:,} Monte Carlo Runs)")
    ax0.set_xlabel("Portfolio Medical Loss Ratio (%)")
    ax0.set_ylabel("Simulation Count")
    ax0.legend()

    # 2. Monthly Gross Premium by Risk State & Plan Tier (ordered Basic -> Standard -> Plus)
    ax1 = axes[0, 1]
    sns.boxplot(
        data=df_priced,
        x="Initial_State_S0",
        y="Monthly_Gross_Premium_PHP",
        hue="Selected_Plan_Tier",
        order=ins_state_order,
        hue_order=tier_order if tier_order else None,
        palette="mako",
        ax=ax1,
    )
    ax1.set_title("Monthly Gross Premium by Risk State & Plan Tier")
    ax1.set_xlabel("Initial Markov State (S0)")
    ax1.set_ylabel("Monthly Gross Premium (PHP)")

    # 3. Stage 4 COB Offset Effect on Monthly Gross Premium (ordered by discount level)
    ax2 = axes[1, 0]
    cob_order = [
        lbl for lbl in ["No COB (0%)", "PhilHealth Only", "Parent HMO Only", "Dual COB (Capped)"]
        if lbl in df_priced["COB_Profile"].unique()
    ]
    sns.barplot(
        data=df_priced,
        x="Initial_State_S0",
        y="Monthly_Gross_Premium_PHP",
        hue="COB_Profile",
        order=ins_state_order,
        hue_order=cob_order,
        errorbar="se",
        palette="Set2",
        ax=ax2,
    )
    ax2.set_title("Stage 4 COB Discount Verification on Monthly Gross Premium")
    ax2.set_xlabel("Initial Markov State (S0)")
    ax2.set_ylabel("Mean Monthly Gross Premium (PHP)")

    # 4. Empirical Positive Annual Claims vs. Fitted Right-Censored Weibull (Moderate R2)
    ax3 = axes[1, 1]
    r2_vals = df_all.loc[df_all["Initial_State_S0"] == "Moderate (R2)", "Annual_Gross_Claim_PHP"].to_numpy(dtype=float)
    focus_state = "Moderate (R2)" if len(r2_vals) >= 10 else "Low (R1)"
    pos_vals = df_all.loc[df_all["Initial_State_S0"] == focus_state, "Annual_Gross_Claim_PHP"].to_numpy(dtype=float)
    pos_vals = pos_vals[pos_vals > 0.0]

    row_w = df_weibull_diag[df_weibull_diag["State_Label"] == focus_state]
    if len(pos_vals) >= 5 and len(row_w) == 1 and not np.isnan(row_w["Weibull_Shape_k"].iloc[0]):
        k_w = float(row_w["Weibull_Shape_k"].iloc[0])
        lam_w = float(row_w["Weibull_Scale_PHP"].iloc[0])
        x_grid = np.linspace(max(1.0, float(pos_vals.min())), float(np.percentile(pos_vals, 98)), 250)
        sns.histplot(
            pos_vals[pos_vals <= x_grid.max()],
            bins=25,
            stat="density",
            color="#3B9C9C",
            alpha=0.5,
            ax=ax3,
            label="Empirical Positive Claims",
        )
        ax3.plot(
            x_grid,
            stats.weibull_min.pdf(x_grid, k_w, loc=0.0, scale=lam_w),
            color="#C55A11",
            linewidth=2.2,
            label=f"Weibull (k={k_w:.2f}, scale={lam_w:,.0f})",
        )
        ax3.set_title(f"Positive Annual Claim Severity vs. Weibull Fit ({focus_state})")
        ax3.set_xlabel("Annual Gross Claim (PHP, <= P98)")
        ax3.set_ylabel("Density")
        ax3.legend()
    else:
        ax3.text(0.5, 0.5, "Insufficient positive claims for Weibull plot", ha="center", va="center")
        ax3.set_axis_off()

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
