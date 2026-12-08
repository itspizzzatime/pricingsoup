"""Diagnostic visualizations for Stage 1 underwriting and simulated gross pre-COB claims."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

STATE_ORDER = ["Low (R1)", "Moderate (R2)", "High (R3)", "Critical (R4)"]


def plot_claims_diagnostics(
    df_claims: pd.DataFrame, figsize: tuple[int, int] = (18, 5)
) -> plt.Figure:
    """Render 1x3 sanity-check dashboard: log distribution, cost composition, and COB separation."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # 1. Monthly Gross Claim Distribution by Risk State (Log Scale)
    plot_df = df_claims[["Initial_State_S0", "Monthly_Gross_Claim_PHP"]].copy()
    plot_df["Monthly_Claim_LogPlot"] = np.maximum(plot_df["Monthly_Gross_Claim_PHP"], 1.0)
    sns.boxplot(
        data=plot_df,
        x="Initial_State_S0",
        y="Monthly_Claim_LogPlot",
        hue="Initial_State_S0",
        order=STATE_ORDER,
        hue_order=STATE_ORDER,
        dodge=False,
        ax=axes[0],
        palette="mako",
    )
    if axes[0].get_legend() is not None:
        axes[0].get_legend().remove()
    axes[0].set_yscale("log")
    axes[0].set_title("Simulated Monthly Gross Pre-COB Claims (Log PHP)")
    axes[0].set_xlabel("Initial Risk State (S0)")
    axes[0].set_ylabel("Monthly Gross Claim (PHP, log scale)")
    axes[0].tick_params(axis="x", rotation=15)

    # 2. Claim Cost Composition by Risk State (OP vs Pharmacy vs Inpatient)
    comp_df = (
        df_claims.groupby("Initial_State_S0")[
            [
                "Annual_Outpatient_Claim_PHP",
                "Annual_Pharmacy_Claim_PHP",
                "Annual_Inpatient_Claim_PHP",
            ]
        ]
        .mean()
        .reindex(STATE_ORDER)
        / 12.0
    )
    comp_df.columns = ["Outpatient", "Pharmacy", "Inpatient / ER"]
    comp_df.plot(kind="bar", stacked=True, ax=axes[1], color=["#2F5597", "#3B9C9C", "#C55A11"])
    axes[1].set_title("Mean Monthly Gross Claim by Cost Bucket")
    axes[1].set_xlabel("Initial Risk State (S0)")
    axes[1].set_ylabel("Mean Monthly Claim (PHP)")
    axes[1].tick_params(axis="x", rotation=15)

    # 3. Design Separation Check: Gross Claim vs. PhilHealth Status within Insurable States
    insurable_check = df_claims[df_claims["Insurable_Eligible"]]
    sns.barplot(
        data=insurable_check,
        x="Initial_State_S0",
        y="Monthly_Gross_Claim_PHP",
        hue="PhilHealth_Konsulta_Active",
        order=["Low (R1)", "Moderate (R2)", "High (R3)"],
        errorbar="se",
        ax=axes[2],
        palette="Set2",
    )
    axes[2].set_title("Design Separation: Gross Claim vs. PhilHealth Status")
    axes[2].set_xlabel("Initial Risk State (S0)")
    axes[2].set_ylabel("Mean Monthly Gross Claim (PHP)")
    axes[2].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    return fig
