"""Exploratory Data Analysis (EDA) plotting helpers for the synthetic student cohort."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_cohort_overview(df_raw: pd.DataFrame, figsize: tuple[int, int] = (15, 10)) -> plt.Figure:
    """Render the 2x2 synthetic cohort validation dashboard."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # 1. Age Distribution by Sex
    sns.histplot(
        data=df_raw,
        x="Age",
        hue="Sex",
        multiple="stack",
        discrete=True,
        ax=axes[0, 0],
        palette="mako",
    )
    axes[0, 0].set_title("Applicant Age Distribution by Sex")
    axes[0, 0].set_xlabel("Age (Years)")
    axes[0, 0].set_ylabel("Count")

    # 2. Smooth Continuous BMI Distribution
    computed_bmi = df_raw["Weight_kg"] / ((df_raw["Height_cm"] / 100.0) ** 2)
    sns.histplot(computed_bmi, bins=30, kde=True, ax=axes[0, 1], color="#2F5597")
    for cutoff in (18.5, 25.0, 30.0):
        axes[0, 1].axvline(cutoff, color="crimson", linestyle="--", linewidth=1, alpha=0.7)
    axes[0, 1].set_title("Derived BMI Distribution (Smooth Shifted Log-Normal)")
    axes[0, 1].set_xlabel("BMI (kg/m²)")
    axes[0, 1].set_ylabel("Count")

    # 3. Top 10 Declared Medical Conditions
    cond_counts = (
        df_raw[df_raw["Primary_Medical_Condition"] != "None"]["Primary_Medical_Condition"]
        .value_counts()
        .head(10)
    )
    sns.barplot(x=cond_counts.values, y=cond_counts.index, ax=axes[1, 0], color="#215967")
    axes[1, 0].set_title("Top 10 Declared Medical Conditions (Oversampled Synthetic Cohort)")
    axes[1, 0].set_xlabel("Student Count")
    axes[1, 0].set_ylabel("")

    # 4. Selected Plan Tier by Clinical Control Status
    sns.countplot(
        data=df_raw,
        x="Selected_Plan_Tier",
        hue="Condition_Control_Status",
        order=["Basic", "Standard", "Plus"],
        ax=axes[1, 1],
        palette="mako",
    )
    axes[1, 1].set_title("Selected Plan Tier by Clinical Control Status")
    axes[1, 1].set_xlabel("Selected Plan Tier")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend(title="Control Status", fontsize=8)

    plt.tight_layout()
    return fig
