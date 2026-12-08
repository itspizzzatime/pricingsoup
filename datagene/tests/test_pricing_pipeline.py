"""Unit & regression tests for Stage 3/4 actuarial pricing modules."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.claim_models import (
    fit_right_censored_weibull,
    fit_state_mlr_curves,
    fit_weibull_diagnostics,
    load_and_verify_claims,
)
from src.csv_safety import spreadsheet_safe_frame
from src.monte_carlo import parse_policy_term_months, run_monte_carlo_simulation
from src.premium_engine import (
    compute_gross_premiums_and_backtest,
    export_pricing_outputs,
    is_truthy_series,
    map_plan_av,
)
from src.pricing_config import (
    load_pricing_configs,
    validate_markov_and_mlr_config,
    validate_pricing_config,
)
from src.underwriting import run_compliance_gate
from src.generators import generate_cohort


def _make_synthetic_df_claims(n_per_state=(120, 80, 40, 20), seed=123) -> pd.DataFrame:
    """Create a self-contained Stage 1/2 synthetic df_claims table for offline testing."""
    rng = np.random.default_rng(seed)
    rows = []
    idx = 1
    specs = [
        (1, "Low (R1)", (1.0, 2.8), 400.0, 0.85, True),
        (2, "Moderate (R2)", (3.0, 5.8), 1700.0, 0.98, True),
        (3, "High (R3)", (6.0, 11.5), 5500.0, 1.00, True),
        (4, "Critical (R4)", (12.0, 16.0), 22000.0, 1.00, False),
    ]
    tiers = ["Basic", "Standard", "Plus"]
    terms = ["Annual", "1 Semester"]
    for (code, label, (s_lo, s_hi), base_mo, p_pos, eligible), count in zip(specs, n_per_state):
        for _ in range(count):
            age = int(rng.integers(18, 25))
            sex_f = int(rng.integers(0, 2))
            bmi = float(np.round(rng.normal(22.5, 3.5), 1))
            s_med = float(np.round(rng.uniform(s_lo, s_hi), 2))
            op = int(rng.poisson(1.0 + code))
            hosp = int(rng.binomial(2, min(0.7, 0.08 * code)))
            maint = int(rng.random() < (0.05 * code))
            tob = int(rng.choice([0, 1, 2], p=[0.8, 0.15, 0.05]))
            routine_mean_annual = 12.0 * (
                base_mo + 40.0 * s_med + 120.0 * hosp + 250.0 * maint
            )
            routine_ann = (
                float(rng.gamma(shape=8.0, scale=routine_mean_annual / 8.0))
                if rng.random() < p_pos
                else 0.0
            )
            pharmacy_share = min(0.35, 0.08 + 0.2 * maint)
            pharmacy_ann = routine_ann * pharmacy_share
            outpatient_ann = routine_ann - pharmacy_ann
            inpatient_probability = {1: 0.08, 2: 0.10, 3: 0.25, 4: 0.45}[code]
            inpatient_ann = (
                float(rng.gamma(shape=1.5, scale=(1800.0 * code) / 1.5))
                if rng.random() < inpatient_probability
                else 0.0
            )
            ann = outpatient_ann + pharmacy_ann + inpatient_ann
            rows.append(
                {
                    "Policy_ID": f"POL-{idx:04d}",
                    "Age": age,
                    "Sex": "Female" if sex_f == 1 else "Male",
                    "BMI": bmi,
                    "Biometric_Verify_Flag": bool(bmi < 15.0 or bmi > 38.0),
                    "S_med": s_med,
                    "Initial_State_Code": code,
                    "Initial_State_S0": label,
                    "Sex_Female": sex_f,
                    "MaintMed_Flag": maint,
                    "Tob_Code": tob,
                    "Prior_1Yr_Outpatient_Consults": op,
                    "Prior_2Yr_Hospitalizations": hosp,
                    "Insurable_Eligible": eligible,
                    "Selected_Plan_Tier": tiers[idx % 3],
                    "Policy_Term": terms[idx % 2],
                    "PhilHealth_Konsulta_Active": "Yes" if idx % 2 == 0 else "No",
                    "Parent_HMO_Dependent": "Yes" if idx % 5 == 0 else "No",
                    "Hazardous_Hobby_Rider_Requested": (
                        "Yes" if idx % 25 == 0 else ("No" if idx % 5 == 0 else "Not Applicable")
                    ),
                    "Maternity_Rider_Requested": (
                        "Yes" if (sex_f == 1 and idx % 20 == 0) else ("Not Applicable" if sex_f == 0 else "No")
                    ),
                    "Annual_Gross_Claim_PHP": round(ann, 2),
                    "Monthly_Gross_Claim_PHP": round(ann / 12.0, 2),
                    "Annual_Outpatient_Claim_PHP": round(outpatient_ann, 2),
                    "Annual_Pharmacy_Claim_PHP": round(pharmacy_ann, 2),
                    "Annual_Inpatient_Claim_PHP": round(inpatient_ann, 2),
                }
            )
            idx += 1
    return pd.DataFrame(rows)


class TestStage34PricingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.markov_cfg, cls.pricing_cfg = load_pricing_configs(ROOT / "config")
        cls.df_raw_claims = _make_synthetic_df_claims()

    def test_config_validation_rejects_bad_markov_rows(self) -> None:
        bad = copy.deepcopy(self.markov_cfg)
        bad["monte_carlo"]["p_monthly"][0][0] = 0.50
        with self.assertRaises(ValueError):
            validate_markov_and_mlr_config(bad)

    def test_config_validation_rejects_excessive_loadings(self) -> None:
        bad = copy.deepcopy(self.pricing_cfg)
        bad["loadings"]["var_expense_ratio"] = 0.70
        bad["loadings"]["profit_margin_ratio"] = 0.35
        with self.assertRaises(ValueError):
            validate_pricing_config(bad)

    def test_policy_term_parser_word_boundaries(self) -> None:
        self.assertEqual(parse_policy_term_months("Annual"), 12)
        self.assertEqual(parse_policy_term_months("1 Semester"), 6)
        self.assertEqual(parse_policy_term_months("Quarterly"), 3)
        self.assertEqual(parse_policy_term_months("16 months"), 16)
        self.assertEqual(parse_policy_term_months("36 months", default_months=12), 12)
        self.assertEqual(parse_policy_term_months("9 months"), 9)

    def test_rider_not_applicable_is_never_billed(self) -> None:
        s = pd.Series(["Yes", "No", "Not Applicable", "None", "", "true", "0", "Active"])
        mask = is_truthy_series(s, self.pricing_cfg["riders"]["truthy_values"])
        self.assertEqual(mask.tolist(), [True, False, False, False, False, True, False, True])

    def test_compliance_gate_fails_closed_without_consent_file(self) -> None:
        intake = pd.DataFrame(
            {
                "Policy_ID": ["POL-1"],
                "Age": [20],
                "Primary_Medical_Condition": ["None"],
            }
        )
        with self.assertRaisesRegex(ValueError, "consent data is required"):
            run_compliance_gate(intake)
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_path = Path(tmpdir) / "missing_admin.csv"
            with self.assertRaises(FileNotFoundError):
                run_compliance_gate(intake, admin_csv_path=missing_path)

    def test_compliance_gate_filters_missing_or_denied_consent(self) -> None:
        intake = pd.DataFrame(
            {
                "Policy_ID": ["MINOR-OK", "ADULT-DENIED", "ADULT-OK"],
                "Age": [17, 20, 19],
                "Primary_Medical_Condition": ["None", "None", "None"],
            }
        )
        consent = pd.DataFrame(
            {
                "Policy_ID": ["MINOR-OK", "ADULT-DENIED", "ADULT-OK"],
                "Student_Number": ["synthetic-1", "synthetic-2", "synthetic-3"],
                "Under_18_Guardian_Consent": ["Yes", "Not Applicable", "Not Applicable"],
                "DPA_Automated_Scoring_Consent": ["Yes", "No", "Yes"],
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "admin.csv"
            consent.to_csv(path, index=False)
            screened, report = run_compliance_gate(intake, admin_csv_path=path)

        self.assertEqual(screened["Policy_ID"].tolist(), ["MINOR-OK", "ADULT-OK"])
        self.assertEqual(report["excluded_noncompliant"], 1)

    def test_generated_admin_dataset_omits_direct_student_number(self) -> None:
        df_admin, _ = generate_cohort(n_students=10, seed=7, config_dir=ROOT / "config")
        self.assertNotIn("Student_Number", df_admin.columns)

    def test_spreadsheet_safe_export_escapes_formula_text_only(self) -> None:
        source = pd.DataFrame(
            {
                "label": ["=1+1", "  @SUM(A1:A2)", "+cmd", "-2", "normal"],
                "amount": [-2.0, 3.0, 0.0, 2.0, 1.0],
            }
        )
        safe = spreadsheet_safe_frame(source)
        self.assertEqual(
            safe["label"].tolist(),
            ["'=1+1", "'  @SUM(A1:A2)", "'+cmd", "'-2", "normal"],
        )
        self.assertEqual(safe["amount"].tolist(), source["amount"].tolist())
        self.assertEqual(source["label"].iloc[0], "=1+1")

    def test_mlr_counterfactual_monotonicity_and_unbiased_se(self) -> None:
        df = load_and_verify_claims(self.df_raw_claims, self.markov_cfg)
        df_scored, df_coefs, df_diag, resid_cv = fit_state_mlr_curves(df, self.markov_cfg)

        self.assertEqual(len(df_coefs), 3)
        self.assertTrue((df_diag["Residual_SE_PHP"] > df_diag["RMSE_PHP"]).all())
        ins = df_scored[df_scored["Insurable_Eligible"]]
        self.assertTrue((ins["MLR_Pred_R1_PHP"] <= ins["MLR_Pred_R2_PHP"]).all())
        self.assertTrue((ins["MLR_Pred_R2_PHP"] <= ins["MLR_Pred_R3_PHP"]).all())
        self.assertTrue((ins["MLR_Pred_R3_PHP"] < ins["MLR_Proxy_R4_PHP"]).all())
        self.assertEqual(resid_cv[4], resid_cv[3])

    def test_component_mlr_and_total_ols_fallback(self) -> None:
        df = load_and_verify_claims(self.df_raw_claims, self.markov_cfg)
        df_scored, df_coefs, df_diag, _ = fit_state_mlr_curves(df, self.markov_cfg)

        self.assertTrue((df_diag["Model_Mode"] == "Component_Wise").all())
        self.assertTrue(df_diag["Routine_R_squared"].notna().all())
        self.assertTrue(df_diag["Inpatient_R_squared"].notna().all())
        for component in ("Routine", "Inpatient"):
            for state in (1, 2, 3):
                self.assertIn(f"MLR_{component}_Pred_R{state}_PHP", df_scored.columns)
        self.assertEqual(len(df_coefs), 3)
        self.assertTrue((df_diag["Residual_SE_PHP"] > df_diag["RMSE_PHP"]).all())
        ins = df_scored[df_scored["Insurable_Eligible"]]
        self.assertTrue((ins["MLR_Pred_R1_PHP"] <= ins["MLR_Pred_R2_PHP"]).all())
        self.assertTrue((ins["MLR_Pred_R2_PHP"] <= ins["MLR_Pred_R3_PHP"]).all())
        self.assertTrue((ins["MLR_Pred_R3_PHP"] < ins["MLR_Proxy_R4_PHP"]).all())

        df_without_components = df.drop(
            columns=[
                "Annual_Outpatient_Claim_PHP",
                "Annual_Pharmacy_Claim_PHP",
                "Annual_Inpatient_Claim_PHP",
            ]
        )
        _, fallback_coefs, fallback_diag, _ = fit_state_mlr_curves(
            df_without_components, self.markov_cfg
        )
        self.assertEqual(len(fallback_coefs), 3)
        self.assertTrue((fallback_diag["Model_Mode"] == "Total_OLS").all())
        self.assertTrue(fallback_diag["Routine_R_squared"].isna().all())

    def test_weibull_right_censored_mle_and_truncated_ks(self) -> None:
        df = load_and_verify_claims(self.df_raw_claims, self.markov_cfg)
        # Force a few R4 observations to hit the stop-loss cap
        cap = float(self.markov_cfg["weibull_diagnostics"]["annual_stoploss_cap_php"])
        r4_idx = df.index[df["Initial_State_Code"] == 4][:4]
        df.loc[r4_idx, "Annual_Gross_Claim_PHP"] = cap

        diag = fit_weibull_diagnostics(df, self.markov_cfg)
        self.assertTrue(diag["MLE_Converged"].all())
        r4_row = diag[diag["State_Label"] == "Critical (R4)"].iloc[0]
        self.assertGreaterEqual(int(r4_row["N_Censored_at_Cap"]), 4)
        self.assertEqual(r4_row["KS_Test_Type"], "Right-Truncated at Cap")

        k_hat, lam_hat, ok = fit_right_censored_weibull(
            df.loc[df["Initial_State_Code"] == 4, "Annual_Gross_Claim_PHP"].to_numpy(),
            cap=cap,
        )
        self.assertTrue(ok)
        self.assertGreater(k_hat, 0.0)
        self.assertGreater(lam_hat, 0.0)

    def test_end_to_end_mc_pricing_reconciliation_and_export(self) -> None:
        df = load_and_verify_claims(self.df_raw_claims, self.markov_cfg)
        df_scored, df_coefs, _, resid_cv = fit_state_mlr_curves(df, self.markov_cfg)

        fast_mc_cfg = copy.deepcopy(self.markov_cfg)
        fast_mc_cfg["monte_carlo"]["n_sim"] = 400
        df_ins, sim_loss, port_stats = run_monte_carlo_simulation(
            df_scored, resid_cv, fast_mc_cfg, seed=2026
        )

        df_priced, mc_summary, tier_summary, port_net, port_mlr, meta = (
            compute_gross_premiums_and_backtest(
                df_ins, sim_loss, self.pricing_cfg, fast_mc_cfg
            )
        )

        # Verify zero "Not Applicable" rider inflation
        expected_haz = int((df_ins["Hazardous_Hobby_Rider_Requested"] == "Yes").sum())
        expected_mat = int((df_ins["Maternity_Rider_Requested"] == "Yes").sum())
        self.assertEqual(meta["rider_active_counts"]["Hazardous_Hobby_Rider_Requested"], expected_haz)
        self.assertEqual(meta["rider_active_counts"]["Maternity_Rider_Requested"], expected_mat)
        self.assertEqual(int(df_priced["Active_Rider_Count"].sum()), expected_haz + expected_mat)

        # Verify student Pure_Premium sum reconciles tightly with portfolio expected net claims
        sum_pure = float(df_priced["Pure_Premium_PHP"].sum())
        mc_expected_net = float(mc_summary["Expected_Net_Claims_PHP"].iloc[0])
        self.assertAlmostEqual(sum_pure, mc_expected_net, delta=1.5)

        # Verify deterministic tier_state_summary sorting
        expected_state_ranks = tier_summary["Initial_State_S0"].map(
            {"Low (R1)": 0, "Moderate (R2)": 1, "High (R3)": 2}
        ).tolist()
        self.assertEqual(expected_state_ranks, sorted(expected_state_ranks))

        # Verify CSV exports contain zero PII columns
        with tempfile.TemporaryDirectory() as tmpdir:
            df_exp, paths = export_pricing_outputs(
                df_coefs, df_priced, mc_summary, self.pricing_cfg, output_dir=tmpdir, export_csv=True
            )
            for p in paths.values():
                self.assertTrue(p.exists())
            for pii_col in ("Student_Name", "Email", "Student_ID", "Phone", "Address"):
                self.assertNotIn(pii_col, df_exp.columns)
            self.assertNotIn("Policy_ID", df_exp.columns)


if __name__ == "__main__":
    unittest.main()
