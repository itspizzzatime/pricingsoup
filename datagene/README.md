# Student Health Insurance Pricing Pipeline

This repository builds a reproducible synthetic student cohort, assigns underwriting risk
states, simulates annual claims, fits cost models, runs a Markov Monte Carlo projection, and
produces plan premiums and portfolio diagnostics. The current checked-in data snapshot contains
25,000 students; the notebook parameters and random seeds control regenerated datasets.

## Pipeline at a glance

```text
config/*.json
      |
      v
notebooks/datagene.ipynb  -> data/df_raw.csv + data/df_admin.csv
      |
      v
notebooks/claims.ipynb    -> underwriting scores + simulated claims
                           -> data/df_claims.csv
      |
      v
notebooks/pricing.ipynb   -> state-specific MLR + Weibull diagnostics
                           -> Markov Monte Carlo + gross premiums
                           -> pricing and portfolio CSVs
      |
      v
plots/*.m                 -> categorized MATLAB figures
```

Run the notebooks in that order. The pricing notebook reads the precomputed Stage 1/2 outputs in
`data/df_claims.csv`; it validates and normalizes their schema rather than regenerating those
scores or claims. CSV readers should use `keep_default_na=False` so literal categorical values
such as `"None"` remain intact.

## Stages

### 1. Synthetic cohort generation

`src/generators.py` combines the distributions and conditional rules in
`config/academic_units.json` and `config/medical_rules.json`. The current cohort notebook uses
\(N=25{,}000\) and seed \(42\). Academic unit, program, age/year, demographic, biometric,
medical-history, lifestyle, placement, coverage, and plan-selection features are generated as
separate groups. Related features are conditional: for example, age affects academic year and
consent status, health conditions affect history/utilization and plan tier, and academic program
or college affects placement and sports exposures.

The notebook writes:

* `data/df_raw.csv`: modeling intake and non-identifying synthetic cohort features.
* `data/df_admin.csv`: policy key, academic metadata, payer, and consent fields. Direct student
  numbers are not generated or exported.

The mandatory compliance gate in `src/underwriting.py` reads only the policy key and the two
consent columns from the administrative file and fails closed if that file is missing. A row is
eligible for scoring only
when DPA automated-scoring consent is `"Yes"` and, for a student under 18, guardian consent is
also `"Yes"`. The gate rejects actual null medical-condition values because `"None"` is a valid
category.

### 2. Underwriting and claim simulation

`src/underwriting.py` maps condition, tobacco, alcohol, narcotics, and BMI information to risk
scores using `config/underwriting_rules.json`. BMI is computed as

\[
\operatorname{BMI} = \frac{\text{Weight}_{kg}}{(\text{Height}_{cm}/100)^2}.
\]

The composite score uses the highest individual score plus weighted secondary scores above 1,
then caps the result at 16:

\[
S_{\mathrm{med}} =
\min\!\left(16,\ s_{\max} +
\sum_{\substack{j \ne j_{\max}\\s_j>1}} w_j s_j\right).
\]

The usual secondary weight is \(0.25\); BMI uses \(0.10\) for the configured linked conditions.
The score maps to the ordered initial states using thresholds 3, 6, and 12:

| State code | Label | Score range | Pricing eligibility |
|---:|---|---|---|
| 1 | Low (R1) | \(S_{\mathrm{med}} < 3\) | Eligible |
| 2 | Moderate (R2) | \(3 \le S_{\mathrm{med}} < 6\) | Eligible |
| 3 | High (R3) | \(6 \le S_{\mathrm{med}} < 12\) | Eligible |
| 4 | Critical (R4) | \(S_{\mathrm{med}} \ge 12\) | Not eligible; modeled as a proxy in MLR |

`src/claims_simulator.py` then simulates outpatient visits, pharmacy costs, and hospital/ER
events using state-specific rates, covariate loadings, Poisson event counts, and Gamma severities.
For a Gamma severity with mean \(m\) and coefficient of variation \(c\), the single-event
parameters are shape \(1/c^2\) and scale \(m c^2\); the aggregate severity for multiple events is
drawn as a Gamma sum. Annual gross claims are capped at PHP 450,000 and monthly gross claims are
annual gross claims divided by 12. The claims notebook writes `data/df_claims.csv`.

### 3. MLR and severity diagnostics

`src/claim_models.py` consumes the precomputed claim file. It fits separate monthly loss models
for R1, R2, and R3. Where all configured components are present, routine (outpatient plus
pharmacy) and inpatient costs are fitted separately and combined. Predictions are scored across
the cohort with state-specific `S_med` bounds; configured guardrails enforce monotonic
counterfactual costs. R4 uses the configured multiple of the R3 prediction rather than a fitted
R4 model.

The annual gross-claim severity diagnostic is a hurdle model: the probability of a positive claim
is estimated separately from the positive-claim severity. Positive severity uses a two-parameter
Weibull distribution with right censoring at the PHP 450,000 stop-loss cap. For shape \(k\), scale
\(\lambda\), uncensored observations \(x_i\), and \(n_c\) observations censored at cap \(C\), the
log-likelihood is

\[
\ell(k,\lambda) =
\sum_{i \in U}
\left[
\log\!\left(\frac{k}{\lambda}\right)
+(k-1)\log\!\left(\frac{x_i}{\lambda}\right)
-\left(\frac{x_i}{\lambda}\right)^k
\right]
-n_c\left(\frac{C}{\lambda}\right)^k.
\]

The corresponding survival probability above \(x\) is
\(1-F(x)=\exp[-(x/\lambda)^k]\). The fit therefore accounts for observations at the stop-loss
limit instead of treating them as uncensored exact amounts.

Claim frequency uses `Sim_Total_Claims_12m`. For a Negative Binomial distribution with dispersion
\(r\) and probability \(p\),

\[
P(K=k) = \frac{\Gamma(k+r)}{\Gamma(r)\,k!}\,p^r(1-p)^k,
\qquad
\mu = r\frac{1-p}{p},
\qquad
p = \frac{r}{r+\mu}.
\]

The Python diagnostics fit \(r\) by bounded maximum likelihood, grouped by the four ordered
`Initial_State_S0` labels, and report empirical and fitted zero-claim rates.

### 4. Monte Carlo, pricing, and portfolio evaluation

`src/monte_carlo.py` simulates each eligible student's monthly Markov state path using the
four-state transition matrix in `config/markov_and_mlr.json`. It applies state-specific MLR
monthly costs and optional Gamma severity shocks for the policy term. The current configuration
uses 2,000 simulations, a 12-month horizon, and prorates the PHP 450,000 annual stop-loss cap for
shorter terms. Student-level expected loss, standard deviation, P95/P99, and R4-entry probability
are calculated from the simulated loss distribution.

`src/premium_engine.py` applies plan Actuarial Value, coordination of benefits, riders, trend,
risk margin, fixed administration, expenses, and profit loading. The configured plan AVs are
Basic \(=0.70\), Standard \(=0.80\), and Plus \(=0.85\). If \(L_i\) is expected term gross loss,
\(T\) the trend factor, \(A_i\) AV, \(B_i\) the COB multiplier, \(R_i\) rider pure premium,
\(m_i=\text{TermMonths}_i/12\), \(q\) the risk margin, \(F\) annual fixed administration,
\(e\) variable expense ratio, and \(g\) profit ratio, then

\[
\begin{aligned}
N_i &= L_i T A_i B_i,\\
P_i^{\mathrm{pure}} &= N_i + R_i,\\
P_i^{\mathrm{gross}} &=
\frac{P_i^{\mathrm{pure}}(1+q)+F m_i}{1-e-g},\\
P_i^{\mathrm{monthly}} &= \frac{P_i^{\mathrm{gross}}}{\text{TermMonths}_i}.
\end{aligned}
\]

The COB discount is the lesser of the configured maximum and the sum of the PhilHealth and
parent-HMO discounts. Rider costs are term-adjusted. Configuration validation rejects invalid
transition probabilities, AVs, and expense/profit loadings.

`src/model_evaluation.py` reports calibration and decile lift, normalized Gini, Monte Carlo
convergence, premium monotonicity checks, and adverse scenarios for trend, morbidity, and R4
severity.

## Generated dataset dictionary

The current CSV snapshot has 25,000 rows in `df_raw.csv`, `df_admin.csv`, and `df_claims.csv`;
24,058 rows in `student_pricing_results.csv` (the insurable population); three coefficient rows
(R1–R3); and one portfolio summary row. These are snapshot counts, not fixed output sizes.

### `data/df_raw.csv` — intake and generated cohort features

| Feature group | Columns | Meaning |
|---|---|---|
| Link and academic profile | `Policy_ID`, `College_Faculty`, `Year_Level` | Synthetic policy key and sampled college/year. `Policy_ID` links the cohort files. |
| Demographics | `Age`, `Sex` | Age and generated sex category. |
| Biometrics | `Height_cm`, `Weight_kg`, `Biometric_Source` | Height, weight, and whether the measurement is a health-record or self-reported source. |
| Medical history | `Primary_Medical_Condition`, `Condition_Control_Status`, `Maintenance_Medication`, `Years_Since_Treatment_or_Remission` | Sampled condition, control status, medication flag, and recency category. |
| Prior utilization | `Prior_1Yr_Outpatient_Consults`, `Prior_2Yr_Hospitalizations` | Prior outpatient consultations and hospitalizations in the stated lookback periods. |
| Lifestyle | `Tobacco_or_Vape_Use`, `Alcohol_Use`, `Non_Prescribed_Narcotics_Use` | Sampled lifestyle categories/indicator. |
| Activities and placement | `Extreme_Hobby_Participation`, `Hazardous_Hobby_Rider_Requested`, `Academic_Placement_Type`, `Varsity_or_Contact_Sport` | Activity exposure, rider request, academic exposure, and sport/impact category. |
| Coverage and election | `PhilHealth_Konsulta_Active`, `Parent_HMO_Dependent`, `Selected_Plan_Tier`, `Policy_Term`, `Maternity_Rider_Requested` | Other coverage, elected plan/term, and rider request flags. |

### `data/df_admin.csv` — administrative and consent data

| Column | Meaning |
|---|---|
| `Policy_ID` | Synthetic link key used to join consent and modeling records. |
| `College_Faculty`, `Degree_Program`, `Year_Level` | Administrative academic placement. |
| `Payer_Identity` | Generated payer category. |
| `Under_18_Guardian_Consent` | Guardian-consent category for minors; otherwise `"Not Applicable"`. |
| `DPA_Automated_Scoring_Consent` | Consent category for automated scoring. |

### `data/df_claims.csv` — intake plus underwriting and claims outputs

This file retains the `df_raw.csv` fields and adds:

| Added columns | Meaning |
|---|---|
| `BMI` | Derived BMI using height and weight. |
| `s_cond`, `s_tob`, `s_alc`, `s_narc`, `s_bmi` | Condition, tobacco, alcohol, narcotics, and BMI risk scores. |
| `S_med` | Capped weighted composite medical risk score. |
| `Initial_State_Code`, `Initial_State_S0` | Numeric state code and ordered label: Low (R1), Moderate (R2), High (R3), Critical (R4). |
| `Biometric_Verify_Flag` | Flag for self-reported biometrics outside configured audit BMI bounds. |
| `Sex_Female`, `MaintMed_Flag`, `Tob_Code` | Numeric modeling indicators/codes. |
| `Insurable_Eligible` | True for initial states R1–R3; false for R4. |
| `Sim_OP_Visits_12m`, `Sim_Hosp_Events_12m` | Simulated annual outpatient visit and hospital/ER event counts. |
| `Sim_Total_Claims_12m` | Annual event-count frequency used for claim-count diagnostics. |
| `Annual_Outpatient_Claim_PHP`, `Annual_Pharmacy_Claim_PHP`, `Annual_Inpatient_Claim_PHP` | Annual simulated gross costs by component. Pharmacy includes maintenance and acute pharmacy costs. |
| `Annual_Gross_Claim_PHP` | Total annual gross claim, subject to the PHP 450,000 stop-loss cap. |
| `Monthly_Gross_Claim_PHP` | Annual gross claim divided by 12. |

### `data/mlr_stage3_coefficients.csv` — state-specific model coefficients

One row per fitted insurable state (R1–R3). `State_Code`, `State_Label`, and `N_Train` identify
the fit. `Intercept` and the feature-named columns hold the aggregate model intercept and
coefficients. The component-wise model also exports `Routine_Intercept`, `Inpatient_Intercept`,
and `Routine_<feature>` / `Inpatient_<feature>` coefficients for features in the configured
component models. Features include age, sex, BMI, `S_med`, prior outpatient/hospital use,
maintenance medication, and tobacco code.

### `data/student_pricing_results.csv` — pseudonymized student pricing results

The export is limited to the configured student-pricing column allowlist. It includes:

* Policy and risk context: `Age`, `Sex`, `BMI`, `Biometric_Verify_Flag`, `S_med`,
  `Initial_State_Code`, `Initial_State_S0`, `Selected_Plan_Tier`, and `Term_Months`.
* MLR counterfactuals: `MLR_Pred_R1_PHP`, `MLR_Pred_R2_PHP`, `MLR_Pred_R3_PHP`, and
  `MLR_Proxy_R4_PHP`.
* Monte Carlo severity: `MC_Expected_Gross_Loss_PHP`, `MC_Std_Gross_Loss_PHP`,
  `MC_P95_Gross_Loss_PHP`, `MC_P99_Gross_Loss_PHP`, and `MC_Prob_Enter_R4_Pct`.
* Pricing adjustments: `Trend_Factor`, `AV_Factor`, `COB_Discount`, `Active_Rider_Count`, and
  `Rider_Pure_PHP`.
* Premium outputs: `Expected_Net_Claim_PHP`, `Pure_Premium_PHP`, `Gross_Premium_PHP`,
  `Monthly_Gross_Premium_PHP`, and `Target_Student_MLR_Pct`.

The export does not include `Policy_ID`, student numbers, student name, email, phone, or address.
String fields beginning with spreadsheet formula characters are escaped on all CSV exports.

### `data/portfolio_mc_summary.csv` — portfolio backtest summary

The single summary row contains `Insurable_Students`, `Total_Gross_Premium_PHP`,
`Expected_Net_Claims_PHP`, `P95_Net_Claims_PHP`, `P99_Net_Claims_PHP`, `Expected_MLR_Pct`,
`P95_MLR_Pct`, `P99_MLR_Pct`, `TVaR99_MLR_Pct`, `Prob_MLR_Exceeds_85Pct`, and
`Prob_MLR_Exceeds_100Pct`.

## Configuration files

| File | Controls |
|---|---|
| `config/academic_units.json` | College/program sampling weights, years of study, payer choices, academic placements, and sports exposure. |
| `config/medical_rules.json` | Health/lifestyle distributions, condition profiles, risk multipliers, and utilization history sampling. |
| `config/underwriting_rules.json` | Valid condition categories, score maps, BMI adjustments, composite-score weights, and risk-state thresholds. |
| `config/claims_params.json` | State-specific claim frequency/severity, covariate loadings, random seed, and annual stop-loss cap. |
| `config/markov_and_mlr.json` | Required Stage 1 schema, ordered states, MLR features/component split, Weibull cap and bounds, Markov transitions, and Monte Carlo settings. |
| `config/pricing_assumptions.json` | Medical trend, plan AV mapping, COB discounts, rider costs, loadings, and export allowlist. |

## MATLAB figures

Plot implementations are organized by subject under `plots/`:

All figures use the shared styling in `plots/apply_plot_style.m` for a consistent palette,
typography, backgrounds, and grid treatment. When calling individual plot functions, add the
`plots/` directory and its subdirectories to the MATLAB path with `addpath(genpath('plots'))`.

* `plots/eda/plot_cohort_overview.m` — generated cohort profile.
* `plots/claims/plot_claims_diagnostics.m` — monthly claims, cost components, and coverage split.
* `plots/claims/plot_hurdle_negbinom_dashboard.m` — right-censored Weibull severity,
  AV-adjusted exceedance, and Negative Binomial frequency.
* `plots/pricing/plot_actuarial_diagnostics.m` — portfolio MLR, premiums, COB, and severity.
* `plots/evaluation/plot_model_evaluation.m` — calibration, residuals, Lorenz curve, and stress
  tests.

To load the current cohort data and open the core cohort/claims dashboards in MATLAB, run
`plots/run_claims_plots.m` from the repository. The pricing and evaluation functions accept the
pricing/diagnostic tables and simulation arrays produced by their corresponding model stages.
Each chart opens in its own figure window, and plotting functions return a vector of figure
handles. The claims diagnostics use base MATLAB likelihood optimizers for the right-censored
Weibull and Negative Binomial fits.

## Reproducibility and validation

The cohort notebook currently uses seed 42; the claims and Markov/pricing configurations use
seed 2026. Consent filtering is required when claims are created and before precomputed claims
are priced. Re-running notebooks overwrites the corresponding CSV outputs. To run the Python test
suite from the repository directory:

```powershell
python -m unittest discover -s tests -v
```
