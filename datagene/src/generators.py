"""Data-driven synthetic cohort generator for UST student health insurance modeling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _resolve_config_dir(config_dir: str | Path | None = None) -> Path:
    """Locate the directory containing academic_units.json and medical_rules.json."""
    if config_dir is not None:
        return Path(config_dir)

    candidates = [
        Path.cwd() / "config",
        Path.cwd().parent / "config",
        Path(__file__).resolve().parent.parent / "config",
        Path(__file__).resolve().parent,
        Path.cwd(),
    ]
    for path in candidates:
        if (path / "academic_units.json").exists() and (path / "medical_rules.json").exists():
            return path
    raise FileNotFoundError(
        "Could not locate academic_units.json and medical_rules.json. "
        "Pass config_dir explicitly or keep them in ./config/."
    )


def load_configs(config_dir: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load and validate academic and medical JSON configuration files."""
    cfg_path = _resolve_config_dir(config_dir)
    with open(cfg_path / "academic_units.json", encoding="utf-8") as f:
        academic_cfg = json.load(f)
    with open(cfg_path / "medical_rules.json", encoding="utf-8") as f:
        medical_cfg = json.load(f)

    unit_weight_sum = sum(u["weight"] for u in academic_cfg["academic_units"])
    if not np.isclose(unit_weight_sum, 1.0, atol=1e-9):
        raise ValueError(f"academic_units weights must sum to 1.0 (got {unit_weight_sum:.6f})")

    for unit in academic_cfg["academic_units"]:
        programs = unit["programs"]
        program_weights = unit.get("program_weights")
        if program_weights is not None:
            if len(program_weights) != len(programs):
                raise ValueError(
                    f"program_weights for {unit['college']} must have the same length "
                    f"as programs ({len(program_weights)} != {len(programs)})"
                )
            if not np.isclose(sum(program_weights), 1.0, atol=1e-9):
                raise ValueError(
                    f"program_weights for {unit['college']} must sum to 1.0 "
                    f"(got {sum(program_weights):.6f})"
                )

    cond_weight_sum = sum(medical_cfg["conditions_base_weights"].values())
    if not np.isclose(cond_weight_sum, 1.0, atol=1e-9):
        raise ValueError(f"conditions_base_weights must sum to 1.0 (got {cond_weight_sum:.6f})")

    return academic_cfg, medical_cfg


def _draw_spec(spec: Any, rng: np.random.Generator) -> Any:
    """Sample from a {values, probs} dict or return a scalar constant directly."""
    if isinstance(spec, dict) and "values" in spec:
        choice = rng.choice(spec["values"], p=spec["probs"])
        return choice.item() if hasattr(choice, "item") else choice
    return spec


def generate_admin_academic(
    n_students: int, academic_cfg: dict[str, Any], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Generate Group 1: Admin, Academic, Demographics & Consent fields."""
    units = academic_cfg["academic_units"]
    ref_year = academic_cfg["reference_year"]
    max_yr_overrides = academic_cfg["program_max_yr_overrides"]
    payer_choices = academic_cfg["payer_choices"]

    unit_probs = np.array([u["weight"] for u in units], dtype=float)
    unit_idx = rng.choice(len(units), size=n_students, p=unit_probs)

    suffix_map = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th"}
    colleges, programs, year_levels, ages, student_numbers = [], [], [], [], []
    used_sn: set[str] = set()

    for idx in unit_idx:
        unit = units[idx]
        college = unit["college"]
        prog_list = unit["programs"]
        prog_weights = unit.get("program_weights")
        if prog_weights is not None and len(prog_weights) != len(prog_list):
            raise ValueError(
                f"program_weights for {college} must have the same length "
                f"as programs ({len(prog_weights)} != {len(prog_list)})"
            )
        program = str(rng.choice(prog_list, p=prog_weights))
        max_yr = max_yr_overrides.get(program, unit["default_max_yr"])

        if college == "Senior High School":
            yr_num = int(rng.choice([11, 12], p=[0.48, 0.52]))
            yr_label = f"SHS Grade {yr_num}"
            base_age = 16 if yr_num == 11 else 17
            age = int(np.clip(base_age + rng.choice([0, 1], p=[0.75, 0.25]), 16, 19))
            entry_year = ref_year - (yr_num - 11)
        elif program == "BS Basic Human Studies (LEAPMed)":
            yr_num = int(rng.choice([1, 2], p=[0.52, 0.48]))
            yr_label = f"{suffix_map[yr_num]} Year"
            base_age = 17 + yr_num
            age = int(np.clip(base_age + rng.choice([0, 1], p=[0.80, 0.20]), 18, 21))
            entry_year = ref_year - (yr_num - 1)
        else:
            if max_yr == 5:
                yr_num = int(rng.choice([1, 2, 3, 4, 5], p=[0.24, 0.22, 0.20, 0.18, 0.16]))
            else:
                yr_num = int(rng.choice([1, 2, 3, 4], p=[0.28, 0.26, 0.24, 0.22]))
            yr_label = f"{suffix_map[yr_num]} Year"
            base_age = 17 + yr_num
            age = int(
                np.clip(
                    base_age + rng.choice([0, 1, 2, 3, 4], p=[0.60, 0.22, 0.10, 0.05, 0.03]),
                    17,
                    25,
                )
            )
            entry_year = ref_year - (yr_num - 1)

        while True:
            sn = f"{entry_year}-{int(rng.integers(100000, 1_000_000))}"
            if sn not in used_sn:
                used_sn.add(sn)
                break

        colleges.append(college)
        programs.append(program)
        year_levels.append(yr_label)
        ages.append(age)
        student_numbers.append(sn)

    colleges_arr = np.array(colleges)
    programs_arr = np.array(programs)
    ages_arr = np.array(ages)

    sexes = rng.choice(["Female", "Male"], size=n_students, p=[0.54, 0.46])
    guardian_consent = np.where(
        ages_arr < 18,
        rng.choice(["Yes", "Pending", "No"], size=n_students, p=[0.94, 0.04, 0.02]),
        "Not Applicable",
    )
    dpa_consent = rng.choice(["Yes", "Pending", "No"], size=n_students, p=[0.98, 0.01, 0.01])

    payers = []
    for col, prog, age in zip(colleges_arr, programs_arr, ages_arr):
        if col == "Senior High School" or age < 18:
            p_payer = [0.87, 0.00, 0.13]
        else:
            p_payer = [0.78, 0.08, 0.14]
        payers.append(str(rng.choice(payer_choices, p=p_payer)))

    return {
        "policy_ids": np.array([f"POL-{i + 1:04d}" for i in range(n_students)]),
        "student_numbers": np.array(student_numbers),
        "colleges": colleges_arr,
        "programs": programs_arr,
        "year_levels": np.array(year_levels),
        "ages": ages_arr,
        "sexes": sexes,
        "guardian_consent": guardian_consent,
        "dpa_consent": dpa_consent,
        "payers": np.array(payers),
    }


def generate_lifestyle_and_hobbies(
    colleges: np.ndarray,
    ages: np.ndarray,
    medical_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate Groups 2 & 3: Verifiable Lifestyle & Extreme Activities."""
    n_students = len(ages)
    life_cfg = medical_cfg["lifestyle"]
    tob_choices = life_cfg["tobacco_choices"]
    alc_choices = life_cfg["alcohol_choices"]

    tobacco, alcohol, narcotics = [], [], []
    for col, age in zip(colleges, ages):
        if col == "Senior High School" or age < 18:
            p_tob, p_alc, p_nar = [0.92, 0.05, 0.03], [0.82, 0.17, 0.01], [0.998, 0.002]
        elif age <= 21:
            p_tob, p_alc, p_nar = [0.75, 0.11, 0.14], [0.46, 0.50, 0.04], [0.991, 0.009]
        else:
            p_tob, p_alc, p_nar = [0.68, 0.12, 0.20], [0.34, 0.58, 0.08], [0.988, 0.012]

        tobacco.append(str(rng.choice(tob_choices, p=p_tob)))
        alcohol.append(str(rng.choice(alc_choices, p=p_alc)))
        narcotics.append(str(rng.choice(["No", "Yes"], p=p_nar)))

    hobby_cfg = life_cfg["extreme_hobbies"]
    extreme_hobbies = rng.choice(hobby_cfg["choices"], size=n_students, p=hobby_cfg["probs"])
    hobby_rider = np.where(
        extreme_hobbies == "None",
        "N/A",
        rng.choice(["No", "Yes"], size=n_students, p=[0.75, 0.25]),
    )

    return {
        "tobacco": np.array(tobacco),
        "alcohol": np.array(alcohol),
        "narcotics": np.array(narcotics),
        "extreme_hobbies": extreme_hobbies,
        "hobby_rider": hobby_rider,
    }


def generate_biometrics(
    sexes: np.ndarray, ages: np.ndarray, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Generate Group 4: Raw Biometrics (height, smooth shifted log-normal BMI -> weight)."""
    n_students = len(ages)
    heights_cm = np.where(
        sexes == "Male",
        rng.normal(166.5, 6.2, n_students),
        rng.normal(154.5, 5.5, n_students),
    )
    heights_cm = np.round(np.clip(heights_cm, 140.0, 192.0), 1)

    age_bmi_shift = np.where(ages >= 23, 0.4, 0.0)
    latent_bmi = np.clip(
        13.5 + age_bmi_shift + rng.lognormal(mean=2.15, sigma=0.45, size=n_students),
        14.8,
        42.0,
    )
    weights_kg = np.round(latent_bmi * ((heights_cm / 100.0) ** 2), 1)
    biometric_source = rng.choice(
        ["UST Health Service Record", "Self-Reported"],
        size=n_students,
        p=[0.76, 0.24],
    )

    return {
        "heights_cm": heights_cm,
        "weights_kg": weights_kg,
        "latent_bmi": latent_bmi,
        "biometric_source": biometric_source,
    }


def _apply_multipliers(
    probs: np.ndarray,
    cond_idx_map: dict[str, int],
    factors: dict[str, float],
) -> None:
    """Apply multiplicative risk adjustments in-place."""
    for cond_name, mult in factors.items():
        probs[cond_idx_map[cond_name]] *= mult


def _sample_condition_profile(
    cond: str, medical_cfg: dict[str, Any], rng: np.random.Generator
) -> tuple[str, str, str, int, int]:
    """Sample (control_status, maint_meds, recency, outpatient_1yr, hosp_2yr) from JSON rules."""
    rule = medical_cfg["condition_profiles"][cond]
    if "template" in rule:
        rule = medical_cfg["templates"][rule["template"]]

    if rule.get("mode") == "by_recency":
        rec = str(_draw_spec(rule["recency"], rng))
        branch = rule["branches"].get(rec, rule["branches"].get("_default"))
        if branch.get("mode") == "by_status":
            status = str(_draw_spec(branch["status"], rng))
            sub = branch["branches"][status]
            meds = str(_draw_spec(sub["maint_meds"], rng))
            outpatient = int(_draw_spec(sub["outpatient_1yr"], rng))
            hosp = int(_draw_spec(sub["hosp_2yr"], rng))
            return status, meds, rec, outpatient, hosp
        status = str(_draw_spec(branch["status"], rng))
        meds = str(_draw_spec(branch["maint_meds"], rng))
        outpatient = int(_draw_spec(branch["outpatient_1yr"], rng))
        hosp = int(_draw_spec(branch["hosp_2yr"], rng))
        return status, meds, rec, outpatient, hosp

    status = str(_draw_spec(rule["status"], rng))
    branch = rule["branches"][status]
    if branch.get("mode") == "by_recency":
        rec = str(_draw_spec(branch["recency"], rng))
        sub = branch["branches"].get(rec, branch["branches"].get("_default"))
        meds = str(_draw_spec(sub["maint_meds"], rng))
        outpatient = int(_draw_spec(sub["outpatient_1yr"], rng))
        hosp = int(_draw_spec(sub["hosp_2yr"], rng))
        return status, meds, rec, outpatient, hosp
    meds = str(_draw_spec(branch["maint_meds"], rng))
    rec = str(_draw_spec(branch["recency"], rng))
    outpatient = int(_draw_spec(branch["outpatient_1yr"], rng))
    hosp = int(_draw_spec(branch["hosp_2yr"], rng))
    return status, meds, rec, outpatient, hosp


def generate_medical_history(
    latent_bmi: np.ndarray,
    sexes: np.ndarray,
    ages: np.ndarray,
    tobacco: np.ndarray,
    alcohol: np.ndarray,
    medical_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate Group 5: Risk-modulated Medical History & Baseline Utilization."""
    cond_weights = medical_cfg["conditions_base_weights"]
    cond_names = list(cond_weights.keys())
    base_probs = np.array(list(cond_weights.values()), dtype=float)
    cond_idx_map = {name: i for i, name in enumerate(cond_names)}
    mults = medical_cfg["risk_multipliers"]

    conditions = []
    for bmi_i, sex_i, age_i, tob_i, alc_i in zip(latent_bmi, sexes, ages, tobacco, alcohol):
        p = base_probs.copy()

        if bmi_i >= 30.0:
            _apply_multipliers(p, cond_idx_map, mults["bmi"]["obese_30_plus"])
        elif bmi_i >= 25.0:
            _apply_multipliers(p, cond_idx_map, mults["bmi"]["overweight_25_plus"])
        elif bmi_i < 18.5:
            _apply_multipliers(p, cond_idx_map, mults["bmi"]["underweight_lt_18_5"])

        if sex_i in mults["sex"]:
            _apply_multipliers(p, cond_idx_map, mults["sex"][sex_i])
        if tob_i in mults["tobacco"]:
            _apply_multipliers(p, cond_idx_map, mults["tobacco"][tob_i])
        if alc_i in mults["alcohol"]:
            _apply_multipliers(p, cond_idx_map, mults["alcohol"][alc_i])

        if age_i >= 23:
            _apply_multipliers(p, cond_idx_map, mults["age"]["gte_23"])
        elif age_i < 18:
            _apply_multipliers(p, cond_idx_map, mults["age"]["lt_18"])

        p /= p.sum()
        conditions.append(str(rng.choice(cond_names, p=p)))

    control_status, maint_meds, recency, outpatient_1yr, hosp_2yr = [], [], [], [], []
    for cond in conditions:
        st, med, rec, op, hp = _sample_condition_profile(cond, medical_cfg, rng)
        control_status.append(st)
        maint_meds.append(med)
        recency.append(rec)
        outpatient_1yr.append(op)
        hosp_2yr.append(hp)

    return {
        "conditions": np.array(conditions),
        "control_status": np.array(control_status),
        "maint_meds": np.array(maint_meds),
        "recency": np.array(recency),
        "outpatient_1yr": np.array(outpatient_1yr),
        "hosp_2yr": np.array(hosp_2yr),
    }


def generate_shadow_exposure(
    colleges: np.ndarray,
    programs: np.ndarray,
    year_levels: np.ndarray,
    academic_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate Group 6: Shadow Exposure (Mechanism B pilot monitoring; zero Phase 1 price weight)."""
    place_choices = academic_cfg["placement_choices"]
    place_rules = academic_cfg["placement_rules"]
    by_prog = place_rules["by_program"]
    by_col = place_rules["by_college"]
    default_rule = place_rules["default"]

    sports_cfg = academic_cfg["sports"]
    ath_colleges = set(sports_cfg["athletic_colleges"])
    ath_programs = set(sports_cfg["athletic_programs"])

    placements, sports = [], []
    for col, prog, yr in zip(colleges, programs, year_levels):
        level_key = "upper" if yr in ("3rd Year", "4th Year", "5th Year") else "lower"
        rule = by_prog.get(prog) or by_col.get(col) or default_rule
        placements.append(str(rng.choice(place_choices, p=rule[level_key])))

        sp_probs = (
            sports_cfg["athletic_probs"]
            if (col in ath_colleges or prog in ath_programs)
            else sports_cfg["default_probs"]
        )
        sports.append(str(rng.choice(sports_cfg["choices"], p=sp_probs)))

    return {
        "placements": np.array(placements),
        "sports": np.array(sports),
    }


def generate_coverage_and_plan(
    ages: np.ndarray,
    sexes: np.ndarray,
    conditions: np.ndarray,
    control_status: np.ndarray,
    medical_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Generate Group 7: Coverage Coordination & Plan Tier Election."""
    n_students = len(ages)
    philhealth = rng.choice(["Yes", "No"], size=n_students, p=[0.68, 0.32])

    parent_hmo = []
    for age in ages:
        if age <= 21:
            p_hmo = [0.40, 0.60]
        elif age <= 23:
            p_hmo = [0.18, 0.82]
        else:
            p_hmo = [0.00, 1.00]
        parent_hmo.append(str(rng.choice(["Yes", "No"], p=p_hmo)))

    policy_term = rng.choice(["Annual", "1 Semester"], size=n_students, p=[0.72, 0.28])
    high_sev = set(medical_cfg["high_severity_conditions"])

    tiers = []
    for cond, st in zip(conditions, control_status):
        if cond in ("None", "Resolved Acute Hospitalization"):
            p_tier = [0.42, 0.43, 0.15]
        elif st == "Uncontrolled / Active / With Complications" or cond in high_sev:
            p_tier = [0.12, 0.38, 0.50]
        else:
            p_tier = [0.24, 0.46, 0.30]
        tiers.append(str(rng.choice(["Basic", "Standard", "Plus"], p=p_tier)))

    maternity_rider = np.where(
        (sexes == "Female") & (ages >= 18),
        rng.choice(["No", "Yes"], size=n_students, p=[0.95, 0.05]),
        "N/A",
    )

    return {
        "philhealth": philhealth,
        "parent_hmo": np.array(parent_hmo),
        "policy_term": policy_term,
        "tiers": np.array(tiers),
        "maternity_rider": maternity_rider,
    }


def generate_cohort(
    n_students: int = 10000,
    seed: int = 42,
    config_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full synthetic data pipeline and return (df_admin, df_raw)."""
    academic_cfg, medical_cfg = load_configs(config_dir)
    rng = np.random.default_rng(seed)

    admin = generate_admin_academic(n_students, academic_cfg, rng)
    life = generate_lifestyle_and_hobbies(admin["colleges"], admin["ages"], medical_cfg, rng)
    bio = generate_biometrics(admin["sexes"], admin["ages"], rng)
    med = generate_medical_history(
        bio["latent_bmi"],
        admin["sexes"],
        admin["ages"],
        life["tobacco"],
        life["alcohol"],
        medical_cfg,
        rng,
    )
    shadow = generate_shadow_exposure(
        admin["colleges"], admin["programs"], admin["year_levels"], academic_cfg, rng
    )
    cov = generate_coverage_and_plan(
        admin["ages"], admin["sexes"], med["conditions"], med["control_status"], medical_cfg, rng
    )

    df_admin = pd.DataFrame(
        {
            "Policy_ID": admin["policy_ids"],
            "Student_Number": admin["student_numbers"],
            "College_Faculty": admin["colleges"],
            "Degree_Program": admin["programs"],
            "Year_Level": admin["year_levels"],
            "Payer_Identity": admin["payers"],
            "Under_18_Guardian_Consent": admin["guardian_consent"],
            "DPA_Automated_Scoring_Consent": admin["dpa_consent"],
        }
    )

    df_raw = pd.DataFrame(
        {
            "Policy_ID": admin["policy_ids"],
            "College_Faculty": admin["colleges"],
            "Year_Level": admin["year_levels"],
            "Age": admin["ages"],
            "Sex": admin["sexes"],
            "Height_cm": bio["heights_cm"],
            "Weight_kg": bio["weights_kg"],
            "Biometric_Source": bio["biometric_source"],
            "Primary_Medical_Condition": med["conditions"],
            "Condition_Control_Status": med["control_status"],
            "Maintenance_Medication": med["maint_meds"],
            "Years_Since_Treatment_or_Remission": med["recency"],
            "Prior_1Yr_Outpatient_Consults": med["outpatient_1yr"],
            "Prior_2Yr_Hospitalizations": med["hosp_2yr"],
            "Tobacco_or_Vape_Use": life["tobacco"],
            "Alcohol_Use": life["alcohol"],
            "Non_Prescribed_Narcotics_Use": life["narcotics"],
            "Extreme_Hobby_Participation": life["extreme_hobbies"],
            "Hazardous_Hobby_Rider_Requested": life["hobby_rider"],
            "Academic_Placement_Type": shadow["placements"],
            "Varsity_or_Contact_Sport": shadow["sports"],
            "PhilHealth_Konsulta_Active": cov["philhealth"],
            "Parent_HMO_Dependent": cov["parent_hmo"],
            "Selected_Plan_Tier": cov["tiers"],
            "Policy_Term": cov["policy_term"],
            "Maternity_Rider_Requested": cov["maternity_rider"],
        }
    )

    return df_admin, df_raw
