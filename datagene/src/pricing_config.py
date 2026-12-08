"""Configuration loader and validator for Stage 3/4 actuarial pricing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_markov_and_mlr_config(cfg: Dict[str, Any]) -> None:
    """Validate Markov transition matrix and Stage 2/3 modeling parameters."""
    mc = cfg["monte_carlo"]
    p_mat = np.asarray(mc["p_monthly"], dtype=float)
    if p_mat.shape != (4, 4):
        raise ValueError(f"p_monthly must have shape (4, 4), got {p_mat.shape}.")
    if np.any(p_mat < 0.0) or np.any(p_mat > 1.0):
        raise ValueError("All entries of p_monthly must lie in [0.0, 1.0].")
    if not np.allclose(p_mat.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f"Each row of p_monthly must sum to 1.0; got {p_mat.sum(axis=1)}.")
    if int(mc["n_sim"]) < 1:
        raise ValueError("monte_carlo.n_sim must be >= 1.")
    if float(cfg["mlr"]["catastrophic_r4_proxy_mult"]) <= 1.0:
        raise ValueError("mlr.catastrophic_r4_proxy_mult must be > 1.0.")


def validate_pricing_config(cfg: Dict[str, Any]) -> None:
    """Validate Stage 4 pricing loadings, trend, AV, and COB parameters."""
    if float(cfg["medical_trend_factor"]) <= 0.0:
        raise ValueError("medical_trend_factor must be > 0.")
    if not (0.0 < float(cfg["default_av"]) <= 1.0):
        raise ValueError("default_av must be in (0, 1].")
    cob = cfg["cob"]
    if not (0.0 <= float(cob["max_discount"]) < 1.0):
        raise ValueError("cob.max_discount must be in [0, 1).")
    load = cfg["loadings"]
    denom = 1.0 - float(load["var_expense_ratio"]) - float(load["profit_margin_ratio"])
    if denom <= 0.0:
        raise ValueError(
            "loadings.var_expense_ratio + loadings.profit_margin_ratio must sum to < 1.0."
        )


def load_pricing_configs(config_dir: str | Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load and validate markov_and_mlr.json and pricing_assumptions.json."""
    cfg_path = Path(config_dir)
    markov_cfg = _load_json(cfg_path / "markov_and_mlr.json")
    pricing_cfg = _load_json(cfg_path / "pricing_assumptions.json")
    validate_markov_and_mlr_config(markov_cfg)
    validate_pricing_config(pricing_cfg)
    return markov_cfg, pricing_cfg
