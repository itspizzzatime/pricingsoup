"""Helpers for writing CSV data that may be opened in spreadsheet software."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

_FORMULA_PREFIX = re.compile(r"^[\t\r\n ]*[=+\-@]")


def spreadsheet_safe_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with formula-like strings prefixed so spreadsheets treat them as text."""
    safe = df.copy()
    for column in safe.columns:
        if not (
            pd.api.types.is_object_dtype(safe[column].dtype)
            or pd.api.types.is_string_dtype(safe[column].dtype)
        ):
            continue

        def escape(value: Any) -> Any:
            if isinstance(value, str) and _FORMULA_PREFIX.match(value):
                return "'" + value
            return value

        safe[column] = safe[column].map(escape)
    return safe


def write_spreadsheet_safe_csv(
    df: pd.DataFrame, path: str | Path, **to_csv_kwargs: Any
) -> None:
    """Write a CSV with formula-like text neutralized in all string columns."""
    spreadsheet_safe_frame(df).to_csv(path, **to_csv_kwargs)
