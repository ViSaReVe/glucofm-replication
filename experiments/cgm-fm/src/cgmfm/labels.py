"""NaN-preserving clinical label helpers shared across evaluation and synthetic calibration.

Label convention: 1.0 / 0.0 / NaN. NaN means the label is unknown (missing lab
value or unrecognised category), never silently coerced to class 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def at_least(x: pd.Series, threshold: float) -> pd.Series:
    """1.0/0.0 threshold label; NaN where the value is missing."""
    x_num = pd.to_numeric(x, errors="coerce")
    return (x_num >= threshold).astype(float).where(x_num.notna())


def any_of(*labels: pd.Series) -> pd.Series:
    """OR of 1.0/0.0/NaN labels: 1.0 if any criterion is met, 0.0 only if every
    criterion is known and unmet, NaN otherwise (e.g. TG missing, LDL normal)."""
    df = pd.concat(labels, axis=1)
    out = pd.Series(np.nan, index=df.index, dtype=float)
    out[df.notna().all(axis=1)] = 0.0
    out[(df == 1).any(axis=1)] = 1.0
    return out


def category(x: pd.Series, mapping: dict[str, int]) -> pd.Series:
    """Map stripped/lower-cased strings to 1.0/0.0; anything unmapped (incl. NaN) -> NaN."""
    return x.astype("string").str.strip().str.lower().map(mapping).astype(float)


_at_least = at_least
_any_of = any_of
_category = category
