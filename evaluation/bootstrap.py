# Question bootstrap confidence intervals for reported percentages. See docs/main.md section 3.13.
from __future__ import annotations

import numpy as np

import config


def _bounds(values: np.ndarray, level: float) -> tuple[float | None, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    tail = (1 - level) / 2
    return float(np.quantile(finite, tail)), float(np.quantile(finite, 1 - tail))


def ratio_ci(
    numerators: list[float],
    denominators: list[float],
    resamples: int | None = None,
    ci_level: float | None = None,
    seed: int | None = None,
) -> dict[str, float | None]:
    """Return point ratio and question bootstrap interval for sum-over-sum counts."""
    count = config.bootstrap_resamples if resamples is None else resamples
    level = config.bootstrap_ci_level if ci_level is None else ci_level
    rng = np.random.default_rng(config.bootstrap_seed if seed is None else seed)
    n = len(numerators)
    denominator_total = float(np.sum(denominators))
    point = float(np.sum(numerators)) / denominator_total if denominator_total else None
    if not n or point is None:
        return {"point": point, "ci_low": None, "ci_high": None}
    numerators_arr = np.asarray(numerators, dtype=float)
    denominators_arr = np.asarray(denominators, dtype=float)
    draws = []
    for _ in range(count):
        indices = rng.integers(0, n, n)
        denominator_sum = denominators_arr[indices].sum()
        draws.append(numerators_arr[indices].sum() / denominator_sum if denominator_sum else np.nan)
    low, high = _bounds(np.asarray(draws, dtype=float), level)
    return {"point": point, "ci_low": low, "ci_high": high}


def mean_ci(values: list[float], resamples: int | None = None, ci_level: float | None = None, seed: int | None = None) -> dict[str, float | None]:
    """Return point mean and question bootstrap interval for per-question values."""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"point": None, "ci_low": None, "ci_high": None}
    count = config.bootstrap_resamples if resamples is None else resamples
    level = config.bootstrap_ci_level if ci_level is None else ci_level
    rng = np.random.default_rng(config.bootstrap_seed if seed is None else seed)
    arr = np.asarray(clean, dtype=float)
    point = float(arr.mean())
    draws = []
    for _ in range(count):
        indices = rng.integers(0, len(arr), len(arr))
        draws.append(float(arr[indices].mean()))
    low, high = _bounds(np.asarray(draws, dtype=float), level)
    return {"point": point, "ci_low": low, "ci_high": high}
