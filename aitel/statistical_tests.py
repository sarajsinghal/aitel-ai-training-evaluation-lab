"""Paired, reproducible statistical summaries for small model-evaluation studies."""
from __future__ import annotations

import math
import random
from statistics import NormalDist, mean, stdev
from typing import Any, Sequence


def _paired_values(baseline: Sequence[float], candidate: Sequence[float]) -> list[float]:
    if len(baseline) != len(candidate):
        raise ValueError("Baseline and candidate values must have the same length.")
    differences: list[float] = []
    for old, new in zip(baseline, candidate):
        if isinstance(old, bool) or isinstance(new, bool):
            raise ValueError("Paired scores must be finite numbers, not booleans.")
        try:
            old_value, new_value = float(old), float(new)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Paired scores must be finite numbers.") from exc
        if not math.isfinite(old_value) or not math.isfinite(new_value):
            raise ValueError("Paired scores must be finite numbers.")
        difference = new_value - old_value
        if not math.isfinite(difference):
            raise ValueError("Paired score differences must be finite numbers.")
        differences.append(difference)
    return differences


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> dict[str, Any]:
    """Return Wilson's score interval for a binomial proportion."""
    if (isinstance(successes, bool) or isinstance(trials, bool)
            or not isinstance(successes, int) or not isinstance(trials, int) or trials < 1):
        raise ValueError("At least one valid trial is required.")
    if successes < 0 or successes > trials:
        raise ValueError("Successes must be between zero and the trial count.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("Confidence level must be between zero and one.")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)) / denominator
    return {"estimate": proportion, "lower": max(0.0, center - margin), "upper": min(1.0, center + margin),
            "confidence_level": confidence, "method": "Wilson score"}


def holm_correction(p_values: dict[str, float | None]) -> dict[str, float | None]:
    """Apply Holm-Bonferroni family-wise correction to named p-values."""
    valid: list[tuple[str, float]] = []
    for name, value in p_values.items():
        if value is None:
            continue
        if isinstance(value, bool) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
            raise ValueError("P-values must be finite numbers between zero and one.")
        valid.append((name, float(value)))
    valid.sort(key=lambda item: item[1])
    adjusted: dict[str, float | None] = {name: None for name in p_values}
    largest_so_far = 0.0
    count = len(valid)
    for rank, (name, value) in enumerate(valid):
        largest_so_far = max(largest_so_far, min(1.0, (count - rank) * value))
        adjusted[name] = largest_so_far
    return adjusted


def paired_comparison(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    confidence: float = 0.95,
    min_samples: int = 10,
    bootstrap_samples: int = 5000,
    permutation_samples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare matched observations using a paired bootstrap CI and sign-flip test."""
    differences = _paired_values(baseline, candidate)
    n = len(differences)
    if (isinstance(min_samples, bool) or not isinstance(min_samples, int)
            or isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int)
            or isinstance(permutation_samples, bool) or not isinstance(permutation_samples, int)
            or min_samples < 2 or bootstrap_samples < 100 or permutation_samples < 100):
        raise ValueError("Use at least two minimum cases and 100 resamples for each inferential test.")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("Confidence level must be between zero and one.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Random seed must be an integer.")
    observed = mean(differences) if differences else None
    if n < min_samples:
        return {
            "n": n, "mean_difference": observed, "confidence_interval": None, "p_value": None,
            "cohen_dz": None, "status": "insufficient_samples",
            "warning": f"At least {min_samples} matched cases are required for inferential results; current results are descriptive only.",
        }

    rng = random.Random(seed)
    boot_means = [mean(rng.choices(differences, k=n)) for _ in range(bootstrap_samples)]
    boot_means.sort()
    tail = (1 - confidence) / 2
    lower = boot_means[min(bootstrap_samples - 1, max(0, int(tail * bootstrap_samples)))]
    upper = boot_means[min(bootstrap_samples - 1, max(0, math.ceil((1 - tail) * bootstrap_samples) - 1))]

    observed_abs = abs(observed)
    if n <= 16:
        total = 1 << n
        extreme = 0
        for mask in range(total):
            permuted = sum(value if mask & (1 << index) else -value for index, value in enumerate(differences)) / n
            if abs(permuted) >= observed_abs - 1e-12:
                extreme += 1
        p_value = extreme / total
        test_method = "exact paired sign-flip permutation"
    else:
        extreme = 0
        for _ in range(permutation_samples):
            permuted = sum(value if rng.getrandbits(1) else -value for value in differences) / n
            if abs(permuted) >= observed_abs - 1e-12:
                extreme += 1
        p_value = (extreme + 1) / (permutation_samples + 1)
        test_method = f"Monte Carlo paired sign-flip permutation ({permutation_samples} draws)"
    standard_deviation = stdev(differences)
    return {
        "n": n,
        "mean_difference": observed,
        "confidence_interval": {
            "lower": lower, "upper": upper, "confidence_level": confidence,
            "method": f"paired percentile bootstrap ({bootstrap_samples} resamples)",
        },
        "p_value": p_value,
        "cohen_dz": observed / standard_deviation if standard_deviation else None,
        "status": "analyzed",
        "test_method": test_method,
        "warning": "Observations must be independent across cases; statistical significance does not establish practical importance.",
    }


def compare_metric_family(comparisons: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Add Holm-adjusted p-values across a predeclared family of comparisons."""
    adjusted = holm_correction({name: result.get("p_value") for name, result in comparisons.items()})
    return {
        name: {**result, "p_value_holm": adjusted[name]}
        for name, result in comparisons.items()
    }
