"""Paired bootstrap resampling for statistical significance testing.

Provides:
    paired_bootstrap_test: Compare two systems on the same data using bootstrap resampling.
"""

from __future__ import annotations

import warnings

import numpy as np


def paired_bootstrap_test(
    metric_fn,
    gt_labels: list,
    system_a_preds: list,
    system_b_preds: list,
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict:
    """Paired bootstrap resampling test for comparing two systems.

    Parameters
    ----------
    metric_fn : callable(gt_labels, predictions) -> float
        Metric function that takes ground truth and predictions, returns a scalar.
    gt_labels : list
        Ground truth labels.
    system_a_preds : list
        Predictions from system A.
    system_b_preds : list
        Predictions from system B.
    n_resamples : int
        Number of bootstrap resamples (default 10000).
    confidence_level : float
        Confidence level for CI (default 0.95).
    random_seed : int
        Random seed for reproducibility (default 42).

    Returns
    -------
    dict with mean_diff, p_value, ci_lower, ci_upper, n_resamples, n_samples.
    """
    n_samples = len(gt_labels)

    if n_samples < 30:
        warnings.warn(
            f"Bootstrap test with n_samples={n_samples} < 30; results may be unreliable.",
            stacklevel=2,
        )

    gt_arr = np.array(gt_labels)
    a_arr = np.array(system_a_preds)
    b_arr = np.array(system_b_preds)

    rng = np.random.RandomState(random_seed)

    # Observed difference: system A - system B
    observed_a = metric_fn(gt_labels, system_a_preds)
    observed_b = metric_fn(gt_labels, system_b_preds)
    observed_diff = observed_a - observed_b

    # Bootstrap resampling
    diffs = np.zeros(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        indices = rng.randint(0, n_samples, size=n_samples)
        gt_boot = gt_arr[indices].tolist()
        a_boot = a_arr[indices].tolist()
        b_boot = b_arr[indices].tolist()
        diffs[i] = metric_fn(gt_boot, a_boot) - metric_fn(gt_boot, b_boot)

    # One-sided p-value: proportion of resamples opposing the observed direction.
    # If observed_diff >= 0, count resamples where diff <= 0 (test H0: A <= B).
    # If observed_diff < 0, count resamples where diff >= 0 (test H0: A >= B).
    # When observed_diff == 0, p-value will be ~0.5 (no evidence for either direction).
    if observed_diff >= 0:
        p_value = float(np.mean(diffs <= 0))
    else:
        p_value = float(np.mean(diffs >= 0))

    # Confidence interval
    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(diffs, 100 * alpha / 2))
    ci_upper = float(np.percentile(diffs, 100 * (1 - alpha / 2)))

    return {
        "mean_diff": float(observed_diff),
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_resamples": n_resamples,
        "n_samples": n_samples,
    }
