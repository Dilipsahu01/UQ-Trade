"""Step 11: Diebold-Mariano test (HAC) and circular block bootstrap for Sharpe differences."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, t as student_t


def diebold_mariano(
    loss_model: np.ndarray,
    loss_baseline: np.ndarray,
    h: int = 1,
    harvey_adj: bool = True,
) -> dict[str, float]:
    """Two-sided Diebold-Mariano test on loss differential d_t = loss_model - loss_baseline.

    Negative DM stat means `loss_model` has lower loss than `loss_baseline`.
    Uses Bartlett (Newey-West) HAC variance with lag h - 1.
    """
    loss_diff = np.asarray(loss_model, dtype=np.float64) - np.asarray(loss_baseline, dtype=np.float64)
    n_obs = len(loss_diff)
    if n_obs < 5:
        return {"dm_stat": np.nan, "p_value": np.nan, "mean_diff": float(np.mean(loss_diff)) if n_obs else np.nan}

    mean_diff = float(np.mean(loss_diff))
    centered_diff = loss_diff - mean_diff
    gamma0 = float(np.dot(centered_diff, centered_diff) / n_obs)
    var_hat = gamma0
    for lag in range(1, h):
        weight = 1.0 - lag / h
        gamma_lag = float(np.dot(centered_diff[lag:], centered_diff[:-lag]) / n_obs)
        var_hat += 2.0 * weight * gamma_lag

    if var_hat <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_diff": mean_diff}

    dm_stat = mean_diff / np.sqrt(var_hat / n_obs)
    if harvey_adj:
        # Harvey, Leybourne, Newbold (1997) finite-sample correction
        scale = np.sqrt((n_obs + 1 - 2 * h + h * (h - 1) / n_obs) / n_obs)
        dm_stat = dm_stat * scale
        p_val = float(2.0 * student_t.sf(abs(dm_stat), df=n_obs - 1))
    else:
        p_val = float(2.0 * norm.sf(abs(dm_stat)))

    return {"dm_stat": float(dm_stat), "p_value": p_val, "mean_diff": mean_diff}


def _sharpe(ret: np.ndarray, periods_per_year: int) -> float:
    sd = float(np.std(ret, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(ret) / sd * np.sqrt(periods_per_year))


def block_bootstrap_sharpe_diff(
    ret_model: np.ndarray,
    ret_baseline: np.ndarray,
    periods_per_year: int,
    block_len: int = 20,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired circular block bootstrap for (Sharpe(model) - Sharpe(baseline))."""
    ret_model_arr = np.asarray(ret_model, dtype=np.float64)
    ret_base_arr = np.asarray(ret_baseline, dtype=np.float64)
    n_obs = len(ret_model_arr)
    if n_obs < 5:
        return {"diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan}

    obs_diff = _sharpe(ret_model_arr, periods_per_year) - _sharpe(ret_base_arr, periods_per_year)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_obs / block_len))
    offsets = np.arange(block_len)

    diffs = np.empty(n_boot, dtype=np.float64)
    for boot_idx in range(n_boot):
        starts = rng.integers(0, n_obs, size=n_blocks)
        sample_idx = (starts[:, None] + offsets[None, :]).ravel()[:n_obs] % n_obs
        diffs[boot_idx] = _sharpe(ret_model_arr[sample_idx], periods_per_year) - _sharpe(
            ret_base_arr[sample_idx], periods_per_year
        )

    ci_lo, ci_hi = np.quantile(diffs, [0.025, 0.975])
    # Two-sided bootstrap p-value centered around observed difference (plus-one correction)
    centered = diffs - np.mean(diffs)
    p_val = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1) / (n_boot + 1))
    return {
        "diff": float(obs_diff),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_value": p_val,
    }
