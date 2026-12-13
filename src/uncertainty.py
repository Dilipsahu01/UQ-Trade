"""Step 7: Point accuracy, uncertainty metrics (PICP/MPIW/NLL), and Val-B recalibration."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

Z_95 = 1.959963984540054


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_true - y_pred
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "dir_acc": float(np.mean((y_pred > 0) == (y_true > 0))),
    }


def gaussian_nll(y_true: np.ndarray, mu: np.ndarray, var: np.ndarray) -> float:
    """Mean Gaussian negative log-likelihood (including 0.5*log(2*pi) constant)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 1e-12)
    return float(0.5 * np.mean(np.log(2.0 * np.pi * var) + (y_true - mu) ** 2 / var))


def interval_metrics(
    y_true: np.ndarray,
    mu: np.ndarray,
    std: np.ndarray,
    level: float = 0.95,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    std = np.maximum(np.asarray(std, dtype=np.float64), 1e-12)
    z = float(norm.ppf(0.5 + 0.5 * level))
    half_width = z * std
    lo = mu - half_width
    hi = mu + half_width
    picp = float(np.mean((y_true >= lo) & (y_true <= hi)))
    mpiw = float(np.mean(2.0 * half_width))
    return {"picp": picp, "mpiw": mpiw}


def fit_coverage_multiplier(
    y_val_b: np.ndarray,
    mu_val_b: np.ndarray,
    std_val_b: np.ndarray,
    level: float = 0.95,
) -> float:
    """Fit scalar c on Val-B so mu +/- z * c * std hits target coverage."""
    z_abs = np.abs(np.asarray(y_val_b) - np.asarray(mu_val_b)) / np.maximum(
        np.asarray(std_val_b), 1e-12
    )
    z_target = float(norm.ppf(0.5 + 0.5 * level))
    return float(np.quantile(z_abs, level) / z_target)


def fit_nll_scale(
    y_val_b: np.ndarray,
    mu_val_b: np.ndarray,
    std_val_b: np.ndarray,
) -> float:
    """Analytical MLE scalar c_nll minimizing Gaussian NLL on Val-B."""
    z = (np.asarray(y_val_b) - np.asarray(mu_val_b)) / np.maximum(
        np.asarray(std_val_b), 1e-12
    )
    return float(np.sqrt(np.mean(z ** 2)))


def calibration_curve(
    y_true: np.ndarray,
    mu: np.ndarray,
    std: np.ndarray,
    levels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected vs observed central interval coverage across nominal levels."""
    if levels is None:
        levels = np.linspace(0.1, 0.95, 18)
    obs = np.array(
        [interval_metrics(y_true, mu, std, level=float(lv))["picp"] for lv in levels],
        dtype=np.float64,
    )
    return levels, obs


def evaluate_uq(
    y_true: np.ndarray,
    mu: np.ndarray,
    u_tot: np.ndarray,
    c_cov: float,
    c_nll: float | None = None,
    level: float = 0.95,
) -> dict[str, float]:
    """Compute raw and Val-B-recalibrated UQ metrics on a test fold."""
    std_raw = np.sqrt(np.maximum(u_tot, 1e-12))
    raw_iv = interval_metrics(y_true, mu, std_raw, level=level)
    cal_iv = interval_metrics(y_true, mu, c_cov * std_raw, level=level)

    out = {
        **point_metrics(y_true, mu),
        "nll_raw": gaussian_nll(y_true, mu, std_raw ** 2),
        "picp_raw": raw_iv["picp"],
        "mpiw_raw": raw_iv["mpiw"],
        "c_cov": float(c_cov),
        "picp_cal": cal_iv["picp"],
        "mpiw_cal": cal_iv["mpiw"],
    }
    if c_nll is not None:
        out["c_nll"] = float(c_nll)
        out["nll_cal"] = gaussian_nll(y_true, mu, (c_nll * std_raw) ** 2)
    return out
