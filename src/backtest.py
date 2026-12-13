"""Steps 4, 9, 10: Backtester, causal rolling percentiles, Strategies S0-S3, RQ4 quadrants.

Horizon-aware version.

The model target may be an h-day forward log return
    y_h[t] = 100 * log(C_{t+h} / C_t)       (built with shift(-h))
but P&L is ALWAYS booked on 1-day realised returns
    r1[t]  = 100 * log(C_{t+1} / C_t)
so overlapping h-day returns are never compounded day after day.

The horizon h is resolved automatically, from (in order of preference):
  1. y_target vs r1           -> infer_horizon()   (also checks alignment)
  2. date / target_date       -> horizon_from_dates()  (same columns splits.py purges on)
  3. explicit horizon=...
If you change the shift in the target / split code, the backtest follows it.
At horizon = 1 every function reproduces the original behaviour exactly.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

HoldMode = Literal["daily", "rebalance", "tranche"]


# ---------------------------------------------------------------------------
# Horizon plumbing
# ---------------------------------------------------------------------------
def daily_pct_log_returns(close) -> np.ndarray:
    """r1[t] = 100 * log(C_{t+1}/C_t). Compute on the FULL series, then slice per split."""
    c = np.asarray(close, dtype=np.float64)
    r = np.full(len(c), np.nan, dtype=np.float64)
    r[:-1] = 100.0 * np.log(c[1:] / c[:-1])
    return r


def horizon_from_dates(dates, target_dates, all_dates=None) -> int:
    """Horizon in ROWS from the (date, target_date) pair used by splits.py purging.

    Pass all_dates (the full sorted date index) so target dates beyond the split are found.
    Counting rows (not calendar days) keeps this correct for markets with gaps.
    """
    ref = pd.DatetimeIndex(all_dates if all_dates is not None else dates)
    d = ref.get_indexer(pd.DatetimeIndex(dates))
    td = ref.get_indexer(pd.DatetimeIndex(target_dates))
    ok = (d >= 0) & (td >= 0)
    if not ok.any():
        raise ValueError("target_date values not found in the date index; pass all_dates.")
    steps = np.unique(td[ok] - d[ok])
    if len(steps) != 1 or steps[0] < 1:
        raise ValueError(f"Inconsistent horizon implied by target_date: {steps}")
    return int(steps[0])


def infer_horizon(y_target, r1, max_h: int = 60, atol: float = 1e-6) -> int:
    """Find h such that y_target[t] == sum(r1[t : t+h]). Raises if no h fits (misalignment)."""
    y = np.asarray(y_target, dtype=np.float64)
    s = pd.Series(np.asarray(r1, dtype=np.float64))
    for h in range(1, max_h + 1):
        fwd = s.rolling(h).sum().shift(-(h - 1)).to_numpy()
        m = np.isfinite(y) & np.isfinite(fwd)
        if m.sum() >= 2 and np.allclose(y[m], fwd[m], rtol=0.0, atol=atol):
            return h
    raise ValueError(
        "y_target is not a forward sum of r1 for any h <= max_h. Check alignment, units "
        "(both must be 100*log-returns from the same price column), or pass horizon explicitly."
    )


def resolve_horizon(r1, horizon: int | None = None, y_target=None) -> int:
    if y_target is None:
        return 1 if horizon is None else int(horizon)
    h_data = infer_horizon(y_target, r1)
    if horizon is not None and int(horizon) != h_data:
        raise ValueError(f"horizon={horizon} but y_target looks like a {h_data}-day return.")
    return h_data


def effective_weights(weights: np.ndarray, horizon: int, mode: HoldMode = "tranche") -> np.ndarray:
    """Turn daily signals for an h-day forecast into the position actually held each day.

    daily     : trade every day on the h-day forecast, earn 1-day returns.
    rebalance : act only every h-th day, hold the position for the block (non-overlapping).
    tranche   : open a 1/h sleeve every day and hold it h days (uses every signal, no overlap
                double counting). Net position = trailing mean of the last h signals.
    """
    w = np.asarray(weights, dtype=np.float64)
    h = int(horizon)
    if h <= 1 or mode == "daily":
        return w.copy()
    if mode == "rebalance":
        return w[(np.arange(len(w)) // h) * h]
    if mode == "tranche":
        return pd.Series(w).rolling(h, min_periods=1).sum().to_numpy() / h
    raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# Causal helpers and strategies (unchanged: scale-free in the target's units)
# ---------------------------------------------------------------------------
def causal_percentile_rank(values: np.ndarray, lookback: int) -> np.ndarray:
    """Strictly causal trailing percentile rank in [0, 1] over values[max(0, i-lookback+1) : i+1]."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        start = max(0, i - lookback + 1)
        win = v[start : i + 1]
        out[i] = float(np.mean(win <= v[i]))
    return out


def causal_rolling_median(values: np.ndarray, lookback: int) -> np.ndarray:
    """Strictly causal trailing median over values[max(0, i-lookback+1) : i+1]."""
    v = np.asarray(values, dtype=np.float64)
    return (
        pd.Series(v)
        .rolling(window=lookback, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64)
    )


def direction_from_mu(mu: np.ndarray, long_short: bool = False) -> np.ndarray:
    mu = np.asarray(mu, dtype=np.float64)
    if long_short:
        return np.where(mu > 0.0, 1.0, np.where(mu < 0.0, -1.0, 0.0))
    return np.where(mu > 0.0, 1.0, 0.0)


def prob_up(mu: np.ndarray, u_tot: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.maximum(np.asarray(u_tot, dtype=np.float64), 1e-12))
    return norm.cdf(np.asarray(mu, dtype=np.float64) / std)


def weights_s0(mu: np.ndarray, long_short: bool = False) -> np.ndarray:
    """S0: Always-trade baseline, size 1."""
    return direction_from_mu(mu, long_short=long_short)


def weights_s1(
    mu: np.ndarray,
    u_tot: np.ndarray,
    alpha: float,
    long_short: bool = False,
) -> np.ndarray:
    """S1: Probability gate using p_up = P(y > 0). No extra sigma thresholds."""
    p = prob_up(mu, u_tot)
    if long_short:
        return np.where(p > alpha, 1.0, np.where(p < 1.0 - alpha, -1.0, 0.0))
    return np.where(p > alpha, 1.0, 0.0)


def weights_s2_raw(
    mu: np.ndarray,
    u_tot: np.ndarray,
    lookback: int,
    long_short: bool = False,
    cap: float = 2.0,
) -> np.ndarray:
    """S2: Total-uncertainty inverse-std sizing normalized by causal trailing median."""
    inv_std = 1.0 / np.sqrt(np.maximum(np.asarray(u_tot, dtype=np.float64), 1e-12))
    med = np.maximum(causal_rolling_median(inv_std, lookback), 1e-12)
    size = np.clip(inv_std / med, 0.0, cap)
    return direction_from_mu(mu, long_short=long_short) * size


def weights_s3_raw(
    mu: np.ndarray,
    u_e: np.ndarray,
    u_a: np.ndarray,
    tau_e: float,
    lookback: int,
    long_short: bool = False,
    cap: float = 2.0,
    gate: Literal["epistemic", "aleatoric"] = "epistemic",
) -> np.ndarray:
    """S3: Decoupled rule — percentile gate on one component + inverse-std sizing on the other.

    gate='epistemic' : gate on q_e < tau_e, size by 1 / sqrt(u_a)  (original).
    gate='aleatoric' : gate on q_a < tau_e, size by 1 / sqrt(u_e)  (RQ4-motivated).
    """
    if gate == "epistemic":
        q_gate = causal_percentile_rank(u_e, lookback)
        inv_std = 1.0 / np.sqrt(np.maximum(np.asarray(u_a, dtype=np.float64), 1e-12))
    elif gate == "aleatoric":
        q_gate = causal_percentile_rank(u_a, lookback)
        inv_std = 1.0 / np.sqrt(np.maximum(np.asarray(u_e, dtype=np.float64), 1e-12))
    else:
        raise ValueError(f"Unknown S3 gate: {gate!r}")
    med = np.maximum(causal_rolling_median(inv_std, lookback), 1e-12)
    size = np.where(q_gate < tau_e, np.clip(inv_std / med, 0.0, cap), 0.0)
    return direction_from_mu(mu, long_short=long_short) * size


def fit_exposure_scalar(
    w_ref_val_b: np.ndarray,
    w_raw_val_b: np.ndarray,
    *,
    horizon: int = 1,
    mode: HoldMode = "tranche",
) -> float:
    """Scale factor fitted on Val-B (post warm-up) so mean(|w_held|) matches S0.

    Matches exposure of the positions actually HELD (after the hold mode), which is
    what the backtest trades. Identical to the old behaviour at horizon = 1.
    """
    ref_exp = float(np.mean(np.abs(effective_weights(w_ref_val_b, horizon, mode))))
    raw_exp = float(np.mean(np.abs(effective_weights(w_raw_val_b, horizon, mode))))
    if raw_exp < 1e-12:
        return 1.0
    return ref_exp / raw_exp


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def _avg_holding_period(weights: np.ndarray) -> float:
    """Mean length (in days) of contiguous runs with the same non-zero position direction."""
    signs = np.sign(weights)
    runs = []
    cur = 0
    prev = 0.0
    for s in signs:
        if s != 0.0 and s == prev:
            cur += 1
        else:
            if cur > 0:
                runs.append(cur)
            cur = 1 if s != 0.0 else 0
            prev = s
    if cur > 0:
        runs.append(cur)
    return float(np.mean(runs)) if runs else 0.0


def run_backtest(
    r1_pct_log_ret: np.ndarray,
    weights: np.ndarray,
    periods_per_year: int,
    cost_rate: float = 0.001,
    delay_days: int = 0,
    *,
    horizon: int | None = None,
    mode: HoldMode = "tranche",
    y_target: np.ndarray | None = None,
) -> dict:
    """Evaluate daily signals against 1-day realised returns r1 = 100 * log(C_{t+1}/C_t).

    weights[t] is the signal formed at close t from the h-day forecast. It is turned into
    the held position by `mode` (see effective_weights) and earns r1[t].
    Pass y_target (the h-day model target for the same rows) to infer/validate h.
    Transaction cost is cost_rate * |w_t - w_{t-1}| on the held position, w_{-1} = 0.
    Everything is booked daily, so periods_per_year stays the daily value for any h.
    """
    r1 = np.asarray(r1_pct_log_ret, dtype=np.float64)
    w_sig = np.asarray(weights, dtype=np.float64)
    if len(r1) != len(w_sig):
        raise ValueError(f"len(r1)={len(r1)} != len(weights)={len(w_sig)}")
    bad = ~np.isfinite(r1)
    if bad[:-1].any():
        raise ValueError(
            "r1 has NaNs before the last row. Compute daily_pct_log_returns on the full "
            "price series first, then slice it with the split's index."
        )
    r1 = np.where(bad, 0.0, r1)  # final row may have no next close

    h = resolve_horizon(r1, horizon, y_target)

    if delay_days > 0:
        w_sig = np.concatenate([np.zeros(delay_days, dtype=np.float64), w_sig[:-delay_days]])
    w = effective_weights(w_sig, h, mode)

    simple_ret = np.expm1(r1 / 100.0)
    prev_w = np.concatenate([[0.0], w[:-1]])
    delta_w = np.abs(w - prev_w)
    costs = cost_rate * delta_w

    net_ret = w * simple_ret - costs
    equity = np.cumprod(1.0 + net_ret)
    running_max = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    drawdown = equity / running_max - 1.0

    std_ret = float(np.std(net_ret, ddof=1)) if len(net_ret) > 1 else 0.0
    sharpe = (
        float(np.mean(net_ret) / std_ret * np.sqrt(periods_per_year))
        if std_ret > 1e-12
        else 0.0
    )

    active = np.abs(w) > 1e-12
    n_active = int(active.sum())
    win_rate = float(np.mean(net_ret[active] > 0.0)) if n_active > 0 else 0.0

    return {
        "horizon": h,
        "mode": mode if h > 1 else "daily",
        "cum_return": float(equity[-1] - 1.0) if len(equity) else 0.0,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()) if len(drawdown) else 0.0,
        "win_rate": win_rate,
        "n_active_days": n_active,
        "n_trades": int(np.sum(delta_w > 1e-12)),
        "daily_turnover": float(np.mean(delta_w)),
        "avg_exposure": float(np.mean(np.abs(w))),
        "avg_holding_days": _avg_holding_period(w),
        "net_returns": net_ret,
        "equity": equity,
        "weights_held": w,
    }


# ---------------------------------------------------------------------------
# RQ4 diagnostics
# ---------------------------------------------------------------------------
def _non_overlapping(idx: np.ndarray, h: int) -> np.ndarray:
    """Greedy subset of sorted indices spaced at least h apart (independent h-day outcomes)."""
    keep, last = [], -(10**12)
    for i in idx:
        if i - last >= h:
            keep.append(i)
            last = i
    return np.asarray(keep, dtype=np.int64)


def rq4_quadrant_diagnostics(
    y_pct_log_ret: np.ndarray,
    mu: np.ndarray,
    u_e: np.ndarray,
    u_a: np.ndarray,
    q_e: np.ndarray,
    q_a: np.ndarray,
    periods_per_year: int,
    tau_e: float = 0.5,
    tau_a: float = 0.5,
    long_short: bool = False,
    cost_rate: float = 0.0,
    *,
    horizon: int = 1,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """RQ4 2x2 epistemic vs aleatoric table with fixed direction sign(mu).

    y_pct_log_ret is the model target (h-day forward return). Each signal is scored on its
    own h-day outcome. Win rate / mean use every signal; Sharpe is annualised with
    periods_per_year / h; drawdown uses only non-overlapping signals so h-day returns are
    never compounded on top of each other.
    """
    h = max(int(horizon), 1)
    y = np.asarray(y_pct_log_ret, dtype=np.float64)
    finite = np.isfinite(y)
    w_all = direction_from_mu(mu, long_short=long_short)
    simple_ret = np.expm1(np.where(finite, y, 0.0) / 100.0)
    day_ret = w_all * simple_ret - cost_rate * np.abs(w_all)
    ann = np.sqrt(periods_per_year / h)

    quads = [
        ("Low_Ue_Low_Ua", (q_e < tau_e) & (q_a < tau_a)),
        ("Low_Ue_High_Ua", (q_e < tau_e) & (q_a >= tau_a)),
        ("High_Ue_Low_Ua", (q_e >= tau_e) & (q_a < tau_a)),
        ("High_Ue_High_Ua", (q_e >= tau_e) & (q_a >= tau_a)),
    ]

    rows = []
    for name, mask in quads:
        mask = np.asarray(mask, dtype=bool) & finite
        n = int(mask.sum())
        if n == 0:
            rows.append(
                {
                    "quadrant": name,
                    "n_days": 0,
                    "n_independent": 0,
                    "win_rate": np.nan,
                    "mean_ret_pct": np.nan,
                    "sharpe": np.nan,
                    "max_drawdown": np.nan,
                }
            )
            continue
        r_q = day_ret[mask]
        sd = float(np.std(r_q, ddof=1)) if n > 1 else 0.0
        sh = float(np.mean(r_q) / sd * ann) if sd > 1e-12 else 0.0
        active_q = np.abs(w_all[mask]) > 1e-12
        wr = float(np.mean(r_q[active_q] > 0.0)) if active_q.any() else 0.0

        ind = _non_overlapping(np.flatnonzero(mask), h)
        eq = np.cumprod(1.0 + day_ret[ind])
        dd = eq / np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:] - 1.0

        rows.append(
            {
                "quadrant": name,
                "n_days": n,
                "n_independent": int(len(ind)),
                "win_rate": wr,
                "mean_ret_pct": float(100.0 * np.mean(r_q)),  # per h-day trade
                "sharpe": sh,
                "max_drawdown": float(dd.min()),
            }
        )

    ue = np.asarray(u_e, dtype=np.float64)
    ua = np.asarray(u_a, dtype=np.float64)
    ok = np.isfinite(ue) & np.isfinite(ua)
    pearson = float(np.corrcoef(ue[ok], ua[ok])[0, 1]) if ok.sum() > 1 else np.nan
    spearman = float(spearmanr(ue[ok], ua[ok]).statistic) if ok.sum() > 1 else np.nan
    return pd.DataFrame(rows), {"pearson_rho": pearson, "spearman_rho": spearman, "horizon": h}


# ---------------------------------------------------------------------------
# Glue to splits.FoldData (duck-typed, no import needed)
# ---------------------------------------------------------------------------
def run_backtest_block(
    fold_data,
    block: str,
    weights: np.ndarray,
    periods_per_year: int,
    cost_rate: float = 0.001,
    delay_days: int = 0,
    *,
    mode: HoldMode = "tranche",
) -> dict:
    """Backtest one block of a splits.FoldData.

    Horizon and 1-day returns come from the fold, and y_target is passed too, so the
    horizon read from target_date is cross-checked against the actual target values.
    """
    if fold_data.r1 is None:
        raise ValueError("FoldData has no r1; rebuild it with splits.build_fold(..., close=...).")
    return run_backtest(
        fold_data.r1[block],
        weights,
        periods_per_year,
        cost_rate,
        delay_days,
        horizon=fold_data.horizon,
        mode=mode,
        y_target=fold_data.y[block],
    )
