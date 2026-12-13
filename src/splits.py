"""Step 3: four-block walk-forward splitter (Train / Val-A / Val-B / Test).

Block boundaries are CALENDAR offsets (pd.DateOffset), not row counts, so
^NSEI (~252 rows/year) and BTC-USD (365 rows/year) cover the same time spans.

Each fold has consecutive half-open blocks [t0,t1) [t1,t2) [t2,t3) [t3,t4):

    Train (60 mo) | Val-A (6 mo) | Val-B (12 mo) | Test (6 mo)

The training start t0 is fixed (expanding window); every later fold moves
all end boundaries forward by `step_months`, so Test blocks tile the
timeline without overlap.

A sample is identified by its ORIGIN date t (features use data up to t,
the label is the return from t to t+h, where h is the forecast horizon
set once in data.py via TARGET_COL / target_date). A sample belongs to the
block that contains its origin date.

The horizon is never hardcoded here: purging reads target_date, and
build_fold() infers h (in rows) from target_date and attaches it, together
with 1-day realised returns r1 for P&L booking, to FoldData.

Leakage rules implemented here
------------------------------
1. Scaler is fit only on feature rows dated before t1 (the Train block).
2. Look-back windows MAY reach back into the previous block (the data is
   causal), but the label may not reach forward: for Train, Val-A and
   Val-B, a sample is purged if its target date falls outside its own
   block (i.e. the last h origins of each block). Test is not purged
   because nothing is trained on it.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from .data import ASSETS, FEATURE_COLS, TARGET_COL, R1_COL, load_prices, build_dataset, make_windows

BLOCK_NAMES = ("train", "val_a", "val_b", "test")


@dataclass(frozen=True)
class SplitConfig:
    train_months: int = 60
    val_a_months: int = 6
    val_b_months: int = 12
    test_months: int = 6
    step_months: int = 6
    allow_partial_last: bool = True      # keep a final shorter Test block
    min_partial_test_obs: int = 60       # ...if it has at least this many samples


@dataclass(frozen=True)
class Fold:
    index: int
    t0: pd.Timestamp
    t1: pd.Timestamp
    t2: pd.Timestamp
    t3: pd.Timestamp
    t4: pd.Timestamp
    partial: bool = False

    names: ClassVar[tuple] = BLOCK_NAMES

    @property
    def edges(self) -> list:
        return [self.t0, self.t1, self.t2, self.t3, self.t4]

    def bounds(self, name: str) -> tuple:
        b = BLOCK_NAMES.index(name)
        return self.edges[b], self.edges[b + 1]


def make_folds(origin_dates: pd.DatetimeIndex, cfg: SplitConfig = SplitConfig()) -> list[Fold]:
    """Create walk-forward folds from the sample origin dates."""
    origins = pd.DatetimeIndex(origin_dates)
    if len(origins) == 0:
        return []
    t0 = origins[0].normalize()
    stop = origins[-1].normalize() + pd.Timedelta(days=1)   # exclusive end of available origins
    folds: list[Fold] = []
    fold_idx = 0
    while True:
        # Every boundary is offset from t0 directly, so month-end clipping never accumulates.
        base = cfg.train_months + fold_idx * cfg.step_months
        t1 = t0 + pd.DateOffset(months=base)
        t2 = t0 + pd.DateOffset(months=base + cfg.val_a_months)
        t3 = t0 + pd.DateOffset(months=base + cfg.val_a_months + cfg.val_b_months)
        t4 = t0 + pd.DateOffset(months=base + cfg.val_a_months + cfg.val_b_months + cfg.test_months)
        if t4 <= stop:
            folds.append(Fold(fold_idx, t0, t1, t2, t3, t4, partial=False))
        else:
            n_test = int(((origins >= t3) & (origins < stop)).sum())
            if cfg.allow_partial_last and t3 < stop and n_test >= cfg.min_partial_test_obs:
                folds.append(Fold(fold_idx, t0, t1, t2, t3, stop, partial=True))
            break
        fold_idx += 1
    return folds


def assign_blocks(origin_dates, target_dates, fold: Fold, purge: bool = True) -> np.ndarray:
    """Block code per sample: 0 train, 1 val_a, 2 val_b, 3 test, -1 unused/purged."""
    origins = pd.DatetimeIndex(origin_dates)
    targets = pd.DatetimeIndex(target_dates)
    edges = fold.edges
    codes = np.full(len(origins), -1, dtype=np.int8)
    for block_idx in range(4):
        mask = np.asarray((origins >= edges[block_idx]) & (origins < edges[block_idx + 1]))
        if purge and block_idx < 3:
            mask &= np.asarray(targets < edges[block_idx + 1])   # label must not reach into the next block
        codes[mask] = block_idx
    return codes


@dataclass
class FoldData:
    fold: Fold
    feature_cols: list
    mean: np.ndarray
    std: np.ndarray
    X: dict            # block -> (n, window, F) float32, scaled with Train statistics
    y: dict            # block -> (n,) float64, percent h-day forward log return (model target)
    origin_dates: dict  # block -> DatetimeIndex
    target_dates: dict  # block -> DatetimeIndex
    n_purged: int
    horizon: int = 1   # forecast horizon in rows, inferred from target_date
    r1: dict | None = None  # block -> (n,) float64, 1-day pct log return C_t -> C_{t+1} (for P&L)


def infer_horizon_rows(index, target_dates) -> int:
    """Forecast horizon in ROWS, read from target_date (the same column purging uses)."""
    idx = pd.DatetimeIndex(index)
    pos_t = idx.get_indexer(pd.DatetimeIndex(target_dates))
    ok = pos_t >= 0
    if not ok.any():
        raise ValueError("No target_date falls inside the dataset index; cannot infer horizon.")
    steps = np.unique(pos_t[ok] - np.arange(len(idx))[ok])
    if len(steps) != 1 or steps[0] < 1:
        raise ValueError(
            f"target_date is not a fixed row shift of the index (steps found: {steps[:10]}). "
            "Build it with a row shift, e.g. index.to_series().shift(-h), not calendar days."
        )
    return int(steps[0])


def daily_returns(dataset: pd.DataFrame, close=None) -> np.ndarray | None:
    """r1[t] = 100 * log(C_{t+1}/C_t) on dataset.index, for P&L booking.

    Uses the R1_COL column that data.build_dataset() writes. Otherwise pass the FULL
    price series as `close`, or keep a close column in the dataset; None if none exist.
    """
    if close is None and R1_COL in dataset.columns:
        return dataset[R1_COL].to_numpy(dtype=float)
    if close is None:
        for c in ("close", "Close", "adj_close", "Adj Close"):
            if c in dataset.columns:
                close = dataset[c]
                break
    if close is None:
        return None
    c = pd.Series(close).astype(float)
    return (100.0 * np.log(c.shift(-1) / c)).reindex(dataset.index).to_numpy(dtype=float)


def build_fold(
    dataset: pd.DataFrame,
    fold: Fold,
    window: int = 30,
    feature_cols: list = FEATURE_COLS,
    purge: bool = True,
    close: pd.Series | None = None,
) -> FoldData:
    """Scale with Train-only statistics, build windows, and split into the four blocks."""
    dates = dataset.index
    feats = dataset[feature_cols].to_numpy(dtype=float)

    train_rows = np.asarray(dates < fold.t1)
    if train_rows.sum() < window:
        raise ValueError("Train block has fewer rows than one window.")
    mean = feats[train_rows].mean(axis=0)
    std = feats[train_rows].std(axis=0, ddof=0)
    std = np.where(std < 1e-12, 1.0, std)
    scaled = (feats - mean) / std

    windows = make_windows(scaled, window)          # sample n ends at row n + window - 1
    origin = dates[window - 1:]
    y_all = dataset[TARGET_COL].to_numpy(dtype=float)[window - 1:]
    td_all = pd.DatetimeIndex(dataset["target_date"].iloc[window - 1:])

    horizon = infer_horizon_rows(dates, dataset["target_date"])
    r1_full = daily_returns(dataset, close)
    if r1_full is None:
        if horizon != 1:
            raise ValueError(
                f"Horizon is {horizon} days, so the backtest needs 1-day returns: "
                "rebuild the dataset with data.build_dataset() (adds the r1 column) "
                "or pass close=prices['Close']."
            )
        r1_full = dataset[TARGET_COL].to_numpy(dtype=float)  # h = 1: target IS the 1-day return
    r1_all = r1_full[window - 1:]

    codes = assign_blocks(origin, td_all, fold, purge=purge)
    X, y, od, td, r1 = {}, {}, {}, {}, {}
    for b, name in enumerate(BLOCK_NAMES):
        m = codes == b
        X[name], y[name], r1[name] = windows[m], y_all[m], r1_all[m]
        od[name], td[name] = origin[m], td_all[m]
    in_span = np.asarray((origin >= fold.t0) & (origin < fold.t4))
    n_purged = int((in_span & (codes == -1)).sum())
    return FoldData(fold, list(feature_cols), mean, std, X, y, od, td, n_purged,
                    horizon=horizon, r1=r1)


def make_folds_for_dataset(dataset: pd.DataFrame, window: int = 30,
                           cfg: SplitConfig = SplitConfig()) -> list[Fold]:
    """Folds from the dataset's sample origins (the first origin needs a full window)."""
    return make_folds(dataset.index[window - 1:], cfg)


def fold_summary(dataset: pd.DataFrame, folds: list[Fold], window: int = 30) -> pd.DataFrame:
    """One row per fold: date ranges and sample counts per block."""
    origin = dataset.index[window - 1:]
    td = pd.DatetimeIndex(dataset["target_date"].iloc[window - 1:])
    rows = []
    for f in folds:
        codes = assign_blocks(origin, td, f)
        row = {"fold": f.index, "partial": f.partial,
               "train_start": f.t0.date(), "test_start": f.t3.date(), "test_end": f.t4.date()}
        for b, name in enumerate(BLOCK_NAMES):
            row[f"n_{name}"] = int((codes == b).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Print the walk-forward fold table for an asset")
    p.add_argument("--asset", choices=list(ASSETS), required=True)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--cache-dir", default="data")
    args = p.parse_args()
    prices, _ = load_prices(args.asset, cache_dir=args.cache_dir)
    ds = build_dataset(prices)
    folds = make_folds_for_dataset(ds, args.window)
    h = infer_horizon_rows(ds.index, ds["target_date"])
    print(f"{args.asset}: {len(folds)} folds, forecast horizon = {h} row(s)")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(fold_summary(ds, folds, args.window).to_string(index=False))


if __name__ == "__main__":
    main()
