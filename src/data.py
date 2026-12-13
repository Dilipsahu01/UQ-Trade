"""Steps 1-2: data loading, data-quality check, features, target, windows.

Everything here is causal: a feature in row t only uses prices up to and
including day t. The target in row t is the forward return over HORIZON
rows (trading days), so it is only known after day t+HORIZON closes (see
`target_date`). HORIZON is the single knob: target, target_date, purging in
splits.py and P&L booking in backtest.py all follow it.

Typical use
-----------
    from src.data import load_prices, build_dataset
    prices, notes = load_prices("nifty50")
    dataset = build_dataset(prices)

Command line
------------
    python -m src.data check --asset nifty50
    python -m src.data check --asset btc

Offline use: if Yahoo Finance is not reachable, put a CSV with columns
Date, Open, High, Low, Close, Volume at the path printed by
`cache_path(asset)` and the loader will use it instead of downloading.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ASSETS = {
    "nifty50": {"ticker": "^NSEI", "start": "2010-01-01", "periods_per_year": 252},
    "btc": {"ticker": "BTC-USD", "start": "2015-01-01", "periods_per_year": 365},
}

# Volume is intentionally NOT a feature (^NSEI volume is unreliable; see plan).
FEATURE_COLS = [
    "ret_1", "ret_5", "ret_10",        # log returns over 1, 5, 10 days, in percent
    "rsi_14",                          # Wilder RSI, bounded 0-100
    "macd", "macd_signal", "macd_hist",  # MACD(12,26,9) as percent of close
    "bb_width",                        # Bollinger width (2 std) / middle band
    "vol_5", "vol_20",                 # rolling std of 1-day returns, percent
]
HORIZON = 1                            # forecast horizon in ROWS (trading days). The one knob.
TARGET_COL = "y"                       # 100 * log(C_{t+HORIZON} / C_t)
R1_COL = "r1"                          # 100 * log(C_{t+1} / C_t): realised 1-day return for P&L,
                                       # NOT a feature (it is future information at origin t)
PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


# ---------------------------------------------------------------------------
# Step 1: loading and cleaning
# ---------------------------------------------------------------------------
def cache_path(asset: str, cache_dir: str | Path = "data") -> Path:
    ticker = ASSETS[asset]["ticker"].lstrip("^").replace("-", "_")
    return Path(cache_dir) / f"{asset}_{ticker}.csv"


def download_prices(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV from Yahoo Finance via yfinance (raw, unadjusted)."""
    import yfinance as yf

    raw = yf.download(
        ticker, start=start, end=end, interval="1d",
        auto_adjust=False, progress=False,
    )
    if raw is None or len(raw) == 0:
        raise RuntimeError(
            f"No data returned for {ticker}. If Yahoo Finance is blocked on this "
            f"machine, place a CSV (Date,Open,High,Low,Close,Volume) at the cache path."
        )
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw


def clean_prices(
    raw: pd.DataFrame,
    drop_incomplete_today: bool = True,
    today: pd.Timestamp | str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Normalize a raw OHLCV frame. Returns (clean frame, notes about what was removed)."""
    notes: dict = {}
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]

    missing = [c for c in ("Open", "High", "Low", "Close") if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "Date"
    df = df.sort_index()
    notes["n_raw_rows"] = int(len(df))

    duplicate_mask = df.index.duplicated(keep="last")
    notes["n_duplicate_dates_removed"] = int(duplicate_mask.sum())
    df = df[~duplicate_mask]

    df = df[[c for c in PRICE_COLS if c in df.columns]].astype(float)

    invalid_close_mask = df["Close"].isna() | (df["Close"] <= 0)
    notes["n_bad_close_rows_removed"] = int(invalid_close_mask.sum())
    df = df[~invalid_close_mask]

    if drop_incomplete_today:
        now = pd.Timestamp(today) if today is not None else pd.Timestamp.now("UTC")
        if now.tzinfo is not None:
            now = now.tz_localize(None)
        incomplete_mask = df.index >= now.normalize()
        notes["n_incomplete_rows_dropped"] = int(incomplete_mask.sum())
        df = df[~incomplete_mask]
    else:
        notes["n_incomplete_rows_dropped"] = 0
    return df, notes


def load_prices(
    asset: str,
    cache_dir: str | Path = "data",
    refresh: bool = False,
    end: str | None = None,
    today: pd.Timestamp | str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load cleaned prices for an asset, using the CSV cache when it exists."""
    cfg = ASSETS[asset]
    path = cache_path(asset, cache_dir)
    if path.exists() and not refresh:
        raw = pd.read_csv(path, index_col=0, parse_dates=True)
        source = f"cache:{path}"
    else:
        raw = download_prices(cfg["ticker"], cfg["start"], end)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path)
        source = f"yfinance:{cfg['ticker']}"
    df, notes = clean_prices(raw, today=today)
    df = df.loc[df.index >= pd.Timestamp(cfg["start"])]
    notes["source"] = source
    return df, notes


def quality_report(df: pd.DataFrame, notes: dict | None = None) -> dict:
    """Data-quality summary. The zero-volume rate is the key Step 1 check."""
    report: dict = dict(notes or {})
    report["rows"] = int(len(df))
    report["first_date"] = str(df.index[0].date())
    report["last_date"] = str(df.index[-1].date())

    gaps = df.index.to_series().diff().dt.days.dropna()
    report["max_gap_days"] = int(gaps.max()) if len(gaps) else 0
    report["n_gaps_over_5_days"] = int((gaps > 5).sum())
    full_days = (df.index[-1] - df.index[0]).days + 1
    report["calendar_days_without_row"] = int(full_days - len(df))  # ~0 expected for BTC only

    if "Volume" in df.columns:
        volume = df["Volume"]
        report["volume_zero_rate"] = float((volume == 0).mean())
        report["volume_nan_rate"] = float(volume.isna().mean())
        by_year = (volume == 0).groupby(df.index.year).mean()
        report["volume_zero_rate_by_year"] = {int(year): round(float(rate), 3) for year, rate in by_year.items()}
    else:
        report["volume_zero_rate"] = None

    if all(col in df.columns for col in ("Open", "High", "Low", "Close")):
        high, low, close, open_price = df["High"], df["Low"], df["Close"], df["Open"]
        report["n_ohlc_inconsistent"] = int(
            ((high < low) | (close > high * (1 + 1e-9)) | (close < low * (1 - 1e-9))).sum()
        )
        report["n_rows_with_zero_ohl"] = int(((open_price == 0) | (high == 0) | (low == 0)).sum())

    log_ret = np.log(df["Close"]).diff().dropna()
    report["n_zero_returns"] = int((log_ret == 0).sum())
    report["zero_return_rate"] = float((log_ret == 0).mean())
    report["max_abs_log_return_pct"] = float(100 * log_ret.abs().max())
    top_moves = log_ret.abs().nlargest(5)
    report["top5_abs_log_returns_pct"] = [
        (str(dt.date()), round(float(100 * log_ret[dt]), 2)) for dt in top_moves.index
    ]
    return report


def format_report(r: dict) -> str:
    lines = ["DATA QUALITY REPORT", "=" * 60]
    skip = {"volume_zero_rate_by_year", "top5_abs_log_returns_pct"}
    for k, v in r.items():
        if k in skip:
            continue
        lines.append(f"{k:32s}: {v}")
    if r.get("volume_zero_rate_by_year"):
        lines.append("zero-volume rate by year       : " +
                     ", ".join(f"{y}:{v}" for y, v in r["volume_zero_rate_by_year"].items()))
    if r.get("top5_abs_log_returns_pct"):
        lines.append("largest |log return| days (%) : " +
                     ", ".join(f"{d}:{v}" for d, v in r["top5_abs_log_returns_pct"]))
    zr = r.get("volume_zero_rate")
    if zr is not None:
        lines.append("-" * 60)
        lines.append(f"Volume is excluded from the shared feature set. Zero-volume rate = {zr:.1%}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 2: features, target, windows
# ---------------------------------------------------------------------------
def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI (exponential smoothing with alpha = 1/window). Causal."""
    price_diff = close.diff()
    gain = price_diff.clip(lower=0.0)
    loss = (-price_diff).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)  # avg_loss == 0 -> inf -> RSI 100
    return rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)  # completely flat -> neutral


def build_features(close: pd.Series) -> pd.DataFrame:
    """Price-only features, all causal and scale-free (no raw price levels)."""
    log_close = np.log(close)
    features = pd.DataFrame(index=close.index)
    features["ret_1"] = 100.0 * log_close.diff(1)
    features["ret_5"] = 100.0 * log_close.diff(5)
    features["ret_10"] = 100.0 * log_close.diff(10)
    features["rsi_14"] = _rsi(close, 14)

    # MACD in percent of close so Bitcoin at $300 and at $100k are comparable.
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    features["macd"] = 100.0 * macd / close
    features["macd_signal"] = 100.0 * signal / close
    features["macd_hist"] = 100.0 * (macd - signal) / close

    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    features["bb_width"] = 4.0 * sd20 / ma20  # (upper - lower) / middle, 2-std bands

    features["vol_5"] = features["ret_1"].rolling(5).std()
    features["vol_20"] = features["ret_1"].rolling(20).std()
    return features


def build_dataset(prices: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Features at day t, target y_t = 100*log(C_{t+h}/C_t), target_date = date of row t+h,
    and r1_t = 100*log(C_{t+1}/C_t) for daily P&L booking.

    The target and target_date use the SAME row shift, so they can never disagree.
    Rows with an undefined feature (warm-up) or target (last h days) are dropped.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be >= 1")
    close = prices["Close"]
    f = build_features(close)
    lc = np.log(close)
    f[TARGET_COL] = 100.0 * (lc.shift(-h) - lc)
    f["target_date"] = pd.Series(close.index, index=close.index).shift(-h)
    f[R1_COL] = 100.0 * (lc.shift(-1) - lc)     # defined wherever the target is (h >= 1)

    valid = f[FEATURE_COLS + [TARGET_COL]].notna().all(axis=1)
    out = f.loc[valid, FEATURE_COLS + [TARGET_COL, "target_date", R1_COL]]

    # The kept rows must be one contiguous block (NaNs only at head and tail).
    pos = close.index.get_indexer(out.index)
    if len(pos) and not np.all(np.diff(pos) == 1):
        raise ValueError("NaN values found inside the series; clean the prices first.")
    if not np.isfinite(out[FEATURE_COLS + [TARGET_COL, R1_COL]].to_numpy()).all():
        raise ValueError("Non-finite values in features or target.")
    return out


def make_windows(values: np.ndarray, window: int) -> np.ndarray:
    """Sliding windows. Output[n] = values[n : n+window]; shape (T-window+1, window, F).

    The window for the sample whose origin is row i = n + window - 1 ends at row i.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    w = sliding_window_view(values, window_shape=window, axis=0)  # (T-window+1, F, window)
    return np.ascontiguousarray(w.transpose(0, 2, 1)).astype(np.float32)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_check(args: argparse.Namespace) -> None:
    prices, notes = load_prices(args.asset, cache_dir=args.cache_dir, refresh=args.refresh)
    print(format_report(quality_report(prices, notes)))
    ds = build_dataset(prices, horizon=args.horizon)
    print("\nDATASET")
    print("=" * 60)
    print(f"rows after feature warm-up      : {len(ds)}")
    print(f"first / last origin date        : {ds.index[0].date()} / {ds.index[-1].date()}")
    print(f"forecast horizon                : {args.horizon} row(s)")
    print(f"features                        : {', '.join(FEATURE_COLS)}")
    print(ds[FEATURE_COLS + [TARGET_COL]].describe().T[["mean", "std", "min", "max"]].round(3))


def main() -> None:
    p = argparse.ArgumentParser(description="UQ-Trade data tools")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="download/load an asset and print the data-quality report")
    c.add_argument("--asset", choices=list(ASSETS), required=True)
    c.add_argument("--cache-dir", default="data")
    c.add_argument("--refresh", action="store_true", help="re-download even if cached")
    c.add_argument("--horizon", type=int, default=HORIZON, help="forecast horizon in rows")
    c.set_defaults(func=_cmd_check)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
