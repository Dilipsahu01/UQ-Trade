"""Leakage and correctness tests for Steps 1-3. All run offline on synthetic data.

Horizon-aware: expectations are written in terms of data.HORIZON, so the suite
stays valid whatever forecast horizon is configured. A few tests also run at
h = 1 and h = 5 explicitly so both settings are always covered.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import (
    FEATURE_COLS, HORIZON, R1_COL, TARGET_COL, build_dataset, clean_prices, make_windows,
    quality_report,
)
from src.splits import (
    BLOCK_NAMES, SplitConfig, assign_blocks, build_fold, fold_summary,
    make_folds, make_folds_for_dataset,
)

NIFTY_INDEX = pd.bdate_range("2010-01-01", "2026-12-10")      # weekdays: ~252 rows/year
BTC_INDEX = pd.date_range("2015-01-01", "2026-12-10", freq="D")  # 365 rows/year


def make_prices(index, seed=0, zero_vol_share=0.4):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(index))))
    vol = rng.integers(1_000, 100_000, len(index)).astype(float)
    vol[: int(zero_vol_share * len(index))] = 0.0
    return pd.DataFrame({"Open": close * 0.999, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": vol}, index=index)


@pytest.fixture(scope="module")
def nifty_ds():
    return build_dataset(make_prices(NIFTY_INDEX, seed=1))


@pytest.fixture(scope="module")
def btc_ds():
    return build_dataset(make_prices(BTC_INDEX, seed=2))


# ----------------------------- Step 1 / 2 ---------------------------------
def test_clean_prices_removes_duplicates_bad_close_and_today():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    raw = pd.DataFrame({"Open": 1.0, "High": 2.0, "Low": 0.5, "Close": [1.0, 1.0, 1.1, np.nan, 1.2, 1.3],
                        "Volume": 10.0}, index=idx)
    df, notes = clean_prices(raw, today="2024-01-05")
    assert notes["n_duplicate_dates_removed"] == 1
    assert notes["n_bad_close_rows_removed"] == 1
    assert notes["n_incomplete_rows_dropped"] == 1
    assert df.index.is_monotonic_increasing and not df.index.has_duplicates
    assert df["Close"].notna().all() and df.index.max() < pd.Timestamp("2024-01-05")


def test_clean_prices_flattens_multiindex_and_timezone():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="Asia/Kolkata")
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Volume"], ["^NSEI"]])
    raw = pd.DataFrame(np.ones((5, 5)), index=idx, columns=cols)
    df, _ = clean_prices(raw, drop_incomplete_today=False)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert df.index.tz is None


def test_quality_report_zero_volume_rate():
    prices = make_prices(NIFTY_INDEX, zero_vol_share=0.4)
    r = quality_report(prices)
    assert r["volume_zero_rate"] == pytest.approx(0.4, abs=0.001)
    assert r["n_ohlc_inconsistent"] == 0
    assert 2010 in r["volume_zero_rate_by_year"]


def test_target_alignment(nifty_ds):
    prices = make_prices(NIFTY_INDEX, seed=1)
    ds = nifty_ds
    t = ds.index[100]
    pos = prices.index.get_loc(t)
    expected = 100 * np.log(prices["Close"].iloc[pos + HORIZON] / prices["Close"].iloc[pos])
    assert ds.loc[t, TARGET_COL] == pytest.approx(expected)
    assert ds.loc[t, "target_date"] == prices.index[pos + HORIZON]


@pytest.mark.parametrize("h", [1, 5])
def test_target_alignment_any_horizon(h):
    prices = make_prices(NIFTY_INDEX, seed=1)
    ds = build_dataset(prices, horizon=h)
    close = prices["Close"].to_numpy()
    pos = prices.index.get_indexer(ds.index)
    np.testing.assert_allclose(ds[TARGET_COL], 100 * np.log(close[pos + h] / close[pos]))
    assert (pd.DatetimeIndex(ds["target_date"]) == prices.index[pos + h]).all()
    # the dataset ends exactly h rows before the last price (no partial labels)
    assert pos[-1] == len(prices) - 1 - h


@pytest.mark.parametrize("h", [1, 5])
def test_r1_is_one_day_return_and_not_a_feature(h):
    prices = make_prices(BTC_INDEX, seed=2)
    ds = build_dataset(prices, horizon=h)
    assert R1_COL not in FEATURE_COLS                  # future info at origin t: never an input
    close = prices["Close"].to_numpy()
    pos = prices.index.get_indexer(ds.index)
    np.testing.assert_allclose(ds[R1_COL], 100 * np.log(close[pos + 1] / close[pos]))
    # h consecutive 1-day returns add up to the h-day target
    fwd = ds[R1_COL].rolling(h).sum().shift(-(h - 1))
    ok = fwd.notna()
    np.testing.assert_allclose(ds.loc[ok, TARGET_COL], fwd[ok], atol=1e-9)


def test_features_are_causal():
    """Rewrite every price AFTER day T. Features up to T must not change.

    (Truncating the data instead would hide forward-looking features, because
    the rows near the cut are dropped as NaN.)
    """
    prices = make_prices(NIFTY_INDEX, seed=3)
    base = build_dataset(prices)
    T = prices.index[2000]
    changed = prices.copy()
    future = np.asarray(changed.index > T)
    rng = np.random.default_rng(0)
    cols = ["Open", "High", "Low", "Close"]
    changed.loc[future, cols] = changed.loc[future, cols].to_numpy() * rng.uniform(0.5, 2.0, (future.sum(), 1))
    other = build_dataset(changed)

    upto = base.index[base.index <= T]
    pd.testing.assert_frame_equal(base.loc[upto, FEATURE_COLS], other.loc[upto, FEATURE_COLS],
                                  check_exact=False, rtol=1e-10)
    # A label may only stay fixed if it is fully known by T, i.e. its target date is <= T.
    # (For h > 1 the labels of the last h-1 origins before T use prices after T.)
    known = base.index[pd.DatetimeIndex(base["target_date"]) <= T]
    assert np.allclose(base.loc[known, TARGET_COL], other.loc[known, TARGET_COL])
    # The label at T is the return T -> T+h, so it MUST react to the rewrite (sanity check)
    assert not np.isclose(base.loc[T, TARGET_COL], other.loc[T, TARGET_COL])


def test_features_do_not_depend_on_price_level():
    """Scaling all prices by a constant must leave every feature unchanged."""
    prices = make_prices(BTC_INDEX, seed=4)
    a = build_dataset(prices)
    b = build_dataset(prices.assign(Open=prices.Open * 500, High=prices.High * 500,
                                    Low=prices.Low * 500, Close=prices.Close * 500))
    pd.testing.assert_frame_equal(a[FEATURE_COLS], b[FEATURE_COLS], check_exact=False, rtol=1e-8)


def test_make_windows_content():
    v = np.arange(40, dtype=float).reshape(20, 2)
    w = make_windows(v, 5)
    assert w.shape == (16, 5, 2)
    assert np.array_equal(w[3], v[3:8])


# ------------------------------ Step 3 ------------------------------------
def test_fold_counts_match_expectation(nifty_ds, btc_ds):
    nf = make_folds_for_dataset(nifty_ds)
    bf = make_folds_for_dataset(btc_ds)
    print(f"nifty folds={len(nf)}  btc folds={len(bf)}")
    assert len(nf) >= 19
    assert len(bf) >= 9


def test_block_edges_ordered_and_tile(btc_ds):
    folds = make_folds_for_dataset(btc_ds)
    for f in folds:
        assert f.t0 < f.t1 < f.t2 < f.t3 < f.t4
    for a, b in zip(folds[:-1], folds[1:]):
        assert b.t0 == a.t0                  # expanding window: same start
        assert b.t3 == a.t4                  # Test blocks tile without overlap


def test_calendar_spans_equal_across_assets(nifty_ds, btc_ds):
    """Both assets use the same calendar lengths even though row counts differ."""
    nf, bf = make_folds_for_dataset(nifty_ds)[0], make_folds_for_dataset(btc_ds)[0]
    for f in (nf, bf):
        assert f.t3 - f.t2 >= pd.Timedelta(days=364) and f.t3 - f.t2 <= pd.Timedelta(days=366)
        assert pd.Timedelta(days=180) <= f.t2 - f.t1 <= pd.Timedelta(days=184)
    # More rows per Val-B block for BTC than for Nifty
    ns, bs = fold_summary(nifty_ds, [nf]), fold_summary(btc_ds, [bf])
    assert bs.loc[0, "n_val_b"] > ns.loc[0, "n_val_b"]
    # the last HORIZON origins of Val-B are purged
    assert 246 - HORIZON <= ns.loc[0, "n_val_b"] <= 262
    assert 361 - HORIZON <= bs.loc[0, "n_val_b"] <= 366


def test_blocks_disjoint_and_labels_do_not_leak(nifty_ds):
    folds = make_folds_for_dataset(nifty_ds)
    window = 30
    origin = nifty_ds.index[window - 1:]
    td = pd.DatetimeIndex(nifty_ds["target_date"].iloc[window - 1:])
    for f in folds[:4] + folds[-2:]:
        codes = assign_blocks(origin, td, f)
        for b in range(3):                          # train, val_a, val_b
            sel = codes == b
            assert sel.any()
            assert td[sel].max() < f.edges[b + 1]   # label stays inside its own block
            assert origin[sel].min() >= f.edges[b]
        # Strict ordering between blocks
        for b in range(3):
            assert origin[codes == b].max() < origin[codes == b + 1].min()
        # Exactly the last HORIZON origins of each of the first three blocks are purged
        in_block = lambda b: np.asarray((origin >= f.edges[b]) & (origin < f.edges[b + 1]))
        for b in range(3):
            purged = in_block(b) & (codes == -1)
            assert purged.sum() == HORIZON
        assert not (in_block(3) & (codes == -1)).any()   # Test is never purged


def test_scaler_uses_train_only(nifty_ds):
    f = make_folds_for_dataset(nifty_ds)[2]
    a = build_fold(nifty_ds, f)
    tampered = nifty_ds.copy()
    later = tampered.index >= f.t1
    tampered.loc[later, FEATURE_COLS] = tampered.loc[later, FEATURE_COLS] * 1000 + 7
    b = build_fold(tampered, f)
    assert np.allclose(a.mean, b.mean) and np.allclose(a.std, b.std)
    assert np.allclose(a.X["train"], b.X["train"], atol=1e-5)
    # ...and the later blocks really did change, so the check is meaningful
    assert not np.allclose(a.X["test"], b.X["test"])


def test_train_features_have_zero_mean_unit_std(nifty_ds):
    fd = build_fold(nifty_ds, make_folds_for_dataset(nifty_ds)[0])
    # last row of each window is the origin row; compare over train origins
    last = fd.X["train"][:, -1, :]
    assert np.allclose(last.mean(axis=0), 0, atol=0.15)
    assert np.allclose(last.std(axis=0), 1, atol=0.15)


def test_window_may_look_back_into_previous_block_but_is_causal(nifty_ds):
    window = 30
    f = make_folds_for_dataset(nifty_ds)[1]
    fd = build_fold(nifty_ds, f, window=window)
    first_val_a = fd.origin_dates["val_a"][0]
    pos = nifty_ds.index.get_loc(first_val_a)
    scaled = (nifty_ds[FEATURE_COLS].to_numpy() - fd.mean) / fd.std
    assert np.allclose(fd.X["val_a"][0], scaled[pos - window + 1: pos + 1], atol=1e-5)
    first_row_date = nifty_ds.index[pos - window + 1]
    assert first_row_date < f.t1                       # reaches back into Train rows
    assert fd.origin_dates["val_a"][0] >= f.t1         # but the sample itself is Val-A
    # label of every sample is the return after its own origin date
    assert (fd.target_dates["val_a"] > fd.origin_dates["val_a"]).all()


def test_shapes_and_no_nans(btc_ds):
    fd = build_fold(btc_ds, make_folds_for_dataset(btc_ds)[0])
    for name in BLOCK_NAMES:
        assert fd.X[name].shape[1:] == (30, len(FEATURE_COLS))
        assert len(fd.X[name]) == len(fd.y[name]) == len(fd.origin_dates[name]) > 0
        assert np.isfinite(fd.X[name]).all() and np.isfinite(fd.y[name]).all()
    assert fd.n_purged == 3 * HORIZON
    assert fd.horizon == HORIZON


@pytest.mark.parametrize("h", [1, 5])
def test_purge_scales_with_horizon(h):
    ds = build_dataset(make_prices(BTC_INDEX, seed=2), horizon=h)
    fd = build_fold(ds, make_folds_for_dataset(ds)[0])
    assert fd.horizon == h
    assert fd.n_purged == 3 * h                        # last h origins of Train, Val-A, Val-B
    for name in BLOCK_NAMES[:3]:
        assert (fd.target_dates[name] < fd.fold.bounds(name)[1]).all()
        assert np.isfinite(fd.r1[name]).all()


def test_partial_last_fold_rules():
    od = pd.date_range("2015-01-01", "2026-12-09", freq="D")
    with_partial = make_folds(od, SplitConfig())
    without = make_folds(od, SplitConfig(allow_partial_last=False))
    assert len(with_partial) == len(without) + 1
    last = with_partial[-1]
    assert last.partial and last.t4 == od[-1] + pd.Timedelta(days=1)
    assert all(not f.partial for f in without)
    # A partial Test block with too few samples is rejected
    short = pd.date_range("2015-01-01", "2022-01-30", freq="D")   # only ~30 days of a new Test block
    assert all(not f.partial for f in make_folds(short, SplitConfig()))
