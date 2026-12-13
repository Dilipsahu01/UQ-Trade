"""Unit tests for Steps 4-7 (Plain LSTM, MeanVarLSTM A1/A2, uncertainty, backtest)."""
from __future__ import annotations

import numpy as np
import pytest

from src.backtest import (
    causal_percentile_rank,
    fit_exposure_scalar,
    rq4_quadrant_diagnostics,
    run_backtest,
    weights_s0,
    weights_s1,
    weights_s2_raw,
    weights_s3_raw,
)
from src.models.lstm_plain import TrainConfig, predict_plain_lstm, train_plain_lstm
from src.models.mean_var_lstm import (
    decompose_mixture,
    predict_deep_ensemble,
    predict_mc_dropout,
    train_deep_ensemble,
    train_mean_var_lstm,
)
from src.uncertainty import (
    evaluate_uq,
    fit_coverage_multiplier,
    fit_nll_scale,
    gaussian_nll,
    interval_metrics,
)


def _toy_data(n_train=96, n_val=32, n_test=40, window=10, n_feat=4, seed=42):
    rng = np.random.default_rng(seed)
    X_tr = rng.normal(size=(n_train, window, n_feat)).astype(np.float32)
    y_tr = rng.normal(0.0, 1.0, size=n_train)
    X_va = rng.normal(size=(n_val, window, n_feat)).astype(np.float32)
    y_va = rng.normal(0.0, 1.0, size=n_val)
    X_te = rng.normal(size=(n_test, window, n_feat)).astype(np.float32)
    y_te = rng.normal(0.0, 1.0, size=n_test)
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def test_plain_lstm_trains_and_predicts_shape():
    X_tr, y_tr, X_va, y_va, X_te, _ = _toy_data()
    cfg = TrainConfig(hidden=16, max_epochs=3, patience=2, device="cpu")
    model, info = train_plain_lstm(X_tr, y_tr, X_va, y_va, seed=0, cfg=cfg)
    preds = predict_plain_lstm(model, X_te, device="cpu")
    assert preds.shape == (len(X_te),)
    assert np.all(np.isfinite(preds))
    assert info["best_epoch"] >= 1


def test_mc_dropout_produces_nonzero_epistemic_variance():
    X_tr, y_tr, X_va, y_va, X_te, _ = _toy_data()
    cfg = TrainConfig(hidden=16, max_epochs=3, patience=2, device="cpu")
    model, _ = train_mean_var_lstm(X_tr, y_tr, X_va, y_va, seed=0, cfg=cfg)
    uq = predict_mc_dropout(model, X_te, n_passes=20, seed=7, device="cpu")
    assert uq.mu.shape == (len(X_te),)
    assert np.all(uq.u_a > 0)
    assert np.all(uq.u_e > 0)
    assert np.allclose(uq.u_tot, uq.u_a + uq.u_e)


def test_deep_ensemble_decomposition_identity():
    X_tr, y_tr, X_va, y_va, X_te, _ = _toy_data()
    cfg = TrainConfig(hidden=16, max_epochs=2, patience=2, device="cpu")
    models, logs = train_deep_ensemble(X_tr, y_tr, X_va, y_va, seeds=(0, 1, 2), cfg=cfg)
    assert len(models) == 3 and len(logs) == 3
    uq = predict_deep_ensemble(models, X_te, device="cpu")
    assert np.all(uq.u_a > 0)
    assert np.all(uq.u_e > 0)
    assert np.allclose(uq.u_tot, uq.u_a + uq.u_e)


def test_decompose_mixture_exact_math():
    mu_s = np.array([[1.0, 2.0], [3.0, 4.0]])
    var_s = np.array([[0.5, 1.5], [1.5, 2.5]])
    uq = decompose_mixture(mu_s, var_s)
    assert np.allclose(uq.mu, [2.0, 3.0])
    assert np.allclose(uq.u_a, [1.0, 2.0])
    assert np.allclose(uq.u_e, [1.0, 1.0])
    assert np.allclose(uq.u_tot, [2.0, 3.0])


def test_recalibration_hits_target_coverage_on_val_b():
    rng = np.random.default_rng(0)
    y = rng.normal(0.0, 2.0, size=1000)
    mu = np.zeros_like(y)
    std = np.ones_like(y)  # under-dispersed by 2x
    c = fit_coverage_multiplier(y, mu, std, level=0.95)
    assert 1.8 < c < 2.2
    cal = interval_metrics(y, mu, c * std, level=0.95)
    assert abs(cal["picp"] - 0.95) < 0.01

    c_nll = fit_nll_scale(y, mu, std)
    assert gaussian_nll(y, mu, (c_nll * std) ** 2) <= gaussian_nll(y, mu, std ** 2)
    rep = evaluate_uq(y, mu, std ** 2, c_cov=c, c_nll=c_nll)
    assert "picp_cal" in rep and "nll_cal" in rep


def test_causal_percentile_rank_has_no_future_leakage():
    rng = np.random.default_rng(1)
    v = rng.uniform(0, 10, size=100)
    q1 = causal_percentile_rank(v, lookback=30)
    v_mod = v.copy()
    v_mod[60:] = 9999.0
    q2 = causal_percentile_rank(v_mod, lookback=30)
    assert np.allclose(q1[:60], q2[:60])


def test_backtest_costs_delay_and_exposure_matching():
    y = np.array([1.0, -1.0, 2.0, 0.5, -0.5])
    w = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
    bt0 = run_backtest(y, w, periods_per_year=252, cost_rate=0.0)
    bt1 = run_backtest(y, w, periods_per_year=252, cost_rate=0.001)
    assert bt1["cum_return"] < bt0["cum_return"]
    assert bt1["n_trades"] == 3  # 0->1, 1->0, 0->1

    bt_delay = run_backtest(y, w, periods_per_year=252, cost_rate=0.0, delay_days=1)
    assert bt_delay["net_returns"][0] == 0.0

    # Exposure matching
    s0 = weights_s0(np.array([1.0, -1.0, 1.0, 1.0]))
    s2 = weights_s2_raw(np.array([1.0, -1.0, 1.0, 1.0]), np.array([1.0, 2.0, 4.0, 1.0]), lookback=3)
    k = fit_exposure_scalar(s0, s2)
    assert np.isclose(np.mean(np.abs(k * s2)), np.mean(np.abs(s0)))


def test_s1_s3_and_rq4_quadrants():
    rng = np.random.default_rng(3)
    n = 120
    y = rng.normal(0.0, 1.0, size=n)
    mu = rng.normal(0.0, 0.5, size=n)
    u_e = rng.uniform(0.1, 1.0, size=n)
    u_a = rng.uniform(0.1, 1.0, size=n)
    w1 = weights_s1(mu, u_e + u_a, alpha=0.55, long_short=False)
    w3 = weights_s3_raw(mu, u_e, u_a, tau_e=0.7, lookback=30, long_short=False)
    w3_ale = weights_s3_raw(mu, u_e, u_a, tau_e=0.7, lookback=30, long_short=False, gate="aleatoric")
    assert np.all((w1 == 0.0) | (w1 == 1.0))
    assert np.all(w3 >= 0.0)
    assert np.all(w3_ale >= 0.0)
    assert not np.allclose(w3, w3_ale)

    q_e = causal_percentile_rank(u_e, lookback=30)
    q_a = causal_percentile_rank(u_a, lookback=30)
    df_q, corr = rq4_quadrant_diagnostics(y, mu, u_e, u_a, q_e, q_a, periods_per_year=252)
    assert len(df_q) == 4
    assert int(df_q["n_days"].sum()) == n
    assert -1.0 <= corr["pearson_rho"] <= 1.0
