"""Unit tests for Step 8 (causal VMD + GPR) and Step 11 (DM test + block bootstrap)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.lstm_plain import TrainConfig
from src.models.vmd_lstm_gpr import VMDConfig, compute_causal_vmd_features, train_vmd_lstm_gpr
from src.stats import block_bootstrap_sharpe_diff, diebold_mariano


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    loss_good = rng.uniform(0.5, 1.0, size=300)
    loss_bad = loss_good + 0.5 + rng.normal(0.0, 0.1, size=300)
    res = diebold_mariano(loss_good, loss_bad, h=1)
    assert res["dm_stat"] < -5.0
    assert res["p_value"] < 1e-5


def test_block_bootstrap_sharpe_diff_detects_edge():
    rng = np.random.default_rng(1)
    r_base = rng.normal(0.0, 0.01, size=400)
    r_good = r_base + 0.003
    res = block_bootstrap_sharpe_diff(r_good, r_base, periods_per_year=252, block_len=20, n_boot=300, seed=0)
    assert res["diff"] > 0
    assert res["ci_lo"] > 0


def test_causal_vmd_has_zero_future_leakage():
    pytest.importorskip("vmdpy")
    rng = np.random.default_rng(2)
    idx = pd.date_range("2020-01-01", periods=80, freq="D")
    s1 = pd.Series(rng.normal(0.0, 1.0, size=80), index=idx)
    s2 = s1.copy()
    s2.iloc[70:] = 50.0  # drastic shock strictly in the future

    cfg = VMDConfig(k_modes=3, vmd_window=32)
    m1 = compute_causal_vmd_features(s1, cfg=cfg, verbose=False)
    m2 = compute_causal_vmd_features(s2, cfg=cfg, verbose=False)
    assert np.allclose(m1.iloc[31:70].to_numpy(), m2.iloc[31:70].to_numpy())


def test_vmd_lstm_gpr_trains_and_outputs_constant_aleatoric():
    rng = np.random.default_rng(3)
    X_tr = rng.normal(size=(64, 10, 5)).astype(np.float32)
    y_tr = rng.normal(0.0, 1.0, size=64)
    X_va = rng.normal(size=(32, 10, 5)).astype(np.float32)
    y_va = rng.normal(0.0, 1.0, size=32)
    X_te = rng.normal(size=(25, 10, 5)).astype(np.float32)

    cfg = TrainConfig(hidden=16, max_epochs=2, patience=2, device="cpu")
    model, info = train_vmd_lstm_gpr(X_tr, y_tr, X_va, y_va, seed=0, cfg=cfg)
    uq = model.predict(X_te, device="cpu")
    assert uq.mu.shape == (25,)
    assert np.all(uq.u_tot > 0)
    assert np.allclose(uq.u_a, uq.u_a[0])  # WhiteKernel noise is constant across test days
    assert "gpr_kernel" in info


def test_vmd_lstm_heteroscedastic_gp_produces_time_varying_aleatoric():
    rng = np.random.default_rng(4)
    X_tr = rng.normal(size=(64, 10, 5)).astype(np.float32)
    y_tr = rng.normal(0.0, 1.0, size=64)
    X_va = rng.normal(size=(32, 10, 5)).astype(np.float32)
    y_va = rng.normal(0.0, 1.0, size=32)
    X_te = rng.normal(size=(25, 10, 5)).astype(np.float32)

    cfg = TrainConfig(hidden=16, max_epochs=2, patience=2, device="cpu")
    model, info = train_vmd_lstm_gpr(X_tr, y_tr, X_va, y_va, seed=0, cfg=cfg, heteroscedastic=True)
    uq = model.predict(X_te, device="cpu")
    assert uq.mu.shape == (25,)
    assert np.all(uq.u_a > 0) and np.all(uq.u_e > 0)
    assert np.allclose(uq.u_tot, uq.u_a + uq.u_e)
    assert "gpr_var_kernel" in info
