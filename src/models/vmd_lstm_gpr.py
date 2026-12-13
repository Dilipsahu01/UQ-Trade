"""Step 8: Architecture B — Causal Rolling VMD -> LSTM -> GPR (fitted on Val-A)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from .lstm_plain import PlainLSTM, TrainConfig, predict_plain_lstm, train_plain_lstm
from .mean_var_lstm import UQPrediction


@dataclass(frozen=True)
class VMDConfig:
    k_modes: int = 5
    vmd_window: int = 256      # must be even for vmdpy
    alpha: float = 2000.0      # bandwidth constraint
    tau: float = 0.0           # noise-tolerance (dual ascent)
    dc: int = 0
    init: int = 1
    tol: float = 1e-7


def vmd_mode_cols(k_modes: int) -> list[str]:
    return [f"vmd_{k}" for k in range(k_modes)]


def _vmd_last_step(signal: np.ndarray, cfg: VMDConfig) -> np.ndarray:
    """Run VMD on a 1D window and return the K mode values at the final (causal) timestamp."""
    from vmdpy import VMD

    sig = np.asarray(signal, dtype=np.float64)
    if len(sig) % 2 == 1:
        sig = sig[1:]  # vmdpy requires even length
    if np.std(sig) < 1e-12:
        return np.zeros(cfg.k_modes, dtype=np.float64)

    modes_matrix, _, _ = VMD(sig, cfg.alpha, cfg.tau, cfg.k_modes, cfg.dc, cfg.init, cfg.tol)
    # modes_matrix has shape (K, len(sig)); take only the last point (timestamp t)
    return np.asarray(modes_matrix[:, -1], dtype=np.float64)


def compute_causal_vmd_features(
    ret_1: pd.Series,
    cfg: VMDConfig = VMDConfig(),
    cache_path: str | Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute strictly causal rolling VMD modes on 1-day log returns.

    For row t, VMD runs ONLY on ret_1[t - vmd_window + 1 : t + 1].
    Rows before vmd_window - 1 are NaN and should be dropped before windowing.
    """
    if cfg.vmd_window % 2 != 0:
        raise ValueError("vmd_window must be even for vmdpy.")

    cols = vmd_mode_cols(cfg.k_modes)
    if cache_path is not None and Path(cache_path).exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if list(cached.columns) == cols and cached.index.equals(ret_1.index):
            return cached

    vals = ret_1.to_numpy(dtype=np.float64)
    n_rows = len(vals)
    modes = np.full((n_rows, cfg.k_modes), np.nan, dtype=np.float64)

    window_len = cfg.vmd_window
    for idx in range(window_len - 1, n_rows):
        window_slice = vals[idx - window_len + 1 : idx + 1]
        if np.all(np.isfinite(window_slice)):
            modes[idx] = _vmd_last_step(window_slice, cfg)
        if verbose and (idx - window_len + 1) % 500 == 0:
            print(f"  [causal VMD] {idx - window_len + 1}/{n_rows - window_len + 1} steps", flush=True)

    df_modes = pd.DataFrame(modes, index=ret_1.index, columns=cols)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df_modes.to_csv(cache_path)
    return df_modes


def attach_causal_vmd(
    dataset: pd.DataFrame,
    prices: pd.DataFrame,
    asset: str,
    cfg: VMDConfig = VMDConfig(),
    cache_dir: str | Path = "data",
) -> pd.DataFrame:
    """Attach causal VMD modes (computed on full ret_1 series) to `dataset`, dropping warm-up."""
    lc = np.log(prices["Close"])
    ret_1_full = 100.0 * lc.diff(1)
    cpath = Path(cache_dir) / f"vmd_{asset}_K{cfg.k_modes}_W{cfg.vmd_window}.csv"
    vmd_df = compute_causal_vmd_features(ret_1_full, cfg=cfg, cache_path=cpath)
    merged = dataset.join(vmd_df, how="inner")
    merged = merged.dropna(subset=vmd_mode_cols(cfg.k_modes))
    return merged


class VMDLSTMGPR:
    """LSTM point predictor (Train, early-stop Val-A) + GPR (fitted strictly on Val-A)."""

    def __init__(
        self,
        lstm: PlainLSTM,
        gpr: GaussianProcessRegressor,
        y_std_scale: float,
        gpr_var: GaussianProcessRegressor | None = None,
    ):
        self.lstm = lstm
        self.gpr = gpr
        self.y_std_scale = y_std_scale
        self.gpr_var = gpr_var

    def predict(self, X: np.ndarray, batch_size: int = 256, device: str | None = None) -> UQPrediction:
        lstm_pred = predict_plain_lstm(self.lstm, X, batch_size=batch_size, device=device)
        x_in = lstm_pred.reshape(-1, 1)

        if self.gpr_var is not None:
            # Most-Likely Heteroscedastic GP: gpr models mean + epistemic std; gpr_var models log(u_a)
            mu, std_e = self.gpr.predict(x_in, return_std=True)
            u_e = np.maximum(std_e ** 2, 1e-12)
            log_ua = np.clip(self.gpr_var.predict(x_in), -18.0, 10.0)
            u_a = np.maximum(np.exp(log_ua), 1e-8)
            u_tot = u_a + u_e
        else:
            mu, std = self.gpr.predict(x_in, return_std=True)
            u_tot = np.maximum(std ** 2, 1e-12)
            # WhiteKernel noise is constant across days; rescale if normalize_y=True
            noise_norm = float(self.gpr.kernel_.k2.noise_level)
            u_a_const = noise_norm * (self.y_std_scale ** 2)
            u_a = np.full_like(u_tot, min(u_a_const, float(u_tot.min())))
            u_e = np.maximum(u_tot - u_a, 0.0)

        return UQPrediction(
            mu=mu.astype(np.float64),
            u_a=u_a.astype(np.float64),
            u_e=u_e.astype(np.float64),
            u_tot=u_tot.astype(np.float64),
        )


def train_vmd_lstm_gpr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val_a: np.ndarray,
    y_val_a: np.ndarray,
    seed: int = 0,
    cfg: TrainConfig = TrainConfig(),
    heteroscedastic: bool = False,
) -> tuple[VMDLSTMGPR, dict]:
    """Train LSTM on Train (early-stop Val-A), then fit GPR on Val-A.

    When `heteroscedastic=True`, fits a two-stage Most-Likely Heteroscedastic GP (MLHGP)
    so aleatoric variance `u_a` varies by day and Architecture B can join RQ4 / S3.
    """
    lstm, info = train_plain_lstm(X_train, y_train, X_val_a, y_val_a, seed=seed, cfg=cfg)
    pred_va = predict_plain_lstm(lstm, X_val_a, device=cfg.device)
    x_va_gp = pred_va.reshape(-1, 1)

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(
        noise_level=1.0, noise_level_bounds=(1e-5, 1e3)
    )
    gpr = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=seed,
    )
    gpr.fit(x_va_gp, y_val_a)
    y_std = float(np.std(y_val_a, ddof=0))
    if y_std == 0.0:
        y_std = 1.0

    gpr_var = None
    if heteroscedastic:
        # Stage 2: fit GP on log squared residuals to estimate input-dependent noise variance
        mu_init = gpr.predict(x_va_gp)
        log_r2 = np.log(np.maximum((y_val_a - mu_init) ** 2, 1e-6))
        var_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3)
        ) + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-4, 1e2))
        gpr_var = GaussianProcessRegressor(
            kernel=var_kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=seed,
        )
        gpr_var.fit(x_va_gp, log_r2)

        # Stage 3: refit mean GP with heteroscedastic per-point noise alpha_i = u_a(x_i)
        alpha_va = np.clip(np.exp(np.clip(gpr_var.predict(x_va_gp), -18.0, 10.0)), 1e-6, 1e4)
        mean_kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3))
        gpr = GaussianProcessRegressor(
            kernel=mean_kernel,
            alpha=alpha_va,
            normalize_y=False,
            n_restarts_optimizer=2,
            random_state=seed,
        )
        gpr.fit(x_va_gp, y_val_a)
        info["gpr_var_kernel"] = str(gpr_var.kernel_)

    info["gpr_kernel"] = str(gpr.kernel_)
    return VMDLSTMGPR(lstm, gpr, y_std, gpr_var=gpr_var), info
