"""Step 12: Walk-forward experiment runner generating Tables T1-T5 and Figures F1-F4.

Examples
--------
    # Fast smoke test (2 folds, 2 seeds, 3 epochs, skip VMD)
    python -m src.run_experiments --asset nifty50 --quick --skip-vmd

    # Full Long/Flat run (primary)
    python -m src.run_experiments --asset nifty50
    python -m src.run_experiments --asset btc

    # Full Long/Short run (secondary ablation)
    python -m src.run_experiments --asset nifty50 --long-short
    python -m src.run_experiments --asset btc --long-short
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import (
    causal_percentile_rank,
    fit_exposure_scalar,
    rq4_quadrant_diagnostics,
    run_backtest,
    weights_s0,
    weights_s1,
    weights_s2_raw,
    weights_s3_raw,
)
from .data import ASSETS, FEATURE_COLS, build_dataset, load_prices
from .models.lstm_plain import TrainConfig, predict_plain_lstm, train_plain_lstm
from .models.mean_var_lstm import (
    UQPrediction,
    predict_deep_ensemble,
    predict_mc_dropout,
    train_deep_ensemble,
)
from .models.vmd_lstm_gpr import VMDConfig, attach_causal_vmd, train_vmd_lstm_gpr, vmd_mode_cols
from .splits import build_fold, make_folds_for_dataset
from .stats import block_bootstrap_sharpe_diff, diebold_mariano
from .uncertainty import (
    calibration_curve,
    evaluate_uq,
    fit_coverage_multiplier,
    fit_nll_scale,
    point_metrics,
)

VAL_B_WARMUP = 60
ALPHA_GRID = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.65)
TAU_E_GRID = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def _tune_s1_alpha(
    r1_vb: np.ndarray,
    y_vb: np.ndarray,
    mu_vb: np.ndarray,
    u_tot_vb: np.ndarray,
    periods: int,
    long_short: bool,
    cost_rate: float,
    horizon: int = 1,
) -> float:
    best_alpha, best_sh = ALPHA_GRID[0], -1e9
    r1_eval = r1_vb[VAL_B_WARMUP:]
    y_eval = y_vb[VAL_B_WARMUP:]
    for a in ALPHA_GRID:
        w = weights_s1(mu_vb, u_tot_vb, alpha=a, long_short=long_short)[VAL_B_WARMUP:]
        if np.mean(np.abs(w) > 0) < 0.05:
            continue
        sh = run_backtest(r1_eval, w, periods, cost_rate=cost_rate, horizon=horizon, y_target=y_eval)["sharpe"]
        if sh > best_sh:
            best_sh, best_alpha = sh, a
    return best_alpha


def _tune_s3_tau(
    r1_vb: np.ndarray,
    y_vb: np.ndarray,
    mu_vb: np.ndarray,
    u_e_vb: np.ndarray,
    u_a_vb: np.ndarray,
    lookback: int,
    periods: int,
    long_short: bool,
    cost_rate: float,
    horizon: int = 1,
    s3_gate: str = "epistemic",
) -> float:
    best_tau, best_sh = 0.70, -1e9
    r1_eval = r1_vb[VAL_B_WARMUP:]
    y_eval = y_vb[VAL_B_WARMUP:]
    for tau in TAU_E_GRID:
        w = weights_s3_raw(
            mu_vb, u_e_vb, u_a_vb, tau, lookback, long_short=long_short, gate=s3_gate
        )[VAL_B_WARMUP:]
        if np.mean(np.abs(w) > 0) < 0.05:
            continue
        sh = run_backtest(r1_eval, w, periods, cost_rate=cost_rate, horizon=horizon, y_target=y_eval)["sharpe"]
        if sh > best_sh:
            best_sh, best_tau = sh, tau
    return best_tau


def _eval_strategies_for_fold(
    r1_vb: np.ndarray,
    r1_te: np.ndarray,
    y_vb: np.ndarray,
    y_te: np.ndarray,
    pred_vb: UQPrediction,
    pred_te: UQPrediction,
    lookback: int,
    periods: int,
    long_short: bool,
    include_s3: bool,
    cost_rate: float = 0.001,
    horizon: int = 1,
    s3_gate: str = "epistemic",
) -> dict[str, dict]:
    """Tune on Val-B (post warm-up), build strictly causal Test weights using [Val-B, Test] buffer."""
    n_vb = len(y_vb)
    mu_cat = np.concatenate([pred_vb.mu, pred_te.mu])
    ut_cat = np.concatenate([pred_vb.u_tot, pred_te.u_tot])
    ue_cat = np.concatenate([pred_vb.u_e, pred_te.u_e])
    ua_cat = np.concatenate([pred_vb.u_a, pred_te.u_a])

    # S0: Always-trade
    w0_vb = weights_s0(pred_vb.mu, long_short=long_short)
    w0_te = weights_s0(pred_te.mu, long_short=long_short)

    # S1: Probability gate
    alpha = _tune_s1_alpha(r1_vb, y_vb, pred_vb.mu, pred_vb.u_tot, periods, long_short, cost_rate, horizon=horizon)
    w1_te = weights_s1(pred_te.mu, pred_te.u_tot, alpha=alpha, long_short=long_short)

    # S2: Total-uncertainty sizing (exposure scalar fit on Val-B post warm-up)
    w2_cat = weights_s2_raw(mu_cat, ut_cat, lookback=lookback, long_short=long_short)
    k2 = fit_exposure_scalar(w0_vb[VAL_B_WARMUP:], w2_cat[VAL_B_WARMUP:n_vb], horizon=horizon)
    w2_te = k2 * w2_cat[n_vb:]

    weights_map = {"S0": w0_te, "S1": w1_te, "S2": w2_te}
    if include_s3:
        tau_e = _tune_s3_tau(
            r1_vb, y_vb, pred_vb.mu, pred_vb.u_e, pred_vb.u_a, lookback, periods,
            long_short, cost_rate, horizon=horizon, s3_gate=s3_gate,
        )
        w3_cat = weights_s3_raw(
            mu_cat, ue_cat, ua_cat, tau_e=tau_e, lookback=lookback, long_short=long_short, gate=s3_gate
        )
        k3 = fit_exposure_scalar(w0_vb[VAL_B_WARMUP:], w3_cat[VAL_B_WARMUP:n_vb], horizon=horizon)
        weights_map["S3"] = k3 * w3_cat[n_vb:]

    out = {}
    for sname, w_te in weights_map.items():
        bt = run_backtest(r1_te, w_te, periods, cost_rate=cost_rate, horizon=horizon, y_target=y_te)
        bt["weights"] = w_te
        out[sname] = bt
    return out


def _save_figures(
    fig_dir: Path,
    asset: str,
    dates: pd.DatetimeIndex,
    y_all: np.ndarray,
    r1_all: np.ndarray,
    model_preds: dict[str, dict[str, np.ndarray]],
    equity_curves: dict[str, np.ndarray],
    periods: int,
    long_short: bool = False,
    horizon: int = 1,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    mode_lbl = "Long/Short" if long_short else "Long/Flat"

    # F1: Predictions with 95% bands on the last 180 test days
    sl = slice(-min(180, len(y_all)), None)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dates[sl], y_all[sl], color="black", lw=0.8, alpha=0.7, label="True return (%)")
    for mname, color in [
        ("A1_MC", "tab:blue"), ("A2_Ens", "tab:green"),
        ("B_VMD_GPR", "tab:orange"), ("B2_VMD_HGP", "tab:red"),
    ]:
        if mname not in model_preds:
            continue
        mu = model_preds[mname]["mu"][sl]
        std = model_preds[mname]["std_cal"][sl]
        ax.plot(dates[sl], mu, lw=1.0, color=color, label=f"{mname} mean")
        ax.fill_between(dates[sl], mu - 1.96 * std, mu + 1.96 * std, color=color, alpha=0.15)
    ax.set_title(f"F1: Test Predictions & Recalibrated 95% Bands ({asset})")
    ax.set_ylabel("Next-day log return (%)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "F1_bands.png", dpi=150)
    plt.close(fig)

    # F2: Calibration curves (raw vs recalibrated)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, title in [(axes[0], "std_raw", "Raw"), (axes[1], "std_cal", "Val-B Recalibrated")]:
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Ideal")
        for mname in ("A1_MC", "A2_Ens", "B_VMD_GPR", "B2_VMD_HGP"):
            if mname not in model_preds:
                continue
            lv, obs = calibration_curve(y_all, model_preds[mname]["mu"], model_preds[mname][key])
            ax.plot(lv, obs, marker="o", ms=3, label=mname)
        ax.set_title(f"F2: Calibration — {title} ({asset})")
        ax.set_xlabel("Nominal coverage")
        ax.set_ylabel("Observed coverage")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "F2_calibration.png", dpi=150)
    plt.close(fig)

    # F3: Directional accuracy & Sharpe vs total-uncertainty percentile cutoff
    if "A2_Ens" in model_preds:
        d = model_preds["A2_Ens"]
        taus = np.linspace(0.2, 1.0, 9)
        accs, sharpes = [], []
        for tau in taus:
            mask = d["q_tot"] <= tau
            sig = np.where(d["mu"] > 0, 1.0, -1.0 if long_short else 0.0)
            w = np.where(mask, sig, 0.0)
            accs.append(float(np.mean((d["mu"][mask] > 0) == (y_all[mask] > 0))) if mask.any() else np.nan)
            sharpes.append(run_backtest(r1_all, w, periods, cost_rate=0.001, horizon=horizon)["sharpe"])
        fig, ax1 = plt.subplots(figsize=(7.5, 4.2))
        ax1.plot(taus, accs, "o-", color="tab:blue", label="Directional Acc")
        ax1.set_xlabel("Max total-uncertainty percentile (tau)")
        ax1.set_ylabel("Directional accuracy", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(taus, sharpes, "s--", color="tab:red", label="Annualized Sharpe")
        ax2.set_ylabel(f"Sharpe ratio ({mode_lbl})", color="tab:red")
        ax1.set_title(f"F3: Accuracy & Sharpe vs Uncertainty Cutoff — A2_Ens ({asset}, {mode_lbl})")
        fig.tight_layout()
        fig.savefig(fig_dir / "F3_threshold_curve.png", dpi=150)
        plt.close(fig)

    # F4: Equity curves vs Buy-and-Hold
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    for label, eq in equity_curves.items():
        ax.plot(dates[: len(eq)], eq, lw=1.2, label=label)
    ax.set_title(f"F4: Out-of-Sample Equity Curves ({mode_lbl}, 10 bps cost) — {asset}")
    ax.set_ylabel("Growth of $1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "F4_equity_curves.png", dpi=150)
    plt.close(fig)


def run_asset(args: argparse.Namespace) -> None:
    asset = args.asset
    long_short = args.long_short
    periods = ASSETS[asset]["periods_per_year"]
    lookback = args.lookback if args.lookback is not None else periods
    suffix = "_long_short" if long_short else ""
    if args.horizon != 1:
        suffix += f"_h{args.horizon}"
    if args.heteroscedastic_gp:
        suffix += "_hgp"
    if args.s3_gate != "epistemic":
        suffix += f"_s3{args.s3_gate}"
    out_dir = Path(args.out_dir) / f"{asset}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    prices, _ = load_prices(asset, cache_dir=args.cache_dir)
    dataset = build_dataset(prices, horizon=args.horizon)
    feature_cols = list(FEATURE_COLS)
    vmd_cols: list[str] = []

    if not args.skip_vmd:
        vmd_cfg = VMDConfig(k_modes=args.vmd_k, vmd_window=args.vmd_window)
        dataset = attach_causal_vmd(dataset, prices, asset=asset, cfg=vmd_cfg, cache_dir=args.cache_dir)
        vmd_cols = vmd_mode_cols(vmd_cfg.k_modes)

    folds = make_folds_for_dataset(dataset, window=args.window)
    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    train_cfg = TrainConfig(
        hidden=32 if args.quick else 64,
        max_epochs=3 if args.quick else 100,
        patience=2 if args.quick else 15,
    )
    seeds = tuple(args.seeds[:2] if args.quick else args.seeds)
    n_mc = 20 if args.quick else 100

    t1_rows, t2_rows = [], []
    stitched_dates, stitched_y, stitched_r1 = [], [], []
    horizon = 1
    stitched: dict[str, dict[str, list]] = {}

    def _init_bucket(name: str) -> None:
        if name not in stitched:
            stitched[name] = {
                "mu": [], "u_a": [], "u_e": [], "u_tot": [],
                "std_raw": [], "std_cal": [], "q_e": [], "q_a": [], "q_tot": [],
                "ret_S0": [], "ret_S1": [], "ret_S2": [], "ret_S3": [],
                "w_S0": [], "w_S1": [], "w_S2": [], "w_S3": [],
            }

    mode_label = "Long/Short" if long_short else "Long/Flat"
    print(f"Running {asset} ({mode_label}): {len(folds)} folds, seeds={seeds}, lookback={lookback}, device={train_cfg.device}")

    for fold in folds:
        fold_data = build_fold(dataset, fold, window=args.window, feature_cols=feature_cols)
        X_tr, y_tr = fold_data.X["train"], fold_data.y["train"]
        X_va, y_va = fold_data.X["val_a"], fold_data.y["val_a"]
        X_vb, y_vb = fold_data.X["val_b"], fold_data.y["val_b"]
        X_te, y_te = fold_data.X["test"], fold_data.y["test"]
        assert fold_data.r1 is not None
        r1_vb, r1_te = fold_data.r1["val_b"], fold_data.r1["test"]
        horizon = fold_data.horizon

        stitched_dates.append(fold_data.origin_dates["test"])
        stitched_y.append(y_te)
        stitched_r1.append(r1_te)

        # 1) Plain LSTM
        plain_te_seeds = []
        for seed in seeds:
            plain_model, _ = train_plain_lstm(X_tr, y_tr, X_va, y_va, seed=seed, cfg=train_cfg)
            pred_te = predict_plain_lstm(plain_model, X_te, device=train_cfg.device)
            plain_te_seeds.append(pred_te)
            t1_rows.append({"fold": fold.index, "model": "Plain_LSTM", "seed": seed, **point_metrics(y_te, pred_te)})
        plain_mu = np.mean(plain_te_seeds, axis=0)
        _init_bucket("Plain_LSTM")
        stitched["Plain_LSTM"]["mu"].append(plain_mu)
        w0_plain = weights_s0(plain_mu, long_short=long_short)
        stitched["Plain_LSTM"]["w_S0"].append(w0_plain)
        stitched["Plain_LSTM"]["ret_S0"].append(
            run_backtest(r1_te, w0_plain, periods, horizon=horizon, y_target=y_te)["net_returns"]
        )

        # 2) Mean-Variance LSTM members -> A1 (MC-Dropout) & A2 (Deep Ensemble)
        ens_models, _ = train_deep_ensemble(X_tr, y_tr, X_va, y_va, seeds=seeds, cfg=train_cfg)

        a1_vb_list, a1_te_list = [], []
        for seed, member_model in zip(seeds, ens_models):
            mc_pred_vb = predict_mc_dropout(member_model, X_vb, n_passes=n_mc, seed=100 + seed, device=train_cfg.device)
            mc_pred_te = predict_mc_dropout(member_model, X_te, n_passes=n_mc, seed=200 + seed, device=train_cfg.device)
            a1_vb_list.append(mc_pred_vb)
            a1_te_list.append(mc_pred_te)

            c_cov = fit_coverage_multiplier(y_vb, mc_pred_vb.mu, np.sqrt(mc_pred_vb.u_tot))
            c_nll = fit_nll_scale(y_vb, mc_pred_vb.mu, np.sqrt(mc_pred_vb.u_tot))
            rep = evaluate_uq(y_te, mc_pred_te.mu, mc_pred_te.u_tot, c_cov=c_cov, c_nll=c_nll)
            t1_rows.append({"fold": fold.index, "model": "A1_MC", "seed": seed, **{k: rep[k] for k in ("rmse", "mae", "dir_acc")}})
            t2_rows.append({"fold": fold.index, "model": "A1_MC", "seed": seed, **rep})

        # Representative single-seed MC-Dropout model for trading, figures, and T4/T5
        # (T1/T2 report mean +/- std across all seeds).
        a1_vb = a1_vb_list[0]
        a1_te = a1_te_list[0]

        # A2: Deep Ensemble
        a2_vb = predict_deep_ensemble(ens_models, X_vb, device=train_cfg.device)
        a2_te = predict_deep_ensemble(ens_models, X_te, device=train_cfg.device)
        c_cov_a2 = fit_coverage_multiplier(y_vb, a2_vb.mu, np.sqrt(a2_vb.u_tot))
        c_nll_a2 = fit_nll_scale(y_vb, a2_vb.mu, np.sqrt(a2_vb.u_tot))
        rep_a2 = evaluate_uq(y_te, a2_te.mu, a2_te.u_tot, c_cov=c_cov_a2, c_nll=c_nll_a2)
        t1_rows.append({"fold": fold.index, "model": "A2_Ens", "seed": -1, **{k: rep_a2[k] for k in ("rmse", "mae", "dir_acc")}})
        t2_rows.append({"fold": fold.index, "model": "A2_Ens", "seed": -1, **rep_a2})

        uq_models_fold: list[tuple[str, UQPrediction, UQPrediction, bool]] = [
            ("A1_MC", a1_vb, a1_te, True),
            ("A2_Ens", a2_vb, a2_te, True),
        ]

        # 3) Architecture B: VMD-LSTM-GPR (standard or heteroscedastic B2)
        if not args.skip_vmd:
            b_name = "B2_VMD_HGP" if args.heteroscedastic_gp else "B_VMD_GPR"
            fold_data_vmd = build_fold(dataset, fold, window=args.window, feature_cols=feature_cols + vmd_cols)
            b_model, _ = train_vmd_lstm_gpr(
                fold_data_vmd.X["train"], fold_data_vmd.y["train"], fold_data_vmd.X["val_a"], fold_data_vmd.y["val_a"],
                seed=seeds[0], cfg=train_cfg, heteroscedastic=args.heteroscedastic_gp,
            )
            b_vb = b_model.predict(fold_data_vmd.X["val_b"], device=train_cfg.device)
            b_te = b_model.predict(fold_data_vmd.X["test"], device=train_cfg.device)
            c_cov_b = fit_coverage_multiplier(y_vb, b_vb.mu, np.sqrt(b_vb.u_tot))
            c_nll_b = fit_nll_scale(y_vb, b_vb.mu, np.sqrt(b_vb.u_tot))
            rep_b = evaluate_uq(y_te, b_te.mu, b_te.u_tot, c_cov=c_cov_b, c_nll=c_nll_b)
            t1_rows.append({"fold": fold.index, "model": b_name, "seed": seeds[0], **{k: rep_b[k] for k in ("rmse", "mae", "dir_acc")}})
            t2_rows.append({"fold": fold.index, "model": b_name, "seed": seeds[0], **rep_b})
            uq_models_fold.append((b_name, b_vb, b_te, args.heteroscedastic_gp))

        # Record stitched test arrays & run strategies S0-S3
        n_vb = len(y_vb)
        for model_name, pred_vb, pred_te, has_s3 in uq_models_fold:
            _init_bucket(model_name)
            c_cov_m = fit_coverage_multiplier(y_vb, pred_vb.mu, np.sqrt(pred_vb.u_tot))
            std_te = np.sqrt(np.maximum(pred_te.u_tot, 1e-12))

            q_e_te = causal_percentile_rank(np.concatenate([pred_vb.u_e, pred_te.u_e]), lookback)[n_vb:]
            q_a_te = causal_percentile_rank(np.concatenate([pred_vb.u_a, pred_te.u_a]), lookback)[n_vb:]
            q_t_te = causal_percentile_rank(np.concatenate([pred_vb.u_tot, pred_te.u_tot]), lookback)[n_vb:]

            model_bucket = stitched[model_name]
            model_bucket["mu"].append(pred_te.mu)
            model_bucket["u_a"].append(pred_te.u_a)
            model_bucket["u_e"].append(pred_te.u_e)
            model_bucket["u_tot"].append(pred_te.u_tot)
            model_bucket["std_raw"].append(std_te)
            model_bucket["std_cal"].append(c_cov_m * std_te)
            model_bucket["q_e"].append(q_e_te)
            model_bucket["q_a"].append(q_a_te)
            model_bucket["q_tot"].append(q_t_te)

            strats = _eval_strategies_for_fold(
                r1_vb, r1_te, y_vb, y_te, pred_vb, pred_te, lookback=lookback, periods=periods,
                long_short=long_short, include_s3=has_s3, cost_rate=0.001, horizon=horizon,
                s3_gate=args.s3_gate,
            )
            for strategy_name, backtest_res in strats.items():
                model_bucket[f"w_{strategy_name}"].append(backtest_res["weights"])
                model_bucket[f"ret_{strategy_name}"].append(backtest_res["net_returns"])

        print(f"  Completed fold {fold.index} ({fold.t3.date()} -> {fold.t4.date()})", flush=True)

    # ---- Stitch full out-of-sample test timeline ----
    dates_all = pd.DatetimeIndex(np.concatenate(stitched_dates))
    y_all = np.concatenate(stitched_y)
    r1_all = np.concatenate(stitched_r1)

    # T1 & T2
    df_t1 = pd.DataFrame(t1_rows)
    df_t2 = pd.DataFrame(t2_rows)
    df_t1.to_csv(out_dir / "T1_accuracy_folds.csv", index=False)
    df_t1.groupby("model")[["rmse", "mae", "dir_acc"]].agg(["mean", "std"]).to_csv(out_dir / "T1_accuracy_summary.csv")
    df_t2.to_csv(out_dir / "T2_uncertainty_folds.csv", index=False)
    df_t2.groupby("model")[["picp_raw", "mpiw_raw", "picp_cal", "mpiw_cal", "nll_raw", "nll_cal"]].agg(["mean", "std"]).to_csv(
        out_dir / "T2_uncertainty_summary.csv"
    )

    # T3: Trading table (including Buy & Hold, cost sensitivity, and 1-day delay check)
    t3_rows = []
    bh_bt = run_backtest(r1_all, np.ones_like(r1_all), periods, cost_rate=0.001, horizon=horizon)
    t3_rows.append({
        "model": "Buy_Hold", "strategy": "BH", "cost_bps": 10, "delay": 0,
        **{k: bh_bt[k] for k in ("cum_return", "sharpe", "max_drawdown", "win_rate", "n_trades", "daily_turnover", "avg_holding_days")},
    })
    equity_curves = {"Buy_Hold": bh_bt["equity"]}

    plain_ret_s0 = np.concatenate(stitched["Plain_LSTM"]["ret_S0"])
    plain_mu_all = np.concatenate(stitched["Plain_LSTM"]["mu"])
    plain_sq_err = (y_all - plain_mu_all) ** 2

    t4_rows, t5_frames = [], []
    model_preds_fig = {}

    for model_name, model_bucket in stitched.items():
        mu_all = np.concatenate(model_bucket["mu"])
        if model_name != "Plain_LSTM":
            model_preds_fig[model_name] = {
                "mu": mu_all,
                "std_raw": np.concatenate(model_bucket["std_raw"]),
                "std_cal": np.concatenate(model_bucket["std_cal"]),
                "q_tot": np.concatenate(model_bucket["q_tot"]),
            }

        for strategy_name in ("S0", "S1", "S2", "S3"):
            if not model_bucket[f"w_{strategy_name}"]:
                continue
            w_all = np.concatenate(model_bucket[f"w_{strategy_name}"])
            for cost_rate in (0.0005, 0.001, 0.002):
                backtest_res = run_backtest(r1_all, w_all, periods, cost_rate=cost_rate, delay_days=0, horizon=horizon)
                t3_rows.append({
                    "model": model_name, "strategy": strategy_name, "cost_bps": int(round(cost_rate * 10000)), "delay": 0,
                    **{k: backtest_res[k] for k in ("cum_return", "sharpe", "max_drawdown", "win_rate", "n_trades", "daily_turnover", "avg_holding_days")},
                })
                if cost_rate == 0.001 and strategy_name in ("S0", "S2", "S3"):
                    equity_curves[f"{model_name}_{strategy_name}"] = backtest_res["equity"]
                if cost_rate == 0.001:
                    backtest_delayed = run_backtest(r1_all, w_all, periods, cost_rate=cost_rate, delay_days=1, horizon=horizon)
                    t3_rows.append({
                        "model": model_name, "strategy": strategy_name, "cost_bps": 10, "delay": 1,
                        **{k: backtest_delayed[k] for k in ("cum_return", "sharpe", "max_drawdown", "win_rate", "n_trades", "daily_turnover", "avg_holding_days")},
                    })
                    if model_name != "Plain_LSTM":
                        bootstrap_res = block_bootstrap_sharpe_diff(backtest_res["net_returns"], plain_ret_s0, periods)
                        dm_sq_err = diebold_mariano((y_all - mu_all) ** 2, plain_sq_err, h=horizon)
                        t4_rows.append({
                            "model": model_name, "strategy": strategy_name,
                            "dm_se_stat": dm_sq_err["dm_stat"], "dm_se_p": dm_sq_err["p_value"],
                            "sharpe_diff_vs_plain": bootstrap_res["diff"], "ci_lo": bootstrap_res["ci_lo"],
                            "ci_hi": bootstrap_res["ci_hi"], "boot_p": bootstrap_res["p_value"],
                        })

        # T5: RQ4 quadrants for A1, A2, and B2_VMD_HGP (gross signal quality, cost_rate=0.0)
        if model_name in ("A1_MC", "A2_Ens", "B2_VMD_HGP"):
            u_e_all = np.concatenate(model_bucket["u_e"])
            u_a_all = np.concatenate(model_bucket["u_a"])
            q_e_all = np.concatenate(model_bucket["q_e"])
            q_a_all = np.concatenate(model_bucket["q_a"])
            quadrant_df, corr = rq4_quadrant_diagnostics(
                y_all, mu_all, u_e_all, u_a_all, q_e_all, q_a_all,
                periods_per_year=periods, long_short=long_short, cost_rate=0.0, horizon=horizon,
            )
            quadrant_df["model"] = model_name
            quadrant_df["pearson_rho"] = corr["pearson_rho"]
            quadrant_df["spearman_rho"] = corr["spearman_rho"]
            t5_frames.append(quadrant_df)

    pd.DataFrame(t3_rows).to_csv(out_dir / "T3_trading.csv", index=False)
    pd.DataFrame(t4_rows).to_csv(out_dir / "T4_significance.csv", index=False)
    if t5_frames:
        pd.concat(t5_frames, ignore_index=True).to_csv(out_dir / "T5_rq4_quadrants.csv", index=False)

    _save_figures(
        out_dir / "figures", asset, dates_all, y_all, r1_all, model_preds_fig,
        equity_curves, periods, long_short=long_short, horizon=horizon,
    )
    print(f"Done. Results saved to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run UQ-Trade walk-forward experiments")
    p.add_argument("--asset", choices=list(ASSETS), required=True)
    p.add_argument("--cache-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--lookback", type=int, default=None, help="Percentile buffer (default: 252 NSEI / 365 BTC)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--max-folds", type=int, default=None)
    p.add_argument("--skip-vmd", action="store_true")
    p.add_argument("--vmd-k", type=int, default=5)
    p.add_argument("--vmd-window", type=int, default=256)
    p.add_argument("--horizon", type=int, default=1, help="Forecast horizon in trading days (e.g. 1, 3, 5)")
    p.add_argument("--heteroscedastic-gp", action="store_true", help="Use heteroscedastic GP (B2_VMD_HGP) with time-varying u_a")
    p.add_argument("--s3-gate", choices=["epistemic", "aleatoric"], default="epistemic", help="Uncertainty component gated in S3")
    p.add_argument("--quick", action="store_true", help="Fast smoke test (2 seeds, 3 epochs)")
    p.add_argument("--long-short", action="store_true", help="Run secondary Long/Short strategy")
    args = p.parse_args()
    run_asset(args)


if __name__ == "__main__":
    main()
