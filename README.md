# UQ-Trade

Uncertainty-aware trading signals for financial time series, comparing **MC-Dropout LSTM (A1)**, **Deep Ensemble (A2)**, and **Causal VMD-LSTM-GPR (B)** against a **Plain LSTM** baseline and **Buy & Hold** on Nifty 50 (`^NSEI`) and Bitcoin (`BTC-USD`). See [project_plan.txt](file:///home/dilip_sahu/IITM/UQ-Trade/project_plan.txt) for the full specification, [FINDINGS.md](file:///home/dilip_sahu/IITM/UQ-Trade/FINDINGS.md) for the technical findings, and [SUMMARY.md](file:///home/dilip_sahu/IITM/UQ-Trade/SUMMARY.md) for a non-technical overview.

## Layout

    UQ-Trade/
      src/
        data.py                 loader, data-quality check, causal features, target, windows
        splits.py               Train / Val-A / Val-B / Test walk-forward folds, purge, train-only scaler
        models/
          lstm_plain.py         Plain LSTM baseline (MSE)
          mean_var_lstm.py      Mean-Variance LSTM (Gaussian NLL) for A1 (MC-Dropout) and A2 (Deep Ensemble)
          vmd_lstm_gpr.py       Causal rolling VMD -> LSTM -> GPR (Architecture B)
        uncertainty.py          PICP, MPIW, Gaussian NLL, Val-B recalibration
        backtest.py             Horizon-aware backtester, strategies S0-S3, RQ4 quadrants
        stats.py                Diebold-Mariano HAC test, circular block bootstrap
        run_experiments.py      Full walk-forward experiment runner (Tables T1-T5, Figures F1-F4)
      tests/                    Offline unit & leakage tests (synthetic data)
      data/                     Cached price and causal VMD CSVs
      results/                  Generated tables (T1-T5) and figures (F1-F4)
      FINDINGS.md               Answers to RQ1-RQ6, empirical findings, limitations
      SUMMARY.md                Non-technical summary (₹100 examples & RQs)
      CONTRIBUTING.md           Branching and Pull Request workflow rules
      SECURITY.md               Security policy and data-handling scope
      requirements.txt
      pytest.ini

## Setup

    pip install -r requirements.txt

## Step 1: Data-Quality Check & Folds

    python -m src.data check --asset nifty50
    python -m src.data check --asset btc

This downloads from Yahoo Finance (or reads cached CSVs under `data/`) and prints row count, date range, gaps, duplicate dates, zero-volume rate, OHLC consistency, and largest daily moves.

Print the walk-forward fold table:

    python -m src.splits --asset nifty50
    python -m src.splits --asset btc

## Running Experiments

    # Fast smoke test (2 seeds, 3 epochs, skip VMD)
    python -m src.run_experiments --asset nifty50 --quick --skip-vmd

    # Full Long/Flat run (primary) -> results/nifty50, results/btc
    python -m src.run_experiments --asset nifty50
    python -m src.run_experiments --asset btc

    # Full Long/Short run (secondary ablation) -> results/*_long_short
    python -m src.run_experiments --asset nifty50 --long-short
    python -m src.run_experiments --asset btc --long-short

    # Future-work ablations (auto-suffixed output directories under results/):
    # 1) Heteroscedastic VMD-LSTM-GPR (B2_VMD_HGP) — enables time-varying u_a, S3 & RQ4 for B
    python -m src.run_experiments --asset nifty50 --heteroscedastic-gp

    # 2) Aleatoric-gated S3 (gate on q_a < tau, size by 1/sqrt(u_e))
    python -m src.run_experiments --asset nifty50 --s3-gate aleatoric

    # 3) Multi-horizon forecasting (e.g. 3-day or 5-day target with 1-day r1 tranche P&L)
    python -m src.run_experiments --asset nifty50 --horizon 5 --skip-vmd

### CLI Flags (`src.run_experiments`)

| Flag | Default | Description |
|---|---|---|
| `--asset` | required | `nifty50` or `btc` |
| `--long-short` | `False` | Run Long/Short ablation instead of Long/Flat |
| `--horizon` | `1` | Forecast horizon in trading days (`1`, `3`, `5`, etc.) |
| `--heteroscedastic-gp` | `False` | Use two-stage Most-Likely Heteroscedastic GP (`B2_VMD_HGP`) |
| `--s3-gate` | `epistemic` | Uncertainty component gated in `S3` (`epistemic` or `aleatoric`) |
| `--skip-vmd` | `False` | Skip Architecture B (avoids VMD warm-up drop & VMD computation) |
| `--vmd-k`, `--vmd-window` | `5`, `256` | Number of VMD modes and causal rolling VMD window |
| `--window`, `--lookback` | `30`, `252`/`365` | LSTM sequence length and causal percentile lookback |
| `--seeds` | `0 1 2 3 4` | Random seeds per fold |
| `--max-folds`, `--quick` | `None`, `False` | Limit folds or run 2-seed / 3-epoch smoke test |
| `--cache-dir`, `--out-dir` | `data`, `results` | Input cache directory and output results root directory |

## Tests

    python -m pytest -q

All tests run offline on synthetic data and verify feature/VMD causality, target & `r1` alignment, train-only scaling, block ordering and label purging, UQ decomposition/recalibration, backtest accounting, and statistical tests.

## Key Design Decisions

- **Walk-forward splits**: Calendar offsets (`pd.DateOffset`) — Train 60 mo | Val-A 6 mo | Val-B 12 mo | Test 6 mo, expanding Train, stepping forward 6 months with non-overlapping Test blocks.
- **No leakage**: Look-back windows may reach into the previous block (causal), while labels may not reach into the next block (last `HORIZON` origins of Train, Val-A, and Val-B are purged). Scalers fit on Train only.
- **Horizon-aware P&L**: Models predict `y` (`HORIZON`-day forward log return), while `backtest.py` books P&L on 1-day realised returns `r1` using `tranche` holding by default.
- **Features**: Price-only and scale-free (`ret_1`, `ret_5`, `ret_10`, `rsi_14`, `macd`, `macd_signal`, `macd_hist`, `bb_width`, `vol_5`, `vol_20`). Volume is excluded.

## Naming Guide (Code Identifiers → Meaning)

- **Models**: `Plain_LSTM` (Baseline Point LSTM) · `A1_MC` (Single-Model MC-Dropout LSTM, 100 passes) · `A2_Ens` (5-Member Deep Ensemble, `seeds 0–4`) · `B_VMD_GPR` (Causal VMD-LSTM + Homoscedastic GPR) · `B2_VMD_HGP` (Causal VMD-LSTM + Heteroscedastic GPR)
- **Strategies**: `Buy_Hold` (`BH`) · `S0` (Always-Trade) · `S1` (Probability Gate) · `S2` (Total-Uncertainty Volatility Sizing) · `S3` (Decoupled Gate & Sizing)
- **Uncertainty**: `u_e` (Epistemic / Model Uncertainty) · `u_a` (Aleatoric / Market Noise) · `u_tot` (`u_a + u_e`) · `q_e`, `q_a`, `q_tot` (Causal Rolling Percentiles)

## Author & Research Attribution

This project was developed by **Dilip Sahu**, a student in the **Department of Computer Science & Engineering, National Institute of Technology (NIT) Mizoram**, during a **Research Internship** at the **Department of Mathematics, Indian Institute of Technology (IIT) Madras**, under the supervision of **Prof. S. Sundar** (Chair Professor, Department of Mathematics). The research focuses on financial time-series forecasting with deep learning under **Uncertainty Quantification (UQ)**, epistemic–aleatoric uncertainty decomposition, and risk-aware quantitative trading.


