# UQ-Trade — Methodology, Data Audit, Statistical Interpretation & Findings

This document explains the end-to-end story of **UQ-Trade**: how the raw data was collected and audited, what anomalies were found and corrected, how the models and trading strategies work, how the statistical tests are interpreted, and what the full experiments conclude for **RQ1–RQ6** (including the future-work ablations).

Result directories:
- **Primary (H=1, Long/Flat)**: [results/nifty50](file:///home/dilip_sahu/IITM/UQ-Trade/results/nifty50), [results/btc](file:///home/dilip_sahu/IITM/UQ-Trade/results/btc)
- **Secondary (H=1, Long/Short)**: [results/nifty50_long_short](file:///home/dilip_sahu/IITM/UQ-Trade/results/nifty50_long_short), [results/btc_long_short](file:///home/dilip_sahu/IITM/UQ-Trade/results/btc_long_short)
- **Future-work ablations**: [results/nifty50_hgp_s3aleatoric](file:///home/dilip_sahu/IITM/UQ-Trade/results/nifty50_hgp_s3aleatoric), [results/btc_hgp_s3aleatoric](file:///home/dilip_sahu/IITM/UQ-Trade/results/btc_hgp_s3aleatoric), [results/nifty50_h5](file:///home/dilip_sahu/IITM/UQ-Trade/results/nifty50_h5)

---

## 1. Data Collection, Raw Data Audit & Corrections

Daily unadjusted OHLCV bars were downloaded from Yahoo Finance via `yfinance` (`auto_adjust=False`) and cached locally in `data/` using [`src/data.py`](file:///home/dilip_sahu/IITM/UQ-Trade/src/data.py):

### Raw Data Summary (`python -m src.data check`)
| Metric | Nifty 50 (`^NSEI`) | Bitcoin (`BTC-USD`) |
|---|---:|---:|
| Cache file | [nifty50_NSEI.csv](file:///home/dilip_sahu/IITM/UQ-Trade/data/nifty50_NSEI.csv) | [btc_BTC_USD.csv](file:///home/dilip_sahu/IITM/UQ-Trade/data/btc_BTC_USD.csv) |
| Raw rows | **4,161** | **4,363** |
| Date range | `2010-01-04` → `2026-12-11` | `2015-01-01` → `2026-12-11` |
| Duplicate / bad Close / incomplete today dropped | 0 / 0 / 0 | 0 / 0 / 0 |
| OHLC inconsistencies / zero OHL rows | 0 / 0 | 0 / 0 |
| Max calendar gap (days) | 6 (`1` gap > 5 days) | 1 (`0` calendar days without row) |
| **Zero-volume rate (overall)** | **18.6%** (`0.1865`) | **0.0%** |
| Daily log-return range (`%`) | `-13.90%` to `+8.40%` | `-46.47%` to `+22.51%` |
| Rows after feature warm-up (34 rows) | **4,127** (`2010-02-22` → `2026-12-10`) | **4,329** (`2015-02-03` → `2026-12-10`) |

### Key Raw-Data Findings & Design Corrections
1. **Why `Volume` was excluded**: The Nifty 50 year-by-year audit showed **100% zero-volume rows in 2010, 2011, and 2012**, plus `5.3%` in 2013 and 2018 (`18.6%` overall). Using `Volume` would feed corrupted zeros into the early training folds, so `Volume` was excluded from [`FEATURE_COLS`](file:///home/dilip_sahu/IITM/UQ-Trade/src/data.py#L41-L47).
2. **Scale-free features only**: Bitcoin trades from a few hundred dollars in 2015 to ~$100k+ later, while Nifty 50 spans ~5,000 to ~26,000. Raw price levels or unnormalized MACD would drift across regimes, so all 10 shared features are scale-free: `ret_1`, `ret_5`, `ret_10` (percent log returns), `rsi_14`, `macd`/`macd_signal`/`macd_hist` (expressed as `%` of `Close`), `bb_width` (normalized by `MA20`), and `vol_5`/`vol_20`.
3. **Percent-return target (`100 * log(C_{t+h}/C_t)`)**: Scaling targets by 100 keeps variance near `O(1)` (`std = 1.038` on Nifty 50, `3.435` on BTC), stabilizing Gaussian NLL optimization.
4. **Separate 1-day P&L return (`r1`)**: When forecasting `h > 1` days ahead, `y` is the `h`-day return, while `r1` is the 1-day return used by [`backtest.py`](file:///home/dilip_sahu/IITM/UQ-Trade/src/backtest.py) so multi-day returns are never double-counted.
5. **Calendar-based walk-forward splits (`splits.py`)**: Because Nifty 50 has ~252 trading days/year and Bitcoin has 365, folds use calendar `pd.DateOffset` (`Train 60 mo | Val-A 6 mo | Val-B 12 mo | Test 6 mo`, step `6 mo`): **19 folds** for Nifty 50 (`2017-08-22` → `2026-12-11` with VMD) and **9 folds** for Bitcoin (`2022-04-13` → `2026-10-13` with VMD). Scalers fit on `Train` only; the last `HORIZON` origins of `Train`, `Val-A`, and `Val-B` are purged so labels never cross block boundaries.
6. **Causal rolling VMD (`vmd_lstm_gpr.py`)**: Standard VMD uses the entire time series (future leakage). The pipeline runs VMD strictly on `[t - 255 : t + 1]` (`W = 256`, `K = 5`) and keeps only the final timestamp `u[:, -1]`, caching the result in `data/vmd_*_K5_W256.csv`.

---

## 1A. Model Architectures: Specialties, Design Rationale & Conceptual Differences (A vs. B)

A central goal of the project is comparing **two fundamentally different uncertainty paradigms** on identical data, features, and walk-forward splits:

| Paradigm | Models | How Uncertainty Is Produced | Core Specialty |
|---|---|---|---|
| **Baseline** | `Plain_LSTM` | None (point forecast only) | Isolates whether adding uncertainty actually improves over standard sequence forecasting. |
| **Architecture A** *(End-to-End Probabilistic Deep Learning)* | `A1_MC`, `A2_Ens` | **Built inside the neural network**: a dual head predicts `(μ, σ²)` trained with Gaussian NLL; spread across stochastic passes (`A1`) or independent members (`A2`) yields `u_e`. | Directly models **time-varying market noise (`u_a`)** and **model disagreement (`u_e`)** in a single unified framework. |
| **Architecture B** *(Hybrid Denoising + Non-Parametric GP)* | `B_VMD_GPR`, `B2_VMD_HGP` | **Decoupled 3-stage pipeline**: causal **VMD** denoises returns → point **LSTM** predicts `y_hat` → **GPR** on `Val-A` maps `y_hat` to a Bayesian posterior `(μ, σ²)`. | Combines **frequency-domain denoising (VMD)** with **non-parametric Bayesian uncertainty (GPR)** without modifying the LSTM loss. |

### Why Each Specific Model and Combination Was Chosen

1. **Why LSTM instead of ARIMA/GARCH or Transformers**:
   - Linear time-series models (ARIMA/GARCH) cannot easily absorb nonlinear multi-indicator interactions across 30-day windows, while large Transformers overfit on ~1,200–2,500 daily financial rows per training fold. A compact 2-layer LSTM (`64` units, `0.2` dropout) captures sequential momentum and volatility regimes without excessive parameter count.
2. **Why Mean-Variance LSTM (`MeanVarLSTM`) instead of standard MSE + residual std**:
   - Training with **Gaussian Negative Log-Likelihood** allows the network to output a **day-specific aleatoric variance** `var_t = softplus(raw) + 1e-6` rather than assuming constant error variance across calm and crash regimes.
3. **Why both `A1_MC` (MC-Dropout) and `A2_Ens` (Deep Ensemble)**:
   - **MC-Dropout (`A1_MC`)** is computationally cheap (1 trained network, `100` stochastic forward passes with dropout active), but literature notes it often underestimates epistemic spread because all passes share the same weights.
   - **Deep Ensemble (`A2_Ens`)** trains `5` independently initialized networks (`seeds 0–4`). Although 5× more expensive to train, independent weight basins capture true model-space diversity, serving as the stronger epistemic reference.
4. **Why `VMD + LSTM + GPR` (`B_VMD_GPR`) instead of raw-price GPR or plain VMD-LSTM**:
   - **Why VMD?** Financial returns are dominated by high-frequency noise. Variational Mode Decomposition (VMD, `K = 5`, causal rolling `W = 256`) separates the series into smooth low-frequency trend modes and high-frequency oscillatory modes before the LSTM sees them.
   - **Why LSTM + GPR together?** A plain VMD-LSTM only gives point forecasts, while a standalone GPR scales poorly (`O(N³)`) on high-dimensional `(30 × 15)` windows. Fitting a 1D GPR on the LSTM's `Val-A` predictions keeps GPR fast and exact while providing smooth Bayesian credible intervals.
   - **Why `B2_VMD_HGP` (Heteroscedastic GP)?** Standard `B_VMD_GPR` uses a homoscedastic `WhiteKernel` (one constant noise level per fold), so it cannot separate daily aleatoric risk. Adding a second GP on log squared residuals (`B2_VMD_HGP`) enables time-varying `u_a`, allowing Architecture B to join `S3` and `RQ4`.

### Key Conceptual Contrast: Architecture A vs. Architecture B
- **Where uncertainty lives**: Architecture A learns uncertainty **end-to-end inside the neural network** during training on `Train`; Architecture B learns uncertainty **post-hoc on `Val-A`** via a non-parametric Gaussian Process on top of a denoised point predictor.
- **Signal smoothness**: Architecture A reacts rapidly to daily feature changes, whereas Architecture B's causal VMD + GPR smoothing produces much slower-moving signals (e.g., `141` trades vs. `323` on Nifty 50 `S0`), trading off responsiveness for lower turnover.

---

## 2. How to Read the Metrics & Statistical Tests

Each statistic in the tables is defined and interpreted as follows:

- **Point Accuracy (`T1`)**:
  - `RMSE` / `MAE` (in `%` daily log return): Lower is better. Because daily returns are mostly noise, differences of `0.005–0.01` are typical.
  - `Dir Acc`: Fraction of days where `sign(mu) == sign(y)`. Above `50%` is better than a coin flip, but drift matters (Nifty 50 is positive ~54% of days, so `53%` can still trail Buy & Hold).
- **Uncertainty Quality (`T2`)**:
  - `PICP` (Prediction Interval Coverage Probability): Fraction of true returns inside `μ ± 1.96 * σ`. For a 95% interval, **target ≈ 0.95**.
  - `MPIW` (Mean Prediction Interval Width): Average width `2 * 1.96 * σ`. **Narrower is better, provided `PICP ≈ 0.95`**.
  - `NLL` (Gaussian Negative Log-Likelihood): Proper scoring rule combining accuracy and calibration. **Lower is better**.
  - `Raw` vs `Cal`: `Cal` multiplies `σ` by a scalar `c` fit strictly on `Val-B` so `Val-B` hits 95% coverage (`c_cov`) or minimizes `Val-B` NLL (`c_nll`), then applies `c` unchanged to `Test`.
- **Trading (`T3`)**:
  - `cum_return`: Total compounded growth (`0.8967 = +89.67%`).
  - `sharpe`: Annualized Sharpe ratio (`mean / std * sqrt(252)` for Nifty 50, `sqrt(365)` for Bitcoin). Measures return per unit of volatility.
  - `max_drawdown`: Worst peak-to-trough drop (`-0.2419 = -24.19%`).
  - `S2` and `S3` are **exposure-matched** to `S0` on `Val-B` so higher Sharpe cannot come merely from sitting in cash.
- **Statistical Significance (`T4`)**:
  - **Diebold–Mariano (`dm_se_stat`, `dm_se_p`)**: Tests whether a model's squared error `(y - μ)²` is significantly different from `Plain_LSTM` using HAC variance. Negative `dm_se_stat` means lower error than `Plain_LSTM`; `dm_se_p < 0.05` means statistically significant.
  - **Circular Block Bootstrap (`sharpe_diff_vs_plain`, `ci_lo`, `ci_hi`, `boot_p`)**: Resamples 20-day blocks (`2,000` iterations) to preserve autocorrelation/volatility clustering. If `[ci_lo, ci_hi]` **contains 0** (and `boot_p >= 0.05`), the Sharpe difference over `Plain_LSTM S0` could be due to chance.
- **RQ4 Quadrants (`T5`)**:
  - Splits test days into 4 regimes using causal rolling percentiles (`q_e`, `q_a` vs `0.5`) with direction fixed at `sign(mu)`, plus `pearson_rho` and `spearman_rho` between `u_e` and `u_a`.

---

## 3. Answers to Research Questions (RQ1–RQ6)

### RQ1. Does adding uncertainty beat a plain LSTM baseline on directional accuracy and trading performance?

**Yes in point metrics and Sharpe for `A2_Ens` (and `B_VMD_GPR` on Nifty 50 Long/Flat), though the improvement is not statistically significant at `p < 0.05`.**

- **Nifty 50 (`T1` / `T3`, 10 bps, `delay=0`)**:
  - `A2_Ens` achieved the best `RMSE` (`0.9579` vs `0.9653` `Plain_LSTM`), `MAE` (`0.7074` vs `0.7139`), and `Dir Acc` (`53.67%` vs `53.19%`).
  - In **Long/Flat**, `A2_Ens S2` reached Sharpe `0.8885` (`+150.42%`, MaxDD `-24.19%`) and `B_VMD_GPR S0` reached Sharpe `0.8865` (`+146.23%`, MaxDD `-14.20%`), beating `Plain_LSTM S0` (`0.5499` Sharpe, `+89.67%`, MaxDD `-37.37%`) and `Buy_Hold` (`0.7284` Sharpe).
  - In **Long/Short**, `A2_Ens S2` (`0.5858` Sharpe, `+94.57%`) and `B_VMD_GPR S0` (`0.5470` Sharpe, `+102.24%`) also beat `Plain_LSTM S0` (`0.2497` Sharpe, `+28.59%`).
- **Bitcoin (`T1` / `T3`, 10 bps, `delay=0`)**:
  - `A2_Ens` achieved the lowest `RMSE` (`2.5396` vs `2.5413`) and `MAE` (`1.7854` vs `1.7994`), while `B_VMD_GPR` had the highest `Dir Acc` (`50.06%` vs `48.82%`).
  - In **both Long/Flat and Long/Short**, `A2_Ens S2` (`0.5785` Sharpe, `+108.57%`) beat `Plain_LSTM S0` (`0.4980` Long/Flat, `0.2581` Long/Short) and `Buy_Hold` (`0.5623` Sharpe, `+101.64%`). `A1_MC` and `B_VMD_GPR` underperformed `Plain_LSTM`.
- **Significance (`T4`)**: No model/strategy passed `p < 0.05` on DM squared error or bootstrap Sharpe difference vs `Plain_LSTM S0` (best: `A2_Ens S2` on Nifty 50 Long/Flat, `sharpe_diff = +0.3415`, `95% CI [-0.1050, +0.7361]`, `boot_p = 0.1229`).

---

### RQ2. Which model gives better-calibrated uncertainty (raw and after Val-B recalibration)?

**`A2_Ens` (Deep Ensemble) gives the best-calibrated uncertainty on both assets, closely followed by `A1_MC`.**

| Asset | Model | PICP Raw → Cal | MPIW Raw → Cal | NLL Raw → Cal |
|---|---|---:|---:|---:|
| **Nifty 50** | `A1_MC` | 0.9440 → 0.9403 | 3.4831 → 3.5554 | 1.3537 → 1.3657 |
| **Nifty 50** | `A2_Ens` | **0.9475** → 0.9434 | **3.4914** → **3.5245** | **1.3357** → **1.3507** |
| **Nifty 50** | `B_VMD_GPR` | 0.9101 → 0.9259 | 3.6643 → 3.7222 | 1.5854 → 1.5501 |
| **Bitcoin** | `A1_MC` | 0.9575 → 0.9541 | 12.0220 → 11.6789 | 2.4146 → 2.3820 |
| **Bitcoin** | `A2_Ens` | 0.9586 → **0.9532** | **12.0187** → **11.5425** | **2.4093** → **2.3786** |
| **Bitcoin** | `B_VMD_GPR` | 0.9494 → 0.9568 | 12.2259 → 12.0658 | 2.4368 → 2.3885 |

- On **Nifty 50**, `A1_MC` and `A2_Ens` are already well-calibrated raw (`0.944–0.948`), so scalar Val-B recalibration adds little.
- On **Bitcoin**, Val-B recalibration tightens intervals (`MPIW` `12.02 → 11.54` for `A2_Ens`) and lowers NLL across all three models (`2.4093 → 2.3786`).
- `B_VMD_GPR` under-covers on Nifty 50 (`0.9101` raw) and has higher NLL because its `WhiteKernel` forces constant daily noise.

---

### RQ3. Does skipping or down-sizing high-uncertainty days improve results?

**Continuous total-uncertainty sizing (`S2`) consistently improves Sharpe and reduces drawdown over always-trading (`S0`), whereas hard gating (`S1`, `S3`) generally hurts returns.**

- **Nifty 50 Long/Flat (`10 bps`)**: `A2_Ens` Sharpe rises from `0.6947` (`S0`) to `0.8885` (`S2`), and MaxDD drops from `-36.43%` to `-24.19%`. `A1_MC` rises from `0.3785` (`S0`) to `0.5389` (`S2`), and MaxDD drops from `-41.16%` to `-27.24%`.
- **Nifty 50 Long/Short (`10 bps`)**: `A2_Ens` rises from `0.4884` (`S0`) to `0.5858` (`S2`).
- **Bitcoin (`10 bps`)**: `A2_Ens` rises from `0.5623` (`S0`) to `0.5785` (`S2`) (`+108.57%` vs `+101.64%`).
- **Hard gating (`S1`, `S3`)**: `S1` lowers drawdown on Nifty 50 (`-29.18%` for `A2_Ens`) at the cost of missed positive-drift days (`0.4532` Sharpe). `S3` underperforms `S2` in every configuration.

---

### RQ4. Epistemic vs. Aleatoric: are signals more reliable when `u_e` is low, when `u_a` is low, or when both are low?

**Low aleatoric uncertainty (`u_a`)—not low epistemic uncertainty (`u_e`)—is what drives higher signal Sharpe and lower drawdown.**

- **Nifty 50 (`T5`, Long/Flat, gross)**:
  - `A2_Ens` (`pearson_rho = 0.4331`, `spearman_rho = 0.2888`):
    - `High_Ue_Low_Ua` (`n = 375`): Win rate **`59.77%`**, Sharpe **`2.2069`**, MaxDD **`-8.95%`**
    - `Low_Ue_Low_Ua` (`n = 711`): Win rate `54.45%`, Sharpe `1.2980`, MaxDD `-12.90%`
    - `Low_Ue_High_Ua` (`n = 465`): Win rate `56.23%`, Sharpe `1.0333`, MaxDD `-12.61%`
    - `High_Ue_High_Ua` (`n = 742`): Win rate `54.11%`, Sharpe `0.5520`, MaxDD `-32.67%`
  - `A1_MC` (`pearson_rho = 0.7581`, `spearman_rho = 0.1565`) shows the exact same pattern: `High_Ue_Low_Ua` has Sharpe `2.2600` (`-9.01%` MaxDD) vs `0.1906` (`-38.47%` MaxDD) for `High_Ue_High_Ua`.
- **Bitcoin (`T5`, Long/Flat, gross)**:
  - `u_e` and `u_a` are **negatively** correlated (`A2_Ens`: Pearson `-0.4463`, Spearman `-0.5541`; `A1_MC`: Pearson `-0.2101`, Spearman `-0.2209`).
  - For `A2_Ens`, `High_Ue_Low_Ua` again leads (Sharpe `1.3221`), while `Low_Ue_High_Ua` is negative (`-0.8257`).
- **Why `S3` underperformed `S2`**: `S3` (with epistemic gating) filters out `High_Ue_Low_Ua`—the highest-Sharpe quadrant on both assets—whereas `S2` scales down primarily during high-`u_a` volatility spikes.

---

### RQ5. Does behavior differ between a stock index (Nifty 50) and a high-volatility asset (Bitcoin)?

**Yes:**
1. **Volatility & Predictability**: Bitcoin daily `RMSE` (`~2.54%`) is ~2.65× Nifty 50 (`~0.96%`), and directional accuracy drops from `~53.0–53.7%` (Nifty 50) to `~48.8–50.1%` (Bitcoin).
2. **`B_VMD_GPR` divergence**: Strong on Nifty 50 Long/Flat (`0.8865` Sharpe, `-14.20%` MaxDD, `141` trades), but fails on Bitcoin (`-0.0521` Long/Flat, `-0.6304` Long/Short, DM squared-error `p = 0.0021` worse than `Plain_LSTM`).
3. **Long/Flat vs Long/Short**: Shorting hurts both assets because both have positive long-term drift, but the penalty is steepest on Bitcoin (`Plain_LSTM S0`: `+71.52%` Long/Flat → `+2.16%` Long/Short).
4. **Epistemic–Aleatoric correlation**: Positive on Nifty 50 (`+0.43` Pearson for `A2_Ens`) vs negative on Bitcoin (`-0.45` Pearson).

---

### RQ6. (Optional) Multi-horizon forecasting & Future-Work Ablations

All three future-work extensions were implemented and evaluated via CLI flags in [`src/run_experiments.py`](file:///home/dilip_sahu/IITM/UQ-Trade/src/run_experiments.py):

1. **Multi-horizon (`--horizon 5`, Nifty 50 Long/Flat, [results/nifty50_h5](file:///home/dilip_sahu/IITM/UQ-Trade/results/nifty50_h5))**:
   - Using 5-day return targets with 1-day `r1` `tranche` holding, probability gating (`S1`) becomes much more effective: `A1_MC S1` achieves Sharpe **`0.6704`** (`+115.27%`, MaxDD `-31.14%`), beating `Plain_LSTM S0` (`0.5562`) and `A1_MC S0` (`0.5399`), and `A2_Ens S1` (`0.4725`, MaxDD `-21.96%`) beats `A2_Ens S0` (`0.3713`, MaxDD `-37.91%`).
2. **Heteroscedastic VMD-LSTM-GPR (`--heteroscedastic-gp` → `B2_VMD_HGP`)** ([results/btc_hgp_s3aleatoric](file:///home/dilip_sahu/IITM/UQ-Trade/results/btc_hgp_s3aleatoric), [results/nifty50_hgp_s3aleatoric](file:///home/dilip_sahu/IITM/UQ-Trade/results/nifty50_hgp_s3aleatoric)):
   - On **Bitcoin**, `B2_VMD_HGP S0` fixes homoscedastic `B_VMD_GPR`'s negative Sharpe (`-0.0521` → **`+0.3051`**, `+20.52%` return) and allows Architecture B to join `T5` RQ4 quadrants (`High_Ue_High_Ua` Sharpe `1.7491`). However, raw intervals are under-dispersed (`PICP raw = 0.7377`, `NLL raw = 3.8592`), requiring Val-B recalibration (`PICP cal = 0.9538`, `NLL cal = 2.5102`).
   - On **Nifty 50**, `B2_VMD_HGP` also under-covers raw (`0.7006` → `0.9360` cal) and trades much more frequently (`653` trades vs `141`), reducing net Sharpe (`-0.0411`).
3. **Aleatoric-gated `S3` (`--s3-gate aleatoric`)**:
   - Gating on `q_a < tau` and sizing by `1 / sqrt(u_e)` still underperforms `S2` on both assets (`A2_Ens S3`: `0.1293` Sharpe on Nifty 50, `0.2960` on Bitcoin), confirming that **continuous inverse-std sizing on total uncertainty (`S2`)** is superior to hard quantile gating on either component alone.

---

## 4. Robustness Checks & Limitations

- **Cost Sensitivity (`5` / `10` / `20 bps`, `delay=0`, Long/Flat)**:
  - Nifty 50 `A2_Ens S2` stays profitable across all fee levels (`+202.31%` / Sharpe `1.0587` at `5 bps`; `+150.42%` / `0.8885` at `10 bps`; `+71.79%` / `0.5478` at `20 bps`).
  - Bitcoin `A2_Ens S2` is nearly fee-invariant (`1.0974` / Sharpe `0.5810` at `5 bps` → `1.0626` / `0.5734` at `20 bps`).
- **1-Day Execution Delay (`10 bps`, `delay=1`, Long/Flat)**:
  - Nifty 50 `A2_Ens S2` drops from `0.8885` to `0.6005` Sharpe (`+80.26%`), while smooth `B_VMD_GPR S0` (`25`-day average hold) holds up at `0.9638`.
  - Bitcoin `delay=1` slightly improves `A2_Ens S2` (`0.5785` → `0.5961`) and `Plain_LSTM S0` (`0.4980` → `0.6206`), confirming that daily close-to-close timing on BTC has negligible short-term alpha.
- **Honest Limitations**:
  - No strategy achieves statistical significance at `p < 0.05` over `Plain_LSTM S0` in `T4`.
  - Causal VMD has boundary distortion at timestamp `t`.
  - `T3`/`T4`/`T5` evaluate `A1_MC` on its primary seed (`seed=0`), whereas `T1`/`T2` average across all 5 seeds.
  - `delay=0` assumes execution at the closing price used to compute features.
- **Trading Action Space & Decoupled Policy Design**:
  - In `Long/Flat`, the system supports **Buy (`+1`)**, **Sell-to-Cash / Exit (`0`)**, and—under `S2`/`S3`—**continuous partial sizing** (from `0` up to `2x`, adjusted freely on any day with `10 bps` turnover cost). With `--long-short`, it adds **Short-Selling (`-1`)**.
  - Forecasting (`A2_Ens` predicting `(μ, u_e, u_a)`) is intentionally decoupled from the position-sizing rule (`S2`). Training a separate Reinforcement Learning (RL) policy directly on portfolio profit is a natural future extension, though on noisy daily returns (~49%–54% directional accuracy), high-capacity RL policies risk severe overfitting compared to parameter-free `S2` or a simple no-trade rebalancing buffer.
