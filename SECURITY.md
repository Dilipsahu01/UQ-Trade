# Security Policy

## Scope & Data Handling

- **UQ-Trade** is an offline research and backtesting codebase. It does not store API keys, exchange credentials, or personally identifiable information.
- Market data is fetched via public Yahoo Finance endpoints (`yfinance`) and cached locally as CSV files under `data/`.
- All neural-network training, uncertainty calibration, and backtesting run locally without external telemetry.

## Reporting a Vulnerability

If a security issue or dependency vulnerability is discovered in this repository, please report it privately to the repository owner via GitHub Security Advisories rather than opening a public issue.
