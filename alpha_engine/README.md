# AlphaEngine
Research-only extension to the existing Alpaca MCP server. Reuse ALPACA_API_KEY and ALPACA_SECRET_KEY from the runtime environment; never commit credentials. Existing server is unchanged.

## Architecture
Alpaca historical bars -> point-in-time sector universe -> causal features -> strategy adapters -> chronological walk-forward evaluation -> cost-adjusted benchmark-relative returns -> qualification -> paper execution (future, disabled by default).

Baseline implementation: long-only momentum, reversal and XGBoost challenger. Planned adapters: FinRL-X (execution/portfolio), Qlib/RD-Agent (factor research), Kronos (forecasting). These upstream integrations are not implemented yet; pin versions and verify interfaces/licenses before integration.

## Validation
Use historical SIP where entitled, explicit feed otherwise. No overnight positions. Signal at completed bar, enter next bar open, exit subsequent bar open. Fit only on preceding observations, purge overlapping labels. Use fixed predeclared universe and benchmark; historical membership/delisting data required before claiming sector-wide alpha. Include spreads, slippage, fees, multiple-testing correction and untouched holdout. Report net return, drawdown, daily Sharpe and benchmark-relative return. No automatic deployment based on retrospective results. Require prospective paper validation and independent risk review.

## Run baseline
Install alpaca-py, pandas, numpy, xgboost and python-dotenv. From repository root:
```
python alpha_engine/research.py --symbols XBI,IBB --benchmark XBI --start 2025-01-01 --end 2026-01-01 --feed iex
```
The baseline is a research prototype, not a production trading system. No orders are submitted.
