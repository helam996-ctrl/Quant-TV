# Legacy QuantTV v1 Audit (`legacy/strategy_tester_v1/`)

## 1. Pipeline Stages & Order
1. **Stage 0 (`research/stage0.py`)**: Integrity checks on Binance OHLCV gaps/duplicates and TV CSV comparison (`outputs/stage0_report.json`).
2. **Stage 1 (`research/run_pipeline.py`)**: Selection run across `2019-01-01..2023-12-31` for 10 Binance perps × 8 timeframes (`1m..4h`).
3. **Stage 2**: 200x random-entry baseline simulations matching trade count & holding period.
4. **Stage 3**: Fixed criteria `C1..C7` (median PF >= 1.1 across timeframes/assets, >=100 trades/asset, >=60% positive years, ex-top-5 > 0, adjacent TF median PF > 1.05, stress PF > 1.0, >=95th pct vs random) + 1,000x Monte Carlo (`outputs/strategy_verdicts.json`).
5. **Options Pipelines**: Separate standalone scripts (`research/options_backtest.py`, `supertrend_options.py`, `multi_time_options.py`, `precompute_crypto_strategies.py`) emitting static JSON files (`outputs/options_strategy_results.json`, `supertrend_options_results.json`, `multi_time_options_results.json`, `outputs/strategy_cache/*.json`).

## 2. Fee & Slippage Assumptions
- **Perp Base**: `0.045%` taker fee per side + per-asset liquidity-scaled slippage (`1.0–2.68 bps`) + historical 8h Binance funding rates on open positions (`research/engine.py`).
- **Perp Stress (2x)**: `0.090%` fee per side + `2x` slippage.
- **Options Base**: Weekly Calendar uses Deribit schedule (`min(0.03% * underlying, 12.5% * opt_px)` + `1.5%` spread slip); Supertrend Options uses `0.5%` ATM half-spread; Ch 6.x precompute uses Bybit non-VIP (`0.03%` capped at `7%` option price) + `1.5%` taker / `0.5%` maker spread slip (`2x` in Stress).

## 3. Data Formats & Loaders
- **Binance Perp (`data/binance/{SYMBOL}/{SYMBOL}_{TF}.parquet` & `_funding.parquet`)**: UTC `open_time`, `open`, `high`, `low`, `close`, `volume`, `close_time`, funding timestamps (`2019-09..2026-12`).
- **Deribit Options (`data/deribit/trades/{BTC,ETH,SOL}/{YYYY}/{MM}/*.parquet`, `index_price/`, `dvol/`, `data/options_normalized/BTC/*.parquet`)**: 124,875 trade files (`13.86M` trades from `2024-11-21..2026-12-09`). `BTC`/`ETH` inverse coin-settled; `SOL_USDC` linear USDC-settled.

## 4. Known Bugs & Architectural Gaps in v1
- **Sign-First Formatting Defects**: Currency negatives formatted as `$-14.10` (`Fees+Fund` column in Screen 02) and percentages double-negated as `--61.21%` (Screen 01 KPI card).
- **Duplicated Engines**: Four independent simulator codebases (Perp, Weekly Calendar, Supertrend Options, Multi-Time / Ch6) with non-unified metrics and schemas.
- **Invalid Aggregation Rule**: Selection gates averaged/medianed PF across timeframes (`1m..4h`) rather than judging `(asset, timeframe)` cells + adjacent clusters with `INCONCLUSIVE` state for low `<30` trade counts.
- **Missing Deep Inspection & Integrity**: No 7-tab causal Trade Inspector (chain snapshot, raw Deribit rows, Greeks/IV path, rule-based loss-cause waterfall), no persistent Trial Registry (`N` trials) for Deflated Sharpe, and no unified Cost/Scenario comparator or TradingView CSV diff mode.
