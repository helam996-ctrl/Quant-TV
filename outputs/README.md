# Volume-Indicator Quantitative Research Pipeline — Report & Verdict

## 1. Plain-Language Verdict

- **What survived:** **None (`0 / 14` strategy-timeframe combinations passed Stage 3).**
- **Holdout (`2024-01-01` to `2025-12-31`):** Kept **completely untouched** (`0` Stage 4/5 holdout reads; verified in [`run_ledger.log`](run_ledger.log)).
- **Why both strategies failed after costs:**
  1. **Fee & slippage drag destroys lower timeframes (`5m`–`1h`):** At `1x` equity sizing, `0.045%` taker fee per side (`0.09%` round trip) plus liquidity-scaled slippage across `600–4,200` trades produces `12%–29%` fee drag on gross profit at `5m` and wipes out accounts (`median PF = 0.73–0.89` across `5m–1h`).
  2. **Outlier dependence (thin tail edge) on `4h`:** `PVO-MACD (4h)` was the single closest contender (`median PF = 1.0402`, `7/10` assets `PF > 1.0`, `100%` positive selection years, `94.5th` percentile vs random), **but** removing the top 5 winning trades turns **9 of 10 assets deeply negative** (`portfolio PnL ex-top-5 = -$107,130.27`). Furthermore, its adjacent `2h` timeframe dropped to `median PF = 0.9478` (no plateau), it fell below `1.0` under `2x` stress costs (`0.9983`), and `2023`-listed coins (`1000PEPEUSDT`, `SUIUSDT`) only had `25` `4h` trades in Selection (`< 100`).
  3. **Beating random ≠ profitable after costs:** `PVO-MACD (5m)` scored at the `100th` percentile of its 200 random-entry simulations because random entries lose even faster (`median PF = 0.73`) under heavy `5m` turnover, while `PVO-MACD` only lost slower (`median PF = 0.804`).
- **What you should NOT trust:**
  - Any `5m–1h` backtest of these default strategies that ignores `0.09%` round-trip taker fees, realistic slippage, or `1x` unlevered sizing.
  - Any apparent `PVO-MACD (4h)` profit driven by 3–5 huge 2020–2023 altcoin pumps without checking `PnL ex-top-5` and adjacent timeframes (`2h` failed at `0.948`).
  - Exploratory `2024–2026` results seen in earlier ad-hoc `1h` chats before this frozen research pipeline was created — treat them strictly as contaminated reference data, not out-of-sample proof.

---

## 2. Pre-Registered Universe, Costs & Data Audit

### Asset Selection Rule (Frozen in [`research/config.json`](../research/config.json))
Top 10 Binance USDT-M perpetual contracts by trailing 12-month average daily USD quote volume (`2025-12-07` to `2026-12-07` closed daily bars) among contracts onboarded on or before `2023-12-07` (`>= 3` years of history):

| Rank | Symbol | Onboard Date | 12m Avg Daily USD Vol | Tick Size | Slippage Model (bps) | `1m` Rows | Funding Rows (gaps > 8h) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `BTCUSDT` | 2019-09-08 | \$11,986,895,123 | `0.1` | `1.00` | 3,811,242 | 7,936 (0) |
| 2 | `ETHUSDT` | 2019-11-27 | \$9,346,396,244 | `0.01` | `1.06` | 3,696,657 | 7,702 (0) |
| 3 | `SOLUSDT` | 2020-09-14 | \$1,988,668,928 | `0.01` | `1.57` | 3,276,224 | 6,903 (0) |
| 4 | `ZECUSDT` | 2020-02-05 | \$1,109,530,367 | `0.01` | `1.81` | 3,596,086 | 7,495 (0) |
| 5 | `XRPUSDT` | 2020-01-06 | \$844,005,103 | `0.0001` | `1.94` | 3,639,028 | 7,582 (0) |
| 6 | `DOGEUSDT` | 2020-07-10 | \$487,373,272 | `0.00001` | `2.23` | 3,371,151 | 7,024 (0) |
| 7 | `BNBUSDT` | 2020-02-10 | \$381,451,061 | `0.01` | `2.37` | 3,588,646 | 7,477 (0) |
| 8 | `1000PEPEUSDT` | 2023-05-05 | \$305,062,657 | `0.0000001` | `2.50` | 1,889,178 | 3,936 (0) |
| 9 | `NEARUSDT` | 2020-10-15 | \$257,760,511 | `0.001` | `2.61` | 3,231,526 | 6,735 (0) |
| 10 | `SUIUSDT` | 2023-05-03 | \$231,886,243 | `0.0001` | `2.68` | 1,892,088 | 3,942 (0) |

- **Data Quality Audit (`data/research/data_quality_audit.json`):** `0` duplicate timestamps, `0` non-positive prices, `0` negative volumes, `0` OHLCV NaNs across all 10 coins. Only `BTCUSDT` had `1` single-minute gap (`1` min) and `ETHUSDT` flagged `1` isolated `>50%` 1-minute spike. All 7 timeframes (`5m, 15m, 30m, 45m, 1h, 2h, 4h`) were built strictly from closed `1m` bars labeled by bucket `open_time`.
- **Funding Audit:** `0` gaps (`>8h`) across all 10 assets (`data/binance/funding_manifest.json`).

### Assumptions & Conservative Execution Rules
1. **Sizing:** `1x` notional of current equity per trade (`qty = cash / entry_fill_price`), no leverage, max `1` position per strategy-asset.
2. **Fees:** `0.045%` taker fee on **every** order (entry, Stop Loss, Take Profit, opposite-signal close); `0.09%` per side in stress tests.
3. **Slippage:** `max(slippage_bps * 1e-4 * price, tick_size)` where `slippage_bps = clip(1.0 * (ADV_BTC / ADV_asset)^0.25, 1.0, 6.0)`, applied to market & stop orders (`2x` in stress tests). Limit Take-Profit orders fill at `activeTP` (or `open` if gapped better).
4. **Intrabar Tie-Breaking:** If both Stop Loss and Take Profit fall inside the same bar's `[low, high]`, **Stop Loss executes first** (strictly conservative).
5. **Strategy Execution Timing:** Preserved exact Pine Script logic (`Force Index` activates `strategy.exit` one bar after entry bar because `strategy.exit` sits inside `if strategy.position_size > 0`; `PVO-MACD` activates `strategy.exit` on entry bar alongside `strategy.entry`).
6. **Bugs / Parity Fixes:** Replaced Python's non-deterministic `hash()` with SHA-256 seed derivation for Stage 2 RNGs so results are bit-for-bit reproducible across runs.

---

## 3. Stage 0 & Stage 3 Funnel Summary

- **Stage 0(a) Lookahead Test:** **PASS** (`0` mismatches on truncated-vs-full signals across `force_index` and `pvo_macd`; pivot delay `pivot_right = 3` verified).
- **Stage 0(b) Fill Model:** **PASS** (`0` same-bar fills; `0` fill-price mismatches).
- **Stage 0(c) TradingView Reconciliation:** **SKIPPED** per user instruction (no `/reconcile` CSVs provided).
- **Stage 0(d) Live-Sim Parity:** **PASS** (`100.0%` match, `0` trade differences on 2021 `BTCUSDT 1h`).
- **Holdout Guard Test:** **PASS** (unauthorized `2024–2025` read blocked and logged as `HOLDOUT_ACCESS_BLOCKED`).

### Stage 3 Funnel Results (`14` Combinations Tested; `2,800` Null Random Trials)

| Strategy | TF | Median PF | Assets PF > 1 | Min Trades | Pos Years % | Portfolio Ex-Top5 (USD) | Adj Best Med PF | Stress Med PF | Rand Pctile | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `force_index` | `5m` | 0.735 | 0% | 612 | 0% | -114,582.28 | 0.804 | 0.583 | 75.5% | **False** |
| `force_index` | `15m` | 0.804 | 0% | 201 | 0% | -112,027.13 | 0.850 | 0.715 | 65.0% | **False** |
| `force_index` | `30m` | 0.850 | 30% | 102 | 60% | -78,339.96 | 0.854 | 0.749 | 69.0% | **False** |
| `force_index` | `45m` | 0.854 | 10% | 62 | 20% | -103,763.22 | 0.850 | 0.787 | 69.0% | **False** |
| `force_index` | `1h` | 0.791 | 10% | 59 | 40% | -132,877.21 | 0.910 | 0.736 | 32.5% | **False** |
| `force_index` | `2h` | 0.910 | 20% | 27 | 40% | -138,248.81 | 0.965 | 0.874 | 80.0% | **False** |
| `force_index` | `4h` | 0.965 | 40% | 11 | 40% | -129,853.73 | 0.910 | 0.935 | 85.5% | **False** |
| `pvo_macd` | `5m` | 0.804 | 0% | 1,100 | 0% | -122,629.74 | 0.840 | 0.627 | 100.0% | **False** |
| `pvo_macd` | `15m` | 0.840 | 10% | 363 | 0% | -133,074.96 | 0.836 | 0.734 | 92.0% | **False** |
| `pvo_macd` | `30m` | 0.836 | 0% | 174 | 0% | -118,886.75 | 0.892 | 0.728 | 61.5% | **False** |
| `pvo_macd` | `45m` | 0.892 | 0% | 124 | 40% | -137,042.08 | 0.892 | 0.804 | 81.5% | **False** |
| `pvo_macd` | `1h` | 0.892 | 10% | 95 | 20% | -111,313.32 | 0.948 | 0.835 | 73.5% | **False** |
| `pvo_macd` | `2h` | 0.948 | 40% | 47 | 60% | -83,603.78 | 1.040 | 0.882 | 84.5% | **False** |
| `pvo_macd` | `4h` | 1.040 | 70% | 25 | 100% | -107,130.27 | 0.948 | 0.998 | 94.5% | **False** |

- **Combinations tested:** `14`
- **Number passing all 7 criteria:** `0`
- **Null trials evaluated (`200 × 14`):** `2,800` (`0` passed criteria 1–6; `0` passed all 7 -> **null pass rate = `0.00%`**, **expected by chance = `0.00`**)

---

## 4. Output Files

- [`results.csv`](results.csv) — all 140 selection combos with full metrics + stress tests + random baseline percentiles
- [`funnel_summary.csv`](funnel_summary.csv) & [`funnel_counts.json`](funnel_counts.json) — stage-by-stage pass counts and null pass rate
- [`survivors.csv`](survivors.csv), [`holdout_results.csv`](holdout_results.csv), [`live_sim_comparison.csv`](live_sim_comparison.csv) — empty (0 survivors; holdout untouched)
- [`run_ledger.log`](run_ledger.log) — immutable audit trail with SHA-256 config hash & git commit hash
- [`charts/selection_median_pf_heatmap.png`](charts/selection_median_pf_heatmap.png) & [`charts/selection_1h_by_asset.png`](charts/selection_1h_by_asset.png) — selection diagnostics
