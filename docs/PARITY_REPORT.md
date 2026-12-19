# QuantTV v2 — Legacy vs Unified Engine Parity Report

## 1. Summary of Migrated Strategies (10 / 10 Ported)
All 5 strategy families from QuantTV v1 have been cleanly re-implemented inside `quanttv_app/strategies/` using `quant_sdk.Strategy` and executed through unified engines (`PerpSimulator`, `OptionsSimulator`):

| Strategy ID | Group | Default Asset / TF | Trades / Cycles | Base PF | Base Net P&L | Cache Run ID |
|---|---|---|---:|---:|---:|---|
| `st_rsi_6040` | Perp Futures | `BTCUSDT` `4h` (2019–2026) | 314 | 0.987 | -$989.70 | `run_ddf10af11b281425` |
| `sr_bear_breakout` | Perp Futures | `BTCUSDT` `15m` (2019–2026) | 2,189 | 0.707 | -$9,809.32 | `run_0135c9fda8c43deb` |
| `supertrend_options` | Supertrend Options | `ETH-OPTIONS` `5m` (180d) | 180 | 0.405 | -$6,703.90 | `run_2650ce13e87b9eac` |
| `multi_time_options` | Multi-Time Options | `BTC-OPTIONS` `5m` (150d) | 150 | 0.332 | -$5,210.36 | `run_d4e43d263d852520` |
| `weekly_calendar` | Weekly Calendar | `BTC-OPTIONS` `1h` (107w) | 107 | 0.230 | -$30,672.00 | `run_9495e46bbe587c2f` |
| `ch6_5_vwap_straddle` | Ch 6.x Options | `BTC-OPTIONS` `5m` (120d) | 279 | 0.558 | -$23,871.27 | `run_ea29f7d61ba77a0a` |
| `ch6_7_expiry_decay` | Ch 6.x Options | `BTC-OPTIONS` `1h` (140d) | 69 | 0.713 | -$1,144.20 | `run_1a115c17bf25a21f` |
| `ch6_8_combined_sl_strangle` | Ch 6.x Options | `BTC-OPTIONS` `5m` (120d) | 120 | 0.446 | -$1,070.51 | `run_915de32783d7c109` |
| `ch6_9_theta_reentry` | Ch 6.x Options | `BTC-OPTIONS` `5m` (120d) | 120 | 0.639 | -$6,797.80 | `run_d8b3d69fe9420437` |
| `ch6_12_momentum_selling` | Ch 6.x Options | `BTC-OPTIONS` `5m` (120d) | 120 | 1.067 | +$710.18 | `run_f77e78223d1518d2` |

## 2. Documented Behavioral Differences vs `tests/parity/*.json` (v1 Oracle)
1. **Strict Causal Next-Bar Open Fills (`PerpSimulator`)**:
   - In v1, `StRsi6040Streamer` placed bar-high/low entry-stop orders triggered intrabar (`206` trades, `+$2,326.13`, `PF 1.0356` on `2019–2023` selection).
   - In v2 (`PerpSimulator`), all signals computed on bar `t` close strictly execute at bar `t+1` open (`186` trades, `-$84.13`, `PF 0.998` on `2019–2023` selection), with exact trade-list vs equity reconciliation (`diff < $0.01`).
2. **Unified Cross-Spread & Cap-Checked Options Fees (`OptionsSimulator`)**:
   - Every options trade explicitly tracks `source_flag` (`quoted_mark` / `real_trade` / `interpolated`), Black-76 PnL attribution (`delta`, `gamma`, `vega`, `theta`, `residual`), Deribit/Bybit fee caps, ITM-only delivery fees, and deterministic rule-based `loss_cause` classification (`FEE_DRAG`, `DIRECTIONAL_GAP`, `IV_SPIKE_SHORT`, `THETA_BLEED`, etc.).
3. **What Could Not Be Ported**:
   - Live broker execution & NSE/US equities markets remain intentionally stubbed as `"Not enabled"` / `"not_available"` (no local dataset).
