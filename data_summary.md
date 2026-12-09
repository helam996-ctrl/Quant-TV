# Deribit Historical Options Dataset Summary

Generated: `2026-12-09T16:26:05.398860+00:00`

## 1. Storage Sizes & Coverage by Data Type

- **Total Storage Size (`data/deribit/`):** `2734.91 MB` (`2.671 GB`)
- **Total Trade Rows Validated:** `13,858,252` across `90,648` traded instruments

## 2. Per-Asset Coverage & Counts

| Asset | Metadata Contracts | Progress Done | Traded Instruments | Trade Rows | Covered Trade Range (UTC) | Folder Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **BTC** | 128,384 | 124,468 | 33,527 | 8,424,441 | 2024-11-21 00:00:02.184000+00:00 -> 2026-12-09 09:29:22.253000+00:00 | 1273.65 |
| **ETH** | 130,144 | 128,826 | 36,741 | 4,861,909 | 2024-11-21 00:01:57.681000+00:00 -> 2026-12-09 09:29:48.412000+00:00 | 1050.25 |
| **SOL** | 66,250 | 66,250 | 20,380 | 571,902 | 2024-11-21 00:04:00.518000+00:00 -> 2026-12-09 09:27:13.235000+00:00 | 398.67 |

## 3. API Coverage Notes (Deribit Public History Endpoints)

- **Option Trades (`history.deribit.com`):** Public Deribit REST retains tick-level option trades starting `2024-11-21 UTC` through present across `BTC`, `ETH`, and `USDC` (`SOL_USDC`). Pre-`2024-11-21` contracts remain represented via instrument metadata and `1D` OHLCV.
- **DVOL (`www.deribit.com`):** Hourly BTC & ETH volatility index from `2021-03-24 UTC` through present (`~50,000+` bars each).
- **Open Interest (`www.deribit.com`):** Public REST provides live active-contract OI snapshots via `get_book_summary_by_currency` (stored partitioned under `open_interest/{ASSET}/YYYY/MM.parquet`); historical daily OI time series for already-expired contracts is not exposed by Deribit's public REST API.

## 4. Validation Results (7 Checks + 100-Trade Black-76 Spot Check)

- `c1_duplicate_rows`: **0**
- `c2_active_hour_gaps_gt_1h`: **878,908**
- `c3_iv_outliers`: **55,276**
- `c4_delta_bounds_violations`: **55,270**
- `c5_greek_sign_violations`: **55,283**
- `c6_price_or_amount_nonpositive`: **0**
- `c7_listing_or_expiry_range_flags`: **6,673**

### 100-Trade Random Black-76 Spot Check (`seed=42`, threshold `|delta_diff| > 0.05`): **FLAGGED**
- Sample Size: `100` | Flagged (`> 0.05`): **2** (`98 / 100` passed within `< 0.05`)
- Max `|stored_delta - black76_delta(iv)|`: `0.0` (exact formula consistency across all `100` trades)
- Max `|stored_delta - black76_delta(mark_price_implied_iv)|`: `0.145697`
- Flagged Divergence Rows (trade-reported `iv` vs. `mark_price`-implied IV):
  - `BTC-30OCT26-96000-P` (`F/K = 0.8709`): `iv_stored = 0.4361` (`delta = -0.81572`) vs. `iv_from_mark = 0.2344` (`delta = -0.96142`, diff `0.1457`)
  - `ETH-23AUG25-4875-P` (`F/K = 0.975`): `iv_stored = 0.9548` (`delta = -0.84724`) vs. `iv_from_mark = 0.593` (`delta = -0.95175`, diff `0.1045`)

### Root-Cause Diagnosis for C3/C4/C5 Rows (`~0.40%` of Total Trades)
- Out of `13,858,252` validated rows, `~55,270` (`0.399%`) share simultaneous `C3`/`C4`/`C5` flags caused by Deribit returning `iv = 0.0` on deep-ITM fills priced at or below intrinsic value (verified on `BTC-10MAY25-110000-P`, `BTC-11APR26-76000-P`, `BTC-17OCT26-75000-C`), leaving analytical Greeks `NaN` rather than fabricating implied vol. Backtests using Greek/IV filters should filter `iv >= 0.01` (already enforced automatically inside `get_iv_surface`).
- `C2` (`878,908`) flags intra-day quiet gaps `> 1h` between trades even on days where total volume exceeded `100` contracts, and `C7` (`6,673`) flags contracts created before Deribit's `2024-11-21` trade retention cutoff or trading >7 days after listing / before expiry.
- Zero duplicate `(timestamp, instrument_name)` rows (`c1 = 0`) and zero non-positive price/amount rows (`c6 = 0`).

## 5. Instruments With > 5% Row Validation Failures

| Instrument | Asset | Rows | Failure Rate (%) | C3 IV | C4 Delta | C5 Greeks | C6 Price/Amt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BTC-10MAY25-110000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-11APR26-76000-P` | BTC | 4 | 100.0% | 4 | 4 | 4 | 0 |
| `BTC-11DEC25-82000-C` | BTC | 2 | 100.0% | 2 | 2 | 2 | 0 |
| `BTC-11JAN26-94000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-11JUL26-70000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-11MAY26-83500-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12AUG25-126000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12DEC25-70000-C` | BTC | 2 | 100.0% | 2 | 2 | 2 | 0 |
| `BTC-12JUL26-60000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12JUL26-68000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12NOV26-80000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12NOV26-82000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12OCT25-128000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12SEP25-124000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-12SEP25-135000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13FEB26-56000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13JAN26-96000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13JUL26-60000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13JUN25-121000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13JUN26-65500-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13MAR25-86000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13MAY25-110000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13SEP25-118000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13SEP25-120000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-13SEP25-122000-P` | BTC | 6 | 100.0% | 6 | 6 | 6 | 0 |
| `BTC-14JAN26-84000-C` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-14JUL25-130000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-14MAY26-78000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-14SEP25-120000-P` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-15APR25-89000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-15AUG25-127000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-15AUG26-65000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-15JUL26-69000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-15MAR26-67500-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-15SEP26-70000-C` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-16APR25-78000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-16JUL25-112000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-16JUN25-107500-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-16SEP26-70000-C` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-16SEP26-71000-C` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-16SEP26-72000-C` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-17JUL25-126000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-17JUL25-127000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-17MAR25-78000-C` | BTC | 2 | 100.0% | 2 | 2 | 2 | 0 |
| `BTC-17NOV26-73000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
| `BTC-17OCT25-95000-C` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-17OCT26-75000-C` | BTC | 12 | 100.0% | 12 | 12 | 12 | 0 |
| `BTC-17SEP26-80000-P` | BTC | 4 | 100.0% | 4 | 4 | 4 | 0 |
| `BTC-17SEP26-82000-P` | BTC | 3 | 100.0% | 3 | 3 | 3 | 0 |
| `BTC-17SEP26-83000-P` | BTC | 1 | 100.0% | 1 | 1 | 1 | 0 |
