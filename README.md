# Binance USDT-M Perpetual Historical Dataset

Pure Binance USDT-M perpetual futures OHLCV + order-flow datasets for 10 major crypto coins across 8 native timeframes (`1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`, `4h`), stored as compressed Apache Parquet files with no spot data mixed in.

## Symbols & Date Coverage (UTC)

| Symbol | USDT-M Perp Start | End (UTC) |
| --- | --- | --- |
| `BTCUSDT` | 2019-09-08 | 2026-12-07 |
| `ETHUSDT` | 2019-11-27 | 2026-12-07 |
| `XRPUSDT` | 2020-01-06 | 2026-12-07 |
| `LINKUSDT` | 2020-01-17 | 2026-12-07 |
| `ADAUSDT` | 2020-01-31 | 2026-12-07 |
| `BNBUSDT` | 2020-02-10 | 2026-12-07 |
| `DOGEUSDT` | 2020-07-10 | 2026-12-07 |
| `SOLUSDT` | 2020-09-14 | 2026-12-07 |
| `AVAXUSDT` | 2020-09-23 | 2026-12-07 |
| `NEARUSDT` | 2020-10-15 | 2026-12-07 |

## Directory Structure

- `data/binance/{SYMBOL}/{SYMBOL}_{INTERVAL}.parquet` — 80 perpetual-only Parquet files
- `data/binance/manifest.json` & `data/binance/manifest.csv` — dataset inventory and row counts
- `scripts/download_binance_history.py` — resumable USDT-M perpetual downloader (`data.binance.vision` + `fapi.binance.com`)
- `scripts/verify_data.py` — schema, monotonic timestamp, NaN, and completeness verifier

## Parquet Schema

| Column | Type | Description |
| --- | --- | --- |
| `open_time` | `timestamp[ms, tz=UTC]` | Candle open timestamp (strictly monotonic, unique) |
| `open`, `high`, `low`, `close` | `float64` | OHLC prices in USDT |
| `volume` | `float64` | Base asset volume |
| `close_time` | `timestamp[ms, tz=UTC]` | Candle close timestamp |
| `quote_volume` | `float64` | Quote asset volume (USDT) |
| `count` | `int64` | Number of trades |
| `taker_buy_volume` | `float64` | Taker buy base volume |
| `taker_buy_quote_volume` | `float64` | Taker buy quote volume (USDT) |

## Quick Usage

```python
import pandas as pd

df = pd.read_parquet("data/binance/BTCUSDT/BTCUSDT_15m.parquet")
```

To refresh or re-download specific pairs/timeframes:

```powershell
python3.11 scripts/download_binance_history.py --symbols BTCUSDT ETHUSDT --intervals 1h 4h --force
python3.11 scripts/verify_data.py
```



to run the dashboard 

python3.11 -m uvicorn dashboard.app:app --host 127.0.0.1 --port 8500
