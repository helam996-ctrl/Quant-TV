# QuantTV Strategy Research Terminal (v2.0)

QuantTV v2 is a unified multi-asset quantitative research platform for Perpetual Futures, Crypto Options, Spot, Dated Futures, and Cross-Instrument strategies backed by Binance OHLCV/funding and Deribit options data.

## Quick Start

```powershell
# Run full lint, typecheck, OpenAPI->TS codegen, pytest, Vite build & Playwright smoke
python3.11 scripts/check.py

# Pre-compute default cached strategy runs into runs/
python3.11 scripts/precompute_all.py

# Launch unified QuantTV v2 terminal (serves FastAPI API + production React UI)
python3.11 -m uvicorn quanttv_app.main:app --host 127.0.0.1 --port 8502
```

## Architecture
- **`quant_sdk/`**: Strategy SDK (`Strategy`, `PARAMS`, `describe()`, strictly causal `CausalDataView`, `CausalChainView`, Pine-faithful indicators, automated `verify_no_lookahead`).
- **`quanttv_app/data/`**: Normalized data layer (`tardis_csv`, `deribit_json`, `generic_table`), SQLite metadata (`runs/quanttv.db`), causal Deribit trade/chain explorer, and 100-trade Black-76 audit.
- **`quanttv_app/engines/`**: Single source of truth for transaction/funding/delivery costs (`costs.py`), metrics & loss-cause taxonomy (`metrics.py`), `PerpSimulator`, `OptionsSimulator` (inverse BTC/ETH + linear USDC SOL), `SpotSimulator`, `FuturesSimulator`, and `CrossInstrumentSimulator`.
- **`quanttv_app/research/`**: Funnel v2 (`gates.yaml` G1–G7 per-cell verdicts, `INCONCLUSIVE`/`FRAGILE` checks), one-way Holdout vault (`2024–2025`), 4-scenario Cost Sensitivity, TradingView CSV parity, Component Ablation (`FILTER_COUNT_CUTTER`), Parameter Plateau, and Deflated Sharpe using persistent Trial Registry `N`.
- **`frontend/`**: React 18 + TypeScript + Vite 5 + `lightweight-charts@4.2.1` + `@tanstack/react-table` / `@tanstack/react-virtual` dark navy terminal.
