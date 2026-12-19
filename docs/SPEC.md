# QUANTTV: TOTAL REBUILD (COMPACT, ZERO-ERROR SPEC)

Reference screenshots: `ui_reference/01..07_*.png`.

## 0. WORK PROTOCOL
1. One phase at a time (Section 11). Each phase ends with `make check` (`openapi-ts` + `ruff` + `mypy` + `tsc` + `pytest -q` + `npm run build` + Playwright smoke) green.
2. Zero placeholders, TODOs, or mock numbers; missing data renders an empty state.
3. Pinned versions: Python 3.11, FastAPI, Pydantic v2, DuckDB, pandas, numpy, scipy; React 18, Vite 5, TypeScript 5, `lightweight-charts@4.2.x`, `@tanstack/react-table`, `@tanstack/react-virtual`.
4. One contract: Pydantic v2 -> OpenAPI -> TS types.
5. Fail loudly: API `{error, detail, where}`; Playwright fails on any `console.error`.
6. Determinism: hash-keyed runs with seed; identical inputs give identical outputs.
7. Background workers with progress streaming; partial results stream cleanly.
8. Terse docs: maintain `docs/DECISIONS.md` and `docs/STATE.md` (max 15 lines).

## 1-10. CORE MODULES
- Archive v1 to `legacy/strategy_tester_v1/` (never imported). Parity baselines in `tests/parity/*.json`.
- Global UI: 8 left-rail icons (Chart/Inspector, Overview, Performance, Yearly, Trades, Research Funnel, Ablation/Compare, Data), group tabs, sign-first numbers (`-$14.10`, `-61.21%`), `YYYY-MM-DD HH:mm` UTC, right Perp Watchlist, TV charts (`lightweight-charts 4.2`).
- Cost & Scenario controls (`Base`, `2x Stress`, `Custom`, 1x-5x multiplier, up to 4 scenarios compared).
- 7-Tab Trade Inspector (`Timeline & Reason`, `Chart`, `Options Legs`, `Chain Snapshot`, `Greeks & IV Path`, `Raw Deribit Data`, `P&L & Loss Causes`).
- Data Layer (`tardis_csv`, `deribit_json`, `generic_table`, Binance OHLCV + funding, Black-76 audit, Deribit explorer).
- Engines: Perp, Options (inverse + linear USDC, Deribit fees, settlement, margin), Spot, Dated Futures, Cross-instrument; NSE/US stubs "Not available".
- Funnel v2 (`gates.yaml`, `G1`–`G7`, cell `(asset, timeframe)`, `PASS`/`FAIL`/`INCONCLUSIVE`, no median across timeframes), TradingView parity CSV diff, Holdout one-way unlock, Yearly & 1h Live Sim, Edge Lab + persistent Trial Registry + Deflated Sharpe.
- Phases 0..8 matching Section 11 + Section 12 Honesty rules.
