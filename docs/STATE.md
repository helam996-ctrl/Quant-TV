# QuantTV Total Rebuild — State

- Active state: `ALL CHECKS GREEN` (ruff, mypy 37 files, tsc, 19 pytest unit, vite build, 7 Playwright UI tests)
- Topbar: 2 tabs (`Options Strategies` empty, `Perp Strategies` with `sr_bear_breakout` evaluated 2019–2023 on 5m/15m/30m/45m)
- TradingView chart & Equity curve fixed (`minBarSpacing: 0.05` + full-range OHLC aggregation from 2019 onward)
- Cutover: QuantTV v2 serving updated build on `http://127.0.0.1:8505`
- Issues: None
