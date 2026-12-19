"""Phase 4 backend API tests for Perp Futures assets, candles, runs, watchlist, and summary."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from quant_sdk import Strategy
from quanttv_app.data.store import get_conn
from quanttv_app.main import app
from quanttv_app.runner.worker import _REGISTRY, register_strategy


class _TempPerpSma(Strategy):
    strategy_id = "_temp_perp_sma"
    name = "Temp Perp SMA"
    group_id = "perp_strategies"
    asset_class = "perp"
    PARAMS = {"fast": 10, "slow": 30}
    DEFAULT_FILTERS = {"use_candle_dir": False}

    def generate_perp_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = df["close"].rolling(int(self.PARAMS["fast"])).mean()
        slow = df["close"].rolling(int(self.PARAMS["slow"])).mean()
        sig = [1 if f > s else (-1 if f < s else 0) for f, s in zip(fast, slow, strict=True)]
        if self.filters.get("use_candle_dir"):
            sig = [s if c != o else 0 for s, c, o in zip(sig, df["close"], df["open"], strict=True)]
        return pd.DataFrame({"signal": sig, "exit": [False] * len(df)}, index=df.index)


def _cleanup_temp(sid: str) -> None:
    _REGISTRY.pop(sid, None)
    conn = get_conn()
    try:
        conn.execute("DELETE FROM strategies WHERE id = ?", (sid,))
        conn.commit()
    finally:
        conn.close()


def test_perp_api_endpoints_real_data() -> None:
    client = TestClient(app)
    assets_res = client.get("/api/v1/perp/assets")
    assert assets_res.status_code == 200
    assets_data = assets_res.json()
    symbols = [a["symbol"] for a in assets_data["assets"]]
    assert "BTCUSDT" in symbols
    assert "4h" in assets_data["timeframes"]

    candles_res = client.get("/api/v1/perp/candles?symbol=BTCUSDT&timeframe=4h&limit=200")
    assert candles_res.status_code == 200
    c_bars = candles_res.json()["bars"]
    assert len(c_bars) == 200
    assert c_bars[0]["time"] < 1577836800  # Overview chart starts in 2019, not 2023!

    c45 = client.get("/api/v1/perp/candles?symbol=BTCUSDT&timeframe=45m&limit=200")
    assert c45.status_code == 200
    assert len(c45.json()["bars"]) == 200
    assert c45.json()["bars"][0]["time"] < 1577836800

    register_strategy(_TempPerpSma, sync_db=False)
    try:
        run_res = client.get("/api/v1/perp/run?strategy_id=_temp_perp_sma&symbol=BTCUSDT&timeframe=4h&cost_mode=base")
        assert run_res.status_code == 200
        run_data = run_res.json()
        assert run_data["status"] == "ok"
        assert run_data["metrics"]["trades_count"] > 50
        sum_trades = sum(t["net_pnl_usd"] for t in run_data["trades"])
        assert abs(sum_trades - run_data["metrics"]["net_profit_usd"]) < 0.1
        run_id = run_data["run_id"]
        assert run_id is not None

        perf_res = client.get(f"/api/v1/perp/performance-summary?run_id={run_id}")
        assert perf_res.status_code == 200
        rows = perf_res.json()
        assert len(rows) >= 10
        assert not any("--" in r["all_trades"] or "$-" in r["all_trades"] for r in rows)
    finally:
        _cleanup_temp("_temp_perp_sma")
