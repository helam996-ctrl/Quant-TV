"""Phase 3 tests: quant_sdk causality/lookahead check, hash-keyed Run Store, Trial Registry, and SSE jobs."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quant_sdk import (
    CausalDataView,
    Intent,
    LookaheadViolationError,
    Strategy,
    StrategyDescribe,
    verify_no_lookahead,
)
from quanttv_app.data.store import get_conn
from quanttv_app.engines.costs import CostConfig
from quanttv_app.main import app
from quanttv_app.runner import execute_strategy_run, load_binance_perp_df, register_strategy
from quanttv_app.runner.worker import _REGISTRY


class _CausalSmaCross(Strategy):
    strategy_id = "test_causal_sma"
    name = "Test Causal SMA Cross"
    group_id = "perp_strategies"
    asset_class = "perp"
    PARAMS = {"fast": 3, "slow": 6}
    DEFAULT_FILTERS = {"require_green": False}

    def describe(self) -> StrategyDescribe:
        return StrategyDescribe(title=self.name, subtitle="Unit test causal SMA")

    def on_bar(self, data: CausalDataView, chain=None) -> Intent:  # type: ignore[override]
        if len(data) < self.PARAMS["slow"]:
            return Intent(action="hold")
        sl = data.slice()
        fast = float(sl["close"].tail(self.PARAMS["fast"]).mean())
        slow = float(sl["close"].tail(self.PARAMS["slow"]).mean())
        self.plot("fast_sma", str(data.time), fast)
        if fast > slow:
            if self.filters.get("require_green") and data.close <= data.open:
                return Intent(action="exit")
            return Intent(action="long", reason=self.reason("fast_above_slow"))
        return Intent(action="short", reason="fast_below_slow")


class _LeakyLookaheadStrategy(Strategy):
    strategy_id = "test_leaky_lookahead"
    name = "Test Leaky"

    def generate_perp_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        future_up = df["close"].shift(-1) > df["close"]
        return pd.DataFrame(
            {
                "signal": [1 if bool(v) else -1 for v in future_up.fillna(False)],
                "exit": [False] * len(df),
            },
            index=df.index,
        )


def _sample_df(n: int = 30) -> pd.DataFrame:
    t0 = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    closes = [100.0 + ((i % 9) - 4) * 2.0 + i * 0.3 for i in range(n)]
    return pd.DataFrame(
        {
            "open_time": [t0 + timedelta(hours=4 * i) for i in range(n)],
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [1000.0] * n,
            "funding_rate": [0.0001] * n,
        }
    )


def test_causal_view_and_lookahead_guard() -> None:
    df = _sample_df(25)
    view = CausalDataView(df, 5)
    assert view.get("close", 0) == float(df["close"].iloc[5])
    assert view.get("close", -1) == float(df["close"].iloc[4])
    with pytest.raises(LookaheadViolationError):
        view.get("close", 1)

    ok_causal, mismatches_c = verify_no_lookahead(_CausalSmaCross, df)
    assert ok_causal is True
    assert mismatches_c == []

    ok_leaky, mismatches_l = verify_no_lookahead(_LeakyLookaheadStrategy, df)
    assert ok_leaky is False
    assert len(mismatches_l) > 0


def test_hash_cache_soft_delete_and_sse_lifecycle() -> None:
    register_strategy(_CausalSmaCross, sync_db=True)
    try:
        df = _sample_df(32)

        rid1, res1, hit1 = execute_strategy_run(
            _CausalSmaCross,
            asset="BTCUSDT",
            timeframe="4h",
            cost_config=CostConfig.preset("base"),
            force_rerun=True,
            df_override=df,
        )
        rid2, res2, hit2 = execute_strategy_run(
            _CausalSmaCross,
            asset="BTCUSDT",
            timeframe="4h",
            cost_config=CostConfig.preset("base"),
            force_rerun=False,
            df_override=df,
        )
        assert rid1 == rid2
        assert hit1 is False
        assert hit2 is True
        assert res1.metrics.net_profit_usd == pytest.approx(res2.metrics.net_profit_usd)
        assert "fast_sma" in res1.plot_series

        # Check API endpoints: restore if left soft-deleted from earlier run, list, soft-delete preserves trial count, restore
        client = TestClient(app)
        client.post("/api/v1/strategies/test_causal_sma/restore")
        s_list = client.get("/api/v1/strategies").json()
        assert any(s["id"] == "test_causal_sma" for s in s_list)
        trials_before = client.get("/api/v1/shell").json()["trial_registry"]["total_trials"]
        assert trials_before >= 1

        del_res = client.delete("/api/v1/strategies/test_causal_sma").json()
        assert del_res["deleted"] is True
        assert del_res["trial_registry_preserved"] >= trials_before
        s_after_del = client.get("/api/v1/strategies").json()
        assert not any(s["id"] == "test_causal_sma" for s in s_after_del)

        rest_res = client.post("/api/v1/strategies/test_causal_sma/restore").json()
        assert rest_res["deleted"] is False

        # Load real Binance BTCUSDT 4h slice & test SSE + background POST /runs
        real_df = load_binance_perp_df("BTCUSDT", "4h", start_date="2024-01-01", end_date="2024-02-01")
        assert not real_df.empty
        sub = client.post(
            "/api/v1/runs",
            json={
                "strategy_id": "test_causal_sma",
                "asset": "BTCUSDT",
                "timeframe": "4h",
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
                "cost_mode": "base",
            },
        ).json()
        run_id = sub["run_id"]
        with client.stream("GET", f"/api/v1/runs/{run_id}/events") as stream:
            body = "".join(stream.iter_text())
            assert "completed" in body

        fetched = client.get(f"/api/v1/runs/{run_id}").json()
        assert fetched["strategy_id"] == "test_causal_sma"
        assert fetched["metrics"]["trades_count"] > 0
    finally:
        _REGISTRY.pop("test_causal_sma", None)
        conn = get_conn()
        try:
            conn.execute("DELETE FROM strategies WHERE id = ?", ("test_causal_sma",))
            conn.commit()
        finally:
            conn.close()
