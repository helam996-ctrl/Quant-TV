"""Phase 6 tests: gates.yaml, Funnel v2 (INCONCLUSIVE/FRAGILE/PASS/FAIL), 4-scenario compare, TV parity."""

from __future__ import annotations

from fastapi.testclient import TestClient

from quanttv_app.main import app
from quanttv_app.research.funnel import evaluate_perp_funnel
from quanttv_app.runner.worker import register_strategy
from tests.test_phase4 import _cleanup_temp, _TempPerpSma


def test_funnel_v2_compare_yearly_and_tv_parity() -> None:
    client = TestClient(app)

    g_res = client.get("/api/v1/research/gates")
    assert g_res.status_code == 200
    assert g_res.json()["perp_gates"]["G1_min_trades_conclusive"] == 30

    register_strategy(_TempPerpSma, sync_db=False)
    try:
        f_data = evaluate_perp_funnel(
            strategy_id="_temp_perp_sma",
            assets=["BTCUSDT", "ETHUSDT"],
            timeframes=["2h", "4h"],
            scaling_mode="bar_count",
            seed=42,
        )
        assert len(f_data["gates"]) == 7
        assert len(f_data["cells"]) == 4
        assert f_data["monte_carlo"]["n_sims"] == 1000
        assert f_data["random_baseline"]["n_sims"] == 200

        cmp_res = client.post(
            "/api/v1/research/compare",
            json={
                "strategy_id": "_temp_perp_sma",
                "asset": "BTCUSDT",
                "timeframe": "4h",
                "presets": ["zero", "base", "stress_2x", "bybit"],
            },
        )
        assert cmp_res.status_code == 200
        scens = cmp_res.json()["scenarios"]
        assert len(scens) == 4
        assert scens[0]["metrics"]["net_profit_usd"] >= scens[2]["metrics"]["net_profit_usd"]

        yr_res = client.get("/api/v1/research/yearly-livesim?strategy_id=_temp_perp_sma&asset=BTCUSDT&timeframe=4h")
        assert yr_res.status_code == 200
        assert yr_res.json()["live_sim_parity"]["status"] == "PASS"

        base_run_id = scens[1]["run_id"]
        run_obj = client.get(f"/api/v1/runs/{base_run_id}").json()
        csv_lines = ["Date/Time,Type,Price USDT"]
        for tr in run_obj["trades"]:
            csv_lines.append(f"{tr['entry_time']},Entry {tr['side'].capitalize()},{tr['entry_price']}")
        tv_res = client.post("/api/v1/research/tv-parity", json={"run_id": base_run_id, "csv_text": "\n".join(csv_lines)})
        assert tv_res.status_code == 200
        assert tv_res.json()["status"] == "PASS"
        assert tv_res.json()["match_pct"] >= 95.0
    finally:
        _cleanup_temp("_temp_perp_sma")
