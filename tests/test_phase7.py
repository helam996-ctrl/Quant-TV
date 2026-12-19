"""Phase 7 tests: Edge Discovery Lab, Component Ablation, Param Sensitivity, DSR, and Holdout Guard."""

from __future__ import annotations

from fastapi.testclient import TestClient

from quanttv_app.main import app
from quanttv_app.research.edge_lab import compute_deflated_sharpe
from quanttv_app.runner.worker import register_strategy
from tests.test_phase4 import _cleanup_temp, _TempPerpSma


def test_deflated_sharpe_penalizes_trials() -> None:
    d_single = compute_deflated_sharpe(sharpe_obs=1.5, n_bars=4380, n_trials=1)
    d_many = compute_deflated_sharpe(sharpe_obs=1.5, n_bars=4380, n_trials=200)
    assert d_many["expected_max_null_sharpe"] > d_single["expected_max_null_sharpe"]
    assert d_many["dsr_probability"] < d_single["dsr_probability"]


def test_edge_lab_endpoint_and_holdout_guard() -> None:
    client = TestClient(app)
    register_strategy(_TempPerpSma, sync_db=False)
    try:
        yr_res = client.get("/api/v1/research/yearly-livesim?strategy_id=_temp_perp_sma&asset=BTCUSDT&timeframe=4h")
        assert yr_res.status_code == 200
        for yrow in yr_res.json()["yearly"]:
            if yrow["year"] in {"2024", "2025"}:
                assert yrow["locked"] is True
                assert yrow["trades"] == 0

        el_res = client.get("/api/v1/research/edge-lab?strategy_id=_temp_perp_sma&asset=BTCUSDT&timeframe=4h")
        assert el_res.status_code == 200
        el = el_res.json()
        assert len(el["ablation"]) >= 2
        assert len(el["sensitivity"]["rows"]) >= 3
        assert len(el["regimes"]) >= 4
        assert len(el["loss_causes"]) >= 1
        assert el["deflated_sharpe"]["n_trials_persistent"] >= 1
    finally:
        _cleanup_temp("_temp_perp_sma")
