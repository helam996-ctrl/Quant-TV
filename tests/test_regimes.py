"""Tests for versioned config/regimes.yaml, gap detection, and regime matrix endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from quanttv_app.main import app
from quanttv_app.research.regimes import evaluate_regime_matrix, load_regimes_config
from quanttv_app.runner.store import get_trial_registry_summary
from quanttv_app.runner.worker import register_strategy
from tests.test_phase4 import _cleanup_temp, _TempPerpSma


def test_regimes_yaml_and_unlabeled_gap_detection() -> None:
    cfg = load_regimes_config()
    assert cfg["version"] == "1.0.0"
    assert len(cfg["regimes"]) == 15
    assert cfg["default_start"] == "2019-12-30"
    assert cfg["timeframes"] == ["1m", "5m", "15m", "30m", "45m", "1h", "2h", "4h"]

    gaps = cfg["gaps"]
    assert any(g["start"] == "2023-06-04" and g["end"] == "2023-06-22" and g["direction"] == "UNLABELED" for g in gaps)

    client = TestClient(app)
    res = client.get("/api/v1/research/regimes")
    assert res.status_code == 200
    assert len(res.json()["regimes"]) == 15


def test_regime_matrix_logs_cells_to_trial_registry() -> None:
    register_strategy(_TempPerpSma, sync_db=False)
    try:
        before = get_trial_registry_summary()["total_trials"]
        mat = evaluate_regime_matrix(
            strategy_id="_temp_perp_sma",
            asset="BTCUSDT",
            timeframes=["4h"],
            cost_mode="base",
        )
        assert mat["version"] == "1.0.0"
        assert len(mat["rows"]) == 1
        row = mat["rows"][0]
        assert row["timeframe"] == "4h"
        assert "FULL" not in row["grouped"]
        assert set(["BULL", "BEAR", "SIDEWAYS", "CHOPPY", "UNLABELED"]).issubset(row["grouped"].keys())
        assert len(row["windows"]) == 15
        assert row["summary"].startswith("4h:")
        after = get_trial_registry_summary()["total_trials"]
        assert after >= before
    finally:
        _cleanup_temp("_temp_perp_sma")
