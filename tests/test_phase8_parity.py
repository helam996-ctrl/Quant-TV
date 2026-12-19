"""Phase 8 verification: 2-tab layout + sr_bear_breakout causal checks + parity oracles + docs intact."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from quant_sdk import verify_no_lookahead
from quanttv_app.main import app
from quanttv_app.runner.worker import list_registered_strategies, load_binance_perp_df
from quanttv_app.strategies.perp.sr_bear_breakout import SrBearBreakoutStrategy

ROOT = Path(__file__).resolve().parent.parent


def test_clean_two_tab_slate_and_sdk_lookahead() -> None:
    assert [cls.strategy_id for cls in list_registered_strategies()] == ["sr_bear_breakout"]
    client = TestClient(app)
    groups = client.get("/api/v1/strategy-groups").json()
    assert [g["id"] for g in groups] == ["options_strategies", "perp_strategies"]
    assert [g["name"] for g in groups] == ["Options Strategies", "Perp Strategies"]
    assert [s["id"] for s in client.get("/api/v1/strategies").json()] == ["sr_bear_breakout"]

    df15 = load_binance_perp_df("BTCUSDT", "15m", start_date="2023-06-01", end_date="2023-09-01")
    assert not df15.empty
    ok, mismatches = verify_no_lookahead(SrBearBreakoutStrategy, df15.head(240))
    assert ok, f"Lookahead violation: {mismatches}"

    df45 = load_binance_perp_df("BTCUSDT", "45m", start_date="2023-06-01", end_date="2023-09-01")
    assert not df45.empty


def test_parity_oracles_and_docs_exist() -> None:
    parity_files = list((ROOT / "tests" / "parity").glob("*.json"))
    assert len(parity_files) >= 5
    for pf in parity_files:
        data = json.loads(pf.read_text(encoding="utf-8"))
        assert "strategy" in data
    assert (ROOT / "docs" / "PARITY_REPORT.md").exists()
    assert (ROOT / "README.md").exists()
