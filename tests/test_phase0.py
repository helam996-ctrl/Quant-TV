"""Phase 0 contract, no-legacy-import guard, and sign-first formatter tests."""

from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient

from quanttv_app.core.formatters import fmt_signed_pct, fmt_signed_usd, fmt_utc_timestamp
from quanttv_app.main import app

ROOT = Path(__file__).resolve().parent.parent


def test_phase0_never_imports_legacy() -> None:
    for pkg in ("quant_sdk", "quanttv_app"):
        for py in (ROOT / pkg).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("legacy"), f"{py} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("legacy"), f"{py} imports {node.module}"


def test_phase0_sign_first_formatters() -> None:
    assert fmt_signed_usd(-14.10) == "-$14.10"
    assert fmt_signed_usd(1579.62) == "+$1,579.62"
    assert fmt_signed_usd(0.0) == "$0.00"
    assert fmt_signed_pct(-61.21) == "-61.21%"
    assert fmt_signed_pct(23.26) == "+23.26%"
    assert fmt_utc_timestamp(1700000000) == "2023-11-14 22:13"


def test_phase0_api_shell_and_no_monaco() -> None:
    pkg_json = (ROOT / "frontend" / "package.json").read_text(encoding="utf-8")
    assert "monaco" not in pkg_json.lower()

    client = TestClient(app)
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["version"] == "2.0.0"

    sh = client.get("/api/v1/shell")
    assert sh.status_code == 200
    body = sh.json()
    assert len(body["groups"]) == 2
    assert [g["id"] for g in body["groups"]] == ["options_strategies", "perp_strategies"]
    assert body["live_broker"]["message"] == "Not enabled"
    assert body["trial_registry"]["total_trials"] >= 0
    strat_ids = [s["id"] for s in client.get("/api/v1/strategies").json()]
    assert "sr_bear_breakout" in strat_ids
