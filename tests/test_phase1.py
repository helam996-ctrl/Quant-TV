"""Phase 1 tests: Data adapters, raw column preservation, Black-76 accuracy, causal chain rebuild, and health."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from quanttv_app.data.adapters import normalize_options_file
from quanttv_app.data.black76 import black76_greeks, implied_vol_black76
from quanttv_app.data.explorer import build_causal_chain_at, run_100_trade_black76_audit
from quanttv_app.main import app


def test_phase1_black76_roundtrip_and_audit() -> None:
    b = black76_greeks(90_000.0, 95_000.0, 7.0 / 365.25, 0.65, "C")
    assert b.price_usd > 0 and 0.0 < b.delta < 0.5
    iv_back = implied_vol_black76(b.price_usd, 90_000.0, 95_000.0, 7.0 / 365.25, "C")
    assert iv_back is not None and abs(iv_back - 0.65) < 1e-3

    audit = run_100_trade_black76_audit(seed=42, sample_size=30)
    assert audit["sample_size"] == 30
    assert audit["median_delta_err"] < 0.01


def test_phase1_adapter_preserves_raw_columns_and_causal_chain(tmp_path: Path) -> None:
    csv_p = tmp_path / "tardis_sample.csv"
    csv_p.write_text(
        "timestamp,symbol,mark_iv,mark_price,index_price,amount,custom_col\n"
        "1733990000000,BTC-27DEC24-100000-C,62.0,0.035,98000,2.5,keep_me\n"
        "1733999000000,BTC-27DEC24-105000-C,64.0,0.020,98500,1.5,future_bar\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "norm"
    res = normalize_options_file(csv_p, out_dir)
    assert res["rows_imported"] == 2
    df = pd.read_parquet(res["files_written"][0])
    assert "raw_json" in df.columns
    assert json.loads(df.iloc[0]["raw_json"])["custom_col"] == "keep_me"

    # Synthetic raw trade dir to verify strict timestamp <= cutoff
    raw_dir = tmp_path / "trades" / "BTC" / "2024" / "12"
    raw_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "timestamp": 1733980000000,
                "instrument_name": "BTC-27DEC24-100000-C",
                "expiry": "2024-12-27",
                "strike": 100000.0,
                "option_type": "C",
                "price": 0.035,
                "amount": 2.0,
                "index_price": 98000.0,
                "mark_price": 0.035,
                "iv": 62.0,
            },
            {
                "timestamp": 1733995000000,
                "instrument_name": "BTC-27DEC24-110000-C",
                "expiry": "2024-12-27",
                "strike": 110000.0,
                "option_type": "C",
                "price": 0.015,
                "amount": 1.0,
                "index_price": 99000.0,
                "mark_price": 0.015,
                "iv": 65.0,
            },
        ]
    ).to_parquet(raw_dir / "BTC-27DEC24-100000-C.parquet", index=False)

    snap = build_causal_chain_at("BTC", 1733985000000, base_dir=tmp_path / "trades")
    insts = {r["instrument_name"] for r in snap["rows"]}
    assert "BTC-27DEC24-100000-C" in insts
    assert "BTC-27DEC24-110000-C" not in insts


def test_phase1_data_api_endpoints() -> None:
    client = TestClient(app)
    r_h = client.get("/api/v1/data/health")
    assert r_h.status_code == 200
    assert len(r_h.json()) == 3

    r_exp = client.get("/api/v1/data/explorer?underlying=BTC&limit=10")
    assert r_exp.status_code == 200
    assert r_exp.json()["total_matched"] <= 10
