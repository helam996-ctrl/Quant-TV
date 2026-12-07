"""FastAPI backend serving the Kalshi-style Quantitative Research Terminal."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Quant Research Terminal", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return df.where(pd.notnull(df), None).to_dict(orient="records")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def get_overview():
    config = _read_json(ROOT_DIR / "research" / "config.json")
    stage0 = _read_json(ROOT_DIR / "outputs" / "stage0_report.json")
    funnel_counts = _read_json(ROOT_DIR / "outputs" / "funnel_counts.json")
    funnel_rows = _read_csv_records(ROOT_DIR / "outputs" / "funnel_summary.csv")
    survivors = _read_csv_records(ROOT_DIR / "outputs" / "survivors.csv")
    results = _read_csv_records(ROOT_DIR / "outputs" / "results.csv")
    for r in results:
        if isinstance(r.get("per_year_pnl"), str):
            try:
                r["per_year_pnl"] = json.loads(r["per_year_pnl"])
            except Exception:
                pass

    ledger = []
    ledger_path = ROOT_DIR / "outputs" / "run_ledger.log"
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ledger.append(json.loads(line))

    return JSONResponse(
        {
            "config": config,
            "stage0": stage0,
            "funnel_counts": funnel_counts,
            "funnel_rows": funnel_rows,
            "survivors": survivors,
            "results": results,
            "ledger": ledger,
        }
    )


@app.get("/api/data-audit")
def get_data_audit():
    dq = _read_json(ROOT_DIR / "data" / "research" / "data_quality_audit.json") or []
    funding = _read_json(ROOT_DIR / "data" / "binance" / "funding_manifest.json") or []
    manifest = _read_csv_records(ROOT_DIR / "data" / "binance" / "manifest.csv")
    return JSONResponse({"data_quality": dq, "funding": funding, "binance_manifest": manifest})


@app.get("/api/legacy-1h/{strategy_id}")
def get_legacy_1h(strategy_id: str):
    if strategy_id == "force_index":
        base = ROOT_DIR / "backtests" / "force_index_1h"
    elif strategy_id == "pvo_macd":
        base = ROOT_DIR / "backtests" / "pvo_macd_1h"
    else:
        raise HTTPException(status_code=404, detail="Unknown strategy")

    tv_json = _read_json(base / "tv_1h_results.json") or []
    live_json = _read_json(base / "live_1m_results.json") or []
    yr_agg = _read_csv_records(base / "yearly" / "yearly_aggregate_summary.csv")
    yr_live = _read_csv_records(base / "yearly" / "yearly_live_1m.csv")
    yr_tv = _read_csv_records(base / "yearly" / "yearly_tv_1h.csv")

    return JSONResponse(
        {
            "strategy": strategy_id,
            "tv_1h": tv_json,
            "live_1m": live_json,
            "yearly_aggregate": yr_agg,
            "yearly_live_1m": yr_live,
            "yearly_tv_1h": yr_tv,
        }
    )
