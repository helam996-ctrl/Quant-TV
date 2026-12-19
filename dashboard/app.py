"""FastAPI backend serving the TradingView-style Next.js Quantitative Terminal."""

from __future__ import annotations

import ast
from collections import OrderedDict
import json
import math
from pathlib import Path
import sys

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
WEB_OUT_DIR = ROOT_DIR / "web" / "out"

sys.path.insert(0, str(ROOT_DIR))
from research.engine import run_backtest_df  # noqa: E402
from research.guard import get_config, load_guarded_market_data, log_ledger  # noqa: E402
from analytics.data_loader import get_data_health  # noqa: E402
from analytics.evaluator import evaluate_registered_strategy  # noqa: E402
from strategies import list_strategies as list_registered_strategies, remove_strategy as remove_registered_strategy  # noqa: E402

app = FastAPI(title="Quant Research Terminal API", version="2.0.0")
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EvaluateReq(BaseModel):
    strategy_id: str
    symbol: str = "BTCUSDT"
    timeframe: str = "4h"
    split: str = "selection"
    allow_holdout: bool = False
    start_date: str | None = None
    end_date: str | None = None
    cost_cfg: dict = Field(default_factory=lambda: {"preset": "1x"})
    filters: dict = Field(default_factory=dict)
    hmm_enabled: bool = True
    hmm_config: dict = Field(default_factory=dict)
    initial_capital: float = 10_000.0
    seed: int = 42


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "quant-tv", "url": "http://127.0.0.1:8500"}


@app.get("/data/health")
def data_health():
    return get_data_health()


@app.get("/api/analytics/strategies")
def api_analytics_strategies(asset_class: str | None = None):
    return {"strategies": list_registered_strategies(asset_class)}


@app.delete("/api/analytics/strategies/{strategy_id}")
def api_remove_analytics_strategy(strategy_id: str):
    removed = remove_registered_strategy(strategy_id)
    cache_file = ROOT_DIR / "outputs" / "strategy_cache" / f"{strategy_id}.json"
    if cache_file.exists():
        cache_file.unlink()
    return {"removed": removed, "strategy_id": strategy_id}


@app.get("/api/analytics/cached/{strategy_id}")
def api_get_cached_strategy(strategy_id: str):
    cache_file = ROOT_DIR / "outputs" / "strategy_cache" / f"{strategy_id}.json"
    if cache_file.exists():
        return FileResponse(cache_file, media_type="application/json")
    res = evaluate_registered_strategy(strategy_id=strategy_id, symbol="BTC", start_date="2024-11-21", end_date="2026-05-01")
    if res.get("status") in ("ok", "no_trades"):
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(res, default=str), encoding="utf-8")
    return res


@app.post("/api/analytics/evaluate")
def api_analytics_evaluate(req: EvaluateReq):
    return evaluate_registered_strategy(
        strategy_id=req.strategy_id,
        symbol=req.symbol,
        timeframe=req.timeframe,
        split=req.split,
        allow_holdout=req.allow_holdout,
        start_date=req.start_date,
        end_date=req.end_date,
        cost_cfg=req.cost_cfg,
        filters=req.filters,
        hmm_enabled=req.hmm_enabled,
        hmm_config=req.hmm_config,
        initial_capital=req.initial_capital,
        seed=req.seed,
    )
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if (WEB_OUT_DIR / "_next").exists():
    app.mount("/_next", StaticFiles(directory=WEB_OUT_DIR / "_next"), name="next_assets")

_CHART_CACHE: OrderedDict[tuple[str, str, str, bool], dict] = OrderedDict()
MAX_CACHE = 12
MAX_CANDLES_RETURN = 200_000


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_records(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size <= 4:
        return []
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return []
    return df.where(pd.notnull(df), None).to_dict(orient="records")


@app.get("/")
def serve_index():
    next_index = WEB_OUT_DIR / "index.html"
    if next_index.exists():
        return FileResponse(next_index)
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def get_overview():
    config = _read_json(ROOT_DIR / "research" / "config.json")
    stage0 = _read_json(ROOT_DIR / "outputs" / "stage0_report.json")
    funnel_counts = _read_json(ROOT_DIR / "outputs" / "funnel_counts.json")
    funnel_rows = _read_csv_records(ROOT_DIR / "outputs" / "funnel_summary.csv")
    survivors = _read_csv_records(ROOT_DIR / "outputs" / "survivors.csv")
    stage3_monte_carlo = _read_json(ROOT_DIR / "outputs" / "stage3_monte_carlo.json")
    verdicts = _read_json(ROOT_DIR / "outputs" / "strategy_verdicts.json") or {}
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
            "stage3_monte_carlo": stage3_monte_carlo,
            "verdicts": verdicts,
            "results": results,
            "ledger": ledger,
        }
    )


def _remove_strategy_from_engine(strategy_id: str) -> None:
    """Safely prune strategy streamer class and factory branch from research/engine.py."""
    engine_path = ROOT_DIR / "research" / "engine.py"
    if not engine_path.exists():
        return
    src = engine_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)

    target_cls_name: str | None = None
    remove_ranges: list[tuple[int, int]] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "make_strategy":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.If)
                    and isinstance(stmt.test, ast.Compare)
                    and isinstance(stmt.test.left, ast.Name)
                    and stmt.test.left.id == "strategy_id"
                    and len(stmt.test.comparators) == 1
                    and isinstance(stmt.test.comparators[0], ast.Constant)
                    and stmt.test.comparators[0].value == strategy_id
                ):
                    remove_ranges.append((stmt.lineno, stmt.end_lineno or stmt.lineno))
                    for inner in stmt.body:
                        if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Call) and isinstance(inner.value.func, ast.Name):
                            target_cls_name = inner.value.func.id

    if target_cls_name:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == target_cls_name:
                remove_ranges.append((node.lineno, node.end_lineno or node.lineno))

    if not remove_ranges:
        return

    remove_line_nums: set[int] = set()
    for start_ln, end_ln in remove_ranges:
        for ln in range(start_ln, end_ln + 1):
            remove_line_nums.add(ln)

    new_src = "".join(line for idx, line in enumerate(lines, 1) if idx not in remove_line_nums)
    ast.parse(new_src)  # Syntax safety guard before writing
    engine_path.write_text(new_src, encoding="utf-8")


@app.delete("/api/strategies/{strategy_id}")
def delete_strategy(strategy_id: str):
    """Remove a strategy cleanly from config, engine, cache, and outputs."""
    cfg_path = ROOT_DIR / "research" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    orig_strats = cfg.get("strategies", [])
    if not any(s.get("id") == strategy_id for s in orig_strats):
        raise HTTPException(status_code=404, detail=f"Strategy not found: {strategy_id}")

    cfg["strategies"] = [s for s in orig_strats if s.get("id") != strategy_id]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Clear memory & stage12 cache
    for k in [k for k in list(_CHART_CACHE.keys()) if k[0] == strategy_id]:
        _CHART_CACHE.pop(k, None)
    cache_dir = ROOT_DIR / "outputs" / "stage12_cache"
    if cache_dir.exists():
        for pkl in cache_dir.glob(f"{strategy_id}_*.pkl"):
            pkl.unlink()

    _remove_strategy_from_engine(strategy_id)

    out_dir = ROOT_DIR / "outputs"
    for csv_name in ["results.csv", "funnel_summary.csv", "survivors.csv", "holdout_results.csv", "live_sim_comparison.csv", "stage3_monte_carlo.csv"]:
        p = out_dir / csv_name
        if p.exists() and p.stat().st_size > 4:
            try:
                df = pd.read_csv(p)
                if "strategy" in df.columns:
                    df = df[df["strategy"] != strategy_id]
                df.to_csv(p, index=False) if not df.empty else p.write_text("", encoding="utf-8")
            except pd.errors.EmptyDataError:
                p.write_text("", encoding="utf-8")

    verdicts_path = out_dir / "strategy_verdicts.json"
    verdicts = _read_json(verdicts_path) or {}
    verdicts.pop(strategy_id, None)
    verdicts_path.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

    stage0_path = out_dir / "stage0_report.json"
    stage0 = _read_json(stage0_path)
    if isinstance(stage0, dict):
        (stage0.get("stage_0a_lookahead") or {}).pop(strategy_id, None)
        (stage0.get("stage_0b_0d_fill_and_live_parity") or {}).pop(strategy_id, None)
        stage0_path.write_text(json.dumps(stage0, indent=2), encoding="utf-8")

    funnel_path = out_dir / "funnel_summary.csv"
    df_f = pd.read_csv(funnel_path) if funnel_path.exists() and funnel_path.stat().st_size > 4 else pd.DataFrame([])
    n_rem = len(df_f)
    old_fc = _read_json(out_dir / "funnel_counts.json") or {}
    funnel_counts = {
        "combinations_tested": n_rem,
        "pass_c1_pf_and_breadth": int(df_f["c1_pf_breadth"].sum()) if n_rem else 0,
        "pass_c2_min_trades": int(df_f["c2_min_trades"].sum()) if n_rem else 0,
        "pass_c3_positive_years": int(df_f["c3_pos_years"].sum()) if n_rem else 0,
        "pass_c4_ex_top5": int(df_f["c4_ex_top5"].sum()) if n_rem else 0,
        "pass_c5_adj_plateau": int(df_f["c5_adj_plateau"].sum()) if n_rem else 0,
        "pass_c6_stress_pf": int(df_f["c6_stress_pf"].sum()) if n_rem else 0,
        "pass_c7_random_95": int(df_f["c7_random_95"].sum()) if n_rem else 0,
        "number_passing_all_7": int(df_f["passed_all"].sum()) if n_rem else 0,
        "null_trials_evaluated": 200 * n_rem if n_rem else 0,
        "null_passes_c1_to_6": old_fc.get("null_passes_c1_to_6", 0) if n_rem else 0,
        "null_passes_all_7": old_fc.get("null_passes_all_7", 0) if n_rem else 0,
        "null_pass_rate": old_fc.get("null_pass_rate", 0.0) if n_rem else 0.0,
        "expected_to_pass_by_chance": old_fc.get("expected_to_pass_by_chance", 0.0) if n_rem else 0.0,
    }
    (out_dir / "funnel_counts.json").write_text(json.dumps(funnel_counts, indent=2), encoding="utf-8")

    mc_path = out_dir / "stage3_monte_carlo.json"
    mc_old = _read_json(mc_path) or {}
    mc_rows = [r for r in mc_old.get("rows", []) if r.get("strategy") != strategy_id]
    mc_status = "COMPLETED" if mc_rows else ("CLEAN_SLATE" if len(cfg["strategies"]) == 0 else "NO_SURVIVORS")
    mc_out = {
        "n_shuffles": 1000,
        "survivors_evaluated": funnel_counts["number_passing_all_7"],
        "status": mc_status,
        "guidance": "The 95th percentile drawdown is the number to budget for in live trading, not the backtest drawdown.",
        "rows": mc_rows,
    }
    mc_path.write_text(json.dumps(mc_out, indent=2), encoding="utf-8")

    charts_dir = out_dir / "charts"
    if len(cfg["strategies"]) == 0 and charts_dir.exists():
        for png in charts_dir.glob("*.png"):
            png.unlink()

    log_ledger("DASHBOARD", "STRATEGY_DELETED", {"strategy": strategy_id, "remaining": [s["id"] for s in cfg["strategies"]]})
    return JSONResponse({"deleted": strategy_id, "remaining_strategies": cfg["strategies"]})


@app.get("/api/data-audit")
def get_data_audit():
    dq = _read_json(ROOT_DIR / "data" / "research" / "data_quality_audit.json") or []
    funding = _read_json(ROOT_DIR / "data" / "binance" / "funding_manifest.json") or []
    manifest = _read_csv_records(ROOT_DIR / "data" / "binance" / "manifest.csv")
    return JSONResponse({"data_quality": dq, "funding": funding, "binance_manifest": manifest})


@app.get("/api/options-results")
def get_options_results():
    opt_path = ROOT_DIR / "outputs" / "options_strategy_results.json"
    data = _read_json(opt_path)
    val = _read_json(ROOT_DIR / "validation_report.json")
    val_summary = None
    if isinstance(val, dict):
        val_summary = {
            "instruments_checked": val.get("instruments_checked"),
            "rows_validated": val.get("rows_validated"),
            "violations_per_check": val.get("violations_per_check"),
            "spot_check_100_trades": {
                k: v for k, v in (val.get("spot_check_100_trades") or {}).items() if k != "sample_preview_10"
            },
            "per_asset_trade_summary": val.get("per_asset_trade_summary"),
        }
    if not data:
        return JSONResponse({"available": False, "validation": val_summary})
    return JSONResponse({"available": True, **data, "validation": val_summary})


@app.delete("/api/options-strategy")
def delete_options_strategy():
    opt_path = ROOT_DIR / "outputs" / "options_strategy_results.json"
    if opt_path.exists():
        opt_path.unlink()
    log_ledger("DASHBOARD", "OPTIONS_STRATEGY_DELETED", {"id": "weekly_hedged_calendar_spread"})
    return JSONResponse({"deleted": "weekly_hedged_calendar_spread", "available": False})


@app.get("/api/multi-time-options")
def get_multi_time_options():
    opt_path = ROOT_DIR / "outputs" / "multi_time_options_results.json"
    data = _read_json(opt_path)
    if not data:
        return JSONResponse({"available": False})
    return JSONResponse({"available": True, **data})


@app.delete("/api/multi-time-options")
def delete_multi_time_options():
    opt_path = ROOT_DIR / "outputs" / "multi_time_options_results.json"
    if opt_path.exists():
        opt_path.unlink()
    log_ledger("DASHBOARD", "MULTI_TIME_OPTIONS_DELETED", {"id": "multi_time_options"})
    return JSONResponse({"deleted": "multi_time_options", "available": False})


@app.get("/api/supertrend-options")
def get_supertrend_options():
    opt_path = ROOT_DIR / "outputs" / "supertrend_options_results.json"
    data = _read_json(opt_path)
    if not data:
        return JSONResponse({"available": False})
    return JSONResponse({"available": True, **data})


@app.delete("/api/supertrend-options")
def delete_supertrend_options():
    opt_path = ROOT_DIR / "outputs" / "supertrend_options_results.json"
    if opt_path.exists():
        opt_path.unlink()
    log_ledger("DASHBOARD", "SUPERTREND_OPTIONS_DELETED", {"id": "supertrend_options"})
    return JSONResponse({"deleted": "supertrend_options", "available": False})


@app.get("/api/legacy-1h/{strategy_id}")
def get_legacy_1h(strategy_id: str):
    if strategy_id in ("", "none", "null"):
        return JSONResponse(
            {
                "strategy": strategy_id,
                "tv_1h": [],
                "live_1m": [],
                "yearly_aggregate": [],
                "yearly_live_1m": [],
                "yearly_tv_1h": [],
            }
        )
    base = ROOT_DIR / "backtests" / f"{strategy_id}_1h"
    return JSONResponse(
        {
            "strategy": strategy_id,
            "tv_1h": _read_json(base / "tv_1h_results.json") or [],
            "live_1m": _read_json(base / "live_1m_results.json") or [],
            "yearly_aggregate": _read_csv_records(base / "yearly" / "yearly_aggregate_summary.csv"),
            "yearly_live_1m": _read_csv_records(base / "yearly" / "yearly_live_1m.csv"),
            "yearly_tv_1h": _read_csv_records(base / "yearly" / "yearly_tv_1h.csv"),
        }
    )


def _side_stats(trades: list[dict], side_filter: str | None = None) -> dict:
    sub = trades if side_filter is None else [t for t in trades if t["side"] == side_filter]
    n = len(sub)
    if n == 0:
        return {
            "trades": 0, "wins": 0, "losses": 0, "win_rate_pct": 0.0,
            "net_pnl": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
            "profit_factor": 0.0, "avg_trade": 0.0, "avg_win": 0.0,
            "avg_loss": 0.0, "win_loss_ratio": 0.0, "largest_win": 0.0,
            "largest_loss": 0.0, "avg_bars": 0.0, "fees": 0.0, "funding": 0.0,
        }
    wins = [t for t in sub if t["net_pnl_usd"] > 0]
    losses = [t for t in sub if t["net_pnl_usd"] <= 0]
    gp = sum(t["net_pnl_usd"] for t in wins)
    gl = sum(t["net_pnl_usd"] for t in losses)
    net = sum(t["net_pnl_usd"] for t in sub)
    pf = gp / abs(gl) if gl < 0 else (999.0 if gp > 0 else 0.0)
    aw = gp / len(wins) if wins else 0.0
    al = gl / len(losses) if losses else 0.0
    return {
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100.0 * len(wins) / n, 2),
        "net_pnl": round(net, 2),
        "gross_profit": round(gp, 2),
        "gross_loss": round(gl, 2),
        "profit_factor": round(pf, 3),
        "avg_trade": round(net / n, 2),
        "avg_win": round(aw, 2),
        "avg_loss": round(al, 2),
        "win_loss_ratio": round(abs(aw / al), 3) if al < 0 else (999.0 if aw > 0 else 0.0),
        "largest_win": round(max((t["net_pnl_usd"] for t in wins), default=0.0), 2),
        "largest_loss": round(min((t["net_pnl_usd"] for t in losses), default=0.0), 2),
        "avg_bars": round(sum(t["bars_held"] for t in sub) / n, 1),
        "fees": round(sum(t["fees_usd"] for t in sub), 2),
        "funding": round(sum(t["funding_paid_usd"] for t in sub), 2),
    }


def _compute_cached_chart_run(strategy: str, symbol: str, timeframe: str, stress: bool) -> dict:
    key = (strategy, symbol, timeframe, stress)
    if key in _CHART_CACHE:
        _CHART_CACHE.move_to_end(key)
        return _CHART_CACHE[key]

    cfg = get_config()
    asset_cfg = next((a for a in cfg["assets"] if a["symbol"] == symbol), None)
    if asset_cfg is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    active_ids = {s["id"] for s in cfg.get("strategies", [])}
    is_clean_slate = strategy in ("", "none", "null") and len(active_ids) == 0
    if not is_clean_slate and strategy not in active_ids:
        raise HTTPException(status_code=404, detail=f"Unknown strategy: {strategy}")
    if timeframe not in cfg["timeframes"]:
        raise HTTPException(status_code=404, detail=f"Unknown timeframe: {timeframe}")

    costs = cfg["costs_and_sizing"]
    fee = float(costs["stress_taker_fee_per_side"] if stress else costs["taker_fee_per_side"])
    slip_mult = float(costs["stress_slippage_multiplier"] if stress else 1.0)

    df = load_guarded_market_data(symbol, timeframe, split="selection", allow_holdout=False, stage="DASHBOARD_CHART")

    if is_clean_slate:
        times_sec = ((df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)
        opens = df["open"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        vols = df["volume"].to_numpy(dtype=np.float64)
        sma50 = df["close"].rolling(50).mean().to_numpy(dtype=np.float64)
        bnh_pct = ((float(closes[-1]) - float(closes[0])) / float(closes[0])) * 100.0 if len(closes) else 0.0
        bundle = {
            "meta": {
                "strategy": "",
                "symbol": symbol,
                "timeframe": timeframe,
                "stress": stress,
                "tick_size": float(asset_cfg["tick_size"]),
                "slippage_bps": float(asset_cfg["slippage_bps"]) * slip_mult,
                "taker_fee_pct": round(fee * 100.0, 4),
                "total_bars": len(times_sec),
                "buy_and_hold_pct": round(bnh_pct, 2),
                "exits_sl": 0,
                "exits_tp": 0,
                "exits_opp": 0,
            },
            "metrics": {"net_return_pct": 0.0, "max_drawdown_pct": 0.0, "max_drawdown_usd": 0.0},
            "summary": {"all": _side_stats([], None), "long": _side_stats([], "Long"), "short": _side_stats([], "Short")},
            "trades": [],
            "equity": [{"time": int(times_sec[0]), "value": 10000.0}, {"time": int(times_sec[-1]), "value": 10000.0}] if len(times_sec) else [],
            "_arrays": (times_sec, opens, highs, lows, closes, vols, sma50),
        }
        _CHART_CACHE[key] = bundle
        while len(_CHART_CACHE) > MAX_CACHE:
            _CHART_CACHE.popitem(last=False)
        return bundle

    df_f = pq.read_table(ROOT_DIR / "data" / "binance" / symbol / f"{symbol}_funding.parquet").to_pandas()
    ft = ((df_f["funding_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    fr = df_f["funding_rate"].to_numpy(dtype=np.float64)

    metrics, sim = run_backtest_df(
        strategy_id=strategy,
        symbol=symbol,
        timeframe=timeframe,
        df=df,
        tick_size=float(asset_cfg["tick_size"]),
        slippage_bps=float(asset_cfg["slippage_bps"]),
        taker_fee_rate=fee,
        initial_capital=float(costs["initial_capital"]),
        slippage_mult=slip_mult,
        funding_times_ms=ft,
        funding_rates=fr,
    )

    times_sec = ((df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    vols = df["volume"].to_numpy(dtype=np.float64)
    sma50 = df["close"].rolling(50).mean().to_numpy(dtype=np.float64)

    # Downsample equity curve to at most 2,500 points for instant UI rendering
    eq_n = len(sim.equity_close)
    step_eq = max(1, eq_n // 2500)
    equity_pts = [
        {"time": int(sim.bar_times_ms[i] // 1000), "value": round(float(sim.equity_close[i]), 2)}
        for i in range(0, eq_n, step_eq)
    ]
    if eq_n > 0 and equity_pts[-1]["time"] != int(sim.bar_times_ms[-1] // 1000):
        equity_pts.append({"time": int(sim.bar_times_ms[-1] // 1000), "value": round(float(sim.equity_close[-1]), 2)})

    trades_out: list[dict] = []
    cum_pnl = 0.0
    for idx, tr in enumerate(sim.trades, 1):
        cum_pnl += tr.net_pnl_usd
        notional = tr.entry_price * tr.qty
        ret_pct = (tr.net_pnl_usd / notional) * 100.0 if notional > 0 else 0.0
        # Exit time snapped to bar open time for exact candlestick marker alignment
        exit_bar_sec = int(times_sec[min(tr.exit_bar, len(times_sec) - 1)])
        entry_bar_sec = int(times_sec[min(tr.entry_bar, len(times_sec) - 1)])
        trades_out.append(
            {
                "id": idx,
                "side": tr.side,
                "entry_bar": tr.entry_bar,
                "exit_bar": tr.exit_bar,
                "entry_time": entry_bar_sec,
                "exit_time": exit_bar_sec,
                "entry_price": tr.entry_price,
                "exit_price": tr.exit_price,
                "sl_price": tr.sl_price,
                "tp_price": tr.tp_price,
                "qty": round(tr.qty, 6),
                "fees_usd": round(tr.fees_usd, 2),
                "funding_paid_usd": round(tr.funding_paid_usd, 2),
                "gross_pnl_usd": round(tr.gross_pnl_usd, 2),
                "net_pnl_usd": round(tr.net_pnl_usd, 2),
                "return_pct": round(ret_pct, 2),
                "cum_pnl_usd": round(cum_pnl, 2),
                "bars_held": max(1, tr.exit_bar - tr.entry_bar),
                "exit_reason": tr.exit_reason,
            }
        )

    bnh_pct = ((float(closes[-1]) - float(closes[0])) / float(closes[0])) * 100.0 if len(closes) else 0.0
    sl_c = sum(1 for t in trades_out if t["exit_reason"] == "Stop Loss")
    tp_c = sum(1 for t in trades_out if t["exit_reason"].startswith("Take Profit"))
    opp_c = sum(1 for t in trades_out if t["exit_reason"].startswith("Opposite"))

    bundle = {
        "meta": {
            "strategy": strategy,
            "symbol": symbol,
            "timeframe": timeframe,
            "stress": stress,
            "tick_size": float(asset_cfg["tick_size"]),
            "slippage_bps": float(asset_cfg["slippage_bps"]) * slip_mult,
            "taker_fee_pct": round(fee * 100.0, 4),
            "total_bars": len(times_sec),
            "buy_and_hold_pct": round(bnh_pct, 2),
            "exits_sl": sl_c,
            "exits_tp": tp_c,
            "exits_opp": opp_c,
        },
        "metrics": metrics,
        "summary": {
            "all": _side_stats(trades_out, None),
            "long": _side_stats(trades_out, "Long"),
            "short": _side_stats(trades_out, "Short"),
        },
        "trades": trades_out,
        "equity": equity_pts,
        "_arrays": (times_sec, opens, highs, lows, closes, vols, sma50),
    }

    _CHART_CACHE[key] = bundle
    while len(_CHART_CACHE) > MAX_CACHE:
        _CHART_CACHE.popitem(last=False)
    return bundle


@app.get("/api/chart-data")
def get_chart_data(
    strategy: str = Query("force_index"),
    symbol: str = Query("BTCUSDT"),
    timeframe: str = Query("1h"),
    stress: bool = Query(False),
    center_time: int | None = Query(None),
):
    bundle = _compute_cached_chart_run(strategy, symbol, timeframe, stress)
    times_sec, opens, highs, lows, closes, vols, sma50 = bundle["_arrays"]
    n = len(times_sec)

    if n <= MAX_CANDLES_RETURN:
        s_idx, e_idx = 0, n
        is_sliced = False
        candles = [
            {
                "time": int(times_sec[i]),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "volume": float(vols[i]),
            }
            for i in range(s_idx, e_idx)
        ]
        sma_pts = [
            {"time": int(times_sec[i]), "value": float(sma50[i])}
            for i in range(s_idx, e_idx)
            if not math.isnan(sma50[i])
        ]
    elif center_time is not None:
        is_sliced = True
        slice_cap = 30_000
        pos = int(np.searchsorted(times_sec, center_time))
        half = slice_cap // 2
        s_idx = max(0, pos - half)
        e_idx = min(n, s_idx + slice_cap)
        if e_idx == n:
            s_idx = max(0, n - slice_cap)
        candles = [
            {
                "time": int(times_sec[i]),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "volume": float(vols[i]),
            }
            for i in range(s_idx, e_idx)
        ]
        sma_pts = [
            {"time": int(times_sec[i]), "value": float(sma50[i])}
            for i in range(s_idx, e_idx)
            if not math.isnan(sma50[i])
        ]
    else:
        # Full-history 2019-2023 overview for high-frequency 1m/5m without browser lag
        is_sliced = False
        s_idx, e_idx = 0, n
        step = max(1, math.ceil(n / 40_000))
        candles = []
        sma_pts = []
        for i in range(0, n, step):
            j = min(n, i + step)
            candles.append(
                {
                    "time": int(times_sec[i]),
                    "open": float(opens[i]),
                    "high": float(np.max(highs[i:j])),
                    "low": float(np.min(lows[i:j])),
                    "close": float(closes[j - 1]),
                    "volume": float(np.sum(vols[i:j])),
                }
            )
            if not math.isnan(sma50[j - 1]):
                sma_pts.append({"time": int(times_sec[i]), "value": float(sma50[j - 1])})

    return JSONResponse(
        {
            "meta": {
                **bundle["meta"],
                "is_sliced": is_sliced,
                "window_start": int(times_sec[s_idx]) if n else 0,
                "window_end": int(times_sec[e_idx - 1]) if n else 0,
            },
            "metrics": bundle["metrics"],
            "summary": bundle["summary"],
            "candles": candles,
            "sma50": sma_pts,
            "trades": bundle["trades"],
            "equity": bundle["equity"],
        }
    )
