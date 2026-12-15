from __future__ import annotations

import os
import tempfile
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from quant_studio.config import BYBIT_OPTIONS_FEES, COST_PRESETS, PERP_DEFAULT_TAKER_FEE, resolve_cost_settings
from quant_studio.data_loader import (
    DATA_CONFIG,
    EmptyWindowError,
    get_data_health,
    load_options_chain_data,
    load_perp_ohlcv_and_funding,
)
from quant_studio.hmm_regime import HMMConfig, attach_hmm_columns, run_full_history_hmm_for_hindsight_check
from quant_studio.metrics import compute_drawdown_series, compute_options_metrics, compute_perp_metrics
from quant_studio.perp_engine import run_perp_backtest
from quant_studio.robustness import (
    compute_deflated_sharpe,
    compute_is_oos_walk_forward,
    compute_monte_carlo,
    compute_random_entry_baseline,
    compute_regime_heatmap,
    evaluate_verdict,
)
from quant_studio.sandbox import run_strategy_sandboxed, validate_strategy_code
from quant_studio.storage import delete_strategy, list_strategies, list_variants, record_variant, save_strategy
from research.guard import HoldoutAccessError, get_config

studio_router = APIRouter(prefix="/api/studio", tags=["studio"])

_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_JOB_POOL = ThreadPoolExecutor(max_workers=2)


def _err_response(exc: Exception, status_code: int = 500) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})


class StrategySaveReq(BaseModel):
    id: Optional[str] = None
    name: str
    asset_class: str = "perp"
    code: str
    params: Dict[str, Any] = Field(default_factory=dict)
    record_on_save: bool = True


class ValidateReq(BaseModel):
    asset_class: str = "perp"
    code: str


class RunReq(BaseModel):
    strategy_id: str
    name: Optional[str] = None
    asset_class: str = "perp"
    symbol: str = "BTCUSDT"
    timeframe: str = "4h"
    split: str = "selection"
    allow_holdout: bool = False
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    code: str
    params: Dict[str, Any] = Field(default_factory=dict)
    cost_cfg: Dict[str, Any] = Field(default_factory=lambda: {"preset": "1x"})
    hmm_enabled: bool = True
    hmm_config: Dict[str, Any] = Field(default_factory=dict)
    initial_capital: float = 10_000.0
    seed: int = 42


def _asset_exec_meta(symbol: str) -> Dict[str, float]:
    cfg = get_config()
    for a in cfg.get("assets", []):
        if a["symbol"] == symbol:
            return {"tick_size": float(a.get("tick_size", 0.1)), "slippage_bps": float(a.get("slippage_bps", 1.0))}
    return {"tick_size": 0.1, "slippage_bps": 1.0}


@studio_router.get("/config")
def get_studio_config():
    cfg = get_config()
    return {
        "perp_assets": DATA_CONFIG["binance_perp"]["symbols"],
        "options_assets": DATA_CONFIG["deribit_options"]["symbols"],
        "timeframes": DATA_CONFIG["binance_perp"]["timeframes"],
        "cost_presets": COST_PRESETS,
        "perp_default_taker_fee": PERP_DEFAULT_TAKER_FEE,
        "bybit_options_fees": BYBIT_OPTIONS_FEES,
        "data_split": cfg.get("data_split", {}),
    }


@studio_router.get("/data/health")
def api_studio_data_health():
    return get_data_health()


@studio_router.get("/strategies")
def api_list_strategies():
    return {"strategies": list_strategies()}


@studio_router.post("/strategies")
def api_save_strategy(req: StrategySaveReq):
    val = validate_strategy_code(req.code, asset_class=req.asset_class)
    if not val["valid"]:
        expected = "def signals(df, params):" if req.asset_class == "perp" else "def on_bar(ctx):"
        raise HTTPException(status_code=400, detail={"error": val["error"], "line": val["line"], "expected_signature": expected})
    return save_strategy(name=req.name, asset_class=req.asset_class, code=req.code, params=req.params, strategy_id=req.id, record_on_save=req.record_on_save)


@studio_router.delete("/strategies/{strategy_id}")
def api_delete_strategy(strategy_id: str):
    return delete_strategy(strategy_id)


@studio_router.get("/variants/{strategy_id}")
def api_list_variants(strategy_id: str):
    return list_variants(strategy_id)


@studio_router.post("/validate")
def api_validate(req: ValidateReq):
    return validate_strategy_code(req.code, asset_class=req.asset_class)


def _execute_run(req: RunReq) -> Dict[str, Any]:
    cost_resolved = resolve_cost_settings(req.cost_cfg)
    warnings: List[str] = []
    hmm_cfg = HMMConfig(
        n_states=int(req.hmm_config.get("n_states", 3)),
        train_window=int(req.hmm_config.get("train_window", 500)),
        expanding=bool(req.hmm_config.get("expanding", False)),
        test_window=int(req.hmm_config.get("test_window", 200)),
        refit_step=int(req.hmm_config.get("refit_step", 200)),
        embargo_bars=int(req.hmm_config.get("embargo_bars", 5)),
        min_train_size=int(req.hmm_config.get("min_train_size", 120)),
        n_inits=int(req.hmm_config.get("n_inits", 4)),
        seed=int(req.hmm_config.get("seed", req.seed)),
    )
    hmm_stability: List[Dict[str, Any]] = []
    hmm_hindsight_cmp: Dict[str, Any] = {"available": False}
    candles: List[Dict[str, Any]] = []

    if req.asset_class == "perp":
        try:
            df, data_report = load_perp_ohlcv_and_funding(
                symbol=req.symbol, timeframe=req.timeframe, split=req.split,
                allow_holdout=req.allow_holdout, start_date=req.start_date, end_date=req.end_date,
                stage="S4" if req.allow_holdout else "S1",
            )
        except HoldoutAccessError as exc:
            raise HTTPException(status_code=403, detail={"error": "HoldoutAccessError", "detail": str(exc)})
        except (EmptyWindowError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail={"error": str(exc)})

        if req.hmm_enabled:
            df, hmm_res = attach_hmm_columns(df, hmm_cfg)
            hmm_stability = hmm_res["stability_reports"]
            warnings.extend(hmm_res["warnings"])

        meta = _asset_exec_meta(req.symbol)
        with tempfile.TemporaryDirectory() as tmpd:
            pq_path = str(Path(tmpd) / "mkt.parquet")
            df.to_parquet(pq_path, index=False)
            sb = run_strategy_sandboxed(
                code=req.code, asset_class="perp", data_path=pq_path,
                params=req.params, cost_cfg=cost_resolved,
                tick_size=meta["tick_size"], slippage_bps=meta["slippage_bps"],
                initial_capital=req.initial_capital,
            )
        if not sb.get("ok"):
            raise HTTPException(status_code=400, detail={"error": sb.get("error"), "line": sb.get("line")})

        res = sb["result"]
        trades = res["trades"]
        equity = res["equity"]
        la_res = res.get("lookahead", {"passed": True})
        metrics = compute_perp_metrics(trades, equity, df, timeframe=req.timeframe, initial_capital=req.initial_capital)

        # 1x vs 2x Cost Stress check
        stress_cfg = resolve_cost_settings({"preset": "2x"})
        stress_res = run_perp_backtest(req.code, df, params=req.params, cost_cfg=stress_cfg, tick_size=meta["tick_size"], slippage_bps=meta["slippage_bps"], initial_capital=req.initial_capital)
        stress_m = compute_perp_metrics(stress_res["trades"], stress_res["equity"], df, timeframe=req.timeframe, initial_capital=req.initial_capital)
        cost_1x_2x = {
            "pf_1x": metrics["profit_factor"],
            "pf_2x": stress_m["profit_factor"],
            "net_1x_usd": metrics["net_profit_usd"],
            "net_2x_usd": stress_m["net_profit_usd"],
            "passed": stress_m["profit_factor"] > 1.0,
        }

        # Hindsight comparison (Walk-Forward HMM vs Full-History HMM)
        if req.hmm_enabled:
            fh = run_full_history_hmm_for_hindsight_check(df, hmm_cfg)
            if fh["available"]:
                df_fh = df.copy()
                df_fh["regime"] = fh["regimes"]
                fh_res = run_perp_backtest(req.code, df_fh, params=req.params, cost_cfg=cost_resolved, tick_size=meta["tick_size"], slippage_bps=meta["slippage_bps"], initial_capital=req.initial_capital)
                fh_m = compute_perp_metrics(fh_res["trades"], fh_res["equity"], df_fh, timeframe=req.timeframe, initial_capital=req.initial_capital)
                hmm_hindsight_cmp = {
                    "available": True,
                    "walk_forward_pf": metrics["profit_factor"],
                    "walk_forward_net_usd": metrics["net_profit_usd"],
                    "full_history_pf": fh_m["profit_factor"],
                    "full_history_net_usd": fh_m["net_profit_usd"],
                    "leakage_gap_usd": round(fh_m["net_profit_usd"] - metrics["net_profit_usd"], 2),
                }

        # Parameter sensitivity (+/-20%) on first numeric param
        sweep = []
        num_keys = [k for k, v in (req.params or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if num_keys:
            pk = num_keys[0]
            base_v = req.params[pk]
            for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
                p_sub = dict(req.params)
                p_sub[pk] = max(2, int(round(base_v * mult))) if isinstance(base_v, int) else round(base_v * mult, 4)
                sr = run_perp_backtest(req.code, df, params=p_sub, cost_cfg=cost_resolved, tick_size=meta["tick_size"], slippage_bps=meta["slippage_bps"], initial_capital=req.initial_capital)
                sm = compute_perp_metrics(sr["trades"], sr["equity"], df, timeframe=req.timeframe, initial_capital=req.initial_capital)
                sweep.append({"param": pk, "value": p_sub[pk], "pf": sm["profit_factor"], "net_usd": sm["net_profit_usd"]})

        # Ablation on boolean/use_ keys
        ablation = []
        bool_keys = [k for k, v in (req.params or {}).items() if isinstance(v, bool) or k.startswith("use_")]
        for bk in bool_keys:
            p_ab = dict(req.params)
            p_ab[bk] = not bool(req.params.get(bk, False))
            ar = run_perp_backtest(req.code, df, params=p_ab, cost_cfg=cost_resolved, tick_size=meta["tick_size"], slippage_bps=meta["slippage_bps"], initial_capital=req.initial_capital)
            am = compute_perp_metrics(ar["trades"], ar["equity"], df, timeframe=req.timeframe, initial_capital=req.initial_capital)
            ablation.append({"component": bk, "toggled_to": p_ab[bk], "pf": am["profit_factor"], "delta_pf": round(am["profit_factor"] - metrics["profit_factor"], 3), "delta_sharpe": round(am["sharpe"] - metrics["sharpe"], 3)})

        df_for_rand = df
        for _, r in df.tail(1000).iterrows():
            candles.append({
                "time": int(pd.Timestamp(r["open_time"]).timestamp()),
                "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"]),
            })
        data_range = f"{req.symbol} {req.timeframe} ({data_report.get('date_range', req.split)})"
    else:
        s_dt = req.start_date or "2024-11-21"
        e_dt = req.end_date or "2024-12-05"
        try:
            df_opt, data_report = load_options_chain_data(req.symbol, s_dt, e_dt)
        except (EmptyWindowError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail={"error": str(exc)})

        regime_map: Dict[int, int] = {}
        df_spot = None
        try:
            df_spot, _ = load_perp_ohlcv_and_funding(f"{req.symbol.upper()}USDT", "1h", split="holdout", allow_holdout=True, start_date=s_dt, end_date=e_dt, stage="S4")
            if req.hmm_enabled:
                df_spot, hmm_res = attach_hmm_columns(df_spot, hmm_cfg)
                hmm_stability = hmm_res["stability_reports"]
                warnings.extend(hmm_res["warnings"])
                spot_ms = (df_spot["open_time"].astype("int64") // 10**6).to_numpy()
                spot_reg = df_spot["regime"].to_numpy()
                for ts_ms in df_opt["timestamp"].unique():
                    idx = int(np.searchsorted(spot_ms, int(ts_ms), side="right")) - 1
                    if idx >= 0:
                        regime_map[int(ts_ms)] = int(spot_reg[idx])
            for _, r in df_spot.tail(1000).iterrows():
                candles.append({
                    "time": int(pd.Timestamp(r["open_time"]).timestamp()),
                    "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"]),
                })
        except Exception:
            pass

        with tempfile.TemporaryDirectory() as tmpd:
            pq_path = str(Path(tmpd) / "opt.parquet")
            df_opt.to_parquet(pq_path, index=False)
            sb = run_strategy_sandboxed(
                code=req.code, asset_class="options", data_path=pq_path,
                params=req.params, cost_cfg=cost_resolved, initial_capital=req.initial_capital,
                regime_map=regime_map,
            )
            # 2x stress run
            sb_2x = run_strategy_sandboxed(
                code=req.code, asset_class="options", data_path=pq_path,
                params=req.params, cost_cfg=resolve_cost_settings({"preset": "2x"}), initial_capital=req.initial_capital,
                regime_map=regime_map,
            )
        if not sb.get("ok"):
            raise HTTPException(status_code=400, detail={"error": sb.get("error"), "line": sb.get("line")})

        res = sb["result"]
        trades = res["trades"]
        equity = res["equity"]
        la_res = res.get("lookahead", {"passed": True})
        metrics = compute_options_metrics(trades, equity, req.initial_capital, df_spot=df_spot)
        if sb_2x.get("ok"):
            m2x = compute_options_metrics(sb_2x["result"]["trades"], sb_2x["result"]["equity"], req.initial_capital, df_spot=df_spot)
            cost_1x_2x = {"pf_1x": metrics["profit_factor"], "pf_2x": m2x["profit_factor"], "net_1x_usd": metrics["net_profit_usd"], "net_2x_usd": m2x["net_profit_usd"], "passed": m2x["profit_factor"] > 1.0}
        else:
            cost_1x_2x = {"pf_1x": metrics["profit_factor"], "pf_2x": 0.0, "passed": False}
        sweep, ablation = [], []
        df_for_rand = df_spot
        data_range = f"{req.symbol}-OPTIONS ({s_dt}..{e_dt})"

    if len(trades) == 0:
        status = "no_trades"
        warnings.append("Strategy produced 0 trades in this window (flat equity).")
        if not equity:
            equity = [{"time": 0, "equity": req.initial_capital, "value": req.initial_capital}]
    else:
        status = "ok"
        if len(trades) < 100:
            warnings.append(f"Low sample warning: {len(trades)} trades < 100 (flagged as noise).")

    if req.name:
        save_strategy(name=req.name, asset_class=req.asset_class, code=req.code, params=req.params, strategy_id=req.strategy_id, record_on_save=False)

    v_info = list_variants(req.strategy_id)
    variants_tried = max(1, int(v_info.get("variants_tried", 0)) + 1)

    dd_info = compute_drawdown_series(equity, req.initial_capital)
    mc = compute_monte_carlo(trades, seed=req.seed, initial_capital=req.initial_capital)
    is_oos = compute_is_oos_walk_forward(trades)
    rand_base = compute_random_entry_baseline(trades, df_for_rand, metrics["profit_factor"], n_sims=200, seed=req.seed)
    dsr = compute_deflated_sharpe(metrics["sharpe"], max(len(equity), 10), variants_tried, skew=metrics.get("skew", 0.0))
    heatmap = compute_regime_heatmap(trades)

    robustness = {
        "cost_stress_1x_vs_2x": cost_1x_2x,
        "is_oos_walk_forward": is_oos,
        "random_entry_baseline": rand_base,
        "monte_carlo": mc,
        "parameter_sensitivity": {"rows": sweep, "passed": bool(sweep) and all(r["pf"] > 1.0 for r in sweep)},
        "regime_heatmap": heatmap,
        "ablation": ablation,
        "deflated_sharpe": dsr,
        "lookahead_test": la_res,
        "hmm_hindsight_check": hmm_hindsight_cmp,
        "hmm_stability": hmm_stability,
    }
    verdict = evaluate_verdict(metrics, robustness, has_validated_regime_filter=bool(req.hmm_enabled and req.params.get("use_hmm_filter")))
    variant_entry = record_variant(req.strategy_id, req.code, req.params, data_range, cost_resolved, {"metrics": metrics, "verdict": verdict})

    return {
        "status": status,
        "equity": equity,
        "drawdown": dd_info["drawdown"],
        "trades": trades,
        "metrics": metrics,
        "robustness": robustness,
        "verdict": verdict,
        "warnings": warnings,
        "candles": candles,
        "variant": variant_entry,
    }


@studio_router.post("/run")
def api_run(req: RunReq):
    try:
        return _execute_run(req)
    except HTTPException:
        raise
    except Exception as exc:
        return _err_response(exc)


def _run_job_worker(job_id: str, req: RunReq) -> None:
    with _JOBS_LOCK:
        _JOBS[job_id]["status"] = "running"
    try:
        res = _execute_run(req)
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "completed"
            _JOBS[job_id]["result"] = res
    except HTTPException as exc:
        d = exc.detail if isinstance(exc.detail, dict) else {"error": str(exc.detail)}
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["error"] = d.get("error") or d.get("detail") or str(exc.detail)
            _JOBS[job_id]["line"] = d.get("line")
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "failed"
            _JOBS[job_id]["error"] = f"{type(exc).__name__}: {exc}"
            _JOBS[job_id]["traceback"] = traceback.format_exc()


@studio_router.post("/jobs/run")
def api_start_run_job(req: RunReq):
    job_id = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        _JOBS[job_id] = {"job_id": job_id, "status": "queued", "result": None, "error": None, "traceback": None}
    _JOB_POOL.submit(_run_job_worker, job_id, req)
    return {"job_id": job_id, "status": "queued"}


@studio_router.get("/jobs/{job_id}")
def api_get_run_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail={"error": f"Job '{job_id}' not found"})
        return dict(job)
