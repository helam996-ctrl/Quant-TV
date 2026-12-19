"""Research Funnel, Holdout Lock, Scenario Compare, Yearly Live Sim, and TV Parity endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from quanttv_app.research.edge_lab import run_edge_lab
from quanttv_app.research.funnel import (
    compare_cost_scenarios,
    compute_yearly_and_live_sim,
    evaluate_perp_funnel,
    get_holdout_status,
    load_gates_config,
    reconcile_tradingview_csv,
    unlock_and_run_holdout,
)
from quanttv_app.research.regimes import evaluate_regime_matrix, load_regimes_config

research_router = APIRouter(prefix="/research", tags=["research"])


class HoldoutUnlockRequest(BaseModel):
    strategy_id: str
    asset: str = "BTCUSDT"
    timeframe: str = "4h"
    note: str = ""


class CompareScenariosRequest(BaseModel):
    strategy_id: str
    asset: str = "BTCUSDT"
    timeframe: str = "4h"
    presets: list[str] = Field(default_factory=lambda: ["zero", "base", "stress_2x", "bybit"])


class TvParityRequest(BaseModel):
    run_id: str
    csv_text: str


@research_router.get("/gates")
def get_gates() -> dict[str, Any]:
    return load_gates_config()


@research_router.get("/funnel")
def get_funnel(
    strategy_id: str = Query("st_rsi_6040"),
    scaling_mode: str = Query("bar_count"),
    seed: int = Query(42),
) -> dict[str, Any]:
    try:
        return evaluate_perp_funnel(strategy_id=strategy_id, scaling_mode=scaling_mode, seed=seed)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "get_funnel"},
        ) from exc


@research_router.get("/holdout-status")
def holdout_status(strategy_id: str = Query("st_rsi_6040")) -> dict[str, Any]:
    return get_holdout_status(strategy_id)


@research_router.post("/holdout-unlock")
def holdout_unlock(req: HoldoutUnlockRequest) -> dict[str, Any]:
    try:
        return unlock_and_run_holdout(
            strategy_id=req.strategy_id,
            asset=req.asset,
            timeframe=req.timeframe,
            note=req.note,
        )
    except PermissionError as exc:
        raise HTTPException(
            status_code=403,
            detail={"error": "HoldoutLocked", "detail": str(exc), "where": "holdout_unlock"},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "holdout_unlock"},
        ) from exc


@research_router.get("/yearly-livesim")
def get_yearly_livesim(
    strategy_id: str = Query("st_rsi_6040"),
    asset: str = Query("BTCUSDT"),
    timeframe: str = Query("4h"),
) -> dict[str, Any]:
    try:
        return compute_yearly_and_live_sim(strategy_id=strategy_id, asset=asset, timeframe=timeframe)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "get_yearly_livesim"},
        ) from exc


@research_router.post("/compare")
def post_compare_scenarios(req: CompareScenariosRequest) -> dict[str, Any]:
    try:
        return compare_cost_scenarios(
            strategy_id=req.strategy_id,
            asset=req.asset,
            timeframe=req.timeframe,
            presets=req.presets,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "post_compare_scenarios"},
        ) from exc


@research_router.post("/tv-parity")
def post_tv_parity(req: TvParityRequest) -> dict[str, Any]:
    try:
        return reconcile_tradingview_csv(run_id=req.run_id, csv_text=req.csv_text)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": str(exc), "where": "post_tv_parity"},
        ) from exc


@research_router.get("/edge-lab")
def get_edge_lab(
    strategy_id: str = Query("st_rsi_6040"),
    asset: str = Query("BTCUSDT"),
    timeframe: str = Query("4h"),
) -> dict[str, Any]:
    try:
        return run_edge_lab(strategy_id=strategy_id, asset=asset, timeframe=timeframe)
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "get_edge_lab"},
        ) from exc


@research_router.get("/regimes")
def get_regimes() -> dict[str, Any]:
    return load_regimes_config()


@research_router.get("/regime-matrix")
def get_regime_matrix(
    strategy_id: str = Query("sr_bear_breakout"),
    asset: str = Query("BTCUSDT"),
    cost_mode: str = Query("base"),
    seed: int = Query(42),
    force_rerun: bool = Query(False),
) -> dict[str, Any]:
    try:
        return evaluate_regime_matrix(
            strategy_id=strategy_id,
            asset=asset,
            cost_mode=cost_mode,
            seed=seed,
            force_rerun=force_rerun,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "get_regime_matrix"},
        ) from exc
