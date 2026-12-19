"""FastAPI `/api/v1` router (Phase 0 shell + empty route stubs)."""

from __future__ import annotations

import csv
import io
import json
import queue
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse

from quanttv_app.api.options_routes import options_router
from quanttv_app.api.perp_routes import perp_router
from quanttv_app.api.research_routes import research_router
from quanttv_app.api.schemas import (
    Black76AuditResponse,
    ChainSnapshotResponse,
    CreateGroupRequest,
    DataImportRequest,
    DataImportResponse,
    DataStatusSummary,
    DeribitExplorerResponse,
    HealthResponse,
    LiveBrokerStubStatus,
    RunStatusSummary,
    ShellPayload,
    StrategyDeleteResponse,
    StrategyGroupSummary,
    StrategySummary,
    SubmitRunRequest,
    SubmitRunResponse,
    TrialRegistrySummary,
)
from quanttv_app.data.adapters import normalize_options_file
from quanttv_app.data.explorer import build_causal_chain_at, query_deribit_trades, run_100_trade_black76_audit
from quanttv_app.data.health import get_all_data_health
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineRunResult
from quanttv_app.runner.jobs import job_manager
from quanttv_app.runner.store import (
    get_trial_registry_summary,
    list_runs_db,
    list_strategies_db,
    load_run_artifact,
    restore_strategy_db,
    soft_delete_strategy_db,
)

router = APIRouter(prefix="/api/v1", tags=["v1"])
ROOT_DIR = Path(__file__).resolve().parent.parent.parent

DEFAULT_GROUPS: list[StrategyGroupSummary] = [
    StrategyGroupSummary(
        id="options_strategies",
        name="Options Strategies",
        asset_class="options",
        tag_chip="DERIBIT OPTIONS",
    ),
    StrategyGroupSummary(
        id="perp_strategies",
        name="Perp Strategies",
        asset_class="perp",
        tag_chip="10 PERPS | 8 TFS",
    ),
]


def _deribit_badge() -> str:
    summary_md = ROOT_DIR / "data_summary.md"
    if summary_md.exists() and "13.86" in summary_md.read_text(encoding="utf-8", errors="ignore"):
        return "DERIBIT 13.86M TRADES"
    deribit_dir = ROOT_DIR / "data" / "deribit" / "trades"
    if deribit_dir.exists():
        count = sum(1 for _ in deribit_dir.rglob("*.parquet"))
        return f"DERIBIT {count:,} FILES"
    return "DERIBIT NO DATA"


def _binance_count() -> int:
    b_dir = ROOT_DIR / "data" / "binance"
    if not b_dir.exists():
        return 0
    return sum(1 for p in b_dir.iterdir() if p.is_dir())


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="2.0.0",
        phase=3,
        deribit_trades_label=_deribit_badge(),
        binance_assets_count=_binance_count(),
    )


@router.get("/shell", response_model=ShellPayload)
def get_shell() -> ShellPayload:
    summary = get_trial_registry_summary()
    return ShellPayload(
        health=get_health(),
        groups=DEFAULT_GROUPS,
        live_broker=LiveBrokerStubStatus(),
        trial_registry=TrialRegistrySummary(**summary),
    )


@router.get("/strategy-groups", response_model=list[StrategyGroupSummary])
def list_strategy_groups() -> list[StrategyGroupSummary]:
    return DEFAULT_GROUPS


@router.post("/strategy-groups", response_model=StrategyGroupSummary)
def create_strategy_group(req: CreateGroupRequest) -> StrategyGroupSummary:
    gid = req.name.lower().strip().replace(" ", "_")
    if any(g.id == gid for g in DEFAULT_GROUPS):
        raise HTTPException(
            status_code=409,
            detail={"error": "GroupExists", "detail": f"Group {gid} already exists", "where": "create_strategy_group"},
        )
    grp = StrategyGroupSummary(
        id=gid,
        name=req.name.strip(),
        asset_class=req.asset_class,
        tag_chip=req.tag_chip,
        is_builtin=False,
    )
    DEFAULT_GROUPS.append(grp)
    return grp


@router.get("/strategies", response_model=list[StrategySummary])
def list_strategies(include_deleted: bool = Query(False)) -> list[StrategySummary]:
    return [StrategySummary(**row) for row in list_strategies_db(include_deleted=include_deleted)]


@router.delete("/strategies/{strategy_id}", response_model=StrategyDeleteResponse)
def delete_strategy(strategy_id: str) -> StrategyDeleteResponse:
    ok = soft_delete_strategy_db(strategy_id)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail={"error": "NotFound", "detail": f"Unknown strategy: {strategy_id}", "where": "delete_strategy"},
        )
    tr = get_trial_registry_summary()["total_trials"]
    return StrategyDeleteResponse(strategy_id=strategy_id, deleted=True, trial_registry_preserved=tr)


@router.post("/strategies/{strategy_id}/restore", response_model=StrategyDeleteResponse)
def restore_strategy(strategy_id: str) -> StrategyDeleteResponse:
    ok = restore_strategy_db(strategy_id)
    if not ok:
        raise HTTPException(
            status_code=404,
            detail={"error": "NotFound", "detail": f"Unknown strategy: {strategy_id}", "where": "restore_strategy"},
        )
    tr = get_trial_registry_summary()["total_trials"]
    return StrategyDeleteResponse(strategy_id=strategy_id, deleted=False, trial_registry_preserved=tr)


@router.get("/runs", response_model=list[RunStatusSummary])
def list_runs(strategy_id: str | None = Query(None), limit: int = Query(100, ge=1, le=500)) -> list[RunStatusSummary]:
    return [RunStatusSummary(**row) for row in list_runs_db(strategy_id=strategy_id, limit=limit)]


@router.post("/runs", response_model=SubmitRunResponse)
def submit_run(req: SubmitRunRequest) -> SubmitRunResponse:
    cost_cfg = CostConfig(mode=req.cost_mode, multiplier=req.cost_multiplier)
    try:
        res = job_manager.submit(
            strategy_id=req.strategy_id,
            asset=req.asset,
            timeframe=req.timeframe,
            params=req.params,
            filters=req.filters,
            cost_config=cost_cfg,
            seed=req.seed,
            start_date=req.start_date,
            end_date=req.end_date,
            force_rerun=req.force_rerun,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": str(exc), "where": "submit_run"},
        ) from exc
    return SubmitRunResponse(**res)


@router.get("/runs/{run_id}", response_model=EngineRunResult)
def get_run_result(run_id: str) -> EngineRunResult:
    res = load_run_artifact(run_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": f"Run {run_id} not found or still running", "where": "get_run_result"},
        )
    return res


@router.get("/runs/{run_id}/events")
def stream_run_events(run_id: str) -> StreamingResponse:
    def _event_gen() -> Any:
        q = job_manager.get_queue(run_id)
        existing = load_run_artifact(run_id)
        if existing is not None and q.empty():
            payload = {"run_id": run_id, "progress_pct": 100, "stage_label": "completed", "status": existing.status}
            yield f"data: {json.dumps(payload)}\n\n"
            return
        for _ in range(120):
            try:
                evt = q.get(timeout=0.5)
                yield f"data: {json.dumps(evt)}\n\n"
                if evt.get("progress_pct", 0) >= 100 or evt.get("status") in {"completed", "error"}:
                    return
            except queue.Empty:
                if load_run_artifact(run_id) is not None:
                    done_p = {"run_id": run_id, "progress_pct": 100, "stage_label": "completed", "status": "completed"}
                    yield f"data: {json.dumps(done_p)}\n\n"
                    return
                yield ": keepalive\n\n"

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


@router.get("/data/health", response_model=list[DataStatusSummary])
def get_data_health() -> list[DataStatusSummary]:
    return [DataStatusSummary(**item) for item in get_all_data_health()]


@router.get("/data/explorer", response_model=DeribitExplorerResponse)
def get_data_explorer(
    underlying: str = Query("BTC"),
    instrument_like: str | None = Query(None),
    expiry: str | None = Query(None),
    strike: float | None = Query(None),
    option_type: str | None = Query(None),
    start_ms: int | None = Query(None),
    end_ms: int | None = Query(None),
    limit: int = Query(150, ge=1, le=1000),
) -> DeribitExplorerResponse:
    return DeribitExplorerResponse(
        **query_deribit_trades(
            underlying=underlying,
            instrument_like=instrument_like,
            expiry=expiry,
            strike=strike,
            option_type=option_type,
            start_ms=start_ms,
            end_ms=end_ms,
            limit=limit,
        )
    )


@router.get("/data/explorer.csv")
def get_data_explorer_csv(
    underlying: str = Query("BTC"),
    instrument_like: str | None = Query(None),
    expiry: str | None = Query(None),
    strike: float | None = Query(None),
    option_type: str | None = Query(None),
    limit: int = Query(500, ge=1, le=1000),
) -> Response:
    res = query_deribit_trades(
        underlying=underlying,
        instrument_like=instrument_like,
        expiry=expiry,
        strike=strike,
        option_type=option_type,
        limit=limit,
    )
    buf = io.StringIO()
    cols = res["columns"]
    writer = csv.DictWriter(buf, fieldnames=cols)
    if cols:
        writer.writeheader()
        writer.writerows(res["rows"])
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="deribit_{underlying.lower()}_trades.csv"'},
    )


@router.get("/data/audit", response_model=Black76AuditResponse)
def get_data_audit(seed: int = Query(42), sample_size: int = Query(100, ge=10, le=200)) -> Black76AuditResponse:
    return Black76AuditResponse(**run_100_trade_black76_audit(seed=seed, sample_size=sample_size))


@router.get("/data/chain-at", response_model=ChainSnapshotResponse)
def get_chain_at(
    underlying: str = Query("BTC"),
    timestamp_ms: int = Query(1733990400000),
    expiry: str | None = Query(None),
    window_hours: float = Query(4.0, ge=0.5, le=24.0),
) -> ChainSnapshotResponse:
    return ChainSnapshotResponse(
        **build_causal_chain_at(underlying=underlying, timestamp_ms=timestamp_ms, expiry=expiry, window_hours=window_hours)
    )


@router.post("/data/import", response_model=DataImportResponse)
def post_data_import(req: DataImportRequest) -> DataImportResponse:
    src = Path(req.source_path)
    if not src.exists():
        raise HTTPException(
            status_code=404,
            detail={
                "error": "FileNotFound",
                "detail": f"Source file does not exist: {req.source_path}",
                "where": "post_data_import",
            },
        )
    res = normalize_options_file(src, ROOT_DIR / req.out_dir, adapter=req.adapter, column_map=req.column_map)
    return DataImportResponse(**res)


@router.get("/live/status", response_model=LiveBrokerStubStatus)
def get_live_status() -> LiveBrokerStubStatus:
    return LiveBrokerStubStatus()


router.include_router(perp_router)
router.include_router(options_router)
router.include_router(research_router)
