"""Hash-keyed Run Store (`runs/{run_id}/`) and persistent Trial Registry (`runs/quanttv.db`)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from quanttv_app.data.store import RUNS_DIR, get_conn
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineRunResult


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_config_hash(
    params: dict[str, Any],
    filters: dict[str, bool],
    asset: str,
    timeframe: str,
    cost_config: CostConfig,
    seed: int = 42,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "params": params,
            "filters": filters,
            "asset": asset,
            "timeframe": timeframe,
            "cost": cost_config.model_dump(),
            "seed": seed,
            "start_date": start_date,
            "end_date": end_date,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_run_id(
    strategy_id: str,
    code_hash: str,
    config_hash: str,
    dataset_version: str = "local_v2",
) -> str:
    raw = f"{strategy_id}|{code_hash}|{config_hash}|{dataset_version}".encode("utf-8")
    return f"run_{hashlib.sha256(raw).hexdigest()[:16]}"


def upsert_strategy_db(
    strategy_id: str,
    group_id: str,
    name: str,
    asset_class: str,
    description_json: dict[str, Any],
    parameters_json: dict[str, Any],
) -> None:
    now = _utc_now_iso()
    conn = get_conn()
    try:
        cur = conn.execute("SELECT created_at_utc, deleted FROM strategies WHERE id = ?", (strategy_id,)).fetchone()
        created = str(cur["created_at_utc"]) if cur else now
        deleted = int(cur["deleted"]) if cur else 0
        conn.execute(
            """
            INSERT OR REPLACE INTO strategies
            (id, group_id, name, asset_class, description_json, parameters_json, deleted, created_at_utc, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                strategy_id,
                group_id,
                name,
                asset_class,
                json.dumps(description_json),
                json.dumps(parameters_json),
                deleted,
                created,
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def list_strategies_db(include_deleted: bool = False) -> list[dict[str, Any]]:
    conn = get_conn()
    try:
        sql = "SELECT * FROM strategies" + ("" if include_deleted else " WHERE deleted = 0") + " ORDER BY group_id, name"
        rows = conn.execute(sql).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": str(r["id"]),
                    "group_id": str(r["group_id"]),
                    "name": str(r["name"]),
                    "asset_class": str(r["asset_class"]),
                    "description": json.loads(str(r["description_json"])),
                    "parameters": json.loads(str(r["parameters_json"])),
                    "deleted": bool(r["deleted"]),
                    "created_at_utc": str(r["created_at_utc"]),
                    "updated_at_utc": str(r["updated_at_utc"]),
                }
            )
        return out
    finally:
        conn.close()


def soft_delete_strategy_db(strategy_id: str) -> bool:
    conn = get_conn()
    try:
        cur = conn.execute(
            "UPDATE strategies SET deleted = 1, updated_at_utc = ? WHERE id = ?",
            (_utc_now_iso(), strategy_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def restore_strategy_db(strategy_id: str) -> bool:
    conn = get_conn()
    try:
        cur = conn.execute(
            "UPDATE strategies SET deleted = 0, updated_at_utc = ? WHERE id = ?",
            (_utc_now_iso(), strategy_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def save_run_status_db(
    run_id: str,
    strategy_id: str,
    code_hash: str,
    config_hash: str,
    cost_scenario: str,
    status: str,
    progress_pct: int,
    stage_label: str,
    error_json: dict[str, Any] | None = None,
    finished: bool = False,
) -> None:
    now = _utc_now_iso()
    conn = get_conn()
    try:
        existing = conn.execute("SELECT created_at_utc FROM strategy_runs WHERE run_id = ?", (run_id,)).fetchone()
        created = str(existing["created_at_utc"]) if existing else now
        conn.execute(
            """
            INSERT OR REPLACE INTO strategy_runs
            (run_id, strategy_id, code_hash, config_hash, cost_scenario,
             status, progress_pct, stage_label, error_json, created_at_utc, finished_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                strategy_id,
                code_hash,
                config_hash,
                cost_scenario,
                status,
                progress_pct,
                stage_label,
                json.dumps(error_json) if error_json else None,
                created,
                now if finished else None,
            ),
        )
        conn.commit()
    finally:
        conn.close()


_RUN_CACHE: dict[str, EngineRunResult] = {}


def _downsample_equity(curve: list[Any], max_points: int = 2500) -> list[Any]:
    if len(curve) <= max_points:
        return curve
    step = max(1, len(curve) // (max_points - 1))
    sampled = curve[::step]
    if sampled[-1] is not curve[-1]:
        sampled.append(curve[-1])
    return sampled


def save_run_artifacts(
    run_id: str,
    strategy_id: str,
    code_hash: str,
    config_hash: str,
    cost_scenario: str,
    result: EngineRunResult,
) -> None:
    out_dir = RUNS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    result.run_id = run_id

    if result.trades:
        trades_flat = [t.model_dump(exclude={"legs", "metadata"}) for t in result.trades]
        pd.DataFrame(trades_flat).to_parquet(out_dir / "trades.parquet", index=False)
    else:
        pd.DataFrame().to_parquet(out_dir / "trades.parquet", index=False)

    if result.equity_curve:
        pd.DataFrame([e.model_dump() for e in result.equity_curve]).to_parquet(
            out_dir / "equity.parquet", index=False
        )

    compact_curve = _downsample_equity(result.equity_curve, max_points=2500)
    compact_res = result.model_copy(update={"equity_curve": compact_curve})
    result.equity_curve = compact_curve
    (out_dir / "result.json").write_text(compact_res.model_dump_json(), encoding="utf-8")
    if len(_RUN_CACHE) >= 300:
        _RUN_CACHE.pop(next(iter(_RUN_CACHE)))
    _RUN_CACHE[run_id] = compact_res

    save_run_status_db(
        run_id=run_id,
        strategy_id=strategy_id,
        code_hash=code_hash,
        config_hash=config_hash,
        cost_scenario=cost_scenario,
        status=result.status if result.status != "error" else "error",
        progress_pct=100,
        stage_label="completed",
        finished=True,
    )

    # Record into persistent trial_registry (never deleted when strategies are deleted)
    trial_id = f"tr_{hashlib.sha256(f'{strategy_id}|{config_hash}|{code_hash}'.encode()).hexdigest()[:16]}"
    summary = {
        "asset": result.asset,
        "timeframe": result.timeframe,
        "profit_factor": result.metrics.profit_factor,
        "sharpe": result.metrics.sharpe,
        "net_profit_usd": result.metrics.net_profit_usd,
        "trades_count": result.metrics.trades_count,
    }
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO trial_registry
            (trial_id, strategy_id, config_hash, code_hash, cost_scenario, summary_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (trial_id, strategy_id, config_hash, code_hash, cost_scenario, json.dumps(summary), _utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def load_run_artifact(run_id: str) -> EngineRunResult | None:
    cached = _RUN_CACHE.get(run_id)
    if cached is not None:
        return cached
    p = RUNS_DIR / run_id / "result.json"
    if not p.exists():
        return None
    res = EngineRunResult.model_validate_json(p.read_text(encoding="utf-8"))
    if len(res.equity_curve) > 2500:
        res.equity_curve = _downsample_equity(res.equity_curve, max_points=2500)
        p.write_text(res.model_dump_json(), encoding="utf-8")
    _RUN_CACHE[run_id] = res
    if len(_RUN_CACHE) > 300:
        _RUN_CACHE.pop(next(iter(_RUN_CACHE)))
    return res


def list_runs_db(strategy_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    conn = get_conn()
    try:
        if strategy_id:
            rows = conn.execute(
                "SELECT * FROM strategy_runs WHERE strategy_id = ? ORDER BY created_at_utc DESC LIMIT ?",
                (strategy_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM strategy_runs ORDER BY created_at_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "run_id": str(r["run_id"]),
                    "strategy_id": str(r["strategy_id"]),
                    "code_hash": str(r["code_hash"]),
                    "config_hash": str(r["config_hash"]),
                    "cost_scenario": str(r["cost_scenario"]),
                    "status": str(r["status"]),
                    "progress_pct": int(r["progress_pct"]),
                    "stage_label": str(r["stage_label"]),
                    "error": json.loads(str(r["error_json"])) if r["error_json"] else None,
                    "created_at_utc": str(r["created_at_utc"]),
                    "finished_at_utc": r["finished_at_utc"],
                }
            )
        return out
    finally:
        conn.close()


def get_trial_registry_summary() -> dict[str, int]:
    conn = get_conn()
    try:
        tr = conn.execute("SELECT COUNT(*) FROM trial_registry").fetchone()
        act = conn.execute("SELECT COUNT(*) FROM strategies WHERE deleted = 0").fetchone()
        dlt = conn.execute("SELECT COUNT(*) FROM strategies WHERE deleted = 1").fetchone()
        return {
            "total_trials": int(tr[0]) if tr else 0,
            "active_strategies": int(act[0]) if act else 0,
            "deleted_strategies": int(dlt[0]) if dlt else 0,
        }
    finally:
        conn.close()
