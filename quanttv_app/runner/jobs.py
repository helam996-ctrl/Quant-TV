"""Background execution job manager with live SSE progress queues."""

from __future__ import annotations

import queue
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from quanttv_app.engines.costs import CostConfig
from quanttv_app.runner.store import compute_config_hash, compute_run_id, load_run_artifact, save_run_status_db
from quanttv_app.runner.worker import execute_strategy_run, get_registered_strategy


class BackgroundJobManager:
    """Runs strategy evaluations asynchronously and publishes progress events for SSE."""

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qtv-worker")
        self._queues: dict[str, queue.Queue[dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _emit(self, run_id: str, progress: int, stage: str, status: str, error: dict[str, Any] | None = None) -> None:
        evt = {
            "run_id": run_id,
            "progress_pct": progress,
            "stage_label": stage,
            "status": status,
            "error": error,
        }
        with self._lock:
            q = self._queues.get(run_id)
        if q is not None:
            q.put(evt)

    def submit(
        self,
        strategy_id: str,
        asset: str,
        timeframe: str = "4h",
        params: dict[str, Any] | None = None,
        filters: dict[str, bool] | None = None,
        cost_config: CostConfig | None = None,
        seed: int = 42,
        start_date: str | None = None,
        end_date: str | None = None,
        force_rerun: bool = False,
    ) -> dict[str, Any]:
        cls = get_registered_strategy(strategy_id)
        if cls is None:
            raise ValueError(f"Unknown strategy_id: {strategy_id}")

        cfg_cost = cost_config or CostConfig.preset("base")
        strat = cls(params=params, filters=filters)
        c_hash = strat.code_hash()
        cfg_hash = compute_config_hash(
            params=strat.PARAMS,
            filters=strat.filters,
            asset=asset,
            timeframe=timeframe,
            cost_config=cfg_cost,
            seed=seed,
            start_date=start_date,
            end_date=end_date,
        )
        run_id = compute_run_id(strat.strategy_id, c_hash, cfg_hash)

        if not force_rerun and load_run_artifact(run_id) is not None:
            with self._lock:
                self._queues.setdefault(run_id, queue.Queue())
            self._emit(run_id, 100, "cache_hit", "completed")
            return {"run_id": run_id, "status": "completed", "cache_hit": True}

        with self._lock:
            self._queues[run_id] = queue.Queue()
        save_run_status_db(
            run_id=run_id,
            strategy_id=strategy_id,
            code_hash=c_hash,
            config_hash=cfg_hash,
            cost_scenario=cfg_cost.mode,
            status="running",
            progress_pct=5,
            stage_label="queued",
        )
        self._emit(run_id, 5, "queued", "running")

        def _work() -> None:
            try:
                def _cb(pct: int, lbl: str) -> None:
                    save_run_status_db(
                        run_id=run_id,
                        strategy_id=strategy_id,
                        code_hash=c_hash,
                        config_hash=cfg_hash,
                        cost_scenario=cfg_cost.mode,
                        status="completed" if pct >= 100 else "running",
                        progress_pct=pct,
                        stage_label=lbl,
                        finished=pct >= 100,
                    )
                    self._emit(run_id, pct, lbl, "completed" if pct >= 100 else "running")

                execute_strategy_run(
                    cls,
                    asset=asset,
                    timeframe=timeframe,
                    params=params,
                    filters=filters,
                    cost_config=cfg_cost,
                    seed=seed,
                    start_date=start_date,
                    end_date=end_date,
                    force_rerun=force_rerun,
                    progress_cb=_cb,
                )
            except Exception as exc:  # noqa: BLE001
                err_obj = {
                    "error": type(exc).__name__,
                    "detail": str(exc),
                    "where": f"BackgroundJobManager({strategy_id})",
                    "traceback": traceback.format_exc(),
                }
                save_run_status_db(
                    run_id=run_id,
                    strategy_id=strategy_id,
                    code_hash=c_hash,
                    config_hash=cfg_hash,
                    cost_scenario=cfg_cost.mode,
                    status="error",
                    progress_pct=100,
                    stage_label="failed",
                    error_json=err_obj,
                    finished=True,
                )
                self._emit(run_id, 100, "failed", "error", error=err_obj)

        self._pool.submit(_work)
        return {"run_id": run_id, "status": "running", "cache_hit": False}

    def get_queue(self, run_id: str) -> queue.Queue[dict[str, Any]]:
        with self._lock:
            return self._queues.setdefault(run_id, queue.Queue())


job_manager = BackgroundJobManager()
