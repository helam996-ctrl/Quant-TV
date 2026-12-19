"""Hash-keyed Run Store, Trial Registry, data loader, and background job manager."""

from quanttv_app.runner.jobs import job_manager
from quanttv_app.runner.store import (
    compute_config_hash,
    compute_run_id,
    get_trial_registry_summary,
    list_runs_db,
    list_strategies_db,
    load_run_artifact,
    restore_strategy_db,
    save_run_artifacts,
    soft_delete_strategy_db,
    upsert_strategy_db,
)
from quanttv_app.runner.worker import (
    execute_strategy_run,
    get_registered_strategy,
    list_registered_strategies,
    load_binance_perp_df,
    register_strategy,
)

__all__ = [
    "compute_config_hash",
    "compute_run_id",
    "execute_strategy_run",
    "get_registered_strategy",
    "get_trial_registry_summary",
    "job_manager",
    "list_registered_strategies",
    "list_runs_db",
    "list_strategies_db",
    "load_binance_perp_df",
    "load_run_artifact",
    "register_strategy",
    "restore_strategy_db",
    "save_run_artifacts",
    "soft_delete_strategy_db",
    "upsert_strategy_db",
]
