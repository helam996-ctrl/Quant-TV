"""Pydantic v2 API schemas — single source of truth for OpenAPI -> TypeScript typegen."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ApiErrorResponse(BaseModel):
    error: str
    detail: str
    where: str
    line: int | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str = "2.0.0"
    phase: int = 0
    deribit_trades_label: str
    binance_assets_count: int


class StrategyGroupSummary(BaseModel):
    id: str
    name: str
    asset_class: Literal["perp", "options", "spot", "futures"]
    tag_chip: str
    is_builtin: bool = True


class LiveBrokerStubStatus(BaseModel):
    enabled: bool = False
    message: str = "Not enabled"


class TrialRegistrySummary(BaseModel):
    total_trials: int = Field(ge=0)
    active_strategies: int = Field(ge=0)
    deleted_strategies: int = Field(ge=0)


class ShellPayload(BaseModel):
    health: HealthResponse
    groups: list[StrategyGroupSummary]
    live_broker: LiveBrokerStubStatus
    trial_registry: TrialRegistrySummary


class DataStatusSummary(BaseModel):
    source: str
    status: Literal["ok", "missing", "degraded"]
    rows: int
    instruments_count: int = 0
    date_start: str | None = None
    date_end: str | None = None
    gaps_count: int = 0
    duplicates_count: int = 0
    crossed_or_zero_bid_count: int = 0
    missing_iv_count: int = 0
    outliers_count: int = 0
    quality_score: float = 0.0
    dataset_version_id: str = "unknown"
    fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class DeribitExplorerResponse(BaseModel):
    columns: list[str]
    rows: list[dict[str, Any]]
    total_matched: int


class Black76AuditRow(BaseModel):
    instrument_name: str
    timestamp_utc: str
    strike: float
    option_type: Literal["C", "P"]
    index_price: float
    iv: float
    recorded_mark_coin: float
    b76_mark_coin: float
    price_err_bps: float
    recorded_delta: float
    b76_delta: float
    delta_err: float


class Black76AuditResponse(BaseModel):
    seed: int
    sample_size: int
    median_price_err_bps: float
    max_price_err_bps: float
    median_delta_err: float
    rows: list[Black76AuditRow]


class ChainRow(BaseModel):
    instrument_name: str
    expiry: str
    dte: float
    strike: float
    option_type: Literal["C", "P"]
    price_coin: float
    price_usd: float
    iv: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    index_price: float
    volume: float
    source_flag: str
    data_age_sec: float


class ChainSnapshotResponse(BaseModel):
    underlying: str
    timestamp_ms: int
    timestamp_utc: str = ""
    expiries: list[str]
    rows: list[ChainRow]


class DataImportRequest(BaseModel):
    source_path: str
    out_dir: str = "data/options_normalized"
    adapter: Literal["tardis_csv", "deribit_json", "generic_table"] | None = None
    column_map: dict[str, str] | None = None


class DataImportResponse(BaseModel):
    adapter: str
    rows_imported: int
    files_written: list[str]
    dataset_version_id: str


class CreateGroupRequest(BaseModel):
    name: str
    asset_class: Literal["perp", "options", "spot", "futures"] = "options"
    tag_chip: str = "CUSTOM GROUP"


class StrategySummary(BaseModel):
    id: str
    group_id: str
    name: str
    asset_class: str
    description: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    deleted: bool = False
    created_at_utc: str = ""
    updated_at_utc: str = ""


class StrategyDeleteResponse(BaseModel):
    strategy_id: str
    deleted: bool
    trial_registry_preserved: int


class SubmitRunRequest(BaseModel):
    strategy_id: str
    asset: str
    timeframe: str = "4h"
    params: dict[str, Any] | None = None
    filters: dict[str, bool] | None = None
    cost_mode: Literal["base", "stress_2x", "custom"] = "base"
    cost_multiplier: float = Field(default=1.0, ge=0.0, le=5.0)
    seed: int = 42
    start_date: str | None = None
    end_date: str | None = None
    force_rerun: bool = False


class SubmitRunResponse(BaseModel):
    run_id: str
    status: str
    cache_hit: bool


class RunStatusSummary(BaseModel):
    run_id: str
    strategy_id: str
    code_hash: str
    config_hash: str
    cost_scenario: str
    status: str
    progress_pct: int
    stage_label: str
    error: dict[str, Any] | None = None
    created_at_utc: str
    finished_at_utc: str | None = None


