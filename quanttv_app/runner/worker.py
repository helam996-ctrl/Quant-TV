"""Deterministic strategy registry, Binance OHLCV+funding loader, and execution worker."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from quant_sdk import Strategy
from quanttv_app.data.store import ROOT_DIR
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineRunResult
from quanttv_app.engines.perp import PerpSimulator
from quanttv_app.engines.spot import SpotSimulator
from quanttv_app.runner.store import (
    compute_config_hash,
    compute_run_id,
    load_run_artifact,
    save_run_artifacts,
    upsert_strategy_db,
)

_REGISTRY: dict[str, type[Strategy]] = {}


def register_strategy(cls: type[Strategy], sync_db: bool = True) -> type[Strategy]:
    """Register a migrated Strategy subclass and sync its metadata row into SQLite."""
    _REGISTRY[cls.strategy_id] = cls
    if sync_db:
        inst = cls()
        desc = inst.describe()
        upsert_strategy_db(
            strategy_id=cls.strategy_id,
            group_id=cls.group_id,
            name=cls.name,
            asset_class=cls.asset_class,
            description_json=desc.model_dump(),
            parameters_json={"PARAMS": inst.PARAMS, "DEFAULT_FILTERS": inst.filters},
        )
    return cls


def get_registered_strategy(strategy_id: str) -> type[Strategy] | None:
    return _REGISTRY.get(strategy_id)


def list_registered_strategies() -> list[type[Strategy]]:
    return list(_REGISTRY.values())


_TF_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "45m": 45,
    "1h": 60,
    "2h": 120,
    "4h": 240,
}


def _resample_closed_bars(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Strictly causal closed-bar OHLCV resampling aligned to UTC epoch."""
    mins = _TF_MINUTES.get(target_tf.lower())
    if mins is None or df.empty:
        return pd.DataFrame()
    rule = f"{mins}min"
    out = (
        df.set_index("open_time")
        .resample(rule, origin="epoch", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "close"])
        .reset_index()
    )
    return out


def load_binance_perp_df(
    symbol: str,
    timeframe: str = "4h",
    start_date: str | None = None,
    end_date: str | None = None,
    base_dir: Path | None = None,
) -> pd.DataFrame:
    """Load UTC OHLCV + causal Binance 8h funding rates aligned on bar `open_time`."""
    sym_u = symbol.upper()
    tf_l = timeframe.lower()
    data_root = (base_dir or ROOT_DIR) / "data" / "binance" / sym_u
    tf_path = data_root / f"{sym_u}_{tf_l}.parquet"
    if tf_path.exists():
        df = pd.read_parquet(tf_path).copy()
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        df = df.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
    else:
        target_m = _TF_MINUTES.get(tf_l)
        if target_m is None or not data_root.exists():
            return pd.DataFrame()
        cache_dir = (base_dir or ROOT_DIR) / "runs" / "resampled_cache"
        cache_path = cache_dir / f"{sym_u}_{tf_l}.parquet"
        if cache_path.exists():
            df = pd.read_parquet(cache_path).copy()
            df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        else:
            src_order = ["15m", "5m", "3m", "1m"]
            chosen_src: Path | None = None
            for cand in src_order:
                cm = _TF_MINUTES[cand]
                cp = data_root / f"{sym_u}_{cand}.parquet"
                if cm < target_m and target_m % cm == 0 and cp.exists():
                    chosen_src = cp
                    break
            if chosen_src is None:
                return pd.DataFrame()
            raw = pd.read_parquet(chosen_src).copy()
            raw["open_time"] = pd.to_datetime(raw["open_time"], utc=True)
            raw = raw.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
            df = _resample_closed_bars(raw, tf_l)
            if df.empty:
                return df
            if base_dir is None:
                cache_dir.mkdir(parents=True, exist_ok=True)
                df.to_parquet(cache_path, index=False)

    if start_date:
        sd = pd.Timestamp(start_date, tz="UTC") if pd.Timestamp(start_date).tzinfo is None else pd.Timestamp(start_date)
        df = df[df["open_time"] >= sd]
    if end_date:
        ed = pd.Timestamp(end_date, tz="UTC") if pd.Timestamp(end_date).tzinfo is None else pd.Timestamp(end_date)
        df = df[df["open_time"] <= ed]

    df = df.reset_index(drop=True)
    if df.empty:
        return df

    # Attach causal funding rates only at bars matching a funding timestamp within bar interval
    fund_path = data_root / f"{symbol.upper()}_funding.parquet"
    df["funding_rate"] = 0.0
    if fund_path.exists():
        fdf = pd.read_parquet(fund_path).copy()
        t_col = next(
            (c for c in ["funding_time", "fundingTime", "open_time"] if c in fdf.columns),
            fdf.columns[0],
        )
        r_col = next(
            (c for c in ["funding_rate", "fundingRate"] if c in fdf.columns),
            fdf.columns[1],
        )
        if pd.api.types.is_datetime64_any_dtype(fdf[t_col]):
            fdf["ft"] = pd.to_datetime(fdf[t_col], utc=True, errors="coerce")
        else:
            fdf["ft"] = pd.to_datetime(fdf[t_col], unit="ms", utc=True, errors="coerce")
            if fdf["ft"].isna().all():
                fdf["ft"] = pd.to_datetime(fdf[t_col], utc=True, errors="coerce")
        fdf["fr"] = pd.to_numeric(fdf[r_col], errors="coerce").fillna(0.0)
        fdf = fdf.dropna(subset=["ft"]).sort_values("ft")
        if not fdf.empty and len(df) >= 2:
            bar_sec = max(60.0, float((df["open_time"].iloc[1] - df["open_time"].iloc[0]).total_seconds()))
            close_times = df["open_time"] + pd.to_timedelta(bar_sec, unit="s")
            # Map each funding event strictly into the bar [open_time, close_time) that contains it
            bar_idx = df["open_time"].searchsorted(fdf["ft"], side="right") - 1
            valid_mask = (bar_idx >= 0) & (bar_idx < len(df))
            if valid_mask.any():
                matched_ft = fdf["ft"].iloc[valid_mask].reset_index(drop=True)
                matched_fr = fdf["fr"].iloc[valid_mask].reset_index(drop=True)
                matched_idx = bar_idx[valid_mask]
                for idx_val, ft_val, fr_val in zip(matched_idx, matched_ft, matched_fr, strict=True):
                    if df["open_time"].iloc[idx_val] <= ft_val <= close_times.iloc[idx_val]:
                        df.loc[df.index[idx_val], "funding_rate"] += float(fr_val)
    return df


def execute_strategy_run(
    strategy_cls: type[Strategy],
    asset: str,
    timeframe: str = "4h",
    params: dict[str, Any] | None = None,
    filters: dict[str, bool] | None = None,
    cost_config: CostConfig | None = None,
    seed: int = 42,
    initial_capital: float = 10_000.0,
    start_date: str | None = None,
    end_date: str | None = None,
    dataset_version: str = "local_v2",
    force_rerun: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
    df_override: pd.DataFrame | None = None,
) -> tuple[str, EngineRunResult, bool]:
    """Deterministically execute a Strategy run or serve cached hash-matched artifact."""
    cfg_cost = cost_config or CostConfig.preset("base")
    strat = strategy_cls(params=params, filters=filters)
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
    run_id = compute_run_id(strat.strategy_id, c_hash, cfg_hash, dataset_version)

    if not force_rerun:
        cached = load_run_artifact(run_id)
        if cached is not None:
            if progress_cb:
                progress_cb(100, "cache_hit")
            return run_id, cached, True

    if progress_cb:
        progress_cb(20, "loading_data")

    custom_runner = getattr(strat, "run_custom_simulation", None)
    if callable(custom_runner):
        if progress_cb:
            progress_cb(55, "simulating_custom")
        result = custom_runner(
            asset=asset,
            timeframe=timeframe,
            cost_config=cfg_cost,
            seed=seed,
            initial_capital=initial_capital,
            start_date=start_date,
            end_date=end_date,
        )
        assert isinstance(result, EngineRunResult)
    else:
        df = df_override if df_override is not None else load_binance_perp_df(asset, timeframe, start_date, end_date)
        if df.empty:
            result = EngineRunResult(
                strategy_id=strat.strategy_id,
                asset=asset,
                timeframe=timeframe,
                instrument_class=strat.asset_class,
                cost_mode=cfg_cost.mode,
                status="no_trades",
                warnings=[f"No data for {asset} {timeframe} in selected window"],
            )
        else:
            if progress_cb:
                progress_cb(50, "generating_signals")
            sig_df = strat.generate_perp_signals(df)
            if progress_cb:
                progress_cb(75, "simulating_engine")
            if strat.asset_class == "spot":
                sim_spot = SpotSimulator(initial_capital=initial_capital, cost_config=cfg_cost)
                result = sim_spot.run(
                    df,
                    sig_df["signal"],
                    symbol=asset,
                    timeframe=timeframe,
                    strategy_id=strat.strategy_id,
                )
            else:
                sim_perp = PerpSimulator(initial_capital=initial_capital, cost_config=cfg_cost)
                result = sim_perp.run(
                    df,
                    sig_df,
                    symbol=asset,
                    timeframe=timeframe,
                    strategy_id=strat.strategy_id,
                    plot_series=strat._plots,
                )

    if progress_cb:
        progress_cb(92, "saving_artifacts")
    save_run_artifacts(
        run_id=run_id,
        strategy_id=strat.strategy_id,
        code_hash=c_hash,
        config_hash=cfg_hash,
        cost_scenario=cfg_cost.mode,
        result=result,
    )
    if progress_cb:
        progress_cb(100, "completed")
    return run_id, result, False
