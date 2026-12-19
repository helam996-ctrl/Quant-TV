"""Options Dashboard & 7-Tab Trade Inspector API endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from quanttv_app.data.explorer import build_causal_chain_at, query_deribit_trades
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineRunResult, HourlyGreeksPoint
from quanttv_app.engines.options_data import load_options_spot_series
from quanttv_app.runner.store import load_run_artifact
from quanttv_app.runner.worker import execute_strategy_run, get_registered_strategy

options_router = APIRouter(tags=["options"])


class OptionsAssetsResponse(BaseModel):
    assets: list[str]
    timeframes: list[str]
    cost_modes: list[str]


class OptionsCandlesResponse(BaseModel):
    underlying: str
    timeframe: str
    bars: list[dict[str, Any]]


def _parse_utc_ms(ts_str: str) -> int:
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00").replace(" ", "T"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return 1733990400000


def _compute_breakevens(legs: list[dict[str, Any]]) -> list[float]:
    strikes = [float(lg["strike"]) for lg in legs if lg.get("strike") is not None]
    if not strikes:
        return []
    net_prem_per_unit = 0.0
    for lg in legs:
        px = float(lg.get("entry_price_usd", 0.0))
        net_prem_per_unit += px if lg.get("side") == "short" else -px
    calls = [float(lg["strike"]) for lg in legs if lg.get("option_type") == "C" and lg.get("strike")]
    puts = [float(lg["strike"]) for lg in legs if lg.get("option_type") == "P" and lg.get("strike")]
    bes: list[float] = []
    if puts:
        bes.append(round(min(puts) - abs(net_prem_per_unit), 2))
    if calls:
        bes.append(round(max(calls) + abs(net_prem_per_unit), 2))
    return sorted(set(bes))


@options_router.get("/options/assets", response_model=OptionsAssetsResponse)
def get_options_assets() -> OptionsAssetsResponse:
    return OptionsAssetsResponse(
        assets=["BTC-OPTIONS", "ETH-OPTIONS", "SOL-OPTIONS"],
        timeframes=["5m", "15m", "1h"],
        cost_modes=["base", "bybit", "stress_2x", "custom"],
    )


@options_router.get("/options/run", response_model=EngineRunResult)
def get_or_run_options(
    strategy_id: str = Query("supertrend_options"),
    underlying: str = Query("ETH-OPTIONS"),
    timeframe: str = Query("5m"),
    cost_mode: str = Query("base"),
    cost_multiplier: float = Query(1.0, ge=0.0, le=5.0),
) -> EngineRunResult:
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "UnknownStrategy",
                "detail": f"Unknown options strategy: {strategy_id}",
                "where": "get_or_run_options",
            },
        )
    if cost_mode == "bybit":
        cfg = CostConfig.preset("bybit", multiplier=cost_multiplier)
    elif cost_mode == "stress_2x":
        cfg = CostConfig.preset("stress_2x", multiplier=cost_multiplier if cost_multiplier != 1.0 else 2.0)
    elif cost_mode == "custom":
        cfg = CostConfig(mode="custom", multiplier=cost_multiplier)
    else:
        cfg = CostConfig.preset("deribit", multiplier=cost_multiplier)

    _, res, _ = execute_strategy_run(cls, asset=underlying, timeframe=timeframe, cost_config=cfg)
    return res


@options_router.get("/options/candles", response_model=OptionsCandlesResponse)
def get_options_candles(
    underlying: str = Query("ETH"),
    timeframe: str = Query("1d"),
    limit: int = Query(900, ge=30, le=3000),
    focus_time: str | None = Query(None),
) -> OptionsCandlesResponse:
    u = underlying.upper().replace("-OPTIONS", "").replace("USDT", "")
    tf = "1h" if (focus_time and timeframe in {"5m", "15m"}) else timeframe
    df = pd.DataFrame()
    for cand_tf in [tf, "4h", "1h", "15m", "5m"]:
        df = load_options_spot_series(u, timeframe=cand_tf)
        if not df.empty:
            tf = cand_tf
            break
    if df.empty:
        return OptionsCandlesResponse(underlying=u, timeframe=tf, bars=[])

    if focus_time:
        ft = pd.Timestamp(focus_time, tz="UTC") if pd.Timestamp(focus_time).tzinfo is None else pd.Timestamp(focus_time)
        idx = int(df["open_time"].searchsorted(ft))
        lo = max(0, idx - limit // 2)
        hi = min(len(df), lo + limit)
        df = df.iloc[lo:hi]
    elif len(df) > limit:
        df = df.tail(limit)

    bars = [
        {
            "time": int(pd.Timestamp(r.open_time).timestamp()),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": float(r.volume),
        }
        for r in df.itertuples(index=False)
    ]
    return OptionsCandlesResponse(underlying=u, timeframe=tf, bars=bars)


@options_router.get("/runs/{run_id}/greeks", response_model=list[HourlyGreeksPoint])
def get_run_greeks(run_id: str) -> list[HourlyGreeksPoint]:
    res = load_run_artifact(run_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": f"Run {run_id} not found", "where": "get_run_greeks"},
        )
    return res.hourly_greeks


@options_router.get("/runs/{run_id}/chain-at")
def get_run_chain_at(run_id: str, trade_id: int = Query(1)) -> dict[str, Any]:
    res = load_run_artifact(run_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": f"Run {run_id} not found", "where": "get_run_chain_at"},
        )
    trade = next((t for t in res.trades if t.trade_id == trade_id), None)
    if trade is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "TradeNotFound", "detail": f"Trade #{trade_id} not in run {run_id}", "where": "get_run_chain_at"},
        )
    u = res.asset.upper().replace("-OPTIONS", "").replace("USDT", "")
    en_ms = _parse_utc_ms(trade.entry_time)
    ex_ms = _parse_utc_ms(trade.exit_time)
    spot_en = trade.legs[0].underlying_spot_entry if trade.legs else trade.entry_price
    spot_ex = trade.legs[0].underlying_spot_exit if trade.legs else trade.exit_price
    entry_snap = build_causal_chain_at(u, en_ms, fallback_spot=spot_en)
    exit_snap = build_causal_chain_at(u, ex_ms, fallback_spot=spot_ex)
    return {"trade_id": trade_id, "entry_chain": entry_snap, "exit_chain": exit_snap}


@options_router.get("/runs/{run_id}/raw-at")
def get_run_raw_at(run_id: str, trade_id: int = Query(1), limit: int = Query(100, ge=1, le=500)) -> dict[str, Any]:
    res = load_run_artifact(run_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": f"Run {run_id} not found", "where": "get_run_raw_at"},
        )
    trade = next((t for t in res.trades if t.trade_id == trade_id), None)
    if trade is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "TradeNotFound", "detail": f"Trade #{trade_id} not found", "where": "get_run_raw_at"},
        )
    u = res.asset.upper().replace("-OPTIONS", "").replace("USDT", "")
    en_ms = _parse_utc_ms(trade.entry_time) - 6 * 3600 * 1000
    ex_ms = _parse_utc_ms(trade.exit_time) + 6 * 3600 * 1000
    inst_like = trade.legs[0].instrument_name[:12] if trade.legs else None
    raw = query_deribit_trades(
        underlying=u,
        instrument_like=inst_like,
        start_ms=en_ms,
        end_ms=ex_ms,
        limit=limit,
    )
    if not raw["rows"]:
        # Broaden to underlying + time window if exact prefix had zero prints
        raw = query_deribit_trades(underlying=u, start_ms=en_ms, end_ms=ex_ms, limit=min(40, limit))
    return raw


@options_router.get("/runs/{run_id}/trade/{trade_id}/inspector")
def get_trade_inspector(run_id: str, trade_id: int) -> dict[str, Any]:
    """Unified payload backing all 7 Trade Inspector tabs."""
    res = load_run_artifact(run_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": f"Run {run_id} not found", "where": "get_trade_inspector"},
        )
    trade = next((t for t in res.trades if t.trade_id == trade_id), None)
    if trade is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "TradeNotFound", "detail": f"Trade #{trade_id} not found", "where": "get_trade_inspector"},
        )

    u = res.asset.upper().replace("-OPTIONS", "").replace("USDT", "")
    legs_dump = [lg.model_dump() for lg in trade.legs]
    strikes = sorted({float(lg["strike"]) for lg in legs_dump if lg.get("strike") is not None})
    breakevens = _compute_breakevens(legs_dump)

    # Hourly Greeks filtered to trade window
    t_en = trade.entry_time
    t_ex = trade.exit_time
    greeks_slice = [g.model_dump() for g in res.hourly_greeks if t_en <= g.time <= t_ex]
    if not greeks_slice and legs_dump:
        greeks_slice = [
            {
                "time": trade.entry_time,
                "spot": legs_dump[0]["underlying_spot_entry"],
                "net_delta": sum(float(lg.get("entry_delta") or 0.0) * float(lg.get("qty", 1.0)) for lg in legs_dump),
                "net_gamma": sum(float(lg.get("entry_gamma") or 0.0) * float(lg.get("qty", 1.0)) for lg in legs_dump),
                "net_vega": sum(float(lg.get("entry_vega") or 0.0) * float(lg.get("qty", 1.0)) for lg in legs_dump),
                "net_theta": sum(float(lg.get("entry_theta") or 0.0) * float(lg.get("qty", 1.0)) for lg in legs_dump),
                "iv_atm": legs_dump[0].get("entry_iv"),
                "equity": trade.equity_after_usd,
            }
        ]

    chains = get_run_chain_at(run_id, trade_id)
    raw = get_run_raw_at(run_id, trade_id, limit=60)
    candles = get_options_candles(underlying=u, timeframe="1h", limit=180, focus_time=trade.entry_time)

    waterfall = [
        {"label": "Gross Mark P&L", "value": trade.gross_pnl_usd},
        {"label": "Delta Component", "value": trade.delta_pnl_usd},
        {"label": "Gamma Component", "value": trade.gamma_pnl_usd},
        {"label": "Vega Component", "value": trade.vega_pnl_usd},
        {"label": "Theta Component", "value": trade.theta_pnl_usd},
        {"label": "Residual / Hedge", "value": trade.residual_pnl_usd},
        {"label": "Trading Fees", "value": -trade.fee_usd},
        {"label": "Spread / Slippage", "value": -trade.slippage_usd},
        {"label": "Delivery Fee", "value": -trade.delivery_fee_usd},
        {"label": "Net P&L", "value": trade.net_pnl_usd},
    ]

    return {
        "run_id": run_id,
        "trade": trade.model_dump(),
        "timeline": {
            "entry_time": trade.entry_time,
            "exit_time": trade.exit_time,
            "entry_reason": trade.entry_reason or "Strategy scheduled rule entry",
            "exit_reason": trade.exit_reason,
            "holding_hours": trade.holding_hours,
            "settlement_currency": legs_dump[0]["settlement_currency"] if legs_dump else "USDT",
        },
        "chart": {
            "bars": candles.bars,
            "strikes": strikes,
            "breakevens": breakevens,
        },
        "legs": legs_dump,
        "chains": chains,
        "greeks_path": greeks_slice,
        "raw_deribit": raw,
        "waterfall": waterfall,
    }
