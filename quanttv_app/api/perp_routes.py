"""Perpetual Futures dashboard API endpoints (assets, candles, watchlist, run, performance summary)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from quanttv_app.data.store import ROOT_DIR
from quanttv_app.engines.costs import ASSET_SLIPPAGE_BPS, CostConfig
from quanttv_app.engines.metrics import EngineRunResult, EngineTrade
from quanttv_app.runner.store import load_run_artifact
from quanttv_app.runner.worker import (
    execute_strategy_run,
    get_registered_strategy,
    load_binance_perp_df,
)

perp_router = APIRouter(prefix="/perp", tags=["perp"])

ORDERED_PERPS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "NEARUSDT",
]
ALL_TFS = ["1m", "5m", "15m", "30m", "45m", "1h", "2h", "4h"]


class PerpAssetInfo(BaseModel):
    symbol: str
    slippage_bps: float
    timeframes: list[str]


class PerpAssetsResponse(BaseModel):
    assets: list[PerpAssetInfo]
    timeframes: list[str]


class CandleBar(BaseModel):
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


class PerpCandlesResponse(BaseModel):
    symbol: str
    timeframe: str
    bars: list[CandleBar]


class WatchlistItem(BaseModel):
    symbol: str
    trades_count: int
    slippage_bps: float
    profit_factor: float
    net_profit_usd: float
    max_drawdown_pct: float


class PerfSummaryRow(BaseModel):
    metric: str
    all_trades: str
    long_trades: str
    short_trades: str
    kind: str = "neutral"  # "usd" | "pct" | "num" | "ratio_usd" | "neutral"


def _available_perp_symbols() -> list[str]:
    b_dir = ROOT_DIR / "data" / "binance"
    if not b_dir.exists():
        return []
    found = {p.name.upper() for p in b_dir.iterdir() if p.is_dir()}
    ordered = [s for s in ORDERED_PERPS if s in found]
    rest = sorted(s for s in found if s not in ORDERED_PERPS)
    return ordered + rest


@perp_router.get("/assets", response_model=PerpAssetsResponse)
def get_perp_assets() -> PerpAssetsResponse:
    b_dir = ROOT_DIR / "data" / "binance"
    assets: list[PerpAssetInfo] = []
    for sym in _available_perp_symbols():
        tfs = [
            tf
            for tf in ALL_TFS
            if (b_dir / sym / f"{sym}_{tf}.parquet").exists()
            or (b_dir / sym / f"{sym}_1m.parquet").exists()
            or (b_dir / sym / f"{sym}_15m.parquet").exists()
        ]
        assets.append(
            PerpAssetInfo(
                symbol=sym,
                slippage_bps=ASSET_SLIPPAGE_BPS.get(sym, 1.5),
                timeframes=tfs,
            )
        )
    return PerpAssetsResponse(assets=assets, timeframes=ALL_TFS)


@perp_router.get("/candles", response_model=PerpCandlesResponse)
def get_perp_candles(
    symbol: str = Query("BTCUSDT"),
    timeframe: str = Query("4h"),
    start_date: str | None = Query("2019-01-01"),
    end_date: str | None = Query("2023-12-31"),
    limit: int = Query(1500, ge=50, le=5000),
    focus_time: str | None = Query(None),
) -> PerpCandlesResponse:
    df = load_binance_perp_df(symbol, timeframe, start_date=start_date, end_date=end_date)
    if df.empty:
        return PerpCandlesResponse(symbol=symbol, timeframe=timeframe, bars=[])

    if focus_time:
        try:
            ft = pd.Timestamp(focus_time, tz="UTC") if pd.Timestamp(focus_time).tzinfo is None else pd.Timestamp(focus_time)
            idx = int(df["open_time"].searchsorted(ft))
            half = limit // 2
            lo = max(0, idx - half)
            hi = min(len(df), lo + limit)
            df = df.iloc[lo:hi]
        except Exception:  # noqa: BLE001
            df = df.tail(limit)
    elif len(df) > limit:
        # Aggregate across full start..end span (e.g., 2019..2023) instead of tail-truncating away 2019-2022
        bucket_idx = (np.arange(len(df)) * limit) // len(df)
        df = (
            df.assign(_b=bucket_idx)
            .groupby("_b", sort=True, as_index=False)
            .agg(
                open_time=("open_time", "first"),
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
            )
            .drop(columns=["_b"], errors="ignore")
        )

    bars = [
        CandleBar(
            time=int(pd.Timestamp(r.open_time).timestamp()),
            open=float(r.open),
            high=float(r.high),
            low=float(r.low),
            close=float(r.close),
            volume=float(r.volume),
        )
        for r in df.itertuples(index=False)
    ]
    return PerpCandlesResponse(symbol=symbol, timeframe=timeframe, bars=bars)


def _parse_filters_json(filters_json: str | None) -> dict[str, bool] | None:
    if not filters_json:
        return None
    try:
        raw = json.loads(filters_json)
        if isinstance(raw, dict):
            return {str(k): bool(v) for k, v in raw.items()}
    except Exception:  # noqa: BLE001
        return None
    return None


@perp_router.get("/run", response_model=EngineRunResult)
def get_or_run_perp(
    strategy_id: str = Query("sr_bear_breakout"),
    symbol: str = Query("BTCUSDT"),
    timeframe: str = Query("15m"),
    cost_mode: str = Query("base"),
    cost_multiplier: float = Query(1.0, ge=0.0, le=5.0),
    start_date: str | None = Query("2019-01-01"),
    end_date: str | None = Query("2023-12-31"),
    filters_json: str | None = Query(None),
) -> EngineRunResult:
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "UnknownStrategy", "detail": f"Unknown strategy: {strategy_id}", "where": "get_or_run_perp"},
        )
    mode_val: Any = cost_mode if cost_mode in {"base", "stress_2x", "custom"} else "base"
    cfg = CostConfig(mode=mode_val, multiplier=cost_multiplier)
    _, res, _ = execute_strategy_run(
        cls,
        asset=symbol,
        timeframe=timeframe,
        filters=_parse_filters_json(filters_json),
        cost_config=cfg,
        start_date=start_date,
        end_date=end_date,
    )
    return res


@perp_router.get("/watchlist", response_model=list[WatchlistItem])
def get_perp_watchlist(
    strategy_id: str = Query("sr_bear_breakout"),
    timeframe: str = Query("15m"),
    cost_mode: str = Query("base"),
    cost_multiplier: float = Query(1.0, ge=0.0, le=5.0),
    start_date: str | None = Query("2019-01-01"),
    end_date: str | None = Query("2023-12-31"),
    filters_json: str | None = Query(None),
) -> list[WatchlistItem]:
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        return []
    mode_val: Any = cost_mode if cost_mode in {"base", "stress_2x", "custom"} else "base"
    cfg = CostConfig(mode=mode_val, multiplier=cost_multiplier)
    parsed_filters = _parse_filters_json(filters_json)
    out: list[WatchlistItem] = []
    for sym in _available_perp_symbols()[:10]:
        _, res, _ = execute_strategy_run(
            cls,
            asset=sym,
            timeframe=timeframe,
            filters=parsed_filters,
            cost_config=cfg,
            start_date=start_date,
            end_date=end_date,
        )
        out.append(
            WatchlistItem(
                symbol=sym,
                trades_count=res.metrics.trades_count,
                slippage_bps=ASSET_SLIPPAGE_BPS.get(sym, 1.5),
                profit_factor=round(res.metrics.profit_factor, 2),
                net_profit_usd=round(res.metrics.net_profit_usd, 2),
                max_drawdown_pct=round(res.metrics.max_drawdown_pct, 2),
            )
        )
    return out


def _fmt_usd(v: float) -> str:
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}${abs(v):,.2f}"


def _fmt_pct(v: float) -> str:
    return f"{v:.2f}%"


def _slice_stats(trades: list[EngineTrade]) -> dict[str, Any]:
    if not trades:
        return {
            "net": 0.0,
            "gp": 0.0,
            "gl": 0.0,
            "pf": 0.0,
            "n": 0,
            "w": 0,
            "l": 0,
            "wr": 0.0,
            "avg": 0.0,
            "avg_w": 0.0,
            "avg_l": 0.0,
            "wl": 0.0,
            "max_w": 0.0,
            "max_l": 0.0,
            "avg_hold": 0.0,
            "fees": 0.0,
            "fund": 0.0,
        }
    wins = [t for t in trades if t.net_pnl_usd > 0]
    losses = [t for t in trades if t.net_pnl_usd <= 0]
    gp = sum(t.net_pnl_usd for t in wins)
    gl = sum(t.net_pnl_usd for t in losses)
    pf = gp / abs(gl) if abs(gl) > 1e-9 else (99.0 if gp > 0 else 0.0)
    avg_w = gp / len(wins) if wins else 0.0
    avg_l = gl / len(losses) if losses else 0.0
    return {
        "net": sum(t.net_pnl_usd for t in trades),
        "gp": gp,
        "gl": gl,
        "pf": pf,
        "n": len(trades),
        "w": len(wins),
        "l": len(losses),
        "wr": len(wins) / len(trades) * 100.0,
        "avg": sum(t.net_pnl_usd for t in trades) / len(trades),
        "avg_w": avg_w,
        "avg_l": avg_l,
        "wl": (avg_w / abs(avg_l)) if abs(avg_l) > 1e-9 else 0.0,
        "max_w": max((t.net_pnl_usd for t in wins), default=0.0),
        "max_l": min((t.net_pnl_usd for t in losses), default=0.0),
        "avg_hold": sum(t.holding_hours for t in trades) / len(trades),
        "fees": sum(t.fee_usd + t.slippage_usd for t in trades),
        "fund": sum(t.funding_usd for t in trades),
    }


@perp_router.get("/performance-summary", response_model=list[PerfSummaryRow])
def get_performance_summary(run_id: str = Query(...)) -> list[PerfSummaryRow]:
    res = load_run_artifact(run_id)
    if res is None:
        raise HTTPException(
            status_code=404,
            detail={"error": "RunNotFound", "detail": f"Run {run_id} not found", "where": "get_performance_summary"},
        )
    all_s = _slice_stats(res.trades)
    long_s = _slice_stats([t for t in res.trades if t.side == "long"])
    short_s = _slice_stats([t for t in res.trades if t.side == "short"])

    def _row(
        metric: str,
        all_v: str,
        long_v: str,
        short_v: str,
        kind: str = "neutral",
    ) -> PerfSummaryRow:
        return PerfSummaryRow(
            metric=metric,
            all_trades=all_v,
            long_trades=long_v,
            short_trades=short_v,
            kind=kind,
        )

    return [
        _row("Net Profit", _fmt_usd(all_s["net"]), _fmt_usd(long_s["net"]), _fmt_usd(short_s["net"]), "usd"),
        _row("Gross Profit", _fmt_usd(all_s["gp"]), _fmt_usd(long_s["gp"]), _fmt_usd(short_s["gp"]), "usd"),
        _row("Gross Loss", _fmt_usd(all_s["gl"]), _fmt_usd(long_s["gl"]), _fmt_usd(short_s["gl"]), "usd"),
        _row("Profit Factor", f"{all_s['pf']:.3f}", f"{long_s['pf']:.3f}", f"{short_s['pf']:.3f}", "num"),
        _row("Total Closed Trades", str(all_s["n"]), str(long_s["n"]), str(short_s["n"]), "num"),
        _row(
            "Winning / Losing Trades",
            f"{all_s['w']} / {all_s['l']}",
            f"{long_s['w']} / {long_s['l']}",
            f"{short_s['w']} / {short_s['l']}",
        ),
        _row("Percent Profitable", _fmt_pct(all_s["wr"]), _fmt_pct(long_s["wr"]), _fmt_pct(short_s["wr"]), "pct"),
        _row("Avg Trade", _fmt_usd(all_s["avg"]), _fmt_usd(long_s["avg"]), _fmt_usd(short_s["avg"]), "usd"),
        _row("Avg Winning Trade", _fmt_usd(all_s["avg_w"]), _fmt_usd(long_s["avg_w"]), _fmt_usd(short_s["avg_w"]), "usd"),
        _row("Avg Losing Trade", _fmt_usd(all_s["avg_l"]), _fmt_usd(long_s["avg_l"]), _fmt_usd(short_s["avg_l"]), "usd"),
        _row("Ratio Avg Win / Avg Loss", f"{all_s['wl']:.3f}", f"{long_s['wl']:.3f}", f"{short_s['wl']:.3f}", "num"),
        _row(
            "Largest Winning / Losing Trade",
            f"{_fmt_usd(all_s['max_w'])} / {_fmt_usd(all_s['max_l'])}",
            f"{_fmt_usd(long_s['max_w'])} / {_fmt_usd(long_s['max_l'])}",
            f"{_fmt_usd(short_s['max_w'])} / {_fmt_usd(short_s['max_l'])}",
        ),
        _row(
            "Avg Holding Hours",
            f"{all_s['avg_hold']:.1f}h",
            f"{long_s['avg_hold']:.1f}h",
            f"{short_s['avg_hold']:.1f}h",
            "num",
        ),
        _row(
            "Commission+Slip / Funding",
            f"{_fmt_usd(-all_s['fees'])} / {_fmt_usd(all_s['fund'])}",
            f"{_fmt_usd(-long_s['fees'])} / {_fmt_usd(long_s['fund'])}",
            f"{_fmt_usd(-short_s['fees'])} / {_fmt_usd(short_s['fund'])}",
        ),
    ]
