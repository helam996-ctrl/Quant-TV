"""Directional Market Regimes loader, gap detector, and full-history multi-TF matrix evaluator."""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any

import pandas as pd
import yaml  # type: ignore[import-untyped]

from quanttv_app.data.store import ROOT_DIR, RUNS_DIR
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineTrade
from quanttv_app.runner.worker import execute_strategy_run, get_registered_strategy, load_binance_perp_df

REGIMES_PATH = ROOT_DIR / "config" / "regimes.yaml"
MATRIX_CACHE_DIR = RUNS_DIR / "regime_matrices"
DEFAULT_MATRIX_TFS = ["1m", "5m", "15m", "30m", "45m", "1h", "2h", "4h"]
DIRECTIONS = ["BULL", "BEAR", "SIDEWAYS", "CHOPPY"]
MIN_CONCLUSIVE_TRADES = 30


def _parse_date(val: str) -> date:
    return date.fromisoformat(val[:10])


def detect_regime_gaps(regimes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return any unlabeled UTC date gaps between consecutive regime windows."""
    if not regimes:
        return []
    ordered = sorted(regimes, key=lambda r: (str(r["start"]), str(r["end"])))
    gaps: list[dict[str, Any]] = []
    cur_end = _parse_date(str(ordered[0]["end"]))
    for reg in ordered[1:]:
        nxt_start = _parse_date(str(reg["start"]))
        nxt_end = _parse_date(str(reg["end"]))
        if nxt_start > cur_end + timedelta(days=1):
            g_start = cur_end + timedelta(days=1)
            g_end = nxt_start - timedelta(days=1)
            gaps.append(
                {
                    "start": g_start.isoformat(),
                    "end": g_end.isoformat(),
                    "days": (g_end - g_start).days + 1,
                    "direction": "UNLABELED",
                    "label": f"Unlabeled gap ({g_start.isoformat()} to {g_end.isoformat()})",
                }
            )
        if nxt_end > cur_end:
            cur_end = nxt_end
    return gaps


def load_regimes_config() -> dict[str, Any]:
    """Load versioned `config/regimes.yaml` and attach detected UNLABELED date gaps."""
    with REGIMES_PATH.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    regimes = list(data.get("regimes", []))
    gaps = detect_regime_gaps(regimes)
    return {
        "version": str(data.get("version", "1.0.0")),
        "name": str(data.get("name", "BTC Directional Market Regimes")),
        "reference_asset": str(data.get("reference_asset", "BTCUSDT")),
        "default_start": str(data.get("default_start", "2019-12-30")),
        "default_end": str(data.get("default_end", "latest")),
        "timeframes": list(data.get("timeframes", DEFAULT_MATRIX_TFS)),
        "directions": list(data.get("directions", DIRECTIONS)),
        "regimes": regimes,
        "gaps": gaps,
    }


def _aggregate_trades_metrics(
    trades: list[EngineTrade],
    initial_capital: float = 10_000.0,
) -> dict[str, Any]:
    """Compute exact regime cell metrics directly from a trade list."""
    n = len(trades)
    if n == 0:
        return {
            "net_profit_usd": 0.0,
            "return_pct": 0.0,
            "trades_count": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "fees_usd": 0.0,
            "slippage_usd": 0.0,
            "funding_usd": 0.0,
            "costs_total_usd": 0.0,
            "status": "INCONCLUSIVE",
        }

    wins = [t for t in trades if t.net_pnl_usd > 0]
    gp = sum(t.net_pnl_usd for t in wins)
    gl = abs(sum(t.net_pnl_usd for t in trades if t.net_pnl_usd <= 0))
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    net_usd = sum(t.net_pnl_usd for t in trades)
    ret_pct = (net_usd / initial_capital) * 100.0 if initial_capital > 0 else 0.0
    fees = sum(t.fee_usd for t in trades)
    slip = sum(t.slippage_usd for t in trades)
    funding = sum(t.funding_usd for t in trades)
    # Net cost drag: fees + slippage minus funding received (positive funding = earned)
    costs_net = fees + slip - funding

    eq = initial_capital
    peak = initial_capital
    max_dd_pct = 0.0
    for t in trades:
        eq += t.net_pnl_usd
        peak = max(peak, eq)
        if peak > 0:
            dd = ((eq - peak) / peak) * 100.0
            if dd < max_dd_pct:
                max_dd_pct = dd

    if n < MIN_CONCLUSIVE_TRADES:
        status = "INCONCLUSIVE"
    elif pf > 1.0:
        status = "PASS"
    else:
        status = "FAIL"

    return {
        "net_profit_usd": round(net_usd, 2),
        "return_pct": round(ret_pct, 2),
        "trades_count": n,
        "win_rate_pct": round((len(wins) / n) * 100.0, 1),
        "profit_factor": round(pf, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "fees_usd": round(fees, 2),
        "slippage_usd": round(slip, 2),
        "funding_usd": round(funding, 2),
        "costs_total_usd": round(costs_net, 2),
        "status": status,
    }


def _metrics_from_run_result(
    trades: list[EngineTrade],
    net_profit_usd: float,
    net_profit_pct: float,
    win_rate_pct: float,
    profit_factor: float,
    max_drawdown_pct: float,
    fees_usd: float,
    slippage_usd: float,
    funding_usd: float,
    run_id: str | None = None,
) -> dict[str, Any]:
    n = len(trades)
    if n < MIN_CONCLUSIVE_TRADES:
        status = "INCONCLUSIVE"
    elif profit_factor > 1.0:
        status = "PASS"
    else:
        status = "FAIL"
    return {
        "run_id": run_id,
        "net_profit_usd": round(net_profit_usd, 2),
        "return_pct": round(net_profit_pct, 2),
        "trades_count": n,
        "win_rate_pct": round(win_rate_pct, 1),
        "profit_factor": round(profit_factor, 3),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "fees_usd": round(fees_usd, 2),
        "slippage_usd": round(slippage_usd, 2),
        "funding_usd": round(funding_usd, 2),
        "costs_total_usd": round(fees_usd + slippage_usd - funding_usd, 2),
        "status": status,
    }


def _build_tf_summary(timeframe: str, grouped: dict[str, dict[str, Any]]) -> str:
    profitable: list[str] = []
    losing: list[str] = []
    inconclusive: list[str] = []
    for d in DIRECTIONS:
        cell = grouped.get(d)
        if not cell or cell["trades_count"] < MIN_CONCLUSIVE_TRADES:
            inconclusive.append(d)
        elif cell["profit_factor"] > 1.0:
            profitable.append(d)
        else:
            losing.append(d)
    parts: list[str] = []
    if profitable:
        parts.append(f"profitable in {' & '.join(profitable)}")
    else:
        parts.append("profitable in none")
    if losing:
        parts.append(f"fails in {', '.join(losing)}")
    if inconclusive:
        parts.append(f"inconclusive in {', '.join(inconclusive)}")
    return f"{timeframe}: {'; '.join(parts)}"


def _assign_direction_for_date(d_str: str, regimes: list[dict[str, Any]]) -> str:
    """Map an ISO date YYYY-MM-DD to its regime direction; first matching window wins on boundary."""
    for reg in regimes:
        if str(reg["start"]) <= d_str <= str(reg["end"]):
            return str(reg["direction"])
    return "UNLABELED"


def _matrix_cache_path(strategy_id: str, asset: str, cost_mode: str, version: str) -> Any:
    return MATRIX_CACHE_DIR / f"{strategy_id}_{asset}_{cost_mode}_v{version}.json"


def evaluate_regime_matrix(
    strategy_id: str,
    asset: str = "BTCUSDT",
    timeframes: list[str] | None = None,
    cost_mode: str = "base",
    seed: int = 42,
    initial_capital: float = 10_000.0,
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Run `strategy_id` sequentially across timeframes x all 15 directional regimes + full window.

    Every `(timeframe, regime)` test is executed through `execute_strategy_run`, so it is
    deterministically cached in the Run Store and recorded as a separate cell in `trial_registry`.
    `G1-G7` gates in `gates.yaml` are never modified.
    """
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")

    cfg = load_regimes_config()
    version = cfg["version"]
    regimes: list[dict[str, Any]] = cfg["regimes"]
    gaps: list[dict[str, Any]] = cfg["gaps"]
    use_tfs = timeframes or cfg["timeframes"]
    default_start = cfg["default_start"]
    cost_cfg = CostConfig.preset(cost_mode if cost_mode in {"base", "stress_2x", "zero", "bybit"} else "base")

    cache_file = _matrix_cache_path(strategy_id, asset.upper(), cost_cfg.mode, version)
    if not force_rerun and timeframes is None and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("version") == version:
                return cached
        except Exception:  # noqa: BLE001
            pass

    rows: list[dict[str, Any]] = []
    latest_seen: str = ""

    for tf in use_tfs:
        df_full = load_binance_perp_df(asset, tf, start_date=default_start, end_date=None)
        if df_full.empty:
            empty_cell = _aggregate_trades_metrics([], initial_capital=initial_capital)
            rows.append(
                {
                    "timeframe": tf,
                    "data_start": None,
                    "data_end": None,
                    "bars_count": 0,
                    "full": empty_cell,
                    "grouped": {d: empty_cell for d in [*DIRECTIONS, "UNLABELED"]},
                    "windows": {str(r["id"]): empty_cell for r in regimes},
                    "summary": f"{tf}: no data available",
                }
            )
            continue

        tf_start = df_full["open_time"].iloc[0].strftime("%Y-%m-%d")
        tf_end = df_full["open_time"].iloc[-1].strftime("%Y-%m-%d")
        if tf_end > latest_seen:
            latest_seen = tf_end

        # 1) Full-period run (2019-12-30 through latest available date, includes UNLABELED gaps)
        full_run_id, full_res, _ = execute_strategy_run(
            cls,
            asset=asset,
            timeframe=tf,
            cost_config=cost_cfg,
            seed=seed,
            initial_capital=initial_capital,
            start_date=default_start,
            end_date=tf_end,
            df_override=df_full,
            force_rerun=force_rerun,
        )
        fm = full_res.metrics
        full_cell = _metrics_from_run_result(
            trades=full_res.trades,
            net_profit_usd=fm.net_profit_usd,
            net_profit_pct=fm.net_profit_pct,
            win_rate_pct=fm.win_rate_pct,
            profit_factor=fm.profit_factor,
            max_drawdown_pct=fm.max_drawdown_pct,
            fees_usd=fm.total_fees_usd,
            slippage_usd=fm.total_slippage_usd,
            funding_usd=fm.total_funding_usd,
            run_id=full_run_id,
        )

        # 2) Individual regime windows (#1..#15), each run & logged separately in trial_registry
        window_cells: dict[str, dict[str, Any]] = {}
        open_times = df_full["open_time"]
        for reg in regimes:
            rid_str = str(reg["id"])
            r_start = str(reg["start"])
            r_end = str(reg["end"])
            sd_ts = pd.Timestamp(f"{r_start} 00:00:00", tz="UTC")
            ed_ts = pd.Timestamp(f"{r_end} 23:59:59", tz="UTC")
            df_win = df_full[(open_times >= sd_ts) & (open_times <= ed_ts)].reset_index(drop=True)
            if df_win.empty:
                window_cells[rid_str] = {
                    **_aggregate_trades_metrics([], initial_capital=initial_capital),
                    "regime_id": reg["id"],
                    "direction": reg["direction"],
                    "label": reg["label"],
                    "start": r_start,
                    "end": r_end,
                    "run_id": None,
                }
                continue
            w_run_id, w_res, _ = execute_strategy_run(
                cls,
                asset=asset,
                timeframe=tf,
                cost_config=cost_cfg,
                seed=seed,
                initial_capital=initial_capital,
                start_date=r_start,
                end_date=r_end,
                df_override=df_win,
                force_rerun=force_rerun,
            )
            wm = w_res.metrics
            window_cells[rid_str] = {
                **_metrics_from_run_result(
                    trades=w_res.trades,
                    net_profit_usd=wm.net_profit_usd,
                    net_profit_pct=wm.net_profit_pct,
                    win_rate_pct=wm.win_rate_pct,
                    profit_factor=wm.profit_factor,
                    max_drawdown_pct=wm.max_drawdown_pct,
                    fees_usd=wm.total_fees_usd,
                    slippage_usd=wm.total_slippage_usd,
                    funding_usd=wm.total_funding_usd,
                    run_id=w_run_id,
                ),
                "regime_id": reg["id"],
                "direction": reg["direction"],
                "label": reg["label"],
                "start": r_start,
                "end": r_end,
            }

        # 3) Grouped direction aggregation from full-period trades (no double-counting boundary dates)
        buckets: dict[str, list[EngineTrade]] = {d: [] for d in [*DIRECTIONS, "UNLABELED"]}
        for tr in full_res.trades:
            dir_key = _assign_direction_for_date(tr.entry_time[:10], regimes)
            buckets[dir_key].append(tr)
        grouped_cells = {
            d: _aggregate_trades_metrics(buckets[d], initial_capital=initial_capital)
            for d in [*DIRECTIONS, "UNLABELED"]
        }

        rows.append(
            {
                "timeframe": tf,
                "data_start": tf_start,
                "data_end": tf_end,
                "bars_count": len(df_full),
                "full": full_cell,
                "grouped": grouped_cells,
                "windows": window_cells,
                "summary": _build_tf_summary(tf, grouped_cells),
            }
        )

    payload: dict[str, Any] = {
        "version": version,
        "name": cfg["name"],
        "strategy_id": strategy_id,
        "asset": asset.upper(),
        "cost_mode": cost_cfg.mode,
        "default_start": default_start,
        "latest_date": latest_seen or "unknown",
        "regimes": regimes,
        "gaps": gaps,
        "directions": DIRECTIONS,
        "rows": rows,
        "total_cells_logged": len(rows) * (len(regimes) + 1),
    }

    if timeframes is None:
        MATRIX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload), encoding="utf-8")

    return payload
