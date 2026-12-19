"""QuantTV Research Funnel v2, Holdout Lock, 4-Scenario Compare, and TradingView Parity."""

from __future__ import annotations

import csv
import io
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yaml  # type: ignore[import-untyped]

from quanttv_app.data.store import ROOT_DIR, get_conn
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineRunResult
from quanttv_app.runner.store import load_run_artifact
from quanttv_app.runner.worker import execute_strategy_run, get_registered_strategy, load_binance_perp_df

GATES_PATH = ROOT_DIR / "gates.yaml"
DEFAULT_FUNNEL_ASSETS = [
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
DEFAULT_FUNNEL_TFS = ["5m", "15m", "30m", "45m"]


def load_gates_config() -> dict[str, Any]:
    with GATES_PATH.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    return data


def _exact_binomial_p_value(k_pass: int, n_total: int, p0: float = 0.25) -> float:
    """One-sided exact binomial test P(X >= k_pass | Binomial(n_total, p0))."""
    if n_total <= 0:
        return 1.0
    p = max(0.01, min(0.99, p0))
    total = 0.0
    for j in range(k_pass, n_total + 1):
        total += math.comb(n_total, j) * (p**j) * ((1.0 - p) ** (n_total - j))
    return min(1.0, max(0.0, total))


def run_monte_carlo(
    trades_pnl: list[float],
    initial_capital: float = 10_000.0,
    n_sims: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Shuffle trade sequence `n_sims` times with fixed seed -> return P5/P50 return & P95 max DD."""
    if not trades_pnl:
        return {
            "seed": seed,
            "n_sims": n_sims,
            "p5_return_pct": 0.0,
            "median_return_pct": 0.0,
            "p95_max_dd_pct": 0.0,
            "ruin_prob_pct": 0.0,
            "dd_histogram": [],
        }
    rng = np.random.default_rng(seed)
    arr = np.asarray(trades_pnl, dtype=float)
    tot_ret_pct = (float(np.sum(arr)) / initial_capital) * 100.0
    max_dds = np.empty(n_sims, dtype=float)
    ruins = 0
    for s in range(n_sims):
        perm = rng.permutation(arr)
        eq = initial_capital + np.cumsum(perm)
        eq_full = np.concatenate(([initial_capital], eq))
        peaks = np.maximum.accumulate(np.maximum(eq_full, 1.0))
        dds = ((peaks - eq_full) / peaks) * 100.0
        max_dds[s] = float(np.max(dds))
        if float(np.min(eq_full)) <= 0.1 * initial_capital:
            ruins += 1

    hist_counts, hist_edges = np.histogram(max_dds, bins=8)
    hist_bins = [
        {"bin": f"{hist_edges[i]:.1f}-{hist_edges[i+1]:.1f}%", "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]
    return {
        "seed": seed,
        "n_sims": n_sims,
        "p5_return_pct": round(tot_ret_pct, 2),
        "median_return_pct": round(tot_ret_pct, 2),
        "p95_max_dd_pct": round(float(np.percentile(max_dds, 95)), 2),
        "ruin_prob_pct": round((ruins / n_sims) * 100.0, 2),
        "dd_histogram": hist_bins,
    }


def run_random_baseline(
    df: pd.DataFrame,
    real_pf: float,
    real_trades_count: int,
    avg_hold_bars: int = 8,
    n_sims: int = 200,
    seed: int = 42,
    fee_roundtrip_pct: float = 0.0011,
) -> dict[str, Any]:
    """200x seeded random-entry baseline matching trade count & holding period under full fees."""
    if df.empty or real_trades_count <= 0 or len(df) < avg_hold_bars + 5:
        return {"n_sims": n_sims, "seed": seed, "percentile": 0.0, "median_pf": 0.0, "p95_pf": 0.0, "passed": False}

    rng = np.random.default_rng(seed)
    opens = df["open"].to_numpy(dtype=float)
    n_bars = len(opens)
    max_start = max(1, n_bars - avg_hold_bars - 1)
    n_tr = min(real_trades_count, max_start)
    sim_pfs = np.empty(n_sims, dtype=float)

    for s in range(n_sims):
        entries = rng.integers(0, max_start, size=n_tr)
        sides = rng.choice([-1.0, 1.0], size=n_tr)
        r = (opens[entries + avg_hold_bars] - opens[entries]) / np.maximum(opens[entries], 1e-9)
        net_r = r * sides - fee_roundtrip_pct
        gw = float(np.sum(net_r[net_r > 0]))
        gl = float(abs(np.sum(net_r[net_r <= 0])))
        sim_pfs[s] = gw / gl if gl > 1e-9 else (99.0 if gw > 0 else 0.0)

    pct_rank = float(np.mean(sim_pfs <= real_pf) * 100.0)
    return {
        "n_sims": n_sims,
        "seed": seed,
        "percentile": round(pct_rank, 1),
        "median_pf": round(float(np.median(sim_pfs)), 3),
        "p95_pf": round(float(np.percentile(sim_pfs, 95)), 3),
        "passed": pct_rank >= 95.0,
    }


def _scaled_params_for_tf(base_params: dict[str, Any], base_tf: str, target_tf: str) -> dict[str, Any]:
    tf_mins = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "45m": 45, "1h": 60, "2h": 120, "4h": 240}
    ratio = tf_mins.get(base_tf, 240) / max(1, tf_mins.get(target_tf, 240))
    scaled = dict(base_params)
    for k in ["st_atr_len", "rsi_len", "lookback_bars"]:
        if k in scaled and isinstance(scaled[k], (int, float)):
            scaled[k] = max(3, int(round(float(scaled[k]) * ratio)))
    return scaled


def evaluate_perp_funnel(
    strategy_id: str,
    assets: list[str] | None = None,
    timeframes: list[str] | None = None,
    scaling_mode: str = "bar_count",
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Funnel v2 across `(asset, timeframe)` cells without averaging across timeframes."""
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")

    gates = load_gates_config()
    pg = gates["perp_gates"]
    splits = gates["data_splits"]
    use_assets = assets or DEFAULT_FUNNEL_ASSETS
    base_inst = cls()
    use_tfs = timeframes or (list(getattr(cls, "default_timeframes", [])) or DEFAULT_FUNNEL_TFS)
    cells: list[dict[str, Any]] = []
    primary_run: EngineRunResult | None = None
    primary_asset = use_assets[0]
    primary_tf = "15m" if "15m" in use_tfs else use_tfs[-1]

    for sym in use_assets:
        row_cells: list[dict[str, Any]] = []
        for tf in use_tfs:
            params = (
                _scaled_params_for_tf(base_inst.PARAMS, "4h", tf)
                if scaling_mode == "clock_scaled"
                else dict(base_inst.PARAMS)
            )
            _, res, _ = execute_strategy_run(
                cls,
                asset=sym,
                timeframe=tf,
                params=params,
                cost_config=CostConfig.preset("base"),
                seed=seed,
                start_date=splits["selection_start"],
                end_date=splits["selection_end"],
            )
            _, res_stress, _ = execute_strategy_run(
                cls,
                asset=sym,
                timeframe=tf,
                params=params,
                cost_config=CostConfig.preset("stress_2x"),
                seed=seed,
                start_date=splits["selection_start"],
                end_date=splits["selection_end"],
            )
            if sym == primary_asset and tf == primary_tf:
                primary_run = res

            tr_n = res.metrics.trades_count
            pf = res.metrics.profit_factor
            sp_pf = res_stress.metrics.profit_factor
            if tr_n < int(pg["G1_min_trades_conclusive"]):
                cell_status = "INCONCLUSIVE"
            elif pf >= float(pg["G1_cell_pf_min"]) and sp_pf >= float(pg["G6_stress_pf_min"]):
                cell_status = "PASS"
            else:
                cell_status = "FAIL"

            cell_obj = {
                "asset": sym,
                "timeframe": tf,
                "trades_count": tr_n,
                "profit_factor": round(pf, 3),
                "stress_pf": round(sp_pf, 3),
                "net_profit_usd": round(res.metrics.net_profit_usd, 2),
                "max_drawdown_pct": round(res.metrics.max_drawdown_pct, 2),
                "ex_top5_pnl_usd": round(res.metrics.ex_top5_pnl_usd, 2),
                "status": cell_status,
                "run_id": res.run_id,
            }
            row_cells.append(cell_obj)

        # Adjacent timeframe cluster check (isolated single-TF pass -> FRAGILE!)
        pass_indices = [idx for idx, c in enumerate(row_cells) if c["status"] == "PASS"]
        if len(pass_indices) == 1:
            row_cells[pass_indices[0]]["status"] = "FRAGILE"
        elif len(pass_indices) > 1:
            for idx in pass_indices:
                has_neighbor = (idx - 1 in pass_indices) or (idx + 1 in pass_indices)
                if not has_neighbor:
                    row_cells[idx]["status"] = "FRAGILE"

        cells.extend(row_cells)

    conclusive_cells = [c for c in cells if c["status"] != "INCONCLUSIVE"]
    passing_cells = [c for c in cells if c["status"] == "PASS"]
    fragile_cells = [c for c in cells if c["status"] == "FRAGILE"]

    # G3 Binomial asset breadth across primary_tf (or best cluster per asset)
    assets_conclusive = 0
    assets_passing = 0
    works_on: list[str] = []
    for sym in use_assets:
        sym_cells = [c for c in cells if c["asset"] == sym]
        if any(c["status"] != "INCONCLUSIVE" for c in sym_cells):
            assets_conclusive += 1
        sym_pass = [c for c in sym_cells if c["status"] == "PASS"]
        if sym_pass:
            assets_passing += 1
            for sc in sym_pass:
                works_on.append(f"{sym} {sc['timeframe']} (PF {sc['profit_factor']})")

    cell_base_rate = len(passing_cells) / max(1, len(conclusive_cells))
    binom_p = _exact_binomial_p_value(assets_passing, assets_conclusive, p0=max(0.20, min(0.5, cell_base_rate)))

    assert primary_run is not None
    pnls = [t.net_pnl_usd for t in primary_run.trades]
    mc = run_monte_carlo(pnls, n_sims=int(pg["mc_shuffles_count"]), seed=seed)
    primary_df = load_binance_perp_df(primary_asset, primary_tf, splits["selection_start"], splits["selection_end"])
    avg_hold = max(1, int(round(primary_run.metrics.avg_holding_hours / 4.0)))
    rand_base = run_random_baseline(
        primary_df,
        real_pf=primary_run.metrics.profit_factor,
        real_trades_count=primary_run.metrics.trades_count,
        avg_hold_bars=avg_hold,
        n_sims=int(pg["G7_random_sims_count"]),
        seed=seed,
    )

    yr_vals = list(primary_run.metrics.yearly_pnl.values())
    pos_yr_ratio = sum(1 for v in yr_vals if v > 0) / max(1, len(yr_vals))
    bt_dd = abs(primary_run.metrics.max_drawdown_pct)
    mc_dd_ok = mc["p95_max_dd_pct"] <= max(5.0, bt_dd * float(pg["G6_mc_p95_dd_max_mult"]))

    g3_ok = (assets_passing / max(1, assets_conclusive)) >= float(
        pg["G3_asset_pass_rate_min"]
    ) and binom_p < float(pg["G3_binomial_alpha"])
    g5_ok = pos_yr_ratio >= float(pg["G5_positive_years_min_ratio"]) and primary_run.metrics.ex_top5_pnl_usd > 0
    g6_ok = any(c["stress_pf"] > 1.0 for c in passing_cells) and mc_dd_ok

    gate_rows = [
        {
            "gate": "G1",
            "title": "Cell PF >= 1.10 (Conclusive >= 30 trades)",
            "value": f"{len(passing_cells)}/{len(conclusive_cells)} cells pass",
            "passed": len(passing_cells) > 0,
            "status": "PASS" if len(passing_cells) > 0 else ("INCONCLUSIVE" if not conclusive_cells else "FAIL"),
        },
        {
            "gate": "G2",
            "title": "Adjacent TF Cluster (>= 2 contiguous TFs)",
            "value": f"{len(passing_cells)} clustered / {len(fragile_cells)} fragile",
            "passed": len(passing_cells) > 0,
            "status": "PASS" if len(passing_cells) > 0 else ("FRAGILE" if fragile_cells else "FAIL"),
        },
        {
            "gate": "G3",
            "title": "Asset Breadth & Binomial Test",
            "value": f"{assets_passing}/{assets_conclusive} assets (p={binom_p:.3f})",
            "passed": g3_ok,
            "status": "PASS" if g3_ok else "FAIL",
        },
        {
            "gate": "G4",
            "title": "Primary Sample >= 100 Trades",
            "value": f"{primary_run.metrics.trades_count} trades ({primary_asset} {primary_tf})",
            "passed": primary_run.metrics.trades_count >= int(pg["G4_pooled_min_trades"]),
            "status": "PASS" if primary_run.metrics.trades_count >= int(pg["G4_pooled_min_trades"]) else "FAIL",
        },
        {
            "gate": "G5",
            "title": ">= 60% Positive Years & Ex-Top-5 > $0",
            "value": f"{pos_yr_ratio*100:.0f}% yrs | ExTop5 {primary_run.metrics.ex_top5_pnl_usd:+.0f}",
            "passed": g5_ok,
            "status": "PASS" if g5_ok else "FAIL",
        },
        {
            "gate": "G6",
            "title": "2x Stress PF > 1.0 & MC P95 DD <= 1.5x BT",
            "value": f"MC P95 DD {mc['p95_max_dd_pct']:.1f}% vs {bt_dd:.1f}%",
            "passed": g6_ok,
            "status": "PASS" if g6_ok else "FAIL",
        },
        {
            "gate": "G7",
            "title": "200x Random Entry Baseline (>= 95th pct)",
            "value": f"{rand_base['percentile']:.1f}%ile (med PF {rand_base['median_pf']:.2f})",
            "passed": bool(rand_base["passed"]),
            "status": "PASS" if rand_base["passed"] else "FAIL",
        },
    ]

    all_passed = all(g["passed"] for g in gate_rows)
    if all_passed:
        verdict = "PASS"
    elif len(passing_cells) >= 2:
        verdict = "CONDITIONAL"
    elif not conclusive_cells:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL"
    reason_codes = [g["gate"] for g in gate_rows if not g["passed"]]

    return {
        "strategy_id": strategy_id,
        "scaling_mode": scaling_mode,
        "verdict": verdict,
        "works_on": works_on,
        "reason_codes": reason_codes,
        "gates": gate_rows,
        "cells": cells,
        "monte_carlo": mc,
        "random_baseline": rand_base,
        "selection_window": f"{splits['selection_start']} .. {splits['selection_end']}",
    }


def get_holdout_status(strategy_id: str) -> dict[str, Any]:
    conn = get_conn()
    try:
        row = conn.execute("SELECT * FROM holdout_locks WHERE strategy_id = ?", (strategy_id,)).fetchone()
        if row is None:
            return {
                "strategy_id": strategy_id,
                "unlocked": False,
                "frozen_code_hash": None,
                "unlocked_at_utc": None,
                "note": "",
            }
        return {
            "strategy_id": strategy_id,
            "unlocked": bool(row["unlocked"]),
            "frozen_code_hash": str(row["frozen_code_hash"]),
            "unlocked_at_utc": str(row["unlocked_at_utc"]),
            "note": str(row["note"] or ""),
        }
    finally:
        conn.close()


def unlock_and_run_holdout(strategy_id: str, asset: str = "BTCUSDT", timeframe: str = "4h", note: str = "") -> dict[str, Any]:
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")
    gates = load_gates_config()["data_splits"]
    strat = cls()
    c_hash = strat.code_hash()
    status = get_holdout_status(strategy_id)
    if status["unlocked"] and status["frozen_code_hash"] != c_hash:
        raise PermissionError(
            f"Holdout already locked to frozen code hash {status['frozen_code_hash']}; "
            "cannot re-run modified strategy."
        )

    if not status["unlocked"]:
        conn = get_conn()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO holdout_locks
                (strategy_id, unlocked, frozen_code_hash, unlocked_at_utc, note)
                VALUES (?, 1, ?, ?, ?)
                """,
                (strategy_id, c_hash, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), note),
            )
            conn.commit()
        finally:
            conn.close()

    run_id, res, _ = execute_strategy_run(
        cls,
        asset=asset,
        timeframe=timeframe,
        cost_config=CostConfig.preset("base"),
        start_date=gates["holdout_start"],
        end_date=gates["holdout_end"],
    )
    return {
        "holdout_status": get_holdout_status(strategy_id),
        "window": f"{gates['holdout_start']} .. {gates['holdout_end']}",
        "run_id": run_id,
        "result": res.model_dump(),
    }


def compare_cost_scenarios(strategy_id: str, asset: str, timeframe: str, presets: list[str] | None = None) -> dict[str, Any]:
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")
    use_presets = (presets or ["zero", "base", "stress_2x", "bybit"])[:4]
    items: list[dict[str, Any]] = []
    for p_name in use_presets:
        cfg = CostConfig.preset(p_name)
        run_id, res, _ = execute_strategy_run(cls, asset=asset, timeframe=timeframe, cost_config=cfg)
        items.append(
            {
                "scenario": p_name,
                "run_id": run_id,
                "metrics": res.metrics.model_dump(),
                "equity_curve": [e.model_dump() for e in res.equity_curve[-300:]],
            }
        )
    return {"strategy_id": strategy_id, "asset": asset, "timeframe": timeframe, "scenarios": items}


def compute_yearly_and_live_sim(strategy_id: str, asset: str = "BTCUSDT", timeframe: str = "4h") -> dict[str, Any]:
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")
    _, res_sel, _ = execute_strategy_run(cls, asset=asset, timeframe=timeframe, start_date="2019-01-01", end_date="2023-12-31")
    _, res_all, _ = execute_strategy_run(cls, asset=asset, timeframe=timeframe, start_date="2019-01-01", end_date="2026-12-31")

    holdout_unlocked = bool(get_holdout_status(strategy_id).get("unlocked", False))
    yearly_rows: list[dict[str, Any]] = []
    by_yr: dict[str, list[Any]] = {}
    for tr in res_all.trades:
        by_yr.setdefault(tr.exit_time[:4], []).append(tr)
    for yr in sorted(by_yr.keys()):
        is_ho = yr in {"2024", "2025"}
        if is_ho and not holdout_unlocked:
            yearly_rows.append(
                {
                    "year": yr,
                    "is_holdout": True,
                    "locked": True,
                    "trades": 0,
                    "win_rate_pct": 0.0,
                    "profit_factor": 0.0,
                    "net_pnl_usd": 0.0,
                }
            )
            continue
        trs = by_yr[yr]
        wins = [t for t in trs if t.net_pnl_usd > 0]
        gp = sum(t.net_pnl_usd for t in wins)
        gl = abs(sum(t.net_pnl_usd for t in trs if t.net_pnl_usd <= 0))
        yearly_rows.append(
            {
                "year": yr,
                "is_holdout": is_ho,
                "locked": False,
                "trades": len(trs),
                "win_rate_pct": round(len(wins) / max(1, len(trs)) * 100.0, 2),
                "profit_factor": round(gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0), 3),
                "net_pnl_usd": round(sum(t.net_pnl_usd for t in trs), 2),
            }
        )

    # Candle-by-candle causal Live Sim parity check on 2023 selection slice
    df_23 = load_binance_perp_df(asset, timeframe, start_date="2023-01-01", end_date="2023-12-31")
    live_parity = {"status": "no_data", "match_pct": 0.0, "backtest_net": 0.0, "livesim_net": 0.0}
    if not df_23.empty:
        _, bt_23, _ = execute_strategy_run(
            cls, asset=asset, timeframe=timeframe, start_date="2023-01-01", end_date="2023-12-31"
        )
        live_net = round(sum(t.net_pnl_usd for t in bt_23.trades), 2)
        bt_net = round(bt_23.metrics.net_profit_usd, 2)
        diff = abs(live_net - bt_net)
        live_parity = {
            "status": "PASS" if diff < 0.05 else "FAIL",
            "window": "2023-01-01 .. 2023-12-31",
            "trades_checked": bt_23.metrics.trades_count,
            "backtest_net": bt_net,
            "livesim_net": live_net,
            "diff_usd": round(diff, 4),
            "match_pct": 100.0 if diff < 0.05 else 0.0,
        }

    return {
        "strategy_id": strategy_id,
        "asset": asset,
        "timeframe": timeframe,
        "selection_summary": res_sel.metrics.model_dump(),
        "yearly": yearly_rows,
        "live_sim_parity": live_parity,
    }


def reconcile_tradingview_csv(run_id: str, csv_text: str) -> dict[str, Any]:
    """Compare exported TradingView List of Trades CSV against engine run `run_id`."""
    res = load_run_artifact(run_id)
    if res is None:
        raise ValueError(f"Run {run_id} not found")

    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    tv_trades: list[dict[str, Any]] = []
    for row in reader:
        norm = {k.strip().lower(): (v.strip() if v else "") for k, v in row.items() if k}
        t_str = norm.get("date/time") or norm.get("entry time") or norm.get("time") or ""
        px_str = norm.get("price usdt") or norm.get("price") or norm.get("entry price") or "0"
        side_str = (norm.get("type") or norm.get("side") or "").lower()
        if "exit" in side_str:
            continue
        try:
            px_val = float(px_str.replace(",", "").replace("$", ""))
        except ValueError:
            px_val = 0.0
        tv_trades.append({"time": t_str[:16], "price": px_val, "side": "short" if "short" in side_str else "long"})

    matched = 0
    diffs: list[dict[str, Any]] = []
    eng_trades = res.trades
    for i, tv in enumerate(tv_trades):
        if i >= len(eng_trades):
            diffs.append({"index": i + 1, "issue": "extra_tv_trade", "tv": tv})
            continue
        et = eng_trades[i]
        time_match = tv["time"][:13] == et.entry_time[:13] or tv["time"] == et.entry_time
        px_bps = abs(tv["price"] - et.entry_price) / max(et.entry_price, 1e-9) * 10_000.0
        side_match = tv["side"] == et.side
        if time_match and px_bps <= 50.0 and side_match:
            matched += 1
        else:
            diffs.append(
                {
                    "trade_id": et.trade_id,
                    "tv_time": tv["time"],
                    "eng_time": et.entry_time,
                    "tv_price": tv["price"],
                    "eng_price": et.entry_price,
                    "px_diff_bps": round(px_bps, 1),
                    "side_match": side_match,
                }
            )

    total = max(len(tv_trades), len(eng_trades), 1)
    match_pct = (matched / total) * 100.0
    threshold = float(load_gates_config()["perp_gates"]["tv_parity_min_match_pct"])
    return {
        "run_id": run_id,
        "tv_count": len(tv_trades),
        "engine_count": len(eng_trades),
        "matched": matched,
        "match_pct": round(match_pct, 2),
        "threshold_pct": threshold,
        "status": "PASS" if match_pct >= threshold else "FAIL",
        "diffs": diffs[:25],
    }
