"""End-to-end quantitative research pipeline (Stages 1 through 5).

Runs strictly against frozen parameters in research/config.json:
- Stage 1: Selection Run (2019-01-01..2023-12-31) on 2 strategies x 10 assets x 7 timeframes
           under normal costs (0.045%/side + liquidity slippage + historical funding)
           and stress costs (0.09%/side + 2x slippage + historical funding).
- Stage 2: 200 random-entry simulations per combo matching trade count, holding duration,
           long/short mix, 1x notional sizing, and full costs + funding.
- Stage 3: Pre-registered 7-criteria funnel on real strategies AND on all 200 random
           portfolios to measure empirical null pass rate.
- Stage 4: Holdout (2024-01-01..2025-12-31) run ONCE on survivors only (untouched if none).
- Stage 5: Live simulator replay on 1m bars with simulated latency for survivors.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.engine import (  # noqa: E402
    EPS,
    LiveSimulator,
    compute_combo_metrics,
    make_strategy,
    run_backtest_df,
)
from research.guard import (  # noqa: E402
    ROOT_DIR,
    get_config,
    load_guarded_market_data,
    log_ledger,
)

OUT_DIR = ROOT_DIR / "outputs"
CHARTS_DIR = OUT_DIR / "charts"
CACHE_DIR = OUT_DIR / "stage12_cache"


def _combo_cache_key(strat_cfg: dict, tf: str, cfg: dict) -> str:
    cls_src = inspect.getsource(type(make_strategy(strat_cfg["id"])))
    payload = json.dumps(
        {
            "strategy": strat_cfg,
            "timeframe": tf,
            "assets": cfg["assets"],
            "costs": cfg["costs_and_sizing"],
            "splits": cfg["data_split"],
            "random": cfg["random_baseline"],
            "src_sha256": hashlib.sha256(cls_src.encode("utf-8")).hexdigest(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _load_funding(symbol: str) -> tuple[np.ndarray, np.ndarray]:
    df_f = pq.read_table(ROOT_DIR / "data" / "binance" / symbol / f"{symbol}_funding.parquet").to_pandas()
    ft = ((df_f["funding_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    fr = df_f["funding_rate"].to_numpy(dtype=np.float64)
    return ft, fr


def run_random_baselines_for_combo(
    df: pd.DataFrame,
    trades: list,
    tick_size: float,
    slippage_bps: float,
    fee_normal: float,
    fee_stress: float,
    stress_slip_mult: float,
    ft: np.ndarray,
    fr: np.ndarray,
    n_sims: int,
    seed: int,
    initial_capital: float = 10_000.0,
) -> dict:
    """Run n_sims vectorized non-overlapping random-entry sims matching trade count,
    average holding time, long/short mix, 1x notional sizing, costs, and funding.
    """
    n_bars = len(df)
    k_trades = len(trades)
    if k_trades == 0 or n_bars < 10:
        empty_sims = [
            {
                "pf": 0.0,
                "net_return_pct": 0.0,
                "stress_pf": 0.0,
                "pnl_ex_top5": 0.0,
                "per_year_pnl": {},
            }
            for _ in range(n_sims)
        ]
        return {"sims": empty_sims, "pf_pct": 50.0, "ret_pct": 50.0, "rand_med_pf": 0.0, "rand_p95_pf": 0.0}

    ot = ((df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    opens = df["open"].to_numpy(dtype=np.float64)
    years_arr = df["open_time"].dt.year.to_numpy(dtype=np.int64)
    unique_years = [int(y) for y in np.unique(years_arr)]

    # Precompute cumulative funding rate at bar index i (sum of funding rates <= ot[i])
    # Searchsorted gives index in ft for each bar open_time
    f_idx_at_bar = np.searchsorted(ft, ot, side="right")
    cum_fr = np.zeros(len(fr) + 1, dtype=np.float64)
    if len(fr) > 0:
        cum_fr[1:] = np.cumsum(fr)

    durations = np.array([max(1, t.exit_bar - t.entry_bar) for t in trades], dtype=np.int64)
    sides = np.array([1 if t.side == "Long" else -1 for t in trades], dtype=np.int64)

    warmup_start = min(50, n_bars // 4)
    usable_bars = n_bars - 1 - warmup_start
    total_dur = int(durations.sum())
    if total_dur + k_trades > usable_bars:
        scale = max(0.1, (usable_bars - k_trades - 1) / max(1, total_dur))
        durations = np.maximum(1, np.floor(durations * scale).astype(np.int64))
        total_dur = int(durations.sum())

    free_bars = max(0, usable_bars - total_dur)
    rng = np.random.default_rng(seed)
    sims_out: list[dict] = []

    for _ in range(n_sims):
        perm_d = rng.permutation(durations)
        perm_s = rng.permutation(sides)

        # Sample K non-overlapping start positions uniformly over [warmup_start, n_bars - 1]
        if free_bars >= k_trades:
            cuts = np.sort(rng.choice(free_bars + 1, size=k_trades, replace=False))
            gaps = np.empty(k_trades, dtype=np.int64)
            gaps[0] = cuts[0]
            if k_trades > 1:
                gaps[1:] = np.diff(cuts) - 1
                gaps = np.maximum(0, gaps)
        else:
            gaps = np.zeros(k_trades, dtype=np.int64)

        entry_bars = warmup_start + np.cumsum(gaps + perm_d) - perm_d
        exit_bars = np.minimum(n_bars - 1, entry_bars + perm_d)

        raw_ent = opens[entry_bars]
        raw_ext = opens[exit_bars]
        slip_ent = np.maximum(slippage_bps * 1e-4 * raw_ent, tick_size)
        slip_ext = np.maximum(slippage_bps * 1e-4 * raw_ext, tick_size)

        # Funding rates accumulated over (ot[entry_bar], ot[exit_bar]]
        fr_sums = cum_fr[f_idx_at_bar[exit_bars]] - cum_fr[f_idx_at_bar[entry_bars]]

        # Normal costs
        ent_px = np.where(perm_s == 1, raw_ent + slip_ent, np.maximum(EPS, raw_ent - slip_ent))
        ext_px = np.where(perm_s == 1, np.maximum(EPS, raw_ext - slip_ext), raw_ext + slip_ext)
        gross_ret = perm_s * (ext_px - ent_px) / ent_px
        fee_ret = fee_normal + (ext_px / ent_px) * fee_normal
        fund_ret = perm_s * (ext_px / ent_px) * fr_sums
        trade_ret = gross_ret - fee_ret - fund_ret

        # Compounded equity across trades (1x notional of equity)
        eq_mult = np.cumprod(np.maximum(0.0, 1.0 + trade_ret))
        prev_eq = np.empty(k_trades, dtype=np.float64)
        prev_eq[0] = initial_capital
        if k_trades > 1:
            prev_eq[1:] = initial_capital * eq_mult[:-1]
        pnls = prev_eq * trade_ret

        wins_mask = pnls > 0
        gp = float(pnls[wins_mask].sum())
        gl = float(pnls[~wins_mask].sum())
        pf = gp / abs(gl) if gl < 0 else (999.0 if gp > 0 else 0.0)
        net_usd = float(pnls.sum())
        net_ret_pct = (net_usd / initial_capital) * 100.0

        win_pnls = np.sort(pnls[wins_mask])[::-1]
        pnl_ex_top5 = net_usd - float(win_pnls[:5].sum())

        # Per-year PnL by exit bar year
        ex_yrs = years_arr[exit_bars]
        yr_pnl = {y: float(pnls[ex_yrs == y].sum()) for y in unique_years}

        # Stress costs
        ent_px_s = np.where(perm_s == 1, raw_ent + stress_slip_mult * slip_ent, np.maximum(EPS, raw_ent - stress_slip_mult * slip_ent))
        ext_px_s = np.where(perm_s == 1, np.maximum(EPS, raw_ext - stress_slip_mult * slip_ext), raw_ext + stress_slip_mult * slip_ext)
        gross_ret_s = perm_s * (ext_px_s - ent_px_s) / ent_px_s
        fee_ret_s = fee_stress + (ext_px_s / ent_px_s) * fee_stress
        fund_ret_s = perm_s * (ext_px_s / ent_px_s) * fr_sums
        trade_ret_s = gross_ret_s - fee_ret_s - fund_ret_s
        eq_mult_s = np.cumprod(np.maximum(0.0, 1.0 + trade_ret_s))
        prev_eq_s = np.empty(k_trades, dtype=np.float64)
        prev_eq_s[0] = initial_capital
        if k_trades > 1:
            prev_eq_s[1:] = initial_capital * eq_mult_s[:-1]
        pnls_s = prev_eq_s * trade_ret_s
        gp_s = float(pnls_s[pnls_s > 0].sum())
        gl_s = float(pnls_s[pnls_s <= 0].sum())
        pf_s = gp_s / abs(gl_s) if gl_s < 0 else (999.0 if gp_s > 0 else 0.0)

        sims_out.append(
            {
                "pf": pf,
                "net_return_pct": net_ret_pct,
                "net_profit_usd": net_usd,
                "stress_pf": pf_s,
                "pnl_ex_top5": pnl_ex_top5,
                "per_year_pnl": yr_pnl,
            }
        )

    return {"sims": sims_out}


def evaluate_group_criteria(
    group_rows: list[dict],
    all_groups_median_pf: dict[tuple[str, str], float],
    random_group_pfs: list[float],
    timeframes_order: list[str],
    pass_cfg: dict,
) -> dict:
    """Evaluate all 7 pre-registered Stage 3 criteria on one (strategy, timeframe)."""
    strat = group_rows[0]["strategy"]
    tf = group_rows[0]["timeframe"]

    pfs = [r["profit_factor"] for r in group_rows]
    stress_pfs = [r["stress_profit_factor"] for r in group_rows]
    trades_list = [r["trades"] for r in group_rows]
    ex_top5_list = [r["pnl_ex_top5_usd"] for r in group_rows]

    median_pf = float(np.median(pfs))
    pct_assets_pf_gt_1 = sum(1 for p in pfs if p > 1.0) / len(group_rows)
    min_trades = int(min(trades_list))

    # Portfolio aggregate per-year PnL across the 10 assets
    all_years = sorted({int(y) for r in group_rows for y in r["per_year_pnl"].keys()})
    port_yr_pnl = {
        yr: sum(float(r["per_year_pnl"].get(yr, r["per_year_pnl"].get(str(yr), 0.0))) for r in group_rows)
        for yr in all_years
    }
    pct_pos_years = sum(1 for v in port_yr_pnl.values() if v > 0) / len(port_yr_pnl) if port_yr_pnl else 0.0

    port_ex_top5 = sum(ex_top5_list)
    med_ex_top5 = float(np.median(ex_top5_list))

    # Adjacent timeframe plateau check
    tf_idx = timeframes_order.index(tf)
    adj_tfs = []
    if tf_idx > 0:
        adj_tfs.append(timeframes_order[tf_idx - 1])
    if tf_idx < len(timeframes_order) - 1:
        adj_tfs.append(timeframes_order[tf_idx + 1])
    adj_best_med_pf = max(all_groups_median_pf[(strat, a)] for a in adj_tfs)

    med_stress_pf = float(np.median(stress_pfs))

    # Portfolio-level random baseline percentile (median PF across 10 assets vs 200 random runs)
    rand_arr = np.asarray(random_group_pfs, dtype=np.float64)
    rand_percentile = float((rand_arr <= median_pf).mean() * 100.0) if len(rand_arr) else 0.0

    c1 = (median_pf >= pass_cfg["min_median_pf"]) and (pct_assets_pf_gt_1 >= pass_cfg["min_pct_assets_pf_gt_1"])
    c2 = min_trades >= pass_cfg["min_trades_per_asset"]
    c3 = pct_pos_years >= pass_cfg["min_pct_positive_years"]
    c4 = (port_ex_top5 > 0.0) and (med_ex_top5 > 0.0)
    c5 = adj_best_med_pf > pass_cfg["min_adjacent_tf_median_pf"]
    c6 = med_stress_pf > pass_cfg["min_stress_median_pf"]
    c7 = rand_percentile >= pass_cfg["min_random_baseline_percentile"]

    return {
        "strategy": strat,
        "timeframe": tf,
        "median_pf": round(median_pf, 4),
        "pct_assets_pf_gt_1": round(pct_assets_pf_gt_1, 2),
        "min_trades": min_trades,
        "pct_positive_years": round(pct_pos_years, 2),
        "portfolio_ex_top5_usd": round(port_ex_top5, 2),
        "median_ex_top5_usd": round(med_ex_top5, 2),
        "adj_best_median_pf": round(adj_best_med_pf, 4),
        "stress_median_pf": round(med_stress_pf, 4),
        "random_baseline_pctile": round(rand_percentile, 2),
        "c1_pf_breadth": c1,
        "c2_min_trades": c2,
        "c3_pos_years": c3,
        "c4_ex_top5": c4,
        "c5_adj_plateau": c5,
        "c6_stress_pf": c6,
        "c7_random_95": c7,
        "passed_all": bool(c1 and c2 and c3 and c4 and c5 and c6 and c7),
    }


def run_trade_shuffle_monte_carlo(
    trade_returns: np.ndarray,
    initial_capital: float = 10_000.0,
    n_shuffles: int = 1000,
    seed: int = 42,
) -> dict:
    """Shuffle closed-trade after-cost return sequence 1,000 times.

    Records the 5th percentile final return (%) and 95th percentile max
    drawdown (%) across all shuffles. The 95th percentile drawdown is the
    conservative live-trading capital drawdown budget.
    """
    n_tr = len(trade_returns)
    if n_tr == 0:
        return {
            "trades": 0,
            "n_shuffles": n_shuffles,
            "backtest_return_pct": 0.0,
            "backtest_max_dd_pct": 0.0,
            "mc_p5_return_pct": 0.0,
            "mc_median_return_pct": 0.0,
            "mc_p95_drawdown_pct": 0.0,
            "mc_median_drawdown_pct": 0.0,
        }

    # Historical sequence baseline metrics (exact compounding with same costs)
    eq_hist = initial_capital * np.cumprod(np.maximum(0.0, 1.0 + trade_returns))
    curve_hist = np.concatenate(([initial_capital], eq_hist))
    peaks_hist = np.maximum.accumulate(curve_hist)
    dd_hist_pct = float(np.max((peaks_hist - curve_hist) / np.maximum(EPS, peaks_hist)) * 100.0)
    ret_hist_pct = float(((eq_hist[-1] - initial_capital) / initial_capital) * 100.0)

    rng = np.random.default_rng(seed)
    ret_out = np.empty(n_shuffles, dtype=np.float64)
    dd_out = np.empty(n_shuffles, dtype=np.float64)
    work = trade_returns.copy()

    for s_i in range(n_shuffles):
        rng.shuffle(work)
        eq = initial_capital * np.cumprod(np.maximum(0.0, 1.0 + work))
        curve = np.concatenate(([initial_capital], eq))
        peaks = np.maximum.accumulate(curve)
        dd_out[s_i] = float(np.max((peaks - curve) / np.maximum(EPS, peaks)) * 100.0)
        ret_out[s_i] = float(((eq[-1] - initial_capital) / initial_capital) * 100.0)

    return {
        "trades": int(n_tr),
        "n_shuffles": int(n_shuffles),
        "backtest_return_pct": round(ret_hist_pct, 2),
        "backtest_max_dd_pct": round(dd_hist_pct, 2),
        "mc_p5_return_pct": round(float(np.percentile(ret_out, 5)), 2),
        "mc_median_return_pct": round(float(np.median(ret_out)), 2),
        "mc_p95_drawdown_pct": round(float(np.percentile(dd_out, 95)), 2),
        "mc_median_drawdown_pct": round(float(np.median(dd_out)), 2),
    }


def build_strategy_verdicts(
    df_funnel: pd.DataFrame,
    cfg: dict,
    mc_report: dict | None = None,
    hold_rows: list[dict] | None = None,
    live_comp_rows: list[dict] | None = None,
) -> dict[str, dict]:
    """Generate per-strategy PASS/FAIL verdict with exact criteria diagnostics."""
    verdicts: dict[str, dict] = {}
    if df_funnel is None or df_funnel.empty:
        return verdicts

    pass_cfg = cfg["pass_criteria"]
    mc_rows = (mc_report or {}).get("rows", [])
    hold_rows = hold_rows or []
    live_comp_rows = live_comp_rows or []

    for st in cfg.get("strategies", []):
        s_id = st["id"]
        s_name = st["name"]
        sub = df_funnel[df_funnel["strategy"] == s_id].copy()
        if sub.empty:
            continue

        surv_df = sub[sub["passed_all"] == True]  # noqa: E712
        passed = len(surv_df) > 0
        surv_tfs = [str(x) for x in surv_df["timeframe"].tolist()]

        best_row_df = surv_df if passed else sub
        best_idx = best_row_df["median_pf"].astype(float).idxmax()
        best = sub.loc[best_idx].to_dict()
        best_tf = str(best["timeframe"])

        c_defs = [
            ("C1", f"Median PF >= {pass_cfg['min_median_pf']} & >= {int(pass_cfg['min_pct_assets_pf_gt_1']*100)}% Assets PF > 1", "c1_pf_breadth", f"PF {best['median_pf']:.3f} ({int(round(best['pct_assets_pf_gt_1']*100))}% assets)"),
            ("C2", f"Min Trades / Asset >= {pass_cfg['min_trades_per_asset']}", "c2_min_trades", f"{int(best['min_trades'])} trades"),
            ("C3", f"Positive Portfolio Years >= {int(pass_cfg['min_pct_positive_years']*100)}%", "c3_pos_years", f"{int(round(best['pct_positive_years']*100))}% yrs"),
            ("C4", "Profitable Ex-Top-5 Winners (> $0)", "c4_ex_top5", f"${best['portfolio_ex_top5_usd']:,.2f}"),
            ("C5", f"Adjacent Timeframe Median PF > {pass_cfg['min_adjacent_tf_median_pf']}", "c5_adj_plateau", f"Adj {best['adj_best_median_pf']:.3f}"),
            ("C6", f"Stress-Cost (2x Slip + 0.09%) Median PF > {pass_cfg['min_stress_median_pf']}", "c6_stress_pf", f"Stress {best['stress_median_pf']:.3f}"),
            ("C7", f">= {pass_cfg['min_random_baseline_percentile']}th Percentile vs 200 Random Runs", "c7_random_95", f"{best['random_baseline_pctile']:.1f}%ile"),
        ]
        criteria_out = []
        for code, lbl, col, val_str in c_defs:
            criteria_out.append(
                {
                    "code": code,
                    "label": lbl,
                    "passed_tfs": int(sub[col].astype(bool).sum()),
                    "total_tfs": int(len(sub)),
                    "best_value": val_str,
                    "passed_best": bool(best[col]),
                }
            )

        reasons: list[str] = []
        if passed:
            reasons.append(
                f"Passed All 7 Stage-3 Gates on {', '.join(surv_tfs)}: Peak median Profit Factor reached {best['median_pf']:.4f} with {int(round(best['pct_assets_pf_gt_1']*100))}% of assets profitable after Base costs and {best['stress_median_pf']:.4f} under 2x Stress costs."
            )
            reasons.append(
                f"Robust Edge & Sample Depth: Minimum {int(best['min_trades'])} trades/asset, {int(round(best['pct_positive_years']*100))}% positive portfolio years, ex-Top-5 PnL ${best['portfolio_ex_top5_usd']:,.2f}, adjacent timeframe PF {best['adj_best_median_pf']:.4f}, and {best['random_baseline_pctile']:.1f}th Monte Carlo percentile."
            )
            s_mc = [r for r in mc_rows if r.get("strategy") == s_id]
            if s_mc:
                worst_dd95 = max(float(r["mc_p95_drawdown_pct"]) for r in s_mc)
                worst_p5ret = min(float(r["mc_p5_return_pct"]) for r in s_mc)
                reasons.append(
                    f"Post-Stage-3 1,000-Shuffle Monte Carlo: Worst-asset 5th percentile return {worst_p5ret:.2f}%, 95th percentile live-budget drawdown -{worst_dd95:.2f}%."
                )
            s_hold = [r for r in hold_rows if r.get("strategy") == s_id]
            if s_hold:
                med_h_pf = float(np.median([float(r["profit_factor"]) for r in s_hold]))
                reasons.append(
                    f"Stage 4 & 5 Validation Complete: 2024–2025 Holdout median PF = {med_h_pf:.4f} across {len(s_hold)} asset runs; Stage 5 1m latency live simulation logged."
                )
            next_action = "Strategy passed Stage 3 and advanced cleanly through Monte Carlo, Holdout (2024–2025), and 1m Live Sim."
        else:
            max_pf_row = sub.loc[sub["median_pf"].astype(float).idxmax()]
            max_stress = float(sub["stress_median_pf"].astype(float).max())
            max_breadth = int(round(float(sub["pct_assets_pf_gt_1"].astype(float).max()) * 100))
            ex5_min = float(sub["portfolio_ex_top5_usd"].astype(float).min())
            ex5_max = float(sub["portfolio_ex_top5_usd"].astype(float).max())
            low_tr_tfs = [f"{r['timeframe']}({int(r['min_trades'])})" for _, r in sub.iterrows() if not bool(r["c2_min_trades"])]
            neg_pf_tfs = [f"{r['timeframe']}({r['median_pf']:.3f})" for _, r in sub.iterrows() if float(r["median_pf"]) < 1.0]

            if int(sub["c1_pf_breadth"].astype(bool).sum()) == 0 or int(sub["c6_stress_pf"].astype(bool).sum()) == 0:
                reasons.append(
                    f"Negative Expectancy After Costs (C1/C6): Peak median PF was {max_pf_row['median_pf']:.4f} on {max_pf_row['timeframe']} (below {pass_cfg['min_median_pf']} gate) with at most {max_breadth}% assets > 1.0 (need {int(pass_cfg['min_pct_assets_pf_gt_1']*100)}%). Under 2x Stress costs peak PF fell to {max_stress:.4f}."
                )
            if int(sub["c4_ex_top5"].astype(bool).sum()) == 0:
                reasons.append(
                    f"No Edge Outside Outliers (C4): Excluding the top-5 winning trades left every timeframe unprofitable across the 10-asset portfolio (${ex5_min:,.2f} to ${ex5_max:,.2f})."
                )
            if low_tr_tfs:
                reasons.append(
                    f"Trade Count / Plateau Breakdown (C2/C5): {', '.join(low_tr_tfs)} fell below {pass_cfg['min_trades_per_asset']} trades/asset, while higher-frequency timeframes ({', '.join(neg_pf_tfs[:4])}) degraded under commission and slippage drag. Adjacent PF passed on {int(sub['c5_adj_plateau'].astype(bool).sum())}/{len(sub)} timeframes."
                )
            if int(sub["c3_pos_years"].astype(bool).sum()) < len(sub):
                reasons.append(
                    f"Multi-Year Instability & Baseline Gate (C3/C7): Positive portfolio years passed on {int(sub['c3_pos_years'].astype(bool).sum())}/{len(sub)} timeframes; 95th-percentile random-entry outperformance passed on {int(sub['c7_random_95'].astype(bool).sum())}/{len(sub)} timeframes."
                )
            next_action = "Holdout (2024–2025) remains locked. Inspect chart trades & diagnostics, then click Delete Strategy to remove it."

        verdicts[s_id] = {
            "id": s_id,
            "name": s_name,
            "status": "PASS" if passed else "FAIL",
            "headline": (
                f"PASSED STAGE 3 — {len(surv_tfs)} / {len(sub)} timeframes survived ({', '.join(surv_tfs)})"
                if passed
                else f"FAILED STAGE 3 — 0 / {len(sub)} timeframes passed criteria C1–C7"
            ),
            "timeframes_tested": int(len(sub)),
            "timeframes_passed": int(len(surv_tfs)),
            "surviving_timeframes": surv_tfs,
            "best_timeframe": best_tf,
            "best_metrics": {
                "median_pf": float(best["median_pf"]),
                "stress_median_pf": float(best["stress_median_pf"]),
                "pct_assets_pf_gt_1": float(best["pct_assets_pf_gt_1"]),
                "min_trades": int(best["min_trades"]),
                "pct_positive_years": float(best["pct_positive_years"]),
                "portfolio_ex_top5_usd": float(best["portfolio_ex_top5_usd"]),
                "adj_best_median_pf": float(best["adj_best_median_pf"]),
                "random_baseline_pctile": float(best["random_baseline_pctile"]),
            },
            "criteria": criteria_out,
            "reasons": reasons,
            "next_action": next_action,
        }
    return verdicts


def make_charts(
    df_results: pd.DataFrame,
    df_funnel: pd.DataFrame,
    survivor_sims: list[dict],
) -> None:
    """Create summary charts (and equity/per-year charts for survivors if any)."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Selection Median PF Heatmap across Strategies x Timeframes
    pivot = df_results.groupby(["strategy", "timeframe"])["profit_factor"].median().unstack()
    tfs = ["1m", "5m", "15m", "30m", "45m", "1h", "2h", "4h"]
    pivot = pivot[[t for t in tfs if t in pivot.columns]]

    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0.75, vmax=1.25, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            ax.text(c, r, f"{pivot.values[r, c]:.3f}", ha="center", va="center", color="black", fontweight="bold")
    ax.set_title("Selection Period (2019–2023): Median Profit Factor Across 10 Assets (After Costs)")
    fig.colorbar(im, ax=ax, label="Median PF")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "selection_median_pf_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. Selection Net Return % by Asset x Strategy (1h & best TF comparison)
    strats_list = sorted(df_results["strategy"].unique())
    fig, axes = plt.subplots(1, len(strats_list), figsize=(6.5 * max(1, len(strats_list)), 4.5), sharey=True)
    if len(strats_list) == 1:
        axes = [axes]
    for ax, strat in zip(axes, strats_list):
        sub = df_results[(df_results["strategy"] == strat) & (df_results["timeframe"] == "1h")].sort_values("net_return_pct")
        colors = ["#2ca02c" if v > 0 else "#d62728" for v in sub["net_return_pct"]]
        ax.barh(sub["symbol"], sub["net_return_pct"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{strat} (1h Selection Net Return %)")
        ax.set_xlabel("Net Return (%)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "selection_1h_by_asset.png", dpi=150)
    plt.close(fig)

    # 3. Equity curves & per-year charts for survivors (if any)
    if survivor_sims:
        for item in survivor_sims:
            strat = item["strategy"]
            tf = item["timeframe"]
            fig, ax = plt.subplots(figsize=(11, 5))
            for sym, sim in item["sims"].items():
                ts = pd.to_datetime(sim.bar_times_ms, unit="ms", utc=True)
                ax.plot(ts, sim.equity_close, label=sym, linewidth=1.2)
            ax.axhline(10_000, color="black", linestyle="--", linewidth=0.8)
            ax.set_title(f"Survivor Holdout Equity Curves: {strat} ({tf})")
            ax.set_ylabel("Equity (USD)")
            ax.legend(ncol=2, fontsize=8)
            fig.tight_layout()
            fig.savefig(CHARTS_DIR / f"survivor_holdout_equity_{strat}_{tf}.png", dpi=150)
            plt.close(fig)

            # Per-year bar chart
            yr_df = item["per_year_df"]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(yr_df["year"].astype(str), yr_df["portfolio_pnl_usd"], color=["#2ca02c" if v > 0 else "#d62728" for v in yr_df["portfolio_pnl_usd"]])
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"Survivor Holdout Portfolio PnL by Year: {strat} ({tf})")
            ax.set_ylabel("Portfolio Net PnL (USD)")
            fig.tight_layout()
            fig.savefig(CHARTS_DIR / f"survivor_holdout_yearly_{strat}_{tf}.png", dpi=150)
            plt.close(fig)


def _run_stage12_worker(args: tuple) -> tuple[str, str, int, dict, list[dict]]:
    """Run one (strategy, timeframe, asset) Stage 1+2 job in a worker process."""
    strat_id, tf, a_idx, asset_cfg, costs, n_sims, base_seed = args
    sym = asset_cfg["symbol"]
    tick = float(asset_cfg["tick_size"])
    slip_bps = float(asset_cfg["slippage_bps"])
    ft, fr = _load_funding(sym)

    df_sel = load_guarded_market_data(sym, tf, split="selection", allow_holdout=False, stage="STAGE_1_SELECTION")
    df_sel = df_sel[["open_time", "close_time", "open", "high", "low", "close", "volume"]].copy()

    m_norm, sim_norm = run_backtest_df(
        strategy_id=strat_id,
        symbol=sym,
        timeframe=tf,
        df=df_sel,
        tick_size=tick,
        slippage_bps=slip_bps,
        taker_fee_rate=float(costs["taker_fee_per_side"]),
        initial_capital=float(costs["initial_capital"]),
        slippage_mult=1.0,
        funding_times_ms=ft,
        funding_rates=fr,
    )
    trades_norm = list(sim_norm.trades)
    sim_norm.equity_close.clear()
    sim_norm.equity_high.clear()
    sim_norm.equity_low.clear()
    sim_norm.bar_times_ms.clear()
    del sim_norm
    gc.collect()

    m_stress, sim_stress = run_backtest_df(
        strategy_id=strat_id,
        symbol=sym,
        timeframe=tf,
        df=df_sel,
        tick_size=tick,
        slippage_bps=slip_bps,
        taker_fee_rate=float(costs["stress_taker_fee_per_side"]),
        initial_capital=float(costs["initial_capital"]),
        slippage_mult=float(costs["stress_slippage_multiplier"]),
        funding_times_ms=ft,
        funding_rates=fr,
    )

    seed_digest = hashlib.sha256(f"{base_seed}:{strat_id}:{sym}:{tf}".encode("utf-8")).digest()
    combo_seed = int.from_bytes(seed_digest[:8], "little")
    sim_stress.equity_close.clear()
    sim_stress.equity_high.clear()
    sim_stress.equity_low.clear()
    sim_stress.bar_times_ms.clear()
    del sim_stress
    gc.collect()
    rb = run_random_baselines_for_combo(
        df=df_sel,
        trades=trades_norm,
        tick_size=tick,
        slippage_bps=slip_bps,
        fee_normal=float(costs["taker_fee_per_side"]),
        fee_stress=float(costs["stress_taker_fee_per_side"]),
        stress_slip_mult=float(costs["stress_slippage_multiplier"]),
        ft=ft,
        fr=fr,
        n_sims=n_sims,
        seed=combo_seed,
        initial_capital=float(costs["initial_capital"]),
    )
    sims_list = rb["sims"]
    sim_pfs = np.array([s["pf"] for s in sims_list], dtype=np.float64)
    sim_rets = np.array([s["net_return_pct"] for s in sims_list], dtype=np.float64)
    pf_pctile = float((sim_pfs <= m_norm["profit_factor"]).mean() * 100.0)
    ret_pctile = float((sim_rets <= m_norm["net_return_pct"]).mean() * 100.0)

    m_norm["stress_profit_factor"] = m_stress["profit_factor"]
    m_norm["stress_net_return_pct"] = m_stress["net_return_pct"]
    m_norm["random_median_pf"] = round(float(np.median(sim_pfs)), 4)
    m_norm["random_p95_pf"] = round(float(np.percentile(sim_pfs, 95)), 4)
    m_norm["real_pf_percentile"] = round(pf_pctile, 2)
    m_norm["real_ret_percentile"] = round(ret_pctile, 2)
    m_norm["data_start_utc"] = df_sel["open_time"].iloc[0].isoformat()
    return strat_id, tf, a_idx, m_norm, sims_list


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = get_config()
    timeframes = cfg["timeframes"]
    assets = cfg["assets"]
    costs = cfg["costs_and_sizing"]
    pass_cfg = cfg["pass_criteria"]
    n_sims = int(cfg["random_baseline"]["n_sims"])
    base_seed = int(cfg["random_baseline"]["seed"])

    log_ledger("STAGE_1", "START_SELECTION_AND_RANDOM_BASELINE", {"combos": len(cfg["strategies"]) * len(assets) * len(timeframes), "n_sims": n_sims})

    if len(cfg["strategies"]) == 0:
        pd.DataFrame([]).to_csv(OUT_DIR / "results.csv", index=False)
        pd.DataFrame([]).to_csv(OUT_DIR / "funnel_summary.csv", index=False)
        pd.DataFrame([]).to_csv(OUT_DIR / "survivors.csv", index=False)
        pd.DataFrame([]).to_csv(OUT_DIR / "holdout_results.csv", index=False)
        pd.DataFrame([]).to_csv(OUT_DIR / "live_sim_comparison.csv", index=False)
        pd.DataFrame([]).to_csv(OUT_DIR / "stage3_monte_carlo.csv", index=False)
        funnel_counts = {
            "combinations_tested": 0,
            "pass_c1_pf_and_breadth": 0,
            "pass_c2_min_trades": 0,
            "pass_c3_positive_years": 0,
            "pass_c4_ex_top5": 0,
            "pass_c5_adj_plateau": 0,
            "pass_c6_stress_pf": 0,
            "pass_c7_random_95": 0,
            "number_passing_all_7": 0,
            "null_trials_evaluated": 0,
            "null_passes_c1_to_6": 0,
            "null_passes_all_7": 0,
            "null_pass_rate": 0.0,
            "expected_to_pass_by_chance": 0.0,
        }
        (OUT_DIR / "funnel_counts.json").write_text(json.dumps(funnel_counts, indent=2), encoding="utf-8")
        mc_report = {
            "n_shuffles": 1000,
            "survivors_evaluated": 0,
            "status": "CLEAN_SLATE",
            "guidance": "The 95th percentile drawdown is the number to budget for in live trading, not the backtest drawdown.",
            "rows": [],
        }
        (OUT_DIR / "stage3_monte_carlo.json").write_text(json.dumps(mc_report, indent=2), encoding="utf-8")
        (OUT_DIR / "strategy_verdicts.json").write_text(json.dumps({}, indent=2), encoding="utf-8")
        if CHARTS_DIR.exists():
            for png in CHARTS_DIR.glob("*.png"):
                png.unlink()
        log_ledger("STAGE_1_3", "CLEAN_SLATE_NO_STRATEGIES", funnel_counts)
        print("Clean slate: 0 passing strategies configured.")
        return 0

    t0 = time.time()
    all_rows: list[dict] = []
    # random_store[(strategy, timeframe)][asset_idx][sim_idx] -> sim dict
    random_store: dict[tuple[str, str], list[list[dict]]] = {}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    strat_cfg_by_id = {st["id"]: st for st in cfg["strategies"]}
    grouped_rows: dict[tuple[str, str], list[tuple[int, dict]]] = {}
    grouped_sims: dict[tuple[str, str], list[tuple[int, list[dict]]]] = {}

    tasks = []
    for strat_cfg in cfg["strategies"]:
        s_id = strat_cfg["id"]
        for tf in timeframes:
            cache_path = CACHE_DIR / f"{s_id}_{tf}.pkl"
            key_hash = _combo_cache_key(strat_cfg, tf, cfg)
            loaded = False
            if cache_path.exists():
                try:
                    with cache_path.open("rb") as fh:
                        c_hash, rows_sorted, sims_sorted = pickle.load(fh)
                    if c_hash == key_hash and len(rows_sorted) == len(assets):
                        grouped_rows[(s_id, tf)] = [(i, r) for i, r in enumerate(rows_sorted)]
                        grouped_sims[(s_id, tf)] = [(i, s) for i, s in enumerate(sims_sorted)]
                        random_store[(s_id, tf)] = sims_sorted
                        print(
                            f"[STAGE 1+2 CACHED] {s_id:12s} {tf:3s} | med_PF={np.median([r['profit_factor'] for r in rows_sorted]):.3f} | "
                            f"med_stress_PF={np.median([r['stress_profit_factor'] for r in rows_sorted]):.3f} | "
                            f"med_rand_pctile={np.median([r['real_pf_percentile'] for r in rows_sorted]):.1f}%",
                            flush=True,
                        )
                        loaded = True
                except Exception:
                    loaded = False
            if not loaded:
                for a_idx, asset_cfg in enumerate(assets):
                    tasks.append((s_id, tf, a_idx, asset_cfg, costs, n_sims, base_seed))

    tasks_htf = [t for t in tasks if t[1] != "1m"]
    tasks_1m = [t for t in tasks if t[1] == "1m"]

    def _consume_pool(task_batch: list[tuple], workers: int) -> None:
        if not task_batch:
            return
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_stage12_worker, t) for t in task_batch]
            for fut in as_completed(futs):
                strat_id, tf, a_idx, m_norm, sims_list = fut.result()
                if tf == "1m":
                    print(f"  [1m] {strat_id:12s} {m_norm['symbol']:12s} | trades={m_norm['trades']} pf={m_norm['profit_factor']:.3f}", flush=True)
                grouped_rows.setdefault((strat_id, tf), []).append((a_idx, m_norm))
                grouped_sims.setdefault((strat_id, tf), []).append((a_idx, sims_list))
                if len(grouped_rows[(strat_id, tf)]) == len(assets):
                    rows_sorted = [x[1] for x in sorted(grouped_rows[(strat_id, tf)], key=lambda p: p[0])]
                    sims_sorted = [x[1] for x in sorted(grouped_sims[(strat_id, tf)], key=lambda p: p[0])]
                    random_store[(strat_id, tf)] = sims_sorted
                    key_hash = _combo_cache_key(strat_cfg_by_id[strat_id], tf, cfg)
                    with (CACHE_DIR / f"{strat_id}_{tf}.pkl").open("wb") as fh:
                        pickle.dump((key_hash, rows_sorted, sims_sorted), fh)
                    print(
                        f"[STAGE 1+2] {strat_id:12s} {tf:3s} | med_PF={np.median([r['profit_factor'] for r in rows_sorted]):.3f} | "
                        f"med_stress_PF={np.median([r['stress_profit_factor'] for r in rows_sorted]):.3f} | "
                        f"med_rand_pctile={np.median([r['real_pf_percentile'] for r in rows_sorted]):.1f}%",
                        flush=True,
                    )

    _consume_pool(tasks_htf, min(6, max(1, os.cpu_count() or 4)))
    for strat_cfg in cfg["strategies"]:
        s_batch = [t for t in tasks_1m if t[0] == strat_cfg["id"]]
        _consume_pool(s_batch, 2)

    for strat_cfg in cfg["strategies"]:
        for tf in timeframes:
            rows_sorted = [x[1] for x in sorted(grouped_rows[(strat_cfg["id"], tf)], key=lambda p: p[0])]
            all_rows.extend(rows_sorted)

    df_results = pd.DataFrame(all_rows)
    df_results_csv = df_results.copy()
    df_results_csv["per_year_pnl"] = df_results_csv["per_year_pnl"].apply(json.dumps)
    df_results_csv.to_csv(OUT_DIR / "results.csv", index=False)

    log_ledger("STAGE_1_2", "COMPLETED_SELECTION_AND_RANDOM", {"elapsed_s": round(time.time() - t0, 1), "combos": len(df_results)})

    # ==========================================================
    # STAGE 3: PRE-REGISTERED FUNNEL + EMPIRICAL NULL PASS RATE
    # ==========================================================
    all_groups_med_pf = {
        (s, tf): float(np.median([r["profit_factor"] for r in all_rows if r["strategy"] == s and r["timeframe"] == tf]))
        for s in [st["id"] for st in cfg["strategies"]]
        for tf in timeframes
    }

    # Build random portfolio median PFs for each (strategy, timeframe, sim_idx)
    rand_group_med_pfs: dict[tuple[str, str], list[float]] = {}
    for key, asset_sims in random_store.items():
        rand_group_med_pfs[key] = [
            float(np.median([asset_sims[a_i][sim_i]["pf"] for a_i in range(len(assets))]))
            for sim_i in range(n_sims)
        ]

    funnel_rows = []
    for s in [st["id"] for st in cfg["strategies"]]:
        for tf in timeframes:
            grp = [r for r in all_rows if r["strategy"] == s and r["timeframe"] == tf]
            ev = evaluate_group_criteria(
                group_rows=grp,
                all_groups_median_pf=all_groups_med_pf,
                random_group_pfs=rand_group_med_pfs[(s, tf)],
                timeframes_order=timeframes,
                pass_cfg=pass_cfg,
            )
            funnel_rows.append(ev)

    df_funnel = pd.DataFrame(funnel_rows)
    df_funnel.to_csv(OUT_DIR / "funnel_summary.csv", index=False)

    # Run identical 7-criterion funnel on all 200 random portfolios -> empirical null pass rate
    null_total = n_sims * len(funnel_rows)
    null_passes_c1_to_6 = 0
    null_passes_all_7 = 0
    for sim_i in range(n_sims):
        sim_med_pfs = {
            key: rand_group_med_pfs[key][sim_i]
            for key in rand_group_med_pfs
        }
        for s in [st["id"] for st in cfg["strategies"]]:
            for tf in timeframes:
                asset_sims = random_store[(s, tf)]
                real_grp = [r for r in all_rows if r["strategy"] == s and r["timeframe"] == tf]
                synth_grp = []
                for a_i, real_r in enumerate(real_grp):
                    s_rec = asset_sims[a_i][sim_i]
                    synth_grp.append(
                        {
                            "strategy": s,
                            "timeframe": tf,
                            "profit_factor": s_rec["pf"],
                            "stress_profit_factor": s_rec["stress_pf"],
                            "trades": real_r["trades"],
                            "pnl_ex_top5_usd": s_rec["pnl_ex_top5"],
                            "per_year_pnl": s_rec["per_year_pnl"],
                        }
                    )
                ev_null = evaluate_group_criteria(
                    group_rows=synth_grp,
                    all_groups_median_pf=sim_med_pfs,
                    random_group_pfs=rand_group_med_pfs[(s, tf)],
                    timeframes_order=timeframes,
                    pass_cfg=pass_cfg,
                )
                if ev_null["c1_pf_breadth"] and ev_null["c2_min_trades"] and ev_null["c3_pos_years"] and ev_null["c4_ex_top5"] and ev_null["c5_adj_plateau"] and ev_null["c6_stress_pf"]:
                    null_passes_c1_to_6 += 1
                if ev_null["passed_all"]:
                    null_passes_all_7 += 1

    null_pass_rate = null_passes_all_7 / null_total if null_total else 0.0
    expected_by_chance = len(funnel_rows) * null_pass_rate

    survivors = df_funnel[df_funnel["passed_all"]].copy()
    survivors.to_csv(OUT_DIR / "survivors.csv", index=False)

    funnel_counts = {
        "combinations_tested": len(df_funnel),
        "pass_c1_pf_and_breadth": int(df_funnel["c1_pf_breadth"].sum()),
        "pass_c2_min_trades": int(df_funnel["c2_min_trades"].sum()),
        "pass_c3_positive_years": int(df_funnel["c3_pos_years"].sum()),
        "pass_c4_ex_top5": int(df_funnel["c4_ex_top5"].sum()),
        "pass_c5_adj_plateau": int(df_funnel["c5_adj_plateau"].sum()),
        "pass_c6_stress_pf": int(df_funnel["c6_stress_pf"].sum()),
        "pass_c7_random_95": int(df_funnel["c7_random_95"].sum()),
        "number_passing_all_7": int(len(survivors)),
        "null_trials_evaluated": null_total,
        "null_passes_c1_to_6": null_passes_c1_to_6,
        "null_passes_all_7": null_passes_all_7,
        "null_pass_rate": round(null_pass_rate, 6),
        "expected_to_pass_by_chance": round(expected_by_chance, 4),
    }
    (OUT_DIR / "funnel_counts.json").write_text(json.dumps(funnel_counts, indent=2), encoding="utf-8")
    log_ledger("STAGE_3", "COMPLETED_FUNNEL", funnel_counts)
    print("\n=== STAGE 3 FUNNEL SUMMARY ===")
    print(json.dumps(funnel_counts, indent=2))
    print(df_funnel[["strategy", "timeframe", "median_pf", "pct_assets_pf_gt_1", "min_trades", "pct_positive_years", "portfolio_ex_top5_usd", "adj_best_median_pf", "stress_median_pf", "random_baseline_pctile", "passed_all"]].to_string(index=False))

    # ==========================================================
    # POST-STAGE 3 MONTE CARLO (1,000 TRADE SHUFFLES PER SURVIVOR)
    # ==========================================================
    mc_rows: list[dict] = []
    if len(survivors) == 0:
        mc_report = {
            "n_shuffles": 1000,
            "survivors_evaluated": 0,
            "status": "NO_SURVIVORS",
            "guidance": "The 95th percentile drawdown is the number to budget for in live trading, not the backtest drawdown.",
            "rows": [],
        }
        (OUT_DIR / "stage3_monte_carlo.json").write_text(json.dumps(mc_report, indent=2), encoding="utf-8")
        pd.DataFrame([]).to_csv(OUT_DIR / "stage3_monte_carlo.csv", index=False)
        log_ledger("STAGE_3_MONTE_CARLO", "SKIPPED_NO_SURVIVORS", mc_report)
    else:
        for _, s_row in survivors.iterrows():
            strat_id = str(s_row["strategy"])
            tf = str(s_row["timeframe"])
            for a_idx, asset_cfg in enumerate(assets):
                sym = asset_cfg["symbol"]
                ft, fr = _load_funding(sym)
                df_sel = load_guarded_market_data(sym, tf, split="selection", allow_holdout=False, stage="STAGE_3_MONTE_CARLO")
                _, sim_norm = run_backtest_df(
                    strategy_id=strat_id,
                    symbol=sym,
                    timeframe=tf,
                    df=df_sel,
                    tick_size=float(asset_cfg["tick_size"]),
                    slippage_bps=float(asset_cfg["slippage_bps"]),
                    taker_fee_rate=float(costs["taker_fee_per_side"]),
                    initial_capital=float(costs["initial_capital"]),
                    slippage_mult=1.0,
                    funding_times_ms=ft,
                    funding_rates=fr,
                )
                tr_rets = np.array(
                    [t.net_pnl_usd / (t.entry_price * t.qty) if (t.entry_price * t.qty) > 0 else 0.0 for t in sim_norm.trades],
                    dtype=np.float64,
                )
                mc_seed = int.from_bytes(hashlib.sha256(f"MC1000:{base_seed}:{strat_id}:{sym}:{tf}".encode("utf-8")).digest()[:8], "little")
                mc_res = run_trade_shuffle_monte_carlo(tr_rets, initial_capital=float(costs["initial_capital"]), n_shuffles=1000, seed=mc_seed)
                mc_rows.append({"strategy": strat_id, "timeframe": tf, "symbol": sym, **mc_res})

        mc_report = {
            "n_shuffles": 1000,
            "survivors_evaluated": int(len(survivors)),
            "status": "COMPLETED",
            "guidance": "The 95th percentile drawdown is the number to budget for in live trading, not the backtest drawdown.",
            "rows": mc_rows,
        }
        (OUT_DIR / "stage3_monte_carlo.json").write_text(json.dumps(mc_report, indent=2), encoding="utf-8")
        pd.DataFrame(mc_rows).to_csv(OUT_DIR / "stage3_monte_carlo.csv", index=False)
        log_ledger("STAGE_3_MONTE_CARLO", "COMPLETED_SURVIVOR_SHUFFLES", {"survivors": int(len(survivors)), "rows": len(mc_rows)})
        print("\n=== STAGE 3 SURVIVOR MONTE CARLO (1,000 TRADE SHUFFLES) ===")
        print(pd.DataFrame(mc_rows)[["strategy", "timeframe", "symbol", "trades", "backtest_return_pct", "mc_p5_return_pct", "backtest_max_dd_pct", "mc_p95_drawdown_pct"]].to_string(index=False))

    # ==========================================================
    # STAGE 4 & 5: HOLDOUT (ONCE) + LIVE SIMULATION (SURVIVORS ONLY)
    # ==========================================================
    hold_rows_out: list[dict] = []
    live_comp_rows_out: list[dict] = []
    survivor_sims_for_charts: list[dict] = []
    if len(survivors) == 0:
        log_ledger("STAGE_4", "SKIPPED_NO_SURVIVORS", {"message": "Holdout 2024-2025 untouched; 0 strategy-timeframes passed Stage 3."})
        log_ledger("STAGE_5", "SKIPPED_NO_SURVIVORS", {"message": "Live simulation skipped; 0 survivors."})
        pd.DataFrame([]).to_csv(OUT_DIR / "holdout_results.csv", index=False)
        pd.DataFrame([]).to_csv(OUT_DIR / "live_sim_comparison.csv", index=False)
    else:
        hold_rows: list[dict] = []
        live_comp_rows: list[dict] = []
        hold_start_ms = int(pd.Timestamp(cfg["data_split"]["holdout_start_utc"]).timestamp() * 1000)

        for _, s_row in survivors.iterrows():
            strat_id = str(s_row["strategy"])
            tf = str(s_row["timeframe"])
            sims_map = {}
            for asset_cfg in assets:
                sym = asset_cfg["symbol"]
                tick = float(asset_cfg["tick_size"])
                slip_bps = float(asset_cfg["slippage_bps"])
                ft, fr = _load_funding(sym)

                df_full = load_guarded_market_data(sym, tf, split="full_up_to_2025", allow_holdout=True, stage="STAGE_4_HOLDOUT")
                warmup_bars = int((df_full["open_time"] < cfg["data_split"]["holdout_start_utc"]).sum())

                m_hold, sim_hold = run_backtest_df(
                    strategy_id=strat_id,
                    symbol=sym,
                    timeframe=tf,
                    df=df_full,
                    tick_size=tick,
                    slippage_bps=slip_bps,
                    taker_fee_rate=float(costs["taker_fee_per_side"]),
                    initial_capital=float(costs["initial_capital"]),
                    slippage_mult=1.0,
                    funding_times_ms=ft,
                    funding_rates=fr,
                    warmup_bars=warmup_bars,
                )
                sel_match = df_results[(df_results["strategy"] == strat_id) & (df_results["symbol"] == sym) & (df_results["timeframe"] == tf)].iloc[0]
                m_hold["sel_pf"] = float(sel_match["profit_factor"])
                m_hold["pf_degradation"] = round(m_hold["profit_factor"] - m_hold["sel_pf"], 4)
                hold_rows.append(m_hold)
                sims_map[sym] = sim_hold

                # Stage 5: Live simulator replay on 1m stream with simulated 1-minute execution latency
                df_1m_full = load_guarded_market_data(sym, "1m", split="full_up_to_2025", allow_holdout=True, stage="STAGE_5_LIVE_SIM")
                ot_htf = ((df_full["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
                ct_htf = ((df_full["close_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
                o_htf = df_full["open"].to_numpy(dtype=np.float64)
                h_htf = df_full["high"].to_numpy(dtype=np.float64)
                l_htf = df_full["low"].to_numpy(dtype=np.float64)
                c_htf = df_full["close"].to_numpy(dtype=np.float64)
                v_htf = df_full["volume"].to_numpy(dtype=np.float64)

                ot_1m = ((df_1m_full["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
                o_1m = df_1m_full["open"].to_numpy(dtype=np.float64)
                h_1m = df_1m_full["high"].to_numpy(dtype=np.float64)
                l_1m = df_1m_full["low"].to_numpy(dtype=np.float64)
                step_ms = int(ct_htf[0] - ot_htf[0] + 1)
                starts_1m = np.searchsorted(ot_1m, ot_htf, side="left")
                ends_1m = np.searchsorted(ot_1m, ot_htf + step_ms, side="left")

                # Run candle-by-candle live replay with 1-minute entry/opp-close latency & 1m intrabar bracket
                live_sim = LiveSimulator(
                    strategy=make_strategy(strat_id),
                    tick_size=tick,
                    slippage_bps=slip_bps,
                    taker_fee_rate=float(costs["taker_fee_per_side"]),
                    initial_capital=float(costs["initial_capital"]),
                    slippage_mult=1.0,
                    funding_times_ms=ft,
                    funding_rates=fr,
                    latency_bars=1,
                )
                for idx_bar in range(len(c_htf)):
                    is_warmup = idx_bar < warmup_bars
                    if is_warmup:
                        live_sim.step_bar(int(ot_htf[idx_bar]), int(ct_htf[idx_bar]), float(o_htf[idx_bar]), float(h_htf[idx_bar]), float(l_htf[idx_bar]), float(c_htf[idx_bar]), float(v_htf[idx_bar]), warmup_only=True)
                        continue
                    s_m, e_m = int(starts_1m[idx_bar]), int(ends_1m[idx_bar])
                    # Latency: market entry/exit executes at 2nd 1m bar (1m delay) instead of 1st 1m bar
                    lat_idx = min(s_m + 1, e_m - 1) if s_m < e_m else -1
                    exec_open = float(o_1m[lat_idx]) if lat_idx >= 0 else float(o_htf[idx_bar])
                    live_sim._apply_funding_up_to(int(ot_htf[idx_bar]), exec_open, inclusive=False)
                    if live_sim.pos_side != 0 and live_sim.queued_close_reason is not None:
                        slp = live_sim._slip(exec_open)
                        ex_px = max(EPS, exec_open - slp) if live_sim.pos_side == 1 else exec_open + slp
                        live_sim._close_position(idx_bar, int(ot_1m[lat_idx]) if lat_idx >= 0 else int(ot_htf[idx_bar]), ex_px, live_sim.queued_close_reason)
                        live_sim.queued_close_reason = None
                    if live_sim.pos_side == 0 and live_sim.queued_entry is not None:
                        s_str, _stop_px, sl_p, tp_p, ex_imm, _ttl, tp1_rr, tp2_rr, tp1_frac, req_pos_risk = live_sim.queued_entry
                        live_sim.queued_entry = None
                        if live_sim.cash > 0 and exec_open > 0:
                            slp = live_sim._slip(exec_open)
                            f_px = exec_open + slp if s_str == "Long" else max(EPS, exec_open - slp)
                            tp1_px = None
                            tp2_px = tp_p
                            ok_ent = True
                            if tp1_rr is not None or req_pos_risk:
                                risk_v = (f_px - sl_p) if (s_str == "Long" and sl_p is not None) else ((sl_p - f_px) if sl_p is not None else 0.0)
                                if req_pos_risk and risk_v <= 0.0:
                                    ok_ent = False
                                elif risk_v > 0.0 and tp1_rr is not None and tp2_rr is not None:
                                    if s_str == "Long":
                                        tp1_px = f_px + tp1_rr * risk_v
                                        tp2_px = f_px + tp2_rr * risk_v
                                    else:
                                        tp1_px = max(EPS, f_px - tp1_rr * risk_v)
                                        tp2_px = max(EPS, f_px - tp2_rr * risk_v)
                            if ok_ent:
                                q_val = live_sim.cash / f_px
                                ef = q_val * f_px * live_sim.taker_fee_rate
                                live_sim.cash -= ef
                                live_sim.pos_side = 1 if s_str == "Long" else -1
                                live_sim.entry_bar = idx_bar
                                live_sim.entry_time_ms = int(ot_1m[lat_idx]) if lat_idx >= 0 else int(ot_htf[idx_bar])
                                live_sim.entry_price = f_px
                                live_sim.qty = q_val
                                live_sim.entry_fee = ef
                                live_sim.pos_funding_paid = 0.0
                                live_sim.active_sl = sl_p
                                live_sim.active_tp = tp2_px
                                live_sim.active_tp1 = tp1_px
                                live_sim.tp1_hit = False
                                live_sim.tp1_fraction = tp1_frac
                                live_sim.exit_orders_active = ex_imm
                    best_eq, worst_eq = live_sim.cash, live_sim.cash
                    if live_sim.pos_side != 0:
                        live_sim.bars_in_position += 1
                        m_start = lat_idx if lat_idx >= 0 else s_m
                        for m in range(m_start, e_m):
                            mo, mh, ml = float(o_1m[m]), float(h_1m[m]), float(l_1m[m])
                            if live_sim.pos_side == 1:
                                best_eq = max(best_eq, live_sim.cash + (mh - live_sim.entry_price) * live_sim.qty)
                                worst_eq = min(worst_eq, live_sim.cash + (ml - live_sim.entry_price) * live_sim.qty)
                                if live_sim.exit_orders_active and (live_sim.active_sl is not None or live_sim.active_tp is not None or live_sim.active_tp1 is not None):
                                    if live_sim.active_sl is not None and mo <= live_sim.active_sl:
                                        live_sim._close_position(idx_bar, int(ot_1m[m]), max(EPS, mo - live_sim._slip(mo)), "Stop Loss")
                                        break
                                    elif live_sim.active_sl is not None and ml <= live_sim.active_sl:
                                        live_sim._close_position(idx_bar, int(ot_1m[m]), max(EPS, live_sim.active_sl - live_sim._slip(live_sim.active_sl)), "Stop Loss")
                                        break
                                    if not live_sim.tp1_hit and live_sim.active_tp1 is not None:
                                        if mo >= live_sim.active_tp1:
                                            live_sim._close_partial(idx_bar, int(ot_1m[m]), mo, live_sim.qty * live_sim.tp1_fraction, "Take Profit 1 (1:1)")
                                            live_sim.tp1_hit = True
                                            live_sim.active_tp1 = None
                                        elif mh >= live_sim.active_tp1:
                                            live_sim._close_partial(idx_bar, int(ot_1m[m]), live_sim.active_tp1, live_sim.qty * live_sim.tp1_fraction, "Take Profit 1 (1:1)")
                                            live_sim.tp1_hit = True
                                            live_sim.active_tp1 = None
                                    if live_sim.pos_side != 0 and live_sim.active_tp is not None:
                                        if mo >= live_sim.active_tp:
                                            live_sim._close_position(idx_bar, int(ot_1m[m]), mo, "Take Profit 2 (1:2)" if live_sim.tp1_hit else "Take Profit")
                                            break
                                        elif mh >= live_sim.active_tp:
                                            live_sim._close_position(idx_bar, int(ot_1m[m]), live_sim.active_tp, "Take Profit 2 (1:2)" if live_sim.tp1_hit else "Take Profit")
                                            break
                            else:
                                best_eq = max(best_eq, live_sim.cash + (live_sim.entry_price - ml) * live_sim.qty)
                                worst_eq = min(worst_eq, live_sim.cash + (live_sim.entry_price - mh) * live_sim.qty)
                                if live_sim.exit_orders_active and (live_sim.active_sl is not None or live_sim.active_tp is not None or live_sim.active_tp1 is not None):
                                    if live_sim.active_sl is not None and mo >= live_sim.active_sl:
                                        live_sim._close_position(idx_bar, int(ot_1m[m]), mo + live_sim._slip(mo), "Stop Loss")
                                        break
                                    elif live_sim.active_sl is not None and mh >= live_sim.active_sl:
                                        live_sim._close_position(idx_bar, int(ot_1m[m]), live_sim.active_sl + live_sim._slip(live_sim.active_sl), "Stop Loss")
                                        break
                                    if not live_sim.tp1_hit and live_sim.active_tp1 is not None:
                                        if mo <= live_sim.active_tp1:
                                            live_sim._close_partial(idx_bar, int(ot_1m[m]), mo, live_sim.qty * live_sim.tp1_fraction, "Take Profit 1 (1:1)")
                                            live_sim.tp1_hit = True
                                            live_sim.active_tp1 = None
                                        elif ml <= live_sim.active_tp1:
                                            live_sim._close_partial(idx_bar, int(ot_1m[m]), live_sim.active_tp1, live_sim.qty * live_sim.tp1_fraction, "Take Profit 1 (1:1)")
                                            live_sim.tp1_hit = True
                                            live_sim.active_tp1 = None
                                    if live_sim.pos_side != 0 and live_sim.active_tp is not None:
                                        if mo <= live_sim.active_tp:
                                            live_sim._close_position(idx_bar, int(ot_1m[m]), mo, "Take Profit 2 (1:2)" if live_sim.tp1_hit else "Take Profit")
                                            break
                                        elif ml <= live_sim.active_tp:
                                            live_sim._close_position(idx_bar, int(ot_1m[m]), live_sim.active_tp, "Take Profit 2 (1:2)" if live_sim.tp1_hit else "Take Profit")
                                            break
                    live_sim._apply_funding_up_to(int(ct_htf[idx_bar]), float(c_htf[idx_bar]), inclusive=True)
                    eq_c = live_sim.cash if live_sim.pos_side == 0 else (live_sim.cash + ((float(c_htf[idx_bar]) - live_sim.entry_price) if live_sim.pos_side == 1 else (live_sim.entry_price - float(c_htf[idx_bar]))) * live_sim.qty)
                    live_sim.equity_close.append(eq_c)
                    live_sim.equity_high.append(max(best_eq, eq_c))
                    live_sim.equity_low.append(min(worst_eq, eq_c))
                    live_sim.bar_times_ms.append(int(ot_htf[idx_bar]))
                    sig = live_sim.strategy.on_bar(float(o_htf[idx_bar]), float(h_htf[idx_bar]), float(l_htf[idx_bar]), float(c_htf[idx_bar]), float(v_htf[idx_bar]), live_sim.pos_side)
                    if live_sim.pos_side == 0 and sig.entry_side is not None and not sig.cancel_pending:
                        if sig.entry_stop_price is not None or (sig.sl_price is not None and (sig.tp_price is not None or sig.tp1_rr is not None)):
                            live_sim.queued_entry = (sig.entry_side, sig.entry_stop_price, sig.sl_price, sig.tp_price, sig.exit_active_on_entry_bar, max(1, sig.entry_cancel_bars), sig.tp1_rr, sig.tp2_rr, sig.tp1_fraction, sig.require_positive_risk)
                    elif live_sim.pos_side == 1:
                        live_sim.queued_close_reason = "Opposite Bearish Signal" if sig.opp_close_long else None
                        live_sim.exit_orders_active = not sig.opp_close_long
                    elif live_sim.pos_side == -1:
                        live_sim.queued_close_reason = "Opposite Bullish Signal" if sig.opp_close_short else None
                        live_sim.exit_orders_active = not sig.opp_close_short

                m_live = compute_combo_metrics(strat_id, sym, tf, live_sim)
                live_comp_rows.append(
                    {
                        "strategy": strat_id,
                        "symbol": sym,
                        "timeframe": tf,
                        "holdout_bt_net_usd": m_hold["net_profit_usd"],
                        "holdout_live_net_usd": m_live["net_profit_usd"],
                        "parity_gap_usd": round(m_live["net_profit_usd"] - m_hold["net_profit_usd"], 2),
                        "holdout_bt_pf": m_hold["profit_factor"],
                        "holdout_live_pf": m_live["profit_factor"],
                        "holdout_bt_trades": m_hold["trades"],
                        "holdout_live_trades": m_live["trades"],
                    }
                )

            all_yrs = sorted({y for r in hold_rows if r["strategy"] == strat_id and r["timeframe"] == tf for y in r["per_year_pnl"].keys()})
            yr_df = pd.DataFrame(
                [
                    {
                        "year": yr,
                        "portfolio_pnl_usd": sum(r["per_year_pnl"].get(yr, 0.0) for r in hold_rows if r["strategy"] == strat_id and r["timeframe"] == tf),
                    }
                    for yr in all_yrs
                ]
            )
            survivor_sims_for_charts.append({"strategy": strat_id, "timeframe": tf, "sims": sims_map, "per_year_df": yr_df})

        pd.DataFrame(hold_rows).to_csv(OUT_DIR / "holdout_results.csv", index=False)
        pd.DataFrame(live_comp_rows).to_csv(OUT_DIR / "live_sim_comparison.csv", index=False)
        hold_rows_out = hold_rows
        live_comp_rows_out = live_comp_rows

    verdicts = build_strategy_verdicts(df_funnel, cfg, mc_report, hold_rows_out, live_comp_rows_out)
    (OUT_DIR / "strategy_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    make_charts(df_results, df_funnel, survivor_sims_for_charts)
    print(f"\nPipeline complete in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
