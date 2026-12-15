from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from quant_studio.config import get_pre_registered_criteria


def compute_monte_carlo(
    trades: List[Dict[str, Any]],
    seed: int = 42,
    n_iter: int = 1000,
    initial_capital: float = 10_000.0,
) -> Dict[str, Any]:
    pnls = np.array([float(t.get("net_pnl_usd", 0.0)) for t in trades], dtype=float)
    if len(pnls) == 0:
        return {
            "seed": seed,
            "iterations": n_iter,
            "p5_return_pct": 0.0,
            "median_return_pct": 0.0,
            "p95_max_dd_pct": 0.0,
            "prob_ruin_pct": 0.0,
            "dd_histogram": [],
            "passed": False,
        }

    rng = np.random.default_rng(seed)
    final_rets = np.empty(n_iter, dtype=float)
    max_dds = np.empty(n_iter, dtype=float)
    ruin_count = 0

    for i in range(n_iter):
        shuffled = rng.permutation(pnls)
        eq = initial_capital + np.cumsum(shuffled)
        eq_full = np.concatenate([[initial_capital], eq])
        peak = np.maximum.accumulate(eq_full)
        dd = np.where(peak > 0, ((eq_full - peak) / peak) * 100.0, 0.0)
        final_rets[i] = ((eq[-1] - initial_capital) / initial_capital) * 100.0
        max_dds[i] = float(abs(np.min(dd)))
        if np.min(eq) <= initial_capital * 0.5:
            ruin_count += 1

    counts, edges = np.histogram(max_dds, bins=10)
    dd_hist = [
        {"bin_label": f"{edges[j]:.1f}%..{edges[j+1]:.1f}%", "count": int(counts[j]), "pct": round(float(counts[j]) / n_iter * 100.0, 1)}
        for j in range(len(counts))
    ]
    p5_ret = round(float(np.percentile(final_rets, 5)), 2)
    p95_dd = round(float(np.percentile(max_dds, 95)), 2)
    return {
        "seed": seed,
        "iterations": n_iter,
        "p5_return_pct": p5_ret,
        "median_return_pct": round(float(np.percentile(final_rets, 50)), 2),
        "p95_max_dd_pct": p95_dd,
        "prob_ruin_pct": round((ruin_count / n_iter) * 100.0, 2),
        "dd_histogram": dd_hist,
        "passed": p5_ret > 0.0,
    }


def compute_random_entry_baseline(
    trades: List[Dict[str, Any]],
    df_bars: Optional[pd.DataFrame],
    real_pf: float,
    n_sims: int = 200,
    seed: int = 42,
    fee_rate: float = 0.00045,
) -> Dict[str, Any]:
    """200+ seeded random-entry simulations matching trade count, holding time, long/short mix, and costs."""
    n_trades = len(trades)
    if n_trades == 0 or df_bars is None or len(df_bars) < 20:
        return {"sims": n_sims, "seed": seed, "percentile": 0.0, "passed": False, "median_random_pf": 0.0}

    rng = np.random.default_rng(seed)
    closes = df_bars["close"].to_numpy(dtype=float)
    n_bars = len(closes)
    holds = np.array([max(1, int(t.get("bars_held", 4))) for t in trades], dtype=int)
    sides = np.array([1.0 if str(t.get("side", "Long")).lower().startswith("l") else -1.0 for t in trades], dtype=float)

    sim_pfs = np.empty(n_sims, dtype=float)
    for s in range(n_sims):
        max_start = max(1, n_bars - int(np.max(holds)) - 1)
        starts = rng.integers(0, max_start, size=n_trades)
        ends = np.minimum(n_bars - 1, starts + holds)
        raw_ret = sides * ((closes[ends] - closes[starts]) / np.maximum(closes[starts], 1e-9)) - (2.0 * fee_rate)
        wins = float(np.sum(raw_ret[raw_ret > 0]))
        losses = float(np.sum(np.abs(raw_ret[raw_ret < 0])))
        sim_pfs[s] = (wins / losses) if losses > 0 else (99.0 if wins > 0 else 0.0)

    pct = float(np.mean(real_pf >= sim_pfs) * 100.0)
    crit = get_pre_registered_criteria()
    return {
        "sims": n_sims,
        "seed": seed,
        "percentile": round(pct, 1),
        "median_random_pf": round(float(np.median(sim_pfs)), 3),
        "passed": pct >= float(crit.get("min_random_baseline_pct", 95.0)),
    }


def compute_deflated_sharpe(sharpe: float, n_obs: int, variants_tried: int, skew: float = 0.0, kurt: float = 3.0) -> Dict[str, Any]:
    """Bailey-Lopez de Prado Deflated Sharpe Ratio penalized by variants_tried."""
    m = max(1, int(variants_tried))
    n = max(10, int(n_obs))
    euler_gamma = 0.5772156649
    if m == 1:
        sr_bench = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / m)
        z2 = norm.ppf(1.0 - 1.0 / (m * math.e))
        sr_bench = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(n - 1, 1))
    denom_sq = max(1.0 - skew * sharpe + ((kurt - 1.0) / 4.0) * (sharpe ** 2), 1e-6)
    z_stat = ((sharpe - sr_bench) * math.sqrt(n - 1)) / math.sqrt(denom_sq)
    prob = float(norm.cdf(z_stat))
    crit = get_pre_registered_criteria()
    return {
        "sharpe": round(sharpe, 3),
        "variants_tried": m,
        "sr_benchmark": round(sr_bench, 3),
        "deflated_sharpe_prob": round(prob, 3),
        "passed": prob >= float(crit.get("min_deflated_sharpe_prob", 0.5)),
    }


def compute_regime_heatmap(trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for t in trades:
        ts = int(t.get("entry_time") or 0)
        if ts <= 0:
            continue
        dt = pd.to_datetime(ts, unit="s" if ts < 10_000_000_000 else "ms", utc=True)
        hmm_s = t.get("hmm_regime", -1)
        sess = "Asia(00-08)" if dt.hour < 8 else ("EU(08-16)" if dt.hour < 16 else "US(16-24)")
        key = f"{dt.year}|{sess}|HMM{hmm_s}"
        b = buckets.setdefault(key, {
            "year": dt.year,
            "session": sess,
            "hmm_state": int(hmm_s) if hmm_s is not None else -1,
            "trades": 0,
            "wins": 0,
            "net_pnl_usd": 0.0,
            "gross_win": 0.0,
            "gross_loss": 0.0,
        })
        net = float(t.get("net_pnl_usd", 0.0))
        b["trades"] += 1
        b["net_pnl_usd"] = round(b["net_pnl_usd"] + net, 2)
        if net > 0:
            b["wins"] += 1
            b["gross_win"] += net
        else:
            b["gross_loss"] += abs(net)

    out = []
    for k in sorted(buckets.keys()):
        b = buckets[k]
        pf = round(b["gross_win"] / b["gross_loss"], 3) if b["gross_loss"] > 0 else (99.0 if b["gross_win"] > 0 else 0.0)
        out.append({
            "year": b["year"],
            "session": b["session"],
            "hmm_state": b["hmm_state"],
            "trades": b["trades"],
            "noise": b["trades"] < 100,
            "win_rate_pct": round(b["wins"] / b["trades"] * 100.0, 1) if b["trades"] else 0.0,
            "profit_factor": pf,
            "net_pnl_usd": b["net_pnl_usd"],
        })
    return out


def compute_is_oos_walk_forward(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(trades) < 6:
        return {"is_pf": 0.0, "oos_pf": 0.0, "degradation_pct": 0.0, "passed": False}
    mid = int(len(trades) * 0.7)
    def _pf(sub):
        w = sum(float(t.get("net_pnl_usd", 0.0)) for t in sub if float(t.get("net_pnl_usd", 0.0)) > 0)
        l = sum(abs(float(t.get("net_pnl_usd", 0.0))) for t in sub if float(t.get("net_pnl_usd", 0.0)) < 0)
        return round(w / l, 3) if l > 0 else (99.0 if w > 0 else 0.0)
    is_pf = _pf(trades[:mid])
    oos_pf = _pf(trades[mid:])
    deg = ((is_pf - oos_pf) / is_pf * 100.0) if is_pf > 0 else 0.0
    crit = get_pre_registered_criteria()
    return {
        "is_trades": mid,
        "oos_trades": len(trades) - mid,
        "is_pf": is_pf,
        "oos_pf": oos_pf,
        "degradation_pct": round(deg, 1),
        "passed": oos_pf >= float(crit.get("min_oos_pf", 1.0)),
    }


def evaluate_verdict(
    metrics: Dict[str, Any],
    robustness: Dict[str, Any],
    has_validated_regime_filter: bool = False,
) -> Dict[str, Any]:
    crit = get_pre_registered_criteria()
    reasons: List[str] = []
    n = int(metrics.get("total_trades", 0))
    pf = float(metrics.get("profit_factor", 0.0))
    dd = abs(float(metrics.get("max_drawdown_pct", 0.0)))

    cost_2x = robustness.get("cost_stress_1x_vs_2x", {})
    mc = robustness.get("monte_carlo", {})
    rand_b = robustness.get("random_entry_baseline", {})
    is_oos = robustness.get("is_oos_walk_forward", {})
    dsr = robustness.get("deflated_sharpe", {})
    la = robustness.get("lookahead_test", {})

    if not la.get("passed", True):
        reasons.append("Lookahead check FAILED")
    if n < int(crit.get("min_trades_per_asset", 100)):
        reasons.append(f"Sample {n} < {crit['min_trades_per_asset']} min trades (noise)")
    if pf < float(crit.get("min_pf_base", 1.1)):
        reasons.append(f"Base PF {pf:.3f} < {crit['min_pf_base']}")
    if not cost_2x.get("passed", False):
        reasons.append(f"2x Stress PF {cost_2x.get('pf_2x', 0.0):.3f} <= {crit['min_pf_2x_stress']}")
    if not is_oos.get("passed", False):
        reasons.append(f"OOS PF {is_oos.get('oos_pf', 0.0):.3f} < {crit['min_oos_pf']}")
    if not rand_b.get("passed", False):
        reasons.append(f"Random baseline {rand_b.get('percentile', 0.0)}% < {crit['min_random_baseline_pct']}%")
    if dd > 0 and float(mc.get("p95_max_dd_pct", 0.0)) > float(crit.get("max_mc_dd_mult", 1.5)) * dd:
        reasons.append("Monte Carlo 95th DD > 1.5x backtest DD")
    if not dsr.get("passed", False):
        reasons.append(f"Deflated Sharpe Prob {dsr.get('deflated_sharpe_prob', 0.0):.2f} < {crit['min_deflated_sharpe_prob']}")

    if not reasons:
        status = "PASS"
        reasons.append("Cleared all pre-registered robustness criteria.")
    elif has_validated_regime_filter and is_oos.get("passed", False) and pf >= 1.0 and la.get("passed", True):
        status = "CONDITIONAL"
        reasons.insert(0, "Conditional on pre-defined OOS-validated HMM regime filter.")
    else:
        status = "FAIL"

    return {
        "status": status,
        "reasons": reasons,
        "criteria_locked": bool(crit.get("locked", False)),
    }
