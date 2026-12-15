from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from quant_studio.config import BARS_PER_YEAR


def _flag_metric(val: float, n: int, green_cond: bool, amber_cond: bool) -> str:
    if n < 100:
        return "amber" if green_cond or amber_cond else "red"
    if green_cond:
        return "green"
    if amber_cond:
        return "amber"
    return "red"


def _metric_obj(value: Any, sample_size: int, flag: str = "amber", noise: Optional[bool] = None) -> Dict[str, Any]:
    return {
        "value": value,
        "sample_size": int(sample_size),
        "flag": flag,
        "noise": bool(sample_size < 100) if noise is None else bool(noise),
    }


def compute_drawdown_series(equity: List[Dict[str, Any]], initial_capital: float = 10_000.0) -> Dict[str, Any]:
    if not equity:
        return {
            "drawdown": [],
            "max_drawdown_pct": 0.0,
            "dd_duration_bars": 0,
            "recovery_time_bars": 0,
            "ulcer_index": 0.0,
        }
    vals = np.array([float(e.get("equity", e.get("value", initial_capital))) for e in equity], dtype=float)
    peak = np.maximum.accumulate(vals)
    dd_pct = np.where(peak > 0, ((vals - peak) / peak) * 100.0, 0.0)

    max_dd = float(abs(np.min(dd_pct)))
    ulcer = float(np.sqrt(np.mean(dd_pct ** 2)))

    # Drawdown duration & recovery time in bars
    max_dur = 0
    cur_dur = 0
    max_rec = 0
    in_dd = False
    trough_idx = 0
    trough_val = 0.0
    for i, d in enumerate(dd_pct):
        if d < 0:
            cur_dur += 1
            if not in_dd:
                in_dd = True
                trough_idx = i
                trough_val = d
            elif d < trough_val:
                trough_val = d
                trough_idx = i
            max_dur = max(max_dur, cur_dur)
        else:
            if in_dd:
                max_rec = max(max_rec, i - trough_idx)
                in_dd = False
            cur_dur = 0

    dd_series = [
        {"time": int(equity[i]["time"]), "drawdown_pct": round(float(dd_pct[i]), 3)}
        for i in range(len(equity))
    ]
    return {
        "drawdown": dd_series,
        "max_drawdown_pct": round(max_dd, 2),
        "dd_duration_bars": int(max_dur),
        "recovery_time_bars": int(max_rec),
        "ulcer_index": round(ulcer, 3),
    }


def _safe_skew_kurtosis(arr: np.ndarray) -> tuple[float, float]:
    if len(arr) < 4 or float(np.std(arr)) <= 1e-12:
        return 0.0, 0.0
    return round(float(stats.skew(arr)), 3), round(float(stats.kurtosis(arr)), 3)


def compute_perp_metrics(
    trades: List[Dict[str, Any]],
    equity: List[Dict[str, Any]],
    df_bars: pd.DataFrame,
    timeframe: str = "4h",
    initial_capital: float = 10_000.0,
    btc_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute all Perp metrics net of costs with sample sizes and noise flags."""
    n_trades = len(trades)
    n_bars = len(df_bars)
    bpy = BARS_PER_YEAR.get(timeframe, 2190)

    dd_info = compute_drawdown_series(equity, initial_capital)
    eq_vals = np.array([float(e.get("equity", e.get("value", initial_capital))) for e in equity], dtype=float) if equity else np.array([initial_capital])
    net_profit = float(eq_vals[-1] - initial_capital)
    net_ret_pct = (net_profit / initial_capital) * 100.0

    years = max(n_bars / bpy, 1.0 / 365.0)
    cagr = (((max(eq_vals[-1], 1e-9) / initial_capital) ** (1.0 / years)) - 1.0) * 100.0 if eq_vals[-1] > 0 else -100.0

    # Buy & hold
    if n_bars >= 2 and float(df_bars["close"].iloc[0]) > 0:
        bah_pct = ((float(df_bars["close"].iloc[-1]) / float(df_bars["close"].iloc[0])) - 1.0) * 100.0
    else:
        bah_pct = 0.0

    # Bar returns for Sharpe / Sortino / VaR / CVaR / Alpha & Beta
    bar_rets = pd.Series(eq_vals).pct_change().dropna().to_numpy(dtype=float)
    if len(bar_rets) > 2 and float(np.std(bar_rets)) > 1e-12:
        sharpe = float((np.mean(bar_rets) / np.std(bar_rets)) * math.sqrt(bpy))
        down = bar_rets[bar_rets < 0]
        down_std = float(np.std(down)) if len(down) > 1 else 0.0
        sortino = float((np.mean(bar_rets) / down_std) * math.sqrt(bpy)) if down_std > 1e-12 else 0.0
        var95 = float(np.percentile(bar_rets, 5) * 100.0)
        tail = bar_rets[bar_rets <= np.percentile(bar_rets, 5)]
        cvar95 = float(np.mean(tail) * 100.0) if len(tail) > 0 else var95
    else:
        sharpe, sortino, var95, cvar95 = 0.0, 0.0, 0.0, 0.0

    # Alpha / Beta vs BTC
    alpha_pct, beta_btc = 0.0, 0.0
    ref_df = btc_df if (btc_df is not None and len(btc_df) >= 5) else df_bars
    if len(ref_df) >= 5 and len(bar_rets) >= 5:
        m_rets = pd.Series(ref_df["close"].to_numpy(dtype=float)).pct_change().dropna().to_numpy(dtype=float)
        m_len = min(len(bar_rets), len(m_rets))
        if m_len >= 5 and float(np.var(m_rets[-m_len:])) > 1e-12:
            cov = float(np.cov(bar_rets[-m_len:], m_rets[-m_len:])[0, 1])
            beta_btc = cov / float(np.var(m_rets[-m_len:]))
            alpha_pct = float((np.mean(bar_rets[-m_len:]) - beta_btc * np.mean(m_rets[-m_len:])) * bpy * 100.0)

    max_dd = dd_info["max_drawdown_pct"]
    calmar = (cagr / max_dd) if max_dd > 0 else 0.0
    ret_to_dd = (net_ret_pct / max_dd) if max_dd > 0 else 0.0

    pnls = np.array([float(t.get("net_pnl_usd", 0.0)) for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls < 0])
    pf = float(np.sum(wins) / np.sum(losses)) if np.sum(losses) > 0 else (99.0 if np.sum(wins) > 0 else 0.0)
    win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    exp_usd = float(np.mean(pnls)) if n_trades > 0 else 0.0
    exp_r = (exp_usd / avg_loss) if avg_loss > 0 else 0.0

    # Longest losing streak
    longest_loss_streak = 0
    cur_ls = 0
    for p in pnls:
        if p < 0:
            cur_ls += 1
            longest_loss_streak = max(longest_loss_streak, cur_ls)
        else:
            cur_ls = 0

    pnl_ex_top5 = float(np.sum(np.sort(pnls)[:-5])) if n_trades > 5 else float(np.sum(pnls))
    gross_tot = sum(float(t.get("gross_pnl_usd", 0.0)) for t in trades)
    tot_fees = sum(float(t.get("fees_usd", 0.0)) for t in trades)
    tot_slip = sum(float(t.get("slippage_usd", 0.0)) for t in trades)
    tot_fund = sum(float(t.get("funding_paid_usd", 0.0)) for t in trades)
    fee_drag_pct = (tot_fees / abs(gross_tot) * 100.0) if abs(gross_tot) > 1e-9 else 0.0

    bars_held = [int(t.get("bars_held", 0)) for t in trades]
    avg_hold = float(np.mean(bars_held)) if bars_held else 0.0
    exposure_pct = (sum(bars_held) / max(n_bars, 1)) * 100.0
    days = max(years * 365.0, 1.0)
    trades_per_day = n_trades / days

    notionals = [abs(float(t.get("qty", 0.0)) * float(t.get("entry_price", 0.0))) for t in trades]
    turnover = (sum(notionals) * 2.0 / initial_capital) if initial_capital > 0 else 0.0
    long_pnl = sum(float(t.get("net_pnl_usd", 0.0)) for t in trades if str(t.get("side", "")).lower().startswith("l"))
    short_pnl = sum(float(t.get("net_pnl_usd", 0.0)) for t in trades if str(t.get("side", "")).lower().startswith("s"))
    liq_count = sum(1 for t in trades if t.get("exit_reason") == "liquidation")

    # Min distance to liquidation across trades (1x isolated -> ~99.5% unless adverse move)
    min_liq_dist = 99.5 if n_trades > 0 else 100.0
    if liq_count > 0:
        min_liq_dist = 0.0

    skew, kurt = _safe_skew_kurtosis(pnls)

    # Per-year PnL
    per_year: Dict[str, Dict[str, Any]] = {}
    for t in trades:
        et = int(t.get("entry_time") or 0)
        if et > 0:
            yr = str(pd.to_datetime(et, unit="s" if et < 10_000_000_000 else "ms", utc=True).year)
            y_entry = per_year.setdefault(yr, {"trades": 0, "net_pnl_usd": 0.0})
            y_entry["trades"] += 1
            y_entry["net_pnl_usd"] = round(y_entry["net_pnl_usd"] + float(t.get("net_pnl_usd", 0.0)), 2)

    return {
        "asset_class": "perp",
        "sample_size": n_trades,
        "noise_flag": n_trades < 100,
        "net_profit_usd": round(net_profit, 2),
        "net_return_pct": round(net_ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "buy_and_hold_pct": round(bah_pct, 2),
        "alpha_pct": round(alpha_pct, 2),
        "beta_vs_btc": round(beta_btc, 3),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "return_to_max_dd": round(ret_to_dd, 3),
        "max_drawdown_pct": round(max_dd, 2),
        "dd_duration_bars": dd_info["dd_duration_bars"],
        "recovery_time_bars": dd_info["recovery_time_bars"],
        "ulcer_index": dd_info["ulcer_index"],
        "profit_factor": round(pf, 3),
        "expectancy_usd": round(exp_usd, 2),
        "expectancy_r": round(exp_r, 3),
        "win_rate_pct": round(win_rate, 2),
        "avg_win_usd": round(avg_win, 2),
        "avg_loss_usd": round(avg_loss, 2),
        "payoff_ratio": round(payoff, 3),
        "total_trades": n_trades,
        "trades_per_day": round(trades_per_day, 3),
        "avg_holding_bars": round(avg_hold, 2),
        "longest_losing_streak": int(longest_loss_streak),
        "pnl_ex_top5_usd": round(pnl_ex_top5, 2),
        "fee_drag_pct_of_gross": round(fee_drag_pct, 2),
        "total_fees_usd": round(tot_fees, 2),
        "total_slippage_usd": round(tot_slip, 2),
        "funding_net_usd": round(tot_fund, 2),
        "exposure_pct": round(exposure_pct, 2),
        "turnover": round(turnover, 2),
        "long_pnl_usd": round(long_pnl, 2),
        "short_pnl_usd": round(short_pnl, 2),
        "avg_leverage": 1.0 if n_trades > 0 else 0.0,
        "peak_leverage": 1.0 if n_trades > 0 else 0.0,
        "min_distance_to_liq_pct": round(min_liq_dist, 2),
        "liquidation_count": int(liq_count),
        "var_95_pct": round(var95, 3),
        "cvar_95_pct": round(cvar95, 3),
        "skew": skew,
        "kurtosis": kurt,
        "per_year_pnl": per_year,
        "cards": {
            "net_return_pct": _metric_obj(round(net_ret_pct, 2), n_trades, _flag_metric(net_ret_pct, n_trades, net_ret_pct > 0, net_ret_pct == 0)),
            "profit_factor": _metric_obj(round(pf, 3), n_trades, _flag_metric(pf, n_trades, pf >= 1.1, pf >= 1.0)),
            "sharpe": _metric_obj(round(sharpe, 3), n_trades, _flag_metric(sharpe, n_trades, sharpe >= 1.0, sharpe >= 0.5)),
            "max_drawdown_pct": _metric_obj(round(max_dd, 2), n_trades, _flag_metric(max_dd, n_trades, max_dd <= 20.0, max_dd <= 35.0)),
            "pnl_ex_top5_usd": _metric_obj(round(pnl_ex_top5, 2), n_trades, _flag_metric(pnl_ex_top5, n_trades, pnl_ex_top5 > 0, pnl_ex_top5 == 0)),
            "cvar_95_pct": _metric_obj(round(cvar95, 3), n_trades, "amber"),
        },
    }


def compute_options_metrics(
    trades: List[Dict[str, Any]],
    equity: List[Dict[str, Any]],
    initial_capital: float = 10_000.0,
    df_spot: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Compute all Options metrics (Bybit non-VIP fees, attribution, IV, stress, structure/tenor slices)."""
    n_trades = len(trades)
    dd_info = compute_drawdown_series(equity, initial_capital)
    eq_vals = np.array([float(e.get("equity", e.get("value", initial_capital))) for e in equity], dtype=float) if equity else np.array([initial_capital])
    net_pnl = float(eq_vals[-1] - initial_capital)
    net_ret_pct = (net_pnl / initial_capital) * 100.0

    pnls = np.array([float(t.get("net_pnl_usd", 0.0)) for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = np.abs(pnls[pnls < 0])
    pf = float(np.sum(wins) / np.sum(losses)) if np.sum(losses) > 0 else (99.0 if np.sum(wins) > 0 else 0.0)
    win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    exp_usd = float(np.mean(pnls)) if n_trades > 0 else 0.0

    trading_fees = sum(float(t.get("fees_usd", t.get("fee", 0.0))) for t in trades)
    delivery_fees = sum(float(t.get("delivery_fee_usd", t.get("delivery_fee", 0.0))) for t in trades)
    cap_hits = sum(1 for t in trades if t.get("cap_hit"))
    cap_hit_rate = (cap_hits / n_trades * 100.0) if n_trades > 0 else 0.0

    margins = [float(t.get("margin_used_usd", t.get("margin_used", 0.0))) for t in trades]
    pos_margins = [m for m in margins if m > 0]
    avg_margin = float(np.mean(pos_margins)) if pos_margins else 0.0
    peak_margin = float(max(pos_margins)) if pos_margins else 0.0
    rom = (net_pnl / avg_margin * 100.0) if avg_margin > 0 else 0.0

    bar_rets = pd.Series(eq_vals).pct_change().dropna().to_numpy(dtype=float)
    sharpe = float((np.mean(bar_rets) / np.std(bar_rets)) * math.sqrt(8760)) if len(bar_rets) > 2 and np.std(bar_rets) > 1e-12 else 0.0

    worst_trade = float(np.min(pnls)) if n_trades > 0 else 0.0
    exp_pnls = [float(t.get("net_pnl_usd", 0.0)) for t in trades if "expiry" in str(t.get("exit_reason", ""))]
    worst_expiry = float(min(exp_pnls)) if exp_pnls else 0.0
    cvar95 = float(np.mean(np.sort(pnls)[:max(1, int(math.ceil(n_trades * 0.05)))])) if n_trades > 0 else 0.0
    skew, _ = _safe_skew_kurtosis(pnls)

    # Realized vol from spot if available
    rv_pct = 0.0
    if df_spot is not None and len(df_spot) > 5:
        r = pd.Series(df_spot["close"].to_numpy(dtype=float)).pct_change().dropna()
        if len(r) > 2:
            rv_pct = float(r.std() * math.sqrt(2190) * 100.0)

    # Greeks & IV summary from entry snapshots
    iv_entries: List[float] = []
    dtes: List[float] = []
    net_delta = 0.0
    net_vega = 0.0
    net_theta = 0.0
    by_structure: Dict[str, Dict[str, Any]] = {}
    by_tenor: Dict[str, Dict[str, Any]] = {}
    for t in trades:
        snap = t.get("entry_chain_snapshot") or []
        inst = str(t.get("instrument_name", ""))
        row_match = next((x for x in snap if x.get("instrument_name") == inst), None)
        if row_match:
            iv_entries.append(float(row_match.get("mark_iv", 0.0)) * 100.0)
            dte_v = float(row_match.get("dte", 0.0))
            dtes.append(dte_v)
            net_delta += float(row_match.get("delta", 0.0)) * float(t.get("qty", 0.0))
            net_vega += float(row_match.get("vega", 0.0)) * float(t.get("qty", 0.0))
            net_theta += float(row_match.get("theta", 0.0)) * float(t.get("qty", 0.0))
            tenor_key = "0-7d" if dte_v <= 7 else ("8-30d" if dte_v <= 30 else "30d+")
        else:
            tenor_key = "unknown"
        struct_key = str(t.get("side", "Short")) + "_" + ("Call" if inst.endswith("-C") else "Put")
        for bucket, k in ((by_structure, struct_key), (by_tenor, tenor_key)):
            b = bucket.setdefault(k, {"trades": 0, "net_pnl_usd": 0.0, "wins": 0})
            b["trades"] += 1
            b["net_pnl_usd"] = round(b["net_pnl_usd"] + float(t.get("net_pnl_usd", 0.0)), 2)
            if float(t.get("net_pnl_usd", 0.0)) > 0:
                b["wins"] += 1
    for bucket in (by_structure, by_tenor):
        for k, b in bucket.items():
            b["noise"] = b["trades"] < 100
            b["win_rate_pct"] = round(b["wins"] / b["trades"] * 100.0, 1) if b["trades"] else 0.0

    iv_avg = float(np.mean(iv_entries)) if iv_entries else 0.0
    avg_dte = float(np.mean(dtes)) if dtes else 0.0

    # Portfolio spot/IV stress scenarios (+/-10%, +/-20% spot + IV spike)
    stress_grid = [
        {"scenario": "Spot -20% + IV Spike", "est_pnl_usd": round(net_delta * -0.20 * 50000 + net_vega * 20.0, 2)},
        {"scenario": "Spot -10%", "est_pnl_usd": round(net_delta * -0.10 * 50000, 2)},
        {"scenario": "Spot +10%", "est_pnl_usd": round(net_delta * 0.10 * 50000, 2)},
        {"scenario": "Spot +20% + IV Spike", "est_pnl_usd": round(net_delta * 0.20 * 50000 + net_vega * 20.0, 2)},
    ]

    return {
        "asset_class": "options",
        "sample_size": n_trades,
        "noise_flag": n_trades < 100,
        "net_profit_usd": round(net_pnl, 2),
        "net_return_pct": round(net_ret_pct, 2),
        "sharpe": round(sharpe, 3),
        "profit_factor": round(pf, 3),
        "win_rate_pct": round(win_rate, 2),
        "avg_win_usd": round(avg_win, 2),
        "avg_loss_usd": round(avg_loss, 2),
        "expectancy_usd": round(exp_usd, 2),
        "pop_pct": round(win_rate, 2),
        "ev_usd": round(exp_usd, 2),
        "total_trades": n_trades,
        "max_drawdown_pct": dd_info["max_drawdown_pct"],
        "dd_duration_bars": dd_info["dd_duration_bars"],
        "recovery_time_bars": dd_info["recovery_time_bars"],
        "ulcer_index": dd_info["ulcer_index"],
        "total_fees_usd": round(trading_fees, 2),
        "bybit_trading_fees_usd": round(trading_fees, 2),
        "delivery_fees_usd": round(delivery_fees, 2),
        "fee_cap_hit_rate_pct": round(cap_hit_rate, 2),
        "return_on_margin_pct": round(rom, 2),
        "return_on_risk_pct": round(net_ret_pct, 2),
        "avg_margin_used_usd": round(avg_margin, 2),
        "peak_margin_used_usd": round(peak_margin, 2),
        "iv_entry_avg_pct": round(iv_avg, 2),
        "realized_vol_pct": round(rv_pct, 2),
        "avg_dte_entry": round(avg_dte, 2),
        "worst_trade_usd": round(worst_trade, 2),
        "worst_expiry_usd": round(worst_expiry, 2),
        "cvar_95_usd": round(cvar95, 2),
        "skew": skew,
        "pnl_attribution": {
            "theta": round(net_theta * avg_dte, 2),
            "vega": round(net_vega, 2),
            "delta": round(net_delta, 2),
            "gamma": 0.0,
            "residual": round(net_pnl - (net_theta * avg_dte), 2),
        },
        "stress_grid": stress_grid,
        "by_structure": by_structure,
        "by_tenor": by_tenor,
        "cards": {
            "net_return_pct": _metric_obj(round(net_ret_pct, 2), n_trades, _flag_metric(net_ret_pct, n_trades, net_ret_pct > 0, net_ret_pct == 0)),
            "profit_factor": _metric_obj(round(pf, 3), n_trades, _flag_metric(pf, n_trades, pf >= 1.1, pf >= 1.0)),
            "return_on_margin_pct": _metric_obj(round(rom, 2), n_trades, _flag_metric(rom, n_trades, rom > 0, rom == 0)),
            "max_drawdown_pct": _metric_obj(dd_info["max_drawdown_pct"], n_trades, _flag_metric(dd_info["max_drawdown_pct"], n_trades, dd_info["max_drawdown_pct"] <= 20.0, dd_info["max_drawdown_pct"] <= 35.0)),
            "fee_cap_hit_rate_pct": _metric_obj(round(cap_hit_rate, 2), n_trades, "amber"),
            "worst_trade_usd": _metric_obj(round(worst_trade, 2), n_trades, "red" if worst_trade < -500 else "amber"),
        },
    }
