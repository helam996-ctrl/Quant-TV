"""Unified trade record, equity curve, loss-cause taxonomy, and quantitative metrics."""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

LossCause = Literal[
    "WINNER",
    "FEE_DRAG",
    "SPREAD_SLIPPAGE",
    "FUNDING_DRAG",
    "IV_CRUSH",
    "IV_SPIKE_SHORT",
    "DIRECTIONAL_GAP",
    "STOP_OUT_NOISE",
    "THETA_BLEED",
    "LIQUIDATION",
    "EXPIRED_OTM",
]


class OptionLegRecord(BaseModel):
    """Per-leg fill & Greek record for options and cross-instrument trades."""

    leg_id: str
    instrument_name: str
    underlying: str
    option_type: Literal["C", "P", "PERP", "FUTURE", "SPOT"]
    side: Literal["long", "short"]
    strike: float | None = None
    expiry_utc: str | None = None
    qty: float
    entry_time: str
    exit_time: str
    entry_price_usd: float
    exit_price_usd: float
    entry_price_coin: float | None = None
    exit_price_coin: float | None = None
    underlying_spot_entry: float
    underlying_spot_exit: float
    entry_iv: float | None = None
    exit_iv: float | None = None
    entry_delta: float | None = None
    entry_gamma: float | None = None
    entry_vega: float | None = None
    entry_theta: float | None = None
    source_flag: Literal["real_trade", "quoted_mark", "interpolated", "missing", "synthetic"] = (
        "real_trade"
    )
    data_age_sec: float = 0.0
    settlement_currency: Literal["BTC", "ETH", "USDC", "USDT"] = "USDT"
    fee_usd: float = 0.0
    spread_cost_usd: float = 0.0
    delivery_fee_usd: float = 0.0
    cap_hit: bool = False
    gross_pnl_usd: float = 0.0
    net_pnl_usd: float = 0.0


class EngineTrade(BaseModel):
    """Single source-of-truth trade schema shared across perp, options, spot, and futures."""

    trade_id: int
    asset: str
    instrument_class: Literal["perp", "options", "spot", "futures", "cross"]
    side: Literal["long", "short", "call", "put", "straddle", "strangle", "calendar", "spread"]
    qty: float
    entry_time: str
    exit_time: str
    entry_price: float
    exit_price: float
    stop_price: float | None = None
    tp_price: float | None = None
    notional_usd: float
    gross_pnl_usd: float
    fee_usd: float = 0.0
    slippage_usd: float = 0.0
    funding_usd: float = 0.0
    borrow_usd: float = 0.0
    delivery_fee_usd: float = 0.0
    net_pnl_usd: float
    return_pct: float
    r_multiple: float | None = None
    holding_hours: float = 0.0
    mae_pct: float = 0.0
    mfe_pct: float = 0.0
    delta_pnl_usd: float = 0.0
    gamma_pnl_usd: float = 0.0
    vega_pnl_usd: float = 0.0
    theta_pnl_usd: float = 0.0
    residual_pnl_usd: float = 0.0
    margin_used_usd: float = 0.0
    cap_hits: int = 0
    liquidated: bool = False
    exit_reason: str = "signal"
    entry_reason: str = ""
    loss_cause: LossCause = "WINNER"
    equity_after_usd: float = 10_000.0
    legs: list[OptionLegRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EquityPoint(BaseModel):
    time: str
    equity: float
    drawdown_pct: float
    buy_hold_equity: float | None = None
    margin_used_usd: float = 0.0


class HourlyGreeksPoint(BaseModel):
    time: str
    spot: float
    net_delta: float
    net_gamma: float
    net_vega: float
    net_theta: float
    iv_atm: float | None = None
    equity: float


class UnifiedMetrics(BaseModel):
    """Consistent net-of-cost research metrics across all asset classes."""

    status: Literal["ok", "no_trades", "error"] = "ok"
    initial_capital: float = 10_000.0
    final_equity: float = 10_000.0
    net_profit_usd: float = 0.0
    net_profit_pct: float = 0.0
    cagr_pct: float = 0.0
    gross_profit_usd: float = 0.0
    gross_loss_usd: float = 0.0
    profit_factor: float = 0.0
    trades_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    win_rate_pct: float = 0.0
    avg_win_usd: float = 0.0
    avg_loss_usd: float = 0.0
    payoff_ratio: float = 0.0
    expectancy_usd: float = 0.0
    expectancy_r: float | None = None
    largest_win_usd: float = 0.0
    largest_loss_usd: float = 0.0
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    avg_holding_hours: float = 0.0
    median_holding_hours: float = 0.0
    exposure_pct: float = 0.0
    turnover_usd: float = 0.0
    max_drawdown_usd: float = 0.0
    max_drawdown_pct: float = 0.0
    longest_dd_days: float = 0.0
    ulcer_index: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    omega: float = 0.0
    var_95_pct: float = 0.0
    cvar_95_pct: float = 0.0
    skew: float = 0.0
    kurtosis: float = 0.0
    total_fees_usd: float = 0.0
    total_slippage_usd: float = 0.0
    total_funding_usd: float = 0.0
    total_borrow_usd: float = 0.0
    total_delivery_fees_usd: float = 0.0
    fee_drag_pct_gross: float = 0.0
    fee_cap_hits: int = 0
    long_pnl_usd: float = 0.0
    short_pnl_usd: float = 0.0
    calls_pnl_usd: float = 0.0
    puts_pnl_usd: float = 0.0
    ex_top5_pnl_usd: float = 0.0
    h1_pnl_usd: float = 0.0
    h2_pnl_usd: float = 0.0
    yearly_pnl: dict[str, float] = Field(default_factory=dict)
    monthly_returns: dict[str, float] = Field(default_factory=dict)
    buy_and_hold_return_pct: float = 0.0
    alpha_annual_pct: float = 0.0
    beta: float = 0.0
    delta_pnl_usd: float = 0.0
    gamma_pnl_usd: float = 0.0
    vega_pnl_usd: float = 0.0
    theta_pnl_usd: float = 0.0
    residual_pnl_usd: float = 0.0
    avg_margin_used_usd: float = 0.0
    peak_margin_used_usd: float = 0.0
    return_on_margin_pct: float = 0.0
    liquidations_count: int = 0
    noise_flag: bool = False
    loss_cause_breakdown: dict[str, int] = Field(default_factory=dict)


class EngineRunResult(BaseModel):
    """Canonical backtest output object stored in Run Store and returned by API."""

    run_id: str | None = None
    strategy_id: str = ""
    asset: str = ""
    timeframe: str = "4h"
    instrument_class: Literal["perp", "options", "spot", "futures", "cross"] = "perp"
    cost_mode: str = "base"
    status: Literal["ok", "no_trades", "error"] = "ok"
    error_message: str | None = None
    metrics: UnifiedMetrics = Field(default_factory=UnifiedMetrics)
    trades: list[EngineTrade] = Field(default_factory=list)
    equity_curve: list[EquityPoint] = Field(default_factory=list)
    hourly_greeks: list[HourlyGreeksPoint] = Field(default_factory=list)
    skipped_quotes: list[dict[str, Any]] = Field(default_factory=list)
    plot_series: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


def classify_loss_cause(trade: EngineTrade) -> LossCause:
    """Rule-based deterministic cause tagger for trade outcome attribution."""
    if trade.net_pnl_usd >= 0:
        return "WINNER"
    if trade.liquidated or "liq" in trade.exit_reason.lower():
        return "LIQUIDATION"
    total_cost = trade.fee_usd + trade.slippage_usd + trade.delivery_fee_usd
    if trade.gross_pnl_usd > 0 and trade.gross_pnl_usd + trade.funding_usd > 0:
        if total_cost >= trade.gross_pnl_usd:
            return "FEE_DRAG"
    if trade.funding_usd < -0.5 * abs(trade.net_pnl_usd):
        return "FUNDING_DRAG"
    if trade.slippage_usd > max(trade.fee_usd, abs(trade.gross_pnl_usd) * 0.4):
        return "SPREAD_SLIPPAGE"

    if trade.instrument_class == "options":
        reason_l = trade.exit_reason.lower()
        if "otm" in reason_l or "expiry_worthless" in reason_l:
            return "EXPIRED_OTM"
        comp = {
            "IV_CRUSH": -trade.vega_pnl_usd if trade.side in {"call", "put"} else 0.0,
            "IV_SPIKE_SHORT": -trade.vega_pnl_usd if trade.vega_pnl_usd < 0 else 0.0,
            "THETA_BLEED": -trade.theta_pnl_usd if trade.theta_pnl_usd < 0 else 0.0,
            "DIRECTIONAL_GAP": -(trade.delta_pnl_usd + trade.gamma_pnl_usd)
            if (trade.delta_pnl_usd + trade.gamma_pnl_usd) < 0
            else 0.0,
        }
        best_k = max(comp, key=lambda k: comp[k])
        if comp[best_k] > 0:
            return best_k  # type: ignore[return-value]
        if trade.mae_pct <= -15.0 or "sl" in reason_l or "stop" in reason_l:
            return "STOP_OUT_NOISE"
        return "DIRECTIONAL_GAP"

    if "sl" in trade.exit_reason.lower() or "stop" in trade.exit_reason.lower():
        if trade.mfe_pct > 0.5:
            return "STOP_OUT_NOISE"
        return "DIRECTIONAL_GAP"
    if trade.mae_pct < -3.0:
        return "DIRECTIONAL_GAP"
    if total_cost >= abs(trade.net_pnl_usd) * 0.45:
        return "FEE_DRAG"
    return "STOP_OUT_NOISE"


def _bars_per_year(timeframe: str) -> float:
    mapping = {
        "1m": 525_960.0,
        "5m": 105_192.0,
        "15m": 35_064.0,
        "30m": 17_532.0,
        "45m": 11_688.0,
        "1h": 8_766.0,
        "2h": 4_383.0,
        "4h": 2_191.5,
        "1d": 365.25,
    }
    return mapping.get(timeframe.lower(), 2_191.5)


def compute_unified_metrics(
    trades: list[EngineTrade],
    equity_curve: list[EquityPoint],
    initial_capital: float = 10_000.0,
    timeframe: str = "4h",
    open_bars: int = 0,
    total_bars: int = 0,
    benchmark_returns: list[float] | None = None,
) -> UnifiedMetrics:
    """Compute full metrics solely from the exact trade list and equity curve."""
    if not trades:
        final_eq = equity_curve[-1].equity if equity_curve else initial_capital
        bh_ret = 0.0
        if equity_curve and equity_curve[0].buy_hold_equity and equity_curve[-1].buy_hold_equity:
            b0 = equity_curve[0].buy_hold_equity
            b1 = equity_curve[-1].buy_hold_equity
            if b0 and b0 > 0 and b1 is not None:
                bh_ret = ((b1 - b0) / b0) * 100.0
        return UnifiedMetrics(
            status="no_trades",
            initial_capital=initial_capital,
            final_equity=final_eq,
            buy_and_hold_return_pct=bh_ret,
            noise_flag=True,
        )

    for tr in trades:
        tr.loss_cause = classify_loss_cause(tr)

    final_eq = equity_curve[-1].equity if equity_curve else initial_capital + sum(
        t.net_pnl_usd for t in trades
    )
    net_usd = final_eq - initial_capital
    net_pct = (net_usd / initial_capital) * 100.0 if initial_capital > 0 else 0.0

    gross_wins = sum(t.net_pnl_usd for t in trades if t.net_pnl_usd > 0)
    gross_losses = abs(sum(t.net_pnl_usd for t in trades if t.net_pnl_usd < 0))
    if gross_losses > 1e-9:
        pf = gross_wins / gross_losses
    elif gross_wins > 0:
        pf = 99.0
    else:
        pf = 0.0

    wins = [t for t in trades if t.net_pnl_usd > 0]
    losses = [t for t in trades if t.net_pnl_usd <= 0]
    n_trades = len(trades)
    win_rate = (len(wins) / n_trades) * 100.0 if n_trades else 0.0
    avg_win = float(np.mean([t.net_pnl_usd for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([abs(t.net_pnl_usd) for t in losses])) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 1e-9 else (99.0 if avg_win > 0 else 0.0)
    expectancy_usd = float(np.mean([t.net_pnl_usd for t in trades]))
    r_vals = [t.r_multiple for t in trades if t.r_multiple is not None]
    expectancy_r = float(np.mean(r_vals)) if r_vals else None

    max_cw = max_cl = cur_w = cur_l = 0
    for t in trades:
        if t.net_pnl_usd > 0:
            cur_w += 1
            cur_l = 0
            max_cw = max(max_cw, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_cl = max(max_cl, cur_l)

    holds = np.array([t.holding_hours for t in trades], dtype=float)
    avg_hold = float(np.mean(holds)) if len(holds) else 0.0
    med_hold = float(np.median(holds)) if len(holds) else 0.0

    # Equity curve statistics (drawdown, ulcer, bar-level Sharpe/Sortino)
    eq_arr = (
        np.array([p.equity for p in equity_curve], dtype=float)
        if equity_curve
        else np.array([initial_capital, final_eq], dtype=float)
    )
    peaks = np.maximum.accumulate(np.maximum(eq_arr, 1e-9))
    dd_pct_arr = ((eq_arr - peaks) / peaks) * 100.0
    dd_usd_arr = eq_arr - peaks
    max_dd_pct = float(np.min(dd_pct_arr)) if len(dd_pct_arr) else 0.0  # negative
    max_dd_usd = float(np.min(dd_usd_arr)) if len(dd_usd_arr) else 0.0  # negative
    ulcer = float(math.sqrt(float(np.mean(dd_pct_arr**2)))) if len(dd_pct_arr) else 0.0

    # Longest drawdown duration in days using bar timestamps if available
    longest_dd_days = 0.0
    if len(equity_curve) >= 2:
        from datetime import datetime

        def _parse_dt(s: str) -> float:
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T")).timestamp()
            except ValueError:
                return 0.0

        ts_arr = [_parse_dt(p.time) for p in equity_curve]
        peak_val = eq_arr[0]
        peak_t = ts_arr[0]
        for i, val in enumerate(eq_arr):
            if val >= peak_val:
                peak_val = val
                peak_t = ts_arr[i]
            elif ts_arr[i] > peak_t > 0:
                longest_dd_days = max(longest_dd_days, (ts_arr[i] - peak_t) / 86400.0)
        total_days = max(1.0, (ts_arr[-1] - ts_arr[0]) / 86400.0) if ts_arr[-1] > ts_arr[0] else 365.25
    else:
        total_days = 365.25

    years = max(0.01, total_days / 365.25)
    cagr = (
        ((max(1e-6, final_eq) / initial_capital) ** (1.0 / years) - 1.0) * 100.0
        if final_eq > 0 and initial_capital > 0
        else -100.0
    )

    ret_series = (
        np.diff(eq_arr) / np.maximum(1e-9, eq_arr[:-1])
        if len(eq_arr) >= 3
        else np.array([t.return_pct / 100.0 for t in trades], dtype=float)
    )
    ann_factor = _bars_per_year(timeframe) if len(eq_arr) >= 3 else max(1.0, n_trades / years)
    std_r = float(np.std(ret_series, ddof=1)) if len(ret_series) > 1 else 0.0
    mean_r = float(np.mean(ret_series)) if len(ret_series) > 0 else 0.0
    sharpe = (mean_r / std_r) * math.sqrt(ann_factor) if std_r > 1e-12 else 0.0
    down_r = ret_series[ret_series < 0]
    down_dev = float(math.sqrt(float(np.mean(down_r**2)))) if len(down_r) > 0 else 0.0
    sortino = (mean_r / down_dev) * math.sqrt(ann_factor) if down_dev > 1e-12 else 0.0
    calmar = (cagr / abs(max_dd_pct)) if abs(max_dd_pct) > 1e-9 else 0.0

    pos_sum = float(np.sum(ret_series[ret_series > 0]))
    neg_sum = float(abs(np.sum(ret_series[ret_series < 0])))
    omega = (pos_sum / neg_sum) if neg_sum > 1e-12 else (99.0 if pos_sum > 0 else 0.0)

    trade_rets = np.array([t.return_pct for t in trades], dtype=float)
    var_95 = float(np.percentile(trade_rets, 5)) if len(trade_rets) else 0.0
    tail = trade_rets[trade_rets <= var_95]
    cvar_95 = float(np.mean(tail)) if len(tail) else var_95

    if len(trade_rets) >= 3 and float(np.std(trade_rets)) > 1e-12:
        centered = trade_rets - np.mean(trade_rets)
        s_val = float(np.std(trade_rets))
        skew = float(np.mean((centered / s_val) ** 3))
        kurt = float(np.mean((centered / s_val) ** 4) - 3.0)
    else:
        skew = 0.0
        kurt = 0.0

    # Yearly & monthly buckets + H1/H2 + Ex-top-5
    yearly: dict[str, float] = {}
    monthly: dict[str, float] = {}
    for t in trades:
        yr = t.exit_time[:4]
        mo = t.exit_time[:7]
        yearly[yr] = yearly.get(yr, 0.0) + t.net_pnl_usd
        monthly[mo] = monthly.get(mo, 0.0) + (t.net_pnl_usd / initial_capital) * 100.0

    sorted_wins = sorted([t.net_pnl_usd for t in trades], reverse=True)
    top5_sum = sum(sorted_wins[:5])
    ex_top5 = sum(t.net_pnl_usd for t in trades) - top5_sum
    mid = n_trades // 2
    h1_pnl = sum(t.net_pnl_usd for t in trades[:mid])
    h2_pnl = sum(t.net_pnl_usd for t in trades[mid:])

    total_fees = sum(t.fee_usd for t in trades)
    total_slip = sum(t.slippage_usd for t in trades)
    total_fund = sum(t.funding_usd for t in trades)
    total_borr = sum(t.borrow_usd for t in trades)
    total_deliv = sum(t.delivery_fee_usd for t in trades)
    gross_before_fees = sum(t.gross_pnl_usd for t in trades)
    all_costs = total_fees + total_slip + abs(min(0.0, total_fund)) + total_borr + total_deliv
    fee_drag = (all_costs / gross_before_fees * 100.0) if gross_before_fees > 1e-9 else 0.0

    bh_ret = 0.0
    if equity_curve and equity_curve[0].buy_hold_equity and equity_curve[-1].buy_hold_equity:
        b0 = equity_curve[0].buy_hold_equity
        b1 = equity_curve[-1].buy_hold_equity
        if b0 and b0 > 0 and b1 is not None:
            bh_ret = ((b1 - b0) / b0) * 100.0

    alpha_ann = 0.0
    beta_val = 0.0
    if benchmark_returns and len(benchmark_returns) == len(ret_series) and len(ret_series) > 2:
        b_arr = np.array(benchmark_returns, dtype=float)
        b_var = float(np.var(b_arr))
        if b_var > 1e-12:
            beta_val = float(np.cov(ret_series, b_arr)[0, 1] / b_var)
            alpha_ann = float((np.mean(ret_series) - beta_val * np.mean(b_arr)) * ann_factor * 100.0)

    margins = [t.margin_used_usd for t in trades if t.margin_used_usd > 0]
    avg_m = float(np.mean(margins)) if margins else 0.0
    peak_m = float(max(margins)) if margins else 0.0
    rom = (net_usd / peak_m) * 100.0 if peak_m > 1e-9 else 0.0

    loss_breakdown: dict[str, int] = {}
    for t in trades:
        loss_breakdown[t.loss_cause] = loss_breakdown.get(t.loss_cause, 0) + 1

    return UnifiedMetrics(
        status="ok",
        initial_capital=initial_capital,
        final_equity=final_eq,
        net_profit_usd=net_usd,
        net_profit_pct=net_pct,
        cagr_pct=cagr,
        gross_profit_usd=gross_wins,
        gross_loss_usd=gross_losses,
        profit_factor=pf,
        trades_count=n_trades,
        win_count=len(wins),
        loss_count=len(losses),
        win_rate_pct=win_rate,
        avg_win_usd=avg_win,
        avg_loss_usd=avg_loss,
        payoff_ratio=payoff,
        expectancy_usd=expectancy_usd,
        expectancy_r=expectancy_r,
        largest_win_usd=max((t.net_pnl_usd for t in trades), default=0.0),
        largest_loss_usd=min((t.net_pnl_usd for t in trades), default=0.0),
        max_consecutive_wins=max_cw,
        max_consecutive_losses=max_cl,
        avg_holding_hours=avg_hold,
        median_holding_hours=med_hold,
        exposure_pct=(open_bars / total_bars * 100.0) if total_bars > 0 else 0.0,
        turnover_usd=sum(t.notional_usd * 2.0 for t in trades),
        max_drawdown_usd=max_dd_usd,
        max_drawdown_pct=max_dd_pct,
        longest_dd_days=longest_dd_days,
        ulcer_index=ulcer,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        omega=omega,
        var_95_pct=var_95,
        cvar_95_pct=cvar_95,
        skew=skew,
        kurtosis=kurt,
        total_fees_usd=total_fees,
        total_slippage_usd=total_slip,
        total_funding_usd=total_fund,
        total_borrow_usd=total_borr,
        total_delivery_fees_usd=total_deliv,
        fee_drag_pct_gross=fee_drag,
        fee_cap_hits=sum(t.cap_hits for t in trades),
        long_pnl_usd=sum(t.net_pnl_usd for t in trades if t.side == "long"),
        short_pnl_usd=sum(t.net_pnl_usd for t in trades if t.side == "short"),
        calls_pnl_usd=sum(t.net_pnl_usd for t in trades if t.side == "call"),
        puts_pnl_usd=sum(t.net_pnl_usd for t in trades if t.side == "put"),
        ex_top5_pnl_usd=ex_top5,
        h1_pnl_usd=h1_pnl,
        h2_pnl_usd=h2_pnl,
        yearly_pnl={k: round(v, 2) for k, v in sorted(yearly.items())},
        monthly_returns={k: round(v, 2) for k, v in sorted(monthly.items())},
        buy_and_hold_return_pct=bh_ret,
        alpha_annual_pct=alpha_ann,
        beta=beta_val,
        delta_pnl_usd=sum(t.delta_pnl_usd for t in trades),
        gamma_pnl_usd=sum(t.gamma_pnl_usd for t in trades),
        vega_pnl_usd=sum(t.vega_pnl_usd for t in trades),
        theta_pnl_usd=sum(t.theta_pnl_usd for t in trades),
        residual_pnl_usd=sum(t.residual_pnl_usd for t in trades),
        avg_margin_used_usd=avg_m,
        peak_margin_used_usd=peak_m,
        return_on_margin_pct=rom,
        liquidations_count=sum(1 for t in trades if t.liquidated),
        noise_flag=n_trades < 100,
        loss_cause_breakdown=loss_breakdown,
    )
