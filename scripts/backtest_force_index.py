"""Backtest 'Force Index Divergence Reversal' (Pine Script v5) on 1h Binance perpetuals.

Runs two separate simulations per coin starting with $10,000 capital, 10% equity
position sizing, 0.045% taker commission per side (buy & sell), and 2 ticks slippage:

1. Mode A — TradingView Standard 1h Bar Backtest (`calc_on_every_tick=false`):
   - Signal evaluated at 1h bar close.
   - `strategy.entry` fills at next 1h bar open (+/- 2 ticks slippage).
   - `strategy.exit` is placed at `i+1` close (when `strategy.position_size != 0`),
     becoming active from `i+2` open; same-bar SL/TP collisions resolved using
     TradingView's standard OHLC open-proximity heuristic.

2. Mode B — Live Tick-by-Tick Simulation (1m Intrabar Execution):
   - Identical 1h signal detection (`calc_on_every_tick=false` on 1h indicators/pivots).
   - Entry fills at `i+1` open (+/- 2 ticks slippage) with immediate SL/TP bracket
     protection active from minute 0 of `i+1`.
   - Price path simulated chronologically across actual 1m perpetual candles
     inside every hour (conservative worst-case on rare same-minute SL/TP collisions),
     including 1m-resolution intrabar drawdown tracking.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "NEARUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
]

# Exact Binance USDT-M Futures PRICE_FILTER tickSize (fetched from fapi.binance.com/fapi/v1/exchangeInfo)
TICK_SIZES = {
    "ADAUSDT": 0.0001,
    "AVAXUSDT": 0.001,
    "BNBUSDT": 0.01,
    "BTCUSDT": 0.10,
    "DOGEUSDT": 0.00001,
    "ETHUSDT": 0.01,
    "LINKUSDT": 0.001,
    "NEARUSDT": 0.001,
    "SOLUSDT": 0.01,
    "XRPUSDT": 0.0001,
}

INITIAL_CAPITAL = 10_000.0
PCT_EQUITY = 0.10
COMMISSION_RATE = 0.00045  # 0.045% taker fee on entry and 0.045% on exit
SLIPPAGE_TICKS = 2

# Strategy Inputs (matching Pine Script defaults)
SMA_PERIOD = 50
FI_PERIOD = 13
PIVOT_LEFT = 5
PIVOT_RIGHT = 3
MIN_BAR_DIST = 5
MAX_BAR_DIST = 60
MAX_WAIT_BARS = 20
SL_BUFFER_PCT = 0.15
RR_RATIO = 2.0
EXIT_ON_OPP_DIV = True


@dataclass
class Trade:
    side: str  # "Long" or "Short"
    entry_bar: int
    exit_bar: int
    entry_time: int  # ms
    exit_time: int   # ms
    entry_price: float
    exit_price: float
    qty: float
    entry_comm: float
    exit_comm: float
    net_pnl: float
    return_pct: float
    bars_held: int
    exit_reason: str


def compute_indicators_and_signals(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute Pine Script v5 SMA(50), Force Index SMA(13), and Pivot events."""
    n = len(close)
    s_close = pd.Series(close)
    sma_val = s_close.rolling(SMA_PERIOD, min_periods=SMA_PERIOD).mean().to_numpy()

    raw_fi = np.full(n, np.nan, dtype=np.float64)
    raw_fi[1:] = (close[1:] - close[:-1]) * volume[1:]
    fi_sma = pd.Series(raw_fi).rolling(FI_PERIOD, min_periods=FI_PERIOD).mean().to_numpy()

    # Exact ta.pivotlow(low, 5, 3) and ta.pivothigh(high, 5, 3)
    # A pivot at center c = i - PIVOT_RIGHT confirms at bar i when strictly lower/higher
    # than all left/right neighbors (standard TradingView ta.pivotlow / ta.pivothigh).
    pl_confirmed = np.zeros(n, dtype=bool)
    ph_confirmed = np.zeros(n, dtype=bool)
    for i in range(PIVOT_LEFT + PIVOT_RIGHT, n):
        c = i - PIVOT_RIGHT
        c_low = low[c]
        left_lows = low[c - PIVOT_LEFT : c]
        right_lows = low[c + 1 : i + 1]
        if np.all(c_low < left_lows) and np.all(c_low < right_lows):
            pl_confirmed[i] = True

        c_high = high[c]
        left_highs = high[c - PIVOT_LEFT : c]
        right_highs = high[c + 1 : i + 1]
        if np.all(c_high > left_highs) and np.all(c_high > right_highs):
            ph_confirmed[i] = True

    return {
        "sma_val": sma_val,
        "fi_sma": fi_sma,
        "pl_confirmed": pl_confirmed,
        "ph_confirmed": ph_confirmed,
    }


def _evaluate_bar_signals(
    i: int,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    ind: dict[str, np.ndarray],
    state: dict,
    position_size: int,
) -> tuple[str | None, float | None, float | None, bool, bool]:
    """Run one bar of Pine Script signal & divergence state machine.

    Returns (pending_entry_side, sl_price, tp_price, new_bull_div, new_bear_div).
    """
    new_bull_div = False
    new_bear_div = False
    c = i - PIVOT_RIGHT

    if ind["pl_confirmed"][i]:
        curr_low_price = float(low[c])
        curr_low_fi = float(ind["fi_sma"][c])
        curr_low_bar = c
        if state["prev_low_price"] is not None and not math.isnan(curr_low_fi) and not math.isnan(state["prev_low_fi"]):
            bar_dist = curr_low_bar - state["prev_low_bar"]
            if (
                MIN_BAR_DIST <= bar_dist <= MAX_BAR_DIST
                and curr_low_price < state["prev_low_price"]
                and curr_low_fi > state["prev_low_fi"]
            ):
                state["bull_div_pending"] = True
                state["bull_div_pivot_low"] = curr_low_price
                state["bull_wait_counter"] = MAX_WAIT_BARS
                new_bull_div = True
        state["prev_low_price"] = curr_low_price
        state["prev_low_fi"] = curr_low_fi
        state["prev_low_bar"] = curr_low_bar

    if ind["ph_confirmed"][i]:
        curr_high_price = float(high[c])
        curr_high_fi = float(ind["fi_sma"][c])
        curr_high_bar = c
        if state["prev_high_price"] is not None and not math.isnan(curr_high_fi) and not math.isnan(state["prev_high_fi"]):
            bar_dist = curr_high_bar - state["prev_high_bar"]
            if (
                MIN_BAR_DIST <= bar_dist <= MAX_BAR_DIST
                and curr_high_price > state["prev_high_price"]
                and curr_high_fi < state["prev_high_fi"]
            ):
                state["bear_div_pending"] = True
                state["bear_div_pivot_high"] = curr_high_price
                state["bear_wait_counter"] = MAX_WAIT_BARS
                new_bear_div = True
        state["prev_high_price"] = curr_high_price
        state["prev_high_fi"] = curr_high_fi
        state["prev_high_bar"] = curr_high_bar

    sma_i = ind["sma_val"][i]
    long_confirm = (
        state["bull_div_pending"]
        and not math.isnan(sma_i)
        and close[i] > sma_i
        and close[i] > open_[i]
    )
    short_confirm = (
        state["bear_div_pending"]
        and not math.isnan(sma_i)
        and close[i] < sma_i
        and close[i] < open_[i]
    )

    pending_entry: str | None = None
    sl_out: float | None = None
    tp_out: float | None = None

    if long_confirm and position_size == 0:
        sl_price = state["bull_div_pivot_low"] * (1.0 - SL_BUFFER_PCT / 100.0)
        risk_dist = float(close[i]) - sl_price
        if risk_dist > 0:
            sl_out = sl_price
            tp_out = float(close[i]) + risk_dist * RR_RATIO
            pending_entry = "Long"
        state["bull_div_pending"] = False

    if short_confirm and position_size == 0:
        sl_price = state["bear_div_pivot_high"] * (1.0 + SL_BUFFER_PCT / 100.0)
        risk_dist = sl_price - float(close[i])
        if risk_dist > 0:
            sl_out = sl_price
            tp_out = float(close[i]) - risk_dist * RR_RATIO
            pending_entry = "Short"
        state["bear_div_pending"] = False

    if state["bull_div_pending"]:
        state["bull_wait_counter"] -= 1
        if state["bull_wait_counter"] <= 0 or low[i] < state["bull_div_pivot_low"]:
            state["bull_div_pending"] = False

    if state["bear_div_pending"]:
        state["bear_wait_counter"] -= 1
        if state["bear_wait_counter"] <= 0 or high[i] > state["bear_div_pivot_high"]:
            state["bear_div_pending"] = False

    return pending_entry, sl_out, tp_out, new_bull_div, new_bear_div


def _init_signal_state() -> dict:
    return {
        "prev_low_price": None,
        "prev_low_fi": None,
        "prev_low_bar": None,
        "prev_high_price": None,
        "prev_high_fi": None,
        "prev_high_bar": None,
        "bull_div_pending": False,
        "bull_div_pivot_low": None,
        "bull_wait_counter": 0,
        "bear_div_pending": False,
        "bear_div_pivot_high": None,
        "bear_wait_counter": 0,
    }


def _close_trade(
    side: str,
    entry_bar: int,
    exit_bar: int,
    entry_time: int,
    exit_time: int,
    entry_price: float,
    exit_price: float,
    qty: float,
    entry_comm: float,
    exit_reason: str,
) -> Trade:
    exit_comm = qty * exit_price * COMMISSION_RATE
    if side == "Long":
        gross = (exit_price - entry_price) * qty
    else:
        gross = (entry_price - exit_price) * qty
    net_pnl = gross - entry_comm - exit_comm
    notional = entry_price * qty
    ret_pct = (net_pnl / notional) * 100.0 if notional > 0 else 0.0
    return Trade(
        side=side,
        entry_bar=entry_bar,
        exit_bar=exit_bar,
        entry_time=entry_time,
        exit_time=exit_time,
        entry_price=entry_price,
        exit_price=exit_price,
        qty=qty,
        entry_comm=entry_comm,
        exit_comm=exit_comm,
        net_pnl=net_pnl,
        return_pct=ret_pct,
        bars_held=max(1, exit_bar - entry_bar),
        exit_reason=exit_reason,
    )


def run_mode_a_tv_1h(
    symbol: str,
    df_1h: pd.DataFrame,
    ind: dict[str, np.ndarray],
    active_start_idx: int = 0,
    active_end_idx: int | None = None,
) -> dict:
    """Mode A: TradingView standard 1h OHLC bar-close backtest."""
    tick = TICK_SIZES[symbol]
    slip = SLIPPAGE_TICKS * tick

    ot = ((df_1h["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    open_ = df_1h["open"].to_numpy(dtype=np.float64)
    high = df_1h["high"].to_numpy(dtype=np.float64)
    low = df_1h["low"].to_numpy(dtype=np.float64)
    close = df_1h["close"].to_numpy(dtype=np.float64)
    n = len(close)
    end_idx = n if active_end_idx is None else active_end_idx
    warmup_start = max(0, active_start_idx - 150)
    span = end_idx - active_start_idx

    state = _init_signal_state()
    cash = INITIAL_CAPITAL
    trades: list[Trade] = []

    # Open position state
    pos_side: str | None = None  # "Long" | "Short" | None
    pos_entry_bar = 0
    pos_entry_time = 0
    pos_entry_price = 0.0
    pos_qty = 0.0
    pos_entry_comm = 0.0
    active_sl: float | None = None
    active_tp: float | None = None
    exit_orders_active = False  # TV places strategy.exit on i+1 close -> active starting i+2

    # Pending market orders queued at previous bar close
    queued_entry: tuple[str, float, float] | None = None
    queued_close_reason: str | None = None

    equity_close = np.empty(span, dtype=np.float64)
    equity_high = np.empty(span, dtype=np.float64)
    equity_low = np.empty(span, dtype=np.float64)

    for i in range(warmup_start, end_idx):
        if i < active_start_idx:
            _evaluate_bar_signals(i, open_, high, low, close, ind, state, 0)
            continue
        # 1. Execute queued market orders at bar i open
        if pos_side is not None and queued_close_reason is not None:
            raw_exit = open_[i]
            exit_px = raw_exit - slip if pos_side == "Long" else raw_exit + slip
            tr = _close_trade(
                pos_side, pos_entry_bar, i, pos_entry_time, int(ot[i]),
                pos_entry_price, exit_px, pos_qty, pos_entry_comm, queued_close_reason,
            )
            trades.append(tr)
            cash += pos_entry_comm + tr.net_pnl
            pos_side = None
            active_sl = None
            active_tp = None
            exit_orders_active = False
            queued_close_reason = None

        if pos_side is None and queued_entry is not None:
            side, sl_px, tp_px = queued_entry
            queued_entry = None
            fill_px = open_[i] + slip if side == "Long" else open_[i] - slip
            notional = cash * PCT_EQUITY
            if notional > 0 and fill_px > 0:
                qty = notional / fill_px
                ent_comm = qty * fill_px * COMMISSION_RATE
                cash -= ent_comm
                pos_side = side
                pos_entry_bar = i
                pos_entry_time = int(ot[i])
                pos_entry_price = fill_px
                pos_qty = qty
                pos_entry_comm = ent_comm
                active_sl = sl_px
                active_tp = tp_px
                exit_orders_active = False  # Not placed until bar i close

        # 2. Check active SL/TP intrabar on 1h OHLC (only if placed on prior bar close)
        intrabar_best_eq = cash
        intrabar_worst_eq = cash
        if pos_side is not None:
            if pos_side == "Long":
                intrabar_best_eq = cash + (high[i] - pos_entry_price) * pos_qty
                intrabar_worst_eq = cash + (low[i] - pos_entry_price) * pos_qty
            else:
                intrabar_best_eq = cash + (pos_entry_price - low[i]) * pos_qty
                intrabar_worst_eq = cash + (pos_entry_price - high[i]) * pos_qty

        if pos_side is not None and exit_orders_active and active_sl is not None and active_tp is not None:
            exited = False
            exit_px = 0.0
            reason = ""
            if pos_side == "Long":
                # Gap open checks
                if open_[i] <= active_sl:
                    exit_px = open_[i] - slip
                    reason = "Stop Loss"
                    exited = True
                elif open_[i] >= active_tp:
                    exit_px = open_[i]
                    reason = "Take Profit"
                    exited = True
                else:
                    hit_sl = low[i] <= active_sl
                    hit_tp = high[i] >= active_tp
                    if hit_sl and hit_tp:
                        # TradingView standard OHLC heuristic: closer extreme to open happens first
                        if abs(open_[i] - low[i]) <= abs(high[i] - open_[i]):
                            exit_px = active_sl - slip
                            reason = "Stop Loss"
                        else:
                            exit_px = active_tp
                            reason = "Take Profit"
                        exited = True
                    elif hit_sl:
                        exit_px = active_sl - slip
                        reason = "Stop Loss"
                        exited = True
                    elif hit_tp:
                        exit_px = active_tp
                        reason = "Take Profit"
                        exited = True
            else:  # Short
                if open_[i] >= active_sl:
                    exit_px = open_[i] + slip
                    reason = "Stop Loss"
                    exited = True
                elif open_[i] <= active_tp:
                    exit_px = open_[i]
                    reason = "Take Profit"
                    exited = True
                else:
                    hit_sl = high[i] >= active_sl
                    hit_tp = low[i] <= active_tp
                    if hit_sl and hit_tp:
                        if abs(high[i] - open_[i]) <= abs(open_[i] - low[i]):
                            exit_px = active_sl + slip
                            reason = "Stop Loss"
                        else:
                            exit_px = active_tp
                            reason = "Take Profit"
                        exited = True
                    elif hit_sl:
                        exit_px = active_sl + slip
                        reason = "Stop Loss"
                        exited = True
                    elif hit_tp:
                        exit_px = active_tp
                        reason = "Take Profit"
                        exited = True

            if exited:
                tr = _close_trade(
                    pos_side, pos_entry_bar, i, pos_entry_time, int(ot[i]),
                    pos_entry_price, exit_px, pos_qty, pos_entry_comm, reason,
                )
                trades.append(tr)
                cash += pos_entry_comm + tr.net_pnl
                if pos_side == "Long":
                    intrabar_best_eq = max(cash, cash if reason == "Take Profit" else cash)
                    intrabar_worst_eq = min(cash, cash)
                pos_side = None
                active_sl = None
                active_tp = None
                exit_orders_active = False

        # 3. Record bar close & intrabar equity
        eq_idx = i - active_start_idx
        if pos_side is None:
            equity_close[eq_idx] = cash
            equity_high[eq_idx] = max(cash, intrabar_best_eq)
            equity_low[eq_idx] = min(cash, intrabar_worst_eq)
        elif pos_side == "Long":
            equity_close[eq_idx] = cash + (close[i] - pos_entry_price) * pos_qty
            equity_high[eq_idx] = intrabar_best_eq
            equity_low[eq_idx] = intrabar_worst_eq
        else:
            equity_close[eq_idx] = cash + (pos_entry_price - close[i]) * pos_qty
            equity_high[eq_idx] = intrabar_best_eq
            equity_low[eq_idx] = intrabar_worst_eq

        # 4. Evaluate Pine Script logic on bar i close
        pos_int = 1 if pos_side == "Long" else (-1 if pos_side == "Short" else 0)
        pending_side, sl_px, tp_px, new_bull_div, new_bear_div = _evaluate_bar_signals(
            i, open_, high, low, close, ind, state, pos_int
        )
        if pending_side is not None and pos_int == 0 and sl_px is not None and tp_px is not None:
            queued_entry = (pending_side, sl_px, tp_px)

        if pos_side == "Long":
            if EXIT_ON_OPP_DIV and new_bear_div:
                queued_close_reason = "Opposite Bearish Divergence"
                exit_orders_active = False
            else:
                exit_orders_active = True
        elif pos_side == "Short":
            if EXIT_ON_OPP_DIV and new_bull_div:
                queued_close_reason = "Opposite Bullish Divergence"
                exit_orders_active = False
            else:
                exit_orders_active = True

    return _compute_metrics(
        symbol=symbol,
        mode="TradingView 1h Bar-Close",
        ot=ot[active_start_idx:end_idx],
        close=close[active_start_idx:end_idx],
        trades=trades,
        pos_side=pos_side,
        pos_entry_price=pos_entry_price,
        pos_qty=pos_qty,
        pos_entry_comm=pos_entry_comm,
        equity_close=equity_close,
        equity_high=equity_high,
        equity_low=equity_low,
    )


def run_mode_b_live_1m(
    symbol: str,
    df_1h: pd.DataFrame,
    ind: dict[str, np.ndarray],
    df_1m: pd.DataFrame,
    active_start_idx: int = 0,
    active_end_idx: int | None = None,
) -> dict:
    """Mode B: Live tick-by-tick simulation using actual 1m perpetual candles."""
    tick = TICK_SIZES[symbol]
    slip = SLIPPAGE_TICKS * tick

    ot_1h = ((df_1h["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    open_1h = df_1h["open"].to_numpy(dtype=np.float64)
    high_1h = df_1h["high"].to_numpy(dtype=np.float64)
    low_1h = df_1h["low"].to_numpy(dtype=np.float64)
    close_1h = df_1h["close"].to_numpy(dtype=np.float64)
    n_1h = len(close_1h)
    end_idx = n_1h if active_end_idx is None else active_end_idx
    warmup_start = max(0, active_start_idx - 150)
    span = end_idx - active_start_idx

    ot_1m = ((df_1m["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    open_1m = df_1m["open"].to_numpy(dtype=np.float64)
    high_1m = df_1m["high"].to_numpy(dtype=np.float64)
    low_1m = df_1m["low"].to_numpy(dtype=np.float64)

    # Pre-index 1m slice bounds [start_idx, end_idx) for every 1h bar
    starts_1m = np.searchsorted(ot_1m, ot_1h, side="left")
    ends_1m = np.searchsorted(ot_1m, ot_1h + 3_600_000, side="left")

    state = _init_signal_state()
    cash = INITIAL_CAPITAL
    trades: list[Trade] = []

    pos_side: str | None = None
    pos_entry_bar = 0
    pos_entry_time = 0
    pos_entry_price = 0.0
    pos_qty = 0.0
    pos_entry_comm = 0.0
    active_sl: float | None = None
    active_tp: float | None = None

    queued_entry: tuple[str, float, float] | None = None
    queued_close_reason: str | None = None

    equity_close = np.empty(span, dtype=np.float64)
    equity_high = np.empty(span, dtype=np.float64)
    equity_low = np.empty(span, dtype=np.float64)

    for i in range(warmup_start, end_idx):
        if i < active_start_idx:
            _evaluate_bar_signals(i, open_1h, high_1h, low_1h, close_1h, ind, state, 0)
            continue
        s_m = int(starts_1m[i])
        e_m = int(ends_1m[i])
        first_open_m = float(open_1m[s_m]) if s_m < e_m else float(open_1h[i])
        first_time_m = int(ot_1m[s_m]) if s_m < e_m else int(ot_1h[i])

        # 1. Execute queued market close at opening tick of hour i
        if pos_side is not None and queued_close_reason is not None:
            exit_px = first_open_m - slip if pos_side == "Long" else first_open_m + slip
            tr = _close_trade(
                pos_side, pos_entry_bar, i, pos_entry_time, first_time_m,
                pos_entry_price, exit_px, pos_qty, pos_entry_comm, queued_close_reason,
            )
            trades.append(tr)
            cash += pos_entry_comm + tr.net_pnl
            pos_side = None
            active_sl = None
            active_tp = None
            queued_close_reason = None

        # 2. Execute queued entry at opening tick of hour i; bracket SL/TP active immediately!
        if pos_side is None and queued_entry is not None:
            side, sl_px, tp_px = queued_entry
            queued_entry = None
            fill_px = first_open_m + slip if side == "Long" else first_open_m - slip
            notional = cash * PCT_EQUITY
            if notional > 0 and fill_px > 0:
                qty = notional / fill_px
                ent_comm = qty * fill_px * COMMISSION_RATE
                cash -= ent_comm
                pos_side = side
                pos_entry_bar = i
                pos_entry_time = first_time_m
                pos_entry_price = fill_px
                pos_qty = qty
                pos_entry_comm = ent_comm
                active_sl = sl_px
                active_tp = tp_px

        # 3. Walk 1m candles chronologically while position is open
        intrabar_best_eq = cash
        intrabar_worst_eq = cash

        if pos_side is not None and active_sl is not None and active_tp is not None:
            if s_m < e_m:
                for m in range(s_m, e_m):
                    m_open = open_1m[m]
                    m_high = high_1m[m]
                    m_low = low_1m[m]
                    if pos_side == "Long":
                        intrabar_best_eq = max(intrabar_best_eq, cash + (m_high - pos_entry_price) * pos_qty)
                        intrabar_worst_eq = min(intrabar_worst_eq, cash + (m_low - pos_entry_price) * pos_qty)
                        if m_open <= active_sl:
                            exit_px = m_open - slip
                            reason = "Stop Loss"
                        elif m_open >= active_tp:
                            exit_px = m_open
                            reason = "Take Profit"
                        elif m_low <= active_sl:
                            # Conservative: if both hit in the exact same 1m bar, SL triggers first
                            exit_px = active_sl - slip
                            reason = "Stop Loss"
                        elif m_high >= active_tp:
                            exit_px = active_tp
                            reason = "Take Profit"
                        else:
                            continue
                    else:  # Short
                        intrabar_best_eq = max(intrabar_best_eq, cash + (pos_entry_price - m_low) * pos_qty)
                        intrabar_worst_eq = min(intrabar_worst_eq, cash + (pos_entry_price - m_high) * pos_qty)
                        if m_open >= active_sl:
                            exit_px = m_open + slip
                            reason = "Stop Loss"
                        elif m_open <= active_tp:
                            exit_px = m_open
                            reason = "Take Profit"
                        elif m_high >= active_sl:
                            exit_px = active_sl + slip
                            reason = "Stop Loss"
                        elif m_low <= active_tp:
                            exit_px = active_tp
                            reason = "Take Profit"
                        else:
                            continue

                    tr = _close_trade(
                        pos_side, pos_entry_bar, i, pos_entry_time, int(ot_1m[m]),
                        pos_entry_price, exit_px, pos_qty, pos_entry_comm, reason,
                    )
                    trades.append(tr)
                    cash += pos_entry_comm + tr.net_pnl
                    intrabar_best_eq = max(intrabar_best_eq, cash)
                    intrabar_worst_eq = min(intrabar_worst_eq, cash)
                    pos_side = None
                    active_sl = None
                    active_tp = None
                    break
            else:
                # Fallback if 1m candle missing (e.g. last partial hour)
                if pos_side == "Long":
                    intrabar_best_eq = cash + (high_1h[i] - pos_entry_price) * pos_qty
                    intrabar_worst_eq = cash + (low_1h[i] - pos_entry_price) * pos_qty
                else:
                    intrabar_best_eq = cash + (pos_entry_price - low_1h[i]) * pos_qty
                    intrabar_worst_eq = cash + (pos_entry_price - high_1h[i]) * pos_qty

        # 4. Record bar close & intrabar equity
        eq_idx = i - active_start_idx
        if pos_side is None:
            equity_close[eq_idx] = cash
            equity_high[eq_idx] = max(cash, intrabar_best_eq)
            equity_low[eq_idx] = min(cash, intrabar_worst_eq)
        elif pos_side == "Long":
            equity_close[eq_idx] = cash + (close_1h[i] - pos_entry_price) * pos_qty
            equity_high[eq_idx] = intrabar_best_eq
            equity_low[eq_idx] = intrabar_worst_eq
        else:
            equity_close[eq_idx] = cash + (pos_entry_price - close_1h[i]) * pos_qty
            equity_high[eq_idx] = intrabar_best_eq
            equity_low[eq_idx] = intrabar_worst_eq

        # 5. Evaluate 1h bar-close Pine Script signals
        pos_int = 1 if pos_side == "Long" else (-1 if pos_side == "Short" else 0)
        pending_side, sl_px, tp_px, new_bull_div, new_bear_div = _evaluate_bar_signals(
            i, open_1h, high_1h, low_1h, close_1h, ind, state, pos_int
        )
        if pending_side is not None and pos_int == 0 and sl_px is not None and tp_px is not None:
            queued_entry = (pending_side, sl_px, tp_px)

        if pos_side == "Long" and EXIT_ON_OPP_DIV and new_bear_div:
            queued_close_reason = "Opposite Bearish Divergence"
        elif pos_side == "Short" and EXIT_ON_OPP_DIV and new_bull_div:
            queued_close_reason = "Opposite Bullish Divergence"

    return _compute_metrics(
        symbol=symbol,
        mode="Live 1m Tick-by-Tick Simulation",
        ot=ot_1h[active_start_idx:end_idx],
        close=close_1h[active_start_idx:end_idx],
        trades=trades,
        pos_side=pos_side,
        pos_entry_price=pos_entry_price,
        pos_qty=pos_qty,
        pos_entry_comm=pos_entry_comm,
        equity_close=equity_close,
        equity_high=equity_high,
        equity_low=equity_low,
    )


def _subset_stats(subset: list[Trade]) -> dict:
    total = len(subset)
    if total == 0:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "net_pnl": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "profit_factor": 0.0,
            "avg_trade": 0.0,
            "avg_trade_pct": 0.0,
            "avg_win": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss": 0.0,
            "avg_loss_pct": 0.0,
            "win_loss_ratio": 0.0,
            "largest_win": 0.0,
            "largest_win_pct": 0.0,
            "largest_loss": 0.0,
            "largest_loss_pct": 0.0,
            "avg_bars": 0.0,
            "avg_bars_win": 0.0,
            "avg_bars_loss": 0.0,
            "commission": 0.0,
        }

    wins = [t for t in subset if t.net_pnl > 0]
    losses = [t for t in subset if t.net_pnl <= 0]
    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = sum(t.net_pnl for t in losses)  # <= 0
    net_pnl = sum(t.net_pnl for t in subset)
    pf = gross_profit / abs(gross_loss) if gross_loss < 0 else (float("inf") if gross_profit > 0 else 0.0)
    avg_win = gross_profit / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    wl_ratio = abs(avg_win / avg_loss) if avg_loss < 0 else (float("inf") if avg_win > 0 else 0.0)

    return {
        "trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100.0 * len(wins) / total, 2),
        "net_pnl": round(net_pnl, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "profit_factor": round(pf, 3) if math.isfinite(pf) else 999.0,
        "avg_trade": round(net_pnl / total, 2),
        "avg_trade_pct": round(sum(t.return_pct for t in subset) / total, 3),
        "avg_win": round(avg_win, 2),
        "avg_win_pct": round(sum(t.return_pct for t in wins) / len(wins), 3) if wins else 0.0,
        "avg_loss": round(avg_loss, 2),
        "avg_loss_pct": round(sum(t.return_pct for t in losses) / len(losses), 3) if losses else 0.0,
        "win_loss_ratio": round(wl_ratio, 3) if math.isfinite(wl_ratio) else 999.0,
        "largest_win": round(max((t.net_pnl for t in wins), default=0.0), 2),
        "largest_win_pct": round(max((t.return_pct for t in wins), default=0.0), 2),
        "largest_loss": round(min((t.net_pnl for t in losses), default=0.0), 2),
        "largest_loss_pct": round(min((t.return_pct for t in losses), default=0.0), 2),
        "avg_bars": round(sum(t.bars_held for t in subset) / total, 1),
        "avg_bars_win": round(sum(t.bars_held for t in wins) / len(wins), 1) if wins else 0.0,
        "avg_bars_loss": round(sum(t.bars_held for t in losses) / len(losses), 1) if losses else 0.0,
        "commission": round(sum(t.entry_comm + t.exit_comm for t in subset), 2),
    }


def _compute_metrics(
    symbol: str,
    mode: str,
    ot: np.ndarray,
    close: np.ndarray,
    trades: list[Trade],
    pos_side: str | None,
    pos_entry_price: float,
    pos_qty: float,
    pos_entry_comm: float,
    equity_close: np.ndarray,
    equity_high: np.ndarray,
    equity_low: np.ndarray,
) -> dict:
    # Drawdown & Run-up (close-to-close and intrabar, TV style)
    peak_close = np.maximum.accumulate(equity_close)
    dd_close_usd = equity_close - peak_close
    dd_close_pct = np.where(peak_close > 0, (dd_close_usd / peak_close) * 100.0, 0.0)

    peak_intra = np.maximum.accumulate(np.maximum(equity_close, equity_high))
    trough_intra = np.minimum(equity_close, equity_low)
    dd_intra_usd = trough_intra - peak_intra
    dd_intra_pct = np.where(peak_intra > 0, (dd_intra_usd / peak_intra) * 100.0, 0.0)

    trough_close = np.minimum.accumulate(equity_close)
    runup_close_usd = equity_close - trough_close
    runup_close_pct = np.where(trough_close > 0, (runup_close_usd / trough_close) * 100.0, 0.0)

    trough_intra_cum = np.minimum.accumulate(trough_intra)
    runup_intra_usd = np.maximum(equity_close, equity_high) - trough_intra_cum
    runup_intra_pct = np.where(trough_intra_cum > 0, (runup_intra_usd / trough_intra_cum) * 100.0, 0.0)

    # Monthly returns for TradingView-style Sharpe & Sortino (risk-free = 0% for crypto)
    eq_series = pd.Series(
        equity_close,
        index=pd.to_datetime(ot, unit="ms", utc=True),
    )
    monthly_eq = eq_series.resample("ME").last().dropna()
    monthly_rets = monthly_eq.pct_change().dropna()
    if len(monthly_rets) > 1 and monthly_rets.std() > 0:
        sharpe = float((monthly_rets.mean() / monthly_rets.std()) * math.sqrt(12.0))
        downside = monthly_rets[monthly_rets < 0]
        down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        sortino = float((monthly_rets.mean() / down_std) * math.sqrt(12.0)) if down_std > 0 else 999.0
    else:
        sharpe = 0.0
        sortino = 0.0

    # Consecutive wins / losses
    max_consec_wins = 0
    max_consec_losses = 0
    cur_w = 0
    cur_l = 0
    for t in trades:
        if t.net_pnl > 0:
            cur_w += 1
            cur_l = 0
            max_consec_wins = max(max_consec_wins, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_consec_losses = max(max_consec_losses, cur_l)

    # Exit reason counts
    sl_count = sum(1 for t in trades if t.exit_reason == "Stop Loss")
    tp_count = sum(1 for t in trades if t.exit_reason == "Take Profit")
    opp_count = sum(1 for t in trades if t.exit_reason.startswith("Opposite"))

    # Open P&L at end (mark-to-market relative to entry, net of entry commission already paid)
    open_pnl = 0.0
    if pos_side == "Long":
        open_pnl = (float(close[-1]) - pos_entry_price) * pos_qty - pos_entry_comm
    elif pos_side == "Short":
        open_pnl = (pos_entry_price - float(close[-1])) * pos_qty - pos_entry_comm

    bnh_pct = ((float(close[-1]) - float(close[0])) / float(close[0])) * 100.0
    bnh_usd = INITIAL_CAPITAL * (bnh_pct / 100.0)

    all_s = _subset_stats(trades)
    long_s = _subset_stats([t for t in trades if t.side == "Long"])
    short_s = _subset_stats([t for t in trades if t.side == "Short"])

    # TradingView reports Net Profit on closed trades (Gross Profit + Gross Loss == Net Profit)
    # and reports Open P&L separately; Final Equity = Initial Capital + Net Profit + Open P&L.
    net_profit_closed = all_s["net_pnl"]
    final_eq = float(equity_close[-1])

    return {
        "symbol": symbol,
        "mode": mode,
        "start_utc": pd.Timestamp(ot[0], unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M"),
        "end_utc": pd.Timestamp(ot[-1], unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M"),
        "bars": len(close),
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": round(final_eq, 2),
        "net_profit": round(net_profit_closed, 2),
        "net_profit_pct": round((net_profit_closed / INITIAL_CAPITAL) * 100.0, 2),
        "total_equity_return_pct": round(((final_eq - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0, 2),
        "open_trades": 1 if pos_side is not None else 0,
        "open_pnl": round(open_pnl, 2),
        "buy_and_hold_usd": round(bnh_usd, 2),
        "buy_and_hold_pct": round(bnh_pct, 2),
        "max_dd_close_usd": round(float(dd_close_usd.min()), 2),
        "max_dd_close_pct": round(float(dd_close_pct.min()), 2),
        "max_dd_intra_usd": round(float(dd_intra_usd.min()), 2),
        "max_dd_intra_pct": round(float(dd_intra_pct.min()), 2),
        "max_runup_close_usd": round(float(runup_close_usd.max()), 2),
        "max_runup_close_pct": round(float(runup_close_pct.max()), 2),
        "max_runup_intra_usd": round(float(runup_intra_usd.max()), 2),
        "max_runup_intra_pct": round(float(runup_intra_pct.max()), 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "max_consec_wins": max_consec_wins,
        "max_consec_losses": max_consec_losses,
        "exits_sl": sl_count,
        "exits_tp": tp_count,
        "exits_opp_div": opp_count,
        "all": all_s,
        "long": long_s,
        "short": short_s,
    }


def flatten_report(res: dict) -> dict:
    """Flatten nested summary dict for CSV comparison tables."""
    row = {
        "symbol": res["symbol"],
        "mode": res["mode"],
        "start_utc": res["start_utc"],
        "end_utc": res["end_utc"],
        "final_equity": res["final_equity"],
        "net_profit": res["net_profit"],
        "net_profit_pct": res["net_profit_pct"],
        "gross_profit": res["all"]["gross_profit"],
        "gross_loss": res["all"]["gross_loss"],
        "profit_factor": res["all"]["profit_factor"],
        "max_dd_close_usd": res["max_dd_close_usd"],
        "max_dd_close_pct": res["max_dd_close_pct"],
        "max_dd_intra_usd": res["max_dd_intra_usd"],
        "max_dd_intra_pct": res["max_dd_intra_pct"],
        "max_runup_intra_usd": res["max_runup_intra_usd"],
        "max_runup_intra_pct": res["max_runup_intra_pct"],
        "sharpe_ratio": res["sharpe_ratio"],
        "sortino_ratio": res["sortino_ratio"],
        "buy_and_hold_pct": res["buy_and_hold_pct"],
        "commission_paid": res["all"]["commission"],
        "total_trades": res["all"]["trades"],
        "wins": res["all"]["wins"],
        "losses": res["all"]["losses"],
        "win_rate_pct": res["all"]["win_rate_pct"],
        "avg_trade": res["all"]["avg_trade"],
        "avg_trade_pct": res["all"]["avg_trade_pct"],
        "avg_win": res["all"]["avg_win"],
        "avg_loss": res["all"]["avg_loss"],
        "win_loss_ratio": res["all"]["win_loss_ratio"],
        "largest_win": res["all"]["largest_win"],
        "largest_loss": res["all"]["largest_loss"],
        "avg_bars": res["all"]["avg_bars"],
        "max_consec_wins": res["max_consec_wins"],
        "max_consec_losses": res["max_consec_losses"],
        "exits_sl": res["exits_sl"],
        "exits_tp": res["exits_tp"],
        "exits_opp_div": res["exits_opp_div"],
        "long_trades": res["long"]["trades"],
        "long_net_pnl": res["long"]["net_pnl"],
        "long_pf": res["long"]["profit_factor"],
        "long_win_rate_pct": res["long"]["win_rate_pct"],
        "short_trades": res["short"]["trades"],
        "short_net_pnl": res["short"]["net_pnl"],
        "short_pf": res["short"]["profit_factor"],
        "short_win_rate_pct": res["short"]["win_rate_pct"],
        "open_trades": res["open_trades"],
        "open_pnl": res["open_pnl"],
    }
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest Force Index Divergence Reversal on 1h + 1m live sim.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/binance"))
    parser.add_argument("--out-dir", type=Path, default=Path("backtests/force_index_1h"))
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mode_a_results: list[dict] = []
    mode_b_results: list[dict] = []

    t0 = time.time()
    for sym in args.symbols:
        ts = time.time()
        df_1h = pq.read_table(args.data_dir / sym / f"{sym}_1h.parquet").to_pandas()
        df_1m = pq.read_table(
            args.data_dir / sym / f"{sym}_1m.parquet",
            columns=["open_time", "open", "high", "low"],
        ).to_pandas()

        ind = compute_indicators_and_signals(
            df_1h["open"].to_numpy(dtype=np.float64),
            df_1h["high"].to_numpy(dtype=np.float64),
            df_1h["low"].to_numpy(dtype=np.float64),
            df_1h["close"].to_numpy(dtype=np.float64),
            df_1h["volume"].to_numpy(dtype=np.float64),
        )

        res_a = run_mode_a_tv_1h(sym, df_1h, ind)
        res_b = run_mode_b_live_1m(sym, df_1h, ind, df_1m)
        mode_a_results.append(res_a)
        mode_b_results.append(res_b)
        print(
            f"[{sym:8s}] ({time.time()-ts:.1f}s) | "
            f"TV 1h: Net=${res_a['net_profit']:,.2f} ({res_a['net_profit_pct']:+.2f}%) PF={res_a['all']['profit_factor']} WR={res_a['all']['win_rate_pct']}% DD={res_a['max_dd_intra_pct']:.2f}% Trades={res_a['all']['trades']} | "
            f"Live 1m: Net=${res_b['net_profit']:,.2f} ({res_b['net_profit_pct']:+.2f}%) PF={res_b['all']['profit_factor']} WR={res_b['all']['win_rate_pct']}% DD={res_b['max_dd_intra_pct']:.2f}% Trades={res_b['all']['trades']}",
            flush=True,
        )

    (args.out_dir / "tv_1h_results.json").write_text(json.dumps(mode_a_results, indent=2), encoding="utf-8")
    (args.out_dir / "live_1m_results.json").write_text(json.dumps(mode_b_results, indent=2), encoding="utf-8")
    pd.DataFrame([flatten_report(r) for r in mode_a_results]).to_csv(args.out_dir / "tv_1h_summary.csv", index=False)
    pd.DataFrame([flatten_report(r) for r in mode_b_results]).to_csv(args.out_dir / "live_1m_summary.csv", index=False)

    print(f"\nCompleted both backtest modes for {len(args.symbols)} coins in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
