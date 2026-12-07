"""Backtest 'PVO-MACD Strategy' (Pine Script v5) on 1h Binance perpetuals.

Runs both full-period and independent calendar-year (2019..2026 YTD) backtests
starting with $10,000 capital per coin, 1% risk-based position sizing,
0.045% taker commission per side (buy & sell), and 2 ticks slippage:

1. Mode A — TradingView 1h Bar-Close Backtest (`calc_on_every_tick=false`)
2. Mode B — Live 1m Tick-by-Tick Simulation (actual 1m intrabar price path)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_force_index import (  # noqa: E402
    COMMISSION_RATE,
    INITIAL_CAPITAL,
    SLIPPAGE_TICKS,
    SYMBOLS,
    TICK_SIZES,
    Trade,
    _close_trade,
    _compute_metrics,
    flatten_report,
)

# PVO-MACD Pine Script Inputs (defaults)
PVO_FAST = 12
PVO_SLOW = 26
PVO_SIG = 9
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIG = 9
SYNC_BARS = 2
SWING_LEN = 10
SL_BUFFER_PCT = 0.15
RISK_PER_TRADE_PCT = 1.0
RR_RATIO = 2.0
EXIT_ON_OPP = True


def pine_ema(src: np.ndarray, length: int) -> np.ndarray:
    """Exact TradingView ta.ema(src, length): SMA-seeded after first valid bar."""
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.flatnonzero(~np.isnan(src))
    if len(valid) < length:
        return out
    k0 = int(valid[0])
    seed_idx = k0 + length - 1
    if seed_idx >= n:
        return out
    # Ensure no NaNs inside initial SMA window
    init_slice = src[k0 : seed_idx + 1]
    if np.isnan(init_slice).any():
        return out
    out[seed_idx] = float(np.mean(init_slice))
    alpha = 2.0 / (length + 1.0)
    one_m = 1.0 - alpha
    for i in range(seed_idx + 1, n):
        out[i] = alpha * src[i] + one_m * out[i - 1]
    return out


def compute_pvo_macd_signals(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact Pine Script v5 PVO, MACD, swing levels, and buy/sell signals."""
    n = len(close)
    vol_fast = pine_ema(volume, PVO_FAST)
    vol_slow = pine_ema(volume, PVO_SLOW)

    pvo_line = np.full(n, np.nan, dtype=np.float64)
    valid_pvo = (~np.isnan(vol_fast)) & (~np.isnan(vol_slow))
    with np.errstate(divide="ignore", invalid="ignore"):
        pvo_line[valid_pvo] = np.where(
            vol_slow[valid_pvo] != 0.0,
            ((vol_fast[valid_pvo] - vol_slow[valid_pvo]) / vol_slow[valid_pvo]) * 100.0,
            0.0,
        )
    pvo_sig = pine_ema(pvo_line, PVO_SIG)

    macd_fast = pine_ema(close, MACD_FAST)
    macd_slow = pine_ema(close, MACD_SLOW)
    macd_line = macd_fast - macd_slow
    macd_sig = pine_ema(macd_line, MACD_SIG)

    pvo_cross_up = np.zeros(n, dtype=bool)
    pvo_cross_down = np.zeros(n, dtype=bool)
    macd_cross_up = np.zeros(n, dtype=bool)
    macd_cross_down = np.zeros(n, dtype=bool)

    for i in range(1, n):
        if not (math.isnan(pvo_line[i]) or math.isnan(pvo_sig[i]) or math.isnan(pvo_line[i - 1]) or math.isnan(pvo_sig[i - 1])):
            if pvo_line[i] > pvo_sig[i] and pvo_line[i - 1] <= pvo_sig[i - 1]:
                pvo_cross_up[i] = True
            if pvo_line[i] < pvo_sig[i] and pvo_line[i - 1] >= pvo_sig[i - 1]:
                pvo_cross_down[i] = True
        if not (math.isnan(macd_line[i]) or math.isnan(macd_sig[i]) or math.isnan(macd_line[i - 1]) or math.isnan(macd_sig[i - 1])):
            if macd_line[i] > macd_sig[i] and macd_line[i - 1] <= macd_sig[i - 1]:
                macd_cross_up[i] = True
            if macd_line[i] < macd_sig[i] and macd_line[i - 1] >= macd_sig[i - 1]:
                macd_cross_down[i] = True

    def _barssince(cond: np.ndarray) -> np.ndarray:
        bs = np.full(n, -1, dtype=np.int64)
        last = -1
        for idx in range(n):
            if cond[idx]:
                last = idx
            if last >= 0:
                bs[idx] = idx - last
        return bs

    bs_pvo_up = _barssince(pvo_cross_up)
    bs_macd_up = _barssince(macd_cross_up)
    bs_pvo_down = _barssince(pvo_cross_down)
    bs_macd_down = _barssince(macd_cross_down)

    buy_cond = (
        (pvo_cross_up | macd_cross_up)
        & (bs_pvo_up >= 0)
        & (bs_macd_up >= 0)
        & (bs_pvo_up <= SYNC_BARS)
        & (bs_macd_up <= SYNC_BARS)
        & (pvo_line > pvo_sig)
        & (macd_line > macd_sig)
    )
    sell_cond = (
        (pvo_cross_down | macd_cross_down)
        & (bs_pvo_down >= 0)
        & (bs_macd_down >= 0)
        & (bs_pvo_down <= SYNC_BARS)
        & (bs_macd_down <= SYNC_BARS)
        & (pvo_line < pvo_sig)
        & (macd_line < macd_sig)
    )

    swing_low = pd.Series(low).rolling(SWING_LEN, min_periods=SWING_LEN).min().to_numpy()
    swing_high = pd.Series(high).rolling(SWING_LEN, min_periods=SWING_LEN).max().to_numpy()

    return {
        "buy_cond": buy_cond,
        "sell_cond": sell_cond,
        "swing_low": swing_low,
        "swing_high": swing_high,
    }


def _evaluate_entry_params(
    i: int,
    close: np.ndarray,
    sig: dict[str, np.ndarray],
    equity: float,
) -> tuple[str, float, float, float] | None:
    """Compute (side, qty, sl_price, tp_price) when buyCondition or sellCondition fires."""
    if equity <= 0.0:
        return None
    risk_cap = equity * (RISK_PER_TRADE_PCT / 100.0)
    c_px = float(close[i])

    if sig["buy_cond"][i]:
        sw_low = float(sig["swing_low"][i])
        if math.isnan(sw_low):
            return None
        sl_px = sw_low * (1.0 - SL_BUFFER_PCT / 100.0)
        risk_dist = c_px - sl_px
        if risk_dist > 0.0:
            qty = risk_cap / risk_dist
            tp_px = c_px + risk_dist * RR_RATIO
            if qty > 0.0:
                return ("Long", qty, sl_px, tp_px)
    elif sig["sell_cond"][i]:
        sw_high = float(sig["swing_high"][i])
        if math.isnan(sw_high):
            return None
        sl_px = sw_high * (1.0 + SL_BUFFER_PCT / 100.0)
        risk_dist = sl_px - c_px
        if risk_dist > 0.0:
            qty = risk_cap / risk_dist
            tp_px = c_px - risk_dist * RR_RATIO
            if qty > 0.0:
                return ("Short", qty, sl_px, tp_px)
    return None


def run_pvo_mode_a_tv_1h(
    symbol: str,
    df_1h: pd.DataFrame,
    sig: dict[str, np.ndarray],
    active_start_idx: int = 0,
    active_end_idx: int | None = None,
) -> dict:
    """Mode A: TradingView 1h OHLC bar-close backtest for PVO-MACD Strategy."""
    tick = TICK_SIZES[symbol]
    slip = SLIPPAGE_TICKS * tick

    ot = ((df_1h["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    open_ = df_1h["open"].to_numpy(dtype=np.float64)
    high = df_1h["high"].to_numpy(dtype=np.float64)
    low = df_1h["low"].to_numpy(dtype=np.float64)
    close = df_1h["close"].to_numpy(dtype=np.float64)

    n = len(close)
    end_idx = n if active_end_idx is None else active_end_idx
    span = end_idx - active_start_idx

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

    queued_entry: tuple[str, float, float, float] | None = None
    queued_close_reason: str | None = None

    equity_close = np.empty(span, dtype=np.float64)
    equity_high = np.empty(span, dtype=np.float64)
    equity_low = np.empty(span, dtype=np.float64)

    for i in range(active_start_idx, end_idx):
        # 1. Execute queued market close at bar i open
        if pos_side is not None and queued_close_reason is not None:
            exit_px = open_[i] - slip if pos_side == "Long" else open_[i] + slip
            tr = _close_trade(
                pos_side, pos_entry_bar, i, pos_entry_time, int(ot[i]),
                pos_entry_price, exit_px, pos_qty, pos_entry_comm, queued_close_reason,
            )
            trades.append(tr)
            cash += pos_entry_comm + tr.net_pnl
            pos_side = None
            active_sl = None
            active_tp = None
            queued_close_reason = None

        # 2. Execute queued entry at bar i open; strategy.exit was submitted with entry so SL/TP active on bar i!
        if pos_side is None and queued_entry is not None:
            side, qty, sl_px, tp_px = queued_entry
            queued_entry = None
            fill_px = open_[i] + slip if side == "Long" else open_[i] - slip
            if cash > 0.0 and fill_px > 0.0 and qty > 0.0:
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

        # 3. Check active SL/TP intrabar on 1h OHLC
        intrabar_best_eq = cash
        intrabar_worst_eq = cash
        if pos_side is not None and active_sl is not None and active_tp is not None:
            if pos_side == "Long":
                intrabar_best_eq = cash + (high[i] - pos_entry_price) * pos_qty
                intrabar_worst_eq = cash + (low[i] - pos_entry_price) * pos_qty
            else:
                intrabar_best_eq = cash + (pos_entry_price - low[i]) * pos_qty
                intrabar_worst_eq = cash + (pos_entry_price - high[i]) * pos_qty

            exited = False
            exit_px = 0.0
            reason = ""
            if pos_side == "Long":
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
            else:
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
                intrabar_best_eq = max(intrabar_best_eq, cash) if reason == "Stop Loss" else cash
                intrabar_worst_eq = min(intrabar_worst_eq, cash)
                pos_side = None
                active_sl = None
                active_tp = None

        # 4. Record bar close & intrabar equity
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

        # 5. Evaluate Pine Script signals at bar i close
        if pos_side is None:
            queued_entry = _evaluate_entry_params(i, close, sig, cash)
        elif pos_side == "Long" and EXIT_ON_OPP and sig["sell_cond"][i]:
            queued_close_reason = "Opposite Bearish Crossover"
        elif pos_side == "Short" and EXIT_ON_OPP and sig["buy_cond"][i]:
            queued_close_reason = "Opposite Bullish Crossover"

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


def run_pvo_mode_b_live_1m(
    symbol: str,
    df_1h: pd.DataFrame,
    sig: dict[str, np.ndarray],
    df_1m: pd.DataFrame,
    active_start_idx: int = 0,
    active_end_idx: int | None = None,
    pre_1m: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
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
    span = end_idx - active_start_idx

    if pre_1m is None:
        ot_1m = ((df_1m["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
        open_1m = df_1m["open"].to_numpy(dtype=np.float64)
        high_1m = df_1m["high"].to_numpy(dtype=np.float64)
        low_1m = df_1m["low"].to_numpy(dtype=np.float64)
        starts_1m = np.searchsorted(ot_1m, ot_1h, side="left")
        ends_1m = np.searchsorted(ot_1m, ot_1h + 3_600_000, side="left")
    else:
        ot_1m, open_1m, high_1m, low_1m, starts_1m, ends_1m = pre_1m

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

    queued_entry: tuple[str, float, float, float] | None = None
    queued_close_reason: str | None = None

    equity_close = np.empty(span, dtype=np.float64)
    equity_high = np.empty(span, dtype=np.float64)
    equity_low = np.empty(span, dtype=np.float64)

    for i in range(active_start_idx, end_idx):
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

        # 2. Execute queued entry at opening tick of hour i; bracket SL/TP active immediately
        if pos_side is None and queued_entry is not None:
            side, qty, sl_px, tp_px = queued_entry
            queued_entry = None
            fill_px = first_open_m + slip if side == "Long" else first_open_m - slip
            if cash > 0.0 and fill_px > 0.0 and qty > 0.0:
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
                            exit_px = active_sl - slip
                            reason = "Stop Loss"
                        elif m_high >= active_tp:
                            exit_px = active_tp
                            reason = "Take Profit"
                        else:
                            continue
                    else:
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
                    intrabar_best_eq = max(intrabar_best_eq, cash) if reason == "Stop Loss" else cash
                    intrabar_worst_eq = min(intrabar_worst_eq, cash)
                    pos_side = None
                    active_sl = None
                    active_tp = None
                    break
            else:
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
        if pos_side is None:
            queued_entry = _evaluate_entry_params(i, close_1h, sig, cash)
        elif pos_side == "Long" and EXIT_ON_OPP and sig["sell_cond"][i]:
            queued_close_reason = "Opposite Bearish Crossover"
        elif pos_side == "Short" and EXIT_ON_OPP and sig["buy_cond"][i]:
            queued_close_reason = "Opposite Bullish Crossover"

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtest PVO-MACD Strategy (full + yearly) on 1h & 1m live sim.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/binance"))
    parser.add_argument("--out-dir", type=Path, default=Path("backtests/pvo_macd_1h"))
    parser.add_argument("--symbols", nargs="+", default=SYMBOLS)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    yearly_dir = args.out_dir / "yearly"
    yearly_dir.mkdir(parents=True, exist_ok=True)

    full_tv: list[dict] = []
    full_live: list[dict] = []
    yr_tv_rows: list[dict] = []
    yr_live_rows: list[dict] = []

    t0 = time.time()
    for sym in args.symbols:
        ts = time.time()
        df_1h = pq.read_table(args.data_dir / sym / f"{sym}_1h.parquet").to_pandas()
        df_1m = pq.read_table(
            args.data_dir / sym / f"{sym}_1m.parquet",
            columns=["open_time", "open", "high", "low"],
        ).to_pandas()

        sig = compute_pvo_macd_signals(
            df_1h["high"].to_numpy(dtype=np.float64),
            df_1h["low"].to_numpy(dtype=np.float64),
            df_1h["close"].to_numpy(dtype=np.float64),
            df_1h["volume"].to_numpy(dtype=np.float64),
        )

        # Precompute 1m searchsorted index once per coin
        ot_1h = ((df_1h["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
        ot_1m = ((df_1m["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
        pre_1m = (
            ot_1m,
            df_1m["open"].to_numpy(dtype=np.float64),
            df_1m["high"].to_numpy(dtype=np.float64),
            df_1m["low"].to_numpy(dtype=np.float64),
            np.searchsorted(ot_1m, ot_1h, side="left"),
            np.searchsorted(ot_1m, ot_1h + 3_600_000, side="left"),
        )

        res_a = run_pvo_mode_a_tv_1h(sym, df_1h, sig)
        res_b = run_pvo_mode_b_live_1m(sym, df_1h, sig, df_1m, pre_1m=pre_1m)
        full_tv.append(res_a)
        full_live.append(res_b)

        years = df_1h["open_time"].dt.year.to_numpy()
        for yr in sorted(int(y) for y in np.unique(years)):
            idx = np.flatnonzero(years == yr)
            s_idx, e_idx = int(idx[0]), int(idx[-1]) + 1
            ra_y = run_pvo_mode_a_tv_1h(sym, df_1h, sig, active_start_idx=s_idx, active_end_idx=e_idx)
            rb_y = run_pvo_mode_b_live_1m(sym, df_1h, sig, df_1m, active_start_idx=s_idx, active_end_idx=e_idx, pre_1m=pre_1m)
            r_a = flatten_report(ra_y)
            r_a["year"] = yr
            yr_tv_rows.append(r_a)
            r_b = flatten_report(rb_y)
            r_b["year"] = yr
            yr_live_rows.append(r_b)

        print(
            f"[{sym:8s}] ({time.time()-ts:.1f}s) | "
            f"TV 1h: Net=${res_a['net_profit']:,.2f} ({res_a['net_profit_pct']:+.2f}%) PF={res_a['all']['profit_factor']} WR={res_a['all']['win_rate_pct']}% DD={res_a['max_dd_intra_pct']:.2f}% Trades={res_a['all']['trades']} | "
            f"Live 1m: Net=${res_b['net_profit']:,.2f} ({res_b['net_profit_pct']:+.2f}%) PF={res_b['all']['profit_factor']} WR={res_b['all']['win_rate_pct']}% DD={res_b['max_dd_intra_pct']:.2f}% Trades={res_b['all']['trades']}",
            flush=True,
        )

    # Save full-period reports
    (args.out_dir / "tv_1h_results.json").write_text(json.dumps(full_tv, indent=2), encoding="utf-8")
    (args.out_dir / "live_1m_results.json").write_text(json.dumps(full_live, indent=2), encoding="utf-8")
    pd.DataFrame([flatten_report(r) for r in full_tv]).to_csv(args.out_dir / "tv_1h_summary.csv", index=False)
    pd.DataFrame([flatten_report(r) for r in full_live]).to_csv(args.out_dir / "live_1m_summary.csv", index=False)

    # Save yearly reports
    df_yr_tv = pd.DataFrame(yr_tv_rows)
    df_yr_live = pd.DataFrame(yr_live_rows)
    df_yr_tv.to_csv(yearly_dir / "yearly_tv_1h.csv", index=False)
    df_yr_live.to_csv(yearly_dir / "yearly_live_1m.csv", index=False)

    agg_records = []
    for mode_label, df_m in [("TV 1h", df_yr_tv), ("Live 1m", df_yr_live)]:
        for yr, grp in df_m.groupby("year"):
            gp = float(grp["gross_profit"].sum())
            gl = float(grp["gross_loss"].sum())
            net = float(grp["net_profit"].sum())
            trades = int(grp["total_trades"].sum())
            wins = int(grp["wins"].sum())
            pf = round(gp / abs(gl), 3) if gl < 0 else (999.0 if gp > 0 else 0.0)
            wr = round(100.0 * wins / trades, 2) if trades else 0.0
            agg_records.append(
                {
                    "mode": mode_label,
                    "year": int(yr),
                    "coins_active": len(grp),
                    "capital_allocated": len(grp) * 10_000,
                    "net_profit": round(net, 2),
                    "net_profit_pct": round(100.0 * net / (len(grp) * 10_000), 2),
                    "gross_profit": round(gp, 2),
                    "gross_loss": round(gl, 2),
                    "profit_factor": pf,
                    "trades": trades,
                    "wins": wins,
                    "win_rate_pct": wr,
                    "avg_max_dd_intra_pct": round(float(grp["max_dd_intra_pct"].mean()), 2),
                    "worst_coin_dd_intra_pct": round(float(grp["max_dd_intra_pct"].min()), 2),
                    "profitable_coins": int((grp["net_profit"] > 0).sum()),
                    "best_coin": grp.loc[grp["net_profit_pct"].idxmax(), "symbol"],
                    "best_coin_pct": round(float(grp["net_profit_pct"].max()), 2),
                    "worst_coin": grp.loc[grp["net_profit_pct"].idxmin(), "symbol"],
                    "worst_coin_pct": round(float(grp["net_profit_pct"].min()), 2),
                    "commission_paid": round(float(grp["commission_paid"].sum()), 2),
                }
            )

    df_agg = pd.DataFrame(agg_records).sort_values(["mode", "year"])
    df_agg.to_csv(yearly_dir / "yearly_aggregate_summary.csv", index=False)
    (yearly_dir / "yearly_results.json").write_text(
        json.dumps({"tv_1h": yr_tv_rows, "live_1m": yr_live_rows, "aggregate": agg_records}, indent=2),
        encoding="utf-8",
    )

    print("\n=== AGGREGATE YEAR-BY-YEAR SUMMARY ===")
    print(df_agg.to_string(index=False))
    print(f"\nCompleted PVO-MACD full + yearly backtests in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
