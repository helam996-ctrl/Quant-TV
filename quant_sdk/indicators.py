"""Causal technical indicators (Pine-faithful RMA, Supertrend, RSI, EMA, ATR, ADX)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def pine_rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder / Pine Script v5 ta.rma initialized cleanly from SMA of first `length` bars."""
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) < length or length <= 0:
        return pd.Series(out, index=series.index)
    init = float(np.nanmean(arr[:length]))
    if math.isnan(init):
        return pd.Series(out, index=series.index)
    out[length - 1] = init
    alpha = 1.0 / length
    prev = init
    for i in range(length, len(arr)):
        val = arr[i]
        if math.isnan(val):
            out[i] = prev
        else:
            prev = alpha * val + (1.0 - alpha) * prev
            out[i] = prev
    return pd.Series(out, index=series.index)


def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 10) -> pd.Series:
    prev_c = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_c).abs(),
            (low - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return pine_rma(tr, length)


def compute_supertrend(
    high: pd.Series, low: pd.Series, close: pd.Series, atr_len: int = 10, factor: float = 3.0
) -> tuple[pd.Series, pd.Series]:
    """Return `(supertrend_line, direction)` where `direction == -1` is bullish, `+1` bearish."""
    atr = compute_atr(high, low, close, atr_len).to_numpy(dtype=float)
    h = high.to_numpy(dtype=float)
    lo = low.to_numpy(dtype=float)
    c = close.to_numpy(dtype=float)
    n = len(c)

    st = np.full(n, np.nan, dtype=float)
    dirs = np.ones(n, dtype=int)
    prev_upper = math.nan
    prev_lower = math.nan
    prev_st = math.nan
    direction = 1

    for i in range(n):
        if math.isnan(atr[i]):
            continue
        hl2 = 0.5 * (h[i] + lo[i])
        b_upper = hl2 + factor * atr[i]
        b_lower = hl2 - factor * atr[i]
        if math.isnan(prev_upper):
            f_upper = b_upper
            f_lower = b_lower
            direction = 1
        else:
            prev_c = c[i - 1]
            f_lower = b_lower if (b_lower > prev_lower or prev_c < prev_lower) else prev_lower
            f_upper = b_upper if (b_upper < prev_upper or prev_c > prev_upper) else prev_upper
            if prev_st == prev_upper:
                direction = -1 if c[i] > f_upper else 1
            else:
                direction = 1 if c[i] < f_lower else -1
        cur_st = f_lower if direction == -1 else f_upper
        st[i] = cur_st
        dirs[i] = direction
        prev_upper = f_upper
        prev_lower = f_lower
        prev_st = cur_st

    return pd.Series(st, index=close.index), pd.Series(dirs, index=close.index)


def compute_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0).fillna(0.0)
    down = (-delta.clip(upper=0.0)).fillna(0.0)
    avg_up = pine_rma(up, length)
    avg_down = pine_rma(down, length)
    rs = avg_up / avg_down.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_down != 0.0, 100.0)
    return rsi.where(avg_up.notna(), np.nan)


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = compute_atr(high, low, close, length).replace(0.0, np.nan)
    plus_di = 100.0 * pine_rma(pd.Series(plus_dm, index=close.index), length) / atr
    minus_di = 100.0 * pine_rma(pd.Series(minus_dm, index=close.index), length) / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return pine_rma(dx.fillna(0.0), length)
