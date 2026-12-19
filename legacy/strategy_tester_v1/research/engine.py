"""Core strategy streamers, cost/funding model, backtest runner, and live simulator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

EPS = 1e-12


@dataclass
class BarSignal:
    """Signal output emitted at bar close t for execution on bar t+1."""

    entry_side: str | None = None  # "Long" | "Short" | None
    sl_price: float | None = None
    tp_price: float | None = None
    opp_close_long: bool = False
    opp_close_short: bool = False
    exit_active_on_entry_bar: bool = True
    entry_stop_price: float | None = None
    entry_cancel_bars: int = 0
    cancel_pending: bool = False
    close_reason: str | None = None
    tp1_rr: float | None = None
    tp2_rr: float | None = None
    tp1_fraction: float = 0.5
    require_positive_risk: bool = False


class StrategyStreamer(Protocol):
    """Streaming bar-by-bar interface guaranteeing zero lookahead."""

    def reset(self) -> None: ...
    def on_bar(
        self,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: float,
        position_side: int,  # 0=flat, 1=long, -1=short
    ) -> BarSignal: ...


class _PineEMA:
    """Incremental SMA-seeded EMA matching Pine Script v5 ta.ema."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 2.0 / (length + 1.0)
        self.one_m = 1.0 - self.alpha
        self.seed_buf: list[float] = []
        self.val = math.nan

    def update(self, x: float) -> float:
        if math.isnan(x):
            return math.nan
        if math.isnan(self.val):
            self.seed_buf.append(x)
            if len(self.seed_buf) == self.length:
                self.val = sum(self.seed_buf) / self.length
                self.seed_buf.clear()
            return self.val
        self.val = self.alpha * x + self.one_m * self.val
        return self.val



class _PineRMA:
    """Incremental SMA-seeded Wilder RMA matching Pine Script v5 ta.rma / ta.atr."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.alpha = 1.0 / length
        self.one_m = 1.0 - self.alpha
        self.seed_buf: list[float] = []
        self.val = math.nan

    def update(self, x: float) -> float:
        if math.isnan(x):
            return math.nan
        if math.isnan(self.val):
            self.seed_buf.append(x)
            if len(self.seed_buf) == self.length:
                self.val = sum(self.seed_buf) / self.length
                self.seed_buf.clear()
            return self.val
        self.val = self.alpha * x + self.one_m * self.val
        return self.val








class StRsi6040Streamer:
    """Exact Pine Script v5 'Positional Supertrend + RSI 60/40 Breakout'."""

    def __init__(self) -> None:
        self.st_atr_len = 10
        self.st_factor = 3.0
        self.rsi_len = 14
        self.rsi_bull_lvl = 60.0
        self.rsi_bear_lvl = 40.0
        self.entry_mode = "Candle High/Low Stop"
        self.init_sl_mode = "Supertrend Line"
        self.swing_len = 10
        self.cancel_bars = 3
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        self.tick_size = 0.0
        self.prev_close: float | None = None
        self.rma_tr = _PineRMA(self.st_atr_len)
        self.prev_upper = math.nan
        self.prev_lower = math.nan
        self.prev_supertrend = math.nan
        self.direction = 1
        self.st_ready = False
        self.prev_st_bull = False
        self.prev_st_bear = False

        self.rma_up = _PineRMA(self.rsi_len)
        self.rma_down = _PineRMA(self.rsi_len)
        self.prev_rsi = math.nan

        self.lows_win: deque[float] = deque(maxlen=self.swing_len)
        self.highs_win: deque[float] = deque(maxlen=self.swing_len)
        self.active_sl: float | None = None

    def set_bar_context(self, open_time_ms: int, tick_size: float = 0.0) -> None:
        self.tick_size = tick_size

    def on_bar(
        self,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: float,
        position_side: int,
    ) -> BarSignal:
        self.bar_idx += 1
        self.lows_win.append(low_px)
        self.highs_win.append(high_px)

        if self.prev_close is None:
            tr = high_px - low_px
        else:
            tr = max(
                high_px - low_px,
                abs(high_px - self.prev_close),
                abs(low_px - self.prev_close),
            )
        atr_val = self.rma_tr.update(tr)

        supertrend = math.nan
        if not math.isnan(atr_val):
            hl2 = 0.5 * (high_px + low_px)
            basic_upper = hl2 + self.st_factor * atr_val
            basic_lower = hl2 - self.st_factor * atr_val
            if math.isnan(self.prev_upper):
                final_upper = basic_upper
                final_lower = basic_lower
                self.direction = 1
            else:
                final_lower = (
                    basic_lower
                    if (basic_lower > self.prev_lower or self.prev_close < self.prev_lower)
                    else self.prev_lower
                )
                final_upper = (
                    basic_upper
                    if (basic_upper < self.prev_upper or self.prev_close > self.prev_upper)
                    else self.prev_upper
                )
                if self.prev_supertrend == self.prev_upper:
                    self.direction = -1 if close_px > final_upper else 1
                else:
                    self.direction = 1 if close_px < final_lower else -1
            supertrend = final_lower if self.direction == -1 else final_upper
            self.prev_upper = final_upper
            self.prev_lower = final_lower
            self.prev_supertrend = supertrend
            self.st_ready = True

        rsi_val = math.nan
        if self.prev_close is not None:
            chg = close_px - self.prev_close
            avg_up = self.rma_up.update(chg if chg > 0.0 else 0.0)
            avg_down = self.rma_down.update(-chg if chg < 0.0 else 0.0)
            if not math.isnan(avg_up) and not math.isnan(avg_down):
                if avg_down == 0.0:
                    rsi_val = 100.0
                elif avg_up == 0.0:
                    rsi_val = 0.0
                else:
                    rsi_val = 100.0 - (100.0 / (1.0 + avg_up / avg_down))

        self.prev_close = close_px
        st_bull = self.st_ready and (self.direction < 0)
        st_bear = self.st_ready and (self.direction > 0)

        sig = BarSignal(exit_active_on_entry_bar=True)

        if self.st_ready and not math.isnan(rsi_val) and not math.isnan(self.prev_rsi):
            rsi_cross_up = (self.prev_rsi <= self.rsi_bull_lvl) and (rsi_val > self.rsi_bull_lvl)
            rsi_cross_down = (self.prev_rsi >= self.rsi_bear_lvl) and (rsi_val < self.rsi_bear_lvl)
            st_flip_bull = st_bull and (not self.prev_st_bull)
            st_flip_bear = st_bear and (not self.prev_st_bear)

            bull_sig = st_bull and (rsi_val > self.rsi_bull_lvl) and (rsi_cross_up or st_flip_bull) and (close_px > open_px)
            bear_sig = st_bear and (rsi_val < self.rsi_bear_lvl) and (rsi_cross_down or st_flip_bear) and (close_px < open_px)

            if position_side == 0:
                if bull_sig:
                    sl_cand = supertrend if self.init_sl_mode == "Supertrend Line" else min(self.lows_win)
                    sl_px = max(EPS, min(sl_cand, low_px) - self.tick_size)
                    self.active_sl = sl_px
                    sig.entry_side = "Long"
                    sig.entry_stop_price = high_px + self.tick_size
                    sig.sl_price = sl_px
                    sig.entry_cancel_bars = self.cancel_bars
                elif bear_sig:
                    sl_cand = supertrend if self.init_sl_mode == "Supertrend Line" else max(self.highs_win)
                    sl_px = max(sl_cand, high_px) + self.tick_size
                    self.active_sl = sl_px
                    sig.entry_side = "Short"
                    sig.entry_stop_price = max(EPS, low_px - self.tick_size)
                    sig.sl_price = sl_px
                    sig.entry_cancel_bars = self.cancel_bars
            elif position_side > 0:
                if self.active_sl is None or (st_bull and supertrend > self.active_sl):
                    if st_bull:
                        self.active_sl = supertrend
                if close_px < supertrend or st_bear:
                    sig.opp_close_long = True
                    sig.close_reason = "Close Below Supertrend"
                else:
                    sig.sl_price = self.active_sl
            elif position_side < 0:
                if self.active_sl is None or (st_bear and supertrend < self.active_sl):
                    if st_bear:
                        self.active_sl = supertrend
                if close_px > supertrend or st_bull:
                    sig.opp_close_short = True
                    sig.close_reason = "Close Above Supertrend"
                else:
                    sig.sl_price = self.active_sl

        self.prev_rsi = rsi_val
        self.prev_st_bull = st_bull
        self.prev_st_bear = st_bear
        return sig


class SrBearBreakoutStreamer:
    """Short-only pure price-action Support & Resistance consolidation breakdown strategy.

    Rules:
    1. Identify consolidation range from at least 2 confirmed swing highs (Resistance)
       and 2 confirmed swing lows (Support) within the rolling lookback window.
    2. Wait for a candle closing strictly below Support (wicks below support ignored).
    3. Ignore bullish breakouts above Resistance (short-only, no longs).
    4. Enter Short at next bar open (100% equity, pyramiding = 0).
    5. SL = Support + 0.60 * (Resistance - Support).
    6. Dual TPs based on Risk = SL - Entry: 50% at TP1 (1:1), 50% at TP2 (1:2).
    """

    def __init__(self) -> None:
        self.pivot_left = 3
        self.pivot_right = 3
        self.lookback_bars = 80
        self.max_pivots = 10
        self.min_range_pct = 0.004
        self.max_range_pct = 0.15
        self.boundary_tol = 0.45
        self.sl_range_pct = 0.60
        self.tp1_rr = 1.0
        self.tp2_rr = 2.0
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        win_len = self.pivot_left + self.pivot_right + 1
        self.h_win: deque[float] = deque(maxlen=win_len)
        self.l_win: deque[float] = deque(maxlen=win_len)
        self.swing_highs: deque[tuple[int, float]] = deque(maxlen=self.max_pivots)
        self.swing_lows: deque[tuple[int, float]] = deque(maxlen=self.max_pivots)
        self.prev_close: float | None = None
        self.consumed_low_idx: int = -1
        self.consumed_range_id: tuple[int, int, int, int] | None = None

    def set_bar_context(self, open_time_ms: int, tick_size: float = 0.0) -> None:
        return None

    def _current_range(self) -> tuple[float, float, tuple[int, int, int, int], int] | None:
        cutoff = self.bar_idx - self.lookback_bars
        r_highs = [(i, p) for i, p in self.swing_highs if i >= cutoff]
        r_lows = [(i, p) for i, p in self.swing_lows if i >= cutoff]
        if len(r_highs) < 2 or len(r_lows) < 2:
            return None

        h1_idx, h1_px = r_highs[-2]
        h2_idx, h2_px = r_highs[-1]
        l1_idx, l1_px = r_lows[-2]
        l2_idx, l2_px = r_lows[-1]

        res = max(h1_px, h2_px)
        sup = min(l1_px, l2_px)
        height = res - sup
        if sup <= 0.0 or height <= 0.0:
            return None
        range_pct = height / sup
        if range_pct < self.min_range_pct or range_pct > self.max_range_pct:
            return None
        if abs(h1_px - h2_px) > self.boundary_tol * height:
            return None
        if abs(l1_px - l2_px) > self.boundary_tol * height:
            return None

        range_id = (h1_idx, h2_idx, l1_idx, l2_idx)
        return res, sup, range_id, l2_idx

    def on_bar(
        self,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: float,
        position_side: int,
    ) -> BarSignal:
        self.bar_idx += 1
        self.h_win.append(high_px)
        self.l_win.append(low_px)

        if len(self.h_win) == self.pivot_left + self.pivot_right + 1:
            p_idx = self.bar_idx - self.pivot_right
            c_h = self.h_win[self.pivot_left]
            c_l = self.l_win[self.pivot_left]
            is_ph = all(c_h >= self.h_win[j] for j in range(self.pivot_left)) and all(
                c_h > self.h_win[j] for j in range(self.pivot_left + 1, len(self.h_win))
            )
            is_pl = all(c_l <= self.l_win[j] for j in range(self.pivot_left)) and all(
                c_l < self.l_win[j] for j in range(self.pivot_left + 1, len(self.l_win))
            )
            if is_ph:
                self.swing_highs.append((p_idx, c_h))
            if is_pl:
                self.swing_lows.append((p_idx, c_l))

        sig = BarSignal()
        rng = self._current_range()
        if rng is not None and self.prev_close is not None:
            res, sup, range_id, l2_idx = rng
            is_fresh = range_id != self.consumed_range_id and l2_idx > self.consumed_low_idx
            if is_fresh:
                if close_px > res:
                    # Bullish breakout above resistance: ignore signal, never take longs
                    self.consumed_range_id = range_id
                    self.consumed_low_idx = l2_idx
                elif close_px < sup and self.prev_close >= sup:
                    # Clean candle close below support triggers short on next bar open
                    self.consumed_range_id = range_id
                    self.consumed_low_idx = l2_idx
                    sl_px = sup + self.sl_range_pct * (res - sup)
                    if position_side == 0 and close_px < sl_px:
                        sig.entry_side = "Short"
                        sig.sl_price = sl_px
                        sig.tp_price = None
                        sig.tp1_rr = self.tp1_rr
                        sig.tp2_rr = self.tp2_rr
                        sig.tp1_fraction = 0.5
                        sig.require_positive_risk = True
                        sig.exit_active_on_entry_bar = True

        self.prev_close = close_px
        return sig


def make_strategy(strategy_id: str) -> StrategyStreamer:
    if strategy_id == "st_rsi_6040":
        return StRsi6040Streamer()
    if strategy_id == "sr_bear_breakout":
        return SrBearBreakoutStreamer()
    raise ValueError(repr(strategy_id))


@dataclass
class ClosedTrade:
    side: str
    entry_bar: int
    exit_bar: int
    entry_time_ms: int
    exit_time_ms: int
    entry_price: float
    exit_price: float
    qty: float
    fees_usd: float
    funding_paid_usd: float
    gross_pnl_usd: float
    net_pnl_usd: float
    exit_reason: str
    sl_price: float | None = None
    tp_price: float | None = None
    entry_stop_price: float | None = None


class LiveSimulator:
    """Unified candle-by-candle execution simulator (used for backtest and Stage 5)."""

    def __init__(
        self,
        strategy: StrategyStreamer,
        tick_size: float,
        slippage_bps: float,
        taker_fee_rate: float = 0.00045,
        initial_capital: float = 10_000.0,
        slippage_mult: float = 1.0,
        funding_times_ms: np.ndarray | None = None,
        funding_rates: np.ndarray | None = None,
        latency_bars: int = 0,
    ) -> None:
        self.strategy = strategy
        self.strategy.reset()
        self.tick_size = tick_size
        self.slippage_bps = slippage_bps
        self.taker_fee_rate = taker_fee_rate
        self.initial_capital = initial_capital
        self.slippage_mult = slippage_mult
        self.funding_times_ms = funding_times_ms if funding_times_ms is not None else np.empty(0, dtype=np.int64)
        self.funding_rates = funding_rates if funding_rates is not None else np.empty(0, dtype=np.float64)
        self.f_ptr = 0
        self.latency_bars = latency_bars

        self.cash = initial_capital
        self.trades: list[ClosedTrade] = []
        self.pos_side = 0  # 0 flat, 1 long, -1 short
        self.entry_bar = 0
        self.entry_time_ms = 0
        self.entry_price = 0.0
        self.qty = 0.0
        self.entry_fee = 0.0
        self.pos_funding_paid = 0.0
        self.active_sl: float | None = None
        self.active_tp: float | None = None
        self.active_tp1: float | None = None
        self.tp1_hit: bool = False
        self.tp1_fraction: float = 0.5
        self.exit_orders_active = False

        self.queued_entry: tuple[str, float | None, float | None, float | None, bool, int, float | None, float | None, float, bool] | None = None
        self.queued_close_reason: str | None = None
        self.entry_stop_price_active: float | None = None
        self.bars_in_position = 0

        self.equity_close: list[float] = []
        self.equity_high: list[float] = []
        self.equity_low: list[float] = []
        self.bar_times_ms: list[int] = []
        self.bar_idx = -1

    def _slip(self, ref_price: float) -> float:
        return max(self.slippage_bps * 1e-4 * ref_price, self.tick_size) * self.slippage_mult

    def _apply_funding_up_to(self, up_to_ms: int, ref_price: float, inclusive: bool = True) -> None:
        n_f = len(self.funding_times_ms)
        while self.f_ptr < n_f:
            ft = int(self.funding_times_ms[self.f_ptr])
            if (ft > up_to_ms) if inclusive else (ft >= up_to_ms):
                break
            if self.pos_side != 0 and ft > self.entry_time_ms:
                fr = float(self.funding_rates[self.f_ptr])
                notional = self.qty * ref_price
                paid = notional * fr if self.pos_side == 1 else -notional * fr
                self.cash -= paid
                self.pos_funding_paid += paid
            self.f_ptr += 1

    def _close_partial(self, exit_bar: int, exit_time_ms: int, exit_price: float, close_qty: float, reason: str) -> None:
        if close_qty <= 0.0 or self.qty <= 0.0:
            return
        if close_qty >= self.qty - EPS:
            self._close_position(exit_bar, exit_time_ms, exit_price, reason)
            return
        frac = close_qty / self.qty
        part_entry_fee = self.entry_fee * frac
        part_funding = self.pos_funding_paid * frac
        exit_fee = close_qty * exit_price * self.taker_fee_rate
        self.cash -= exit_fee
        gross = (exit_price - self.entry_price) * close_qty if self.pos_side == 1 else (self.entry_price - exit_price) * close_qty
        self.cash += gross
        net = gross - part_entry_fee - exit_fee - part_funding
        self.trades.append(
            ClosedTrade(
                side="Long" if self.pos_side == 1 else "Short",
                entry_bar=self.entry_bar,
                exit_bar=exit_bar,
                entry_time_ms=self.entry_time_ms,
                exit_time_ms=exit_time_ms,
                entry_price=self.entry_price,
                exit_price=exit_price,
                qty=close_qty,
                fees_usd=part_entry_fee + exit_fee,
                funding_paid_usd=part_funding,
                gross_pnl_usd=gross,
                net_pnl_usd=net,
                exit_reason=reason,
                sl_price=self.active_sl,
                tp_price=exit_price,
                entry_stop_price=self.entry_stop_price_active,
            )
        )
        self.qty -= close_qty
        self.entry_fee -= part_entry_fee
        self.pos_funding_paid -= part_funding

    def _close_position(self, exit_bar: int, exit_time_ms: int, exit_price: float, reason: str) -> None:
        exit_fee = self.qty * exit_price * self.taker_fee_rate
        self.cash -= exit_fee
        gross = (exit_price - self.entry_price) * self.qty if self.pos_side == 1 else (self.entry_price - exit_price) * self.qty
        # Return entry principal + realized PnL relative to cash tracking:
        # Note cash was charged entry_fee, funding_paid, exit_fee. Adding gross brings cash to exact equity!
        self.cash += gross
        net = gross - self.entry_fee - exit_fee - self.pos_funding_paid
        self.trades.append(
            ClosedTrade(
                side="Long" if self.pos_side == 1 else "Short",
                entry_bar=self.entry_bar,
                exit_bar=exit_bar,
                entry_time_ms=self.entry_time_ms,
                exit_time_ms=exit_time_ms,
                entry_price=self.entry_price,
                exit_price=exit_price,
                qty=self.qty,
                fees_usd=self.entry_fee + exit_fee,
                funding_paid_usd=self.pos_funding_paid,
                gross_pnl_usd=gross,
                net_pnl_usd=net,
                exit_reason=reason,
                sl_price=self.active_sl,
                tp_price=self.active_tp,
                entry_stop_price=self.entry_stop_price_active,
            )
        )
        self.pos_side = 0
        self.qty = 0.0
        self.active_sl = None
        self.active_tp = None
        self.active_tp1 = None
        self.tp1_hit = False
        self.tp1_fraction = 0.5
        self.entry_stop_price_active = None
        self.exit_orders_active = False

    def step_bar(
        self,
        open_time_ms: int,
        close_time_ms: int,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: float,
        warmup_only: bool = False,
    ) -> None:
        """Process one closed candle chronologically."""
        self.bar_idx += 1

        if warmup_only:
            self._apply_funding_up_to(close_time_ms, close_px, inclusive=True)
            if hasattr(self.strategy, "set_bar_context"):
                self.strategy.set_bar_context(open_time_ms, self.tick_size)
            self.strategy.on_bar(open_px, high_px, low_px, close_px, volume, 0)
            return

        # Advance past any funding before bar open
        self._apply_funding_up_to(open_time_ms, open_px, inclusive=False)

        # 1. Execute queued opposite-signal / close-cross market close at bar open
        if self.pos_side != 0 and self.queued_close_reason is not None:
            slip = self._slip(open_px)
            exit_px = max(EPS, open_px - slip) if self.pos_side == 1 else open_px + slip
            self._close_position(self.bar_idx, open_time_ms, exit_px, self.queued_close_reason)
            self.queued_close_reason = None

        # 2. Execute queued market or pending stop entry (1x notional of equity, no leverage)
        if self.pos_side == 0 and self.queued_entry is not None:
            side_str, stop_px, sl_px, tp_px, exit_imm, ttl, tp1_rr, tp2_rr, tp1_frac, req_pos_risk = self.queued_entry
            self.queued_entry = None
            triggered = False
            ref_px = open_px
            if stop_px is None:
                triggered = True
            elif side_str == "Long" and high_px >= stop_px:
                triggered = True
                ref_px = max(open_px, stop_px)
            elif side_str == "Short" and low_px <= stop_px:
                triggered = True
                ref_px = min(open_px, stop_px)

            if triggered and self.cash > 0.0 and ref_px > 0.0:
                slip = self._slip(ref_px)
                fill_px = ref_px + slip if side_str == "Long" else max(EPS, ref_px - slip)
                valid_entry = True
                tp1_px = None
                tp2_px = tp_px
                if tp1_rr is not None or req_pos_risk:
                    risk = (fill_px - sl_px) if (side_str == "Long" and sl_px is not None) else ((sl_px - fill_px) if sl_px is not None else 0.0)
                    if req_pos_risk and risk <= 0.0:
                        valid_entry = False
                    elif risk > 0.0 and tp1_rr is not None and tp2_rr is not None:
                        if side_str == "Long":
                            tp1_px = fill_px + tp1_rr * risk
                            tp2_px = fill_px + tp2_rr * risk
                        else:
                            tp1_px = max(EPS, fill_px - tp1_rr * risk)
                            tp2_px = max(EPS, fill_px - tp2_rr * risk)
                if valid_entry:
                    qty = self.cash / fill_px  # 1x notional of equity
                    ent_fee = qty * fill_px * self.taker_fee_rate
                    self.cash -= ent_fee
                    self.pos_side = 1 if side_str == "Long" else -1
                    self.entry_bar = self.bar_idx
                    self.entry_time_ms = open_time_ms
                    self.entry_price = fill_px
                    self.qty = qty
                    self.entry_fee = ent_fee
                    self.pos_funding_paid = 0.0
                    self.active_sl = sl_px
                    self.active_tp = tp2_px
                    self.active_tp1 = tp1_px
                    self.tp1_hit = False
                    self.tp1_fraction = tp1_frac
                    self.entry_stop_price_active = stop_px
                    self.exit_orders_active = exit_imm
            elif not triggered and stop_px is not None:
                ttl -= 1
                if ttl > 0:
                    self.queued_entry = (side_str, stop_px, sl_px, tp_px, exit_imm, ttl, tp1_rr, tp2_rr, tp1_frac, req_pos_risk)

        # 3. Check active SL/TP intrabar (conservative: SL wins ties!)
        best_eq = self.cash
        worst_eq = self.cash
        if self.pos_side != 0:
            self.bars_in_position += 1
            if self.pos_side == 1:
                best_eq = self.cash + (high_px - self.entry_price) * self.qty
                worst_eq = self.cash + (low_px - self.entry_price) * self.qty
            else:
                best_eq = self.cash + (self.entry_price - low_px) * self.qty
                worst_eq = self.cash + (self.entry_price - high_px) * self.qty

            if self.exit_orders_active and (self.active_sl is not None or self.active_tp is not None or self.active_tp1 is not None):
                exited = False
                exit_px = 0.0
                reason = ""
                check_open_gap = not (self.entry_bar == self.bar_idx and self.entry_stop_price_active is not None)
                if self.pos_side == 1:
                    if check_open_gap and self.active_sl is not None and open_px <= self.active_sl:
                        exit_px = max(EPS, open_px - self._slip(open_px))
                        reason = "Stop Loss"
                        exited = True
                    elif self.active_sl is not None and low_px <= self.active_sl:
                        exit_px = max(EPS, self.active_sl - self._slip(self.active_sl))
                        reason = "Stop Loss"
                        exited = True
                    else:
                        if not self.tp1_hit and self.active_tp1 is not None:
                            if check_open_gap and open_px >= self.active_tp1:
                                self._close_partial(self.bar_idx, close_time_ms, open_px, self.qty * self.tp1_fraction, "Take Profit 1 (1:1)")
                                self.tp1_hit = True
                                self.active_tp1 = None
                            elif high_px >= self.active_tp1:
                                self._close_partial(self.bar_idx, close_time_ms, self.active_tp1, self.qty * self.tp1_fraction, "Take Profit 1 (1:1)")
                                self.tp1_hit = True
                                self.active_tp1 = None
                        if self.pos_side != 0 and self.active_tp is not None:
                            if check_open_gap and open_px >= self.active_tp:
                                exit_px = open_px
                                reason = "Take Profit 2 (1:2)" if self.tp1_hit else "Take Profit"
                                exited = True
                            elif high_px >= self.active_tp:
                                exit_px = self.active_tp
                                reason = "Take Profit 2 (1:2)" if self.tp1_hit else "Take Profit"
                                exited = True
                else:
                    if check_open_gap and self.active_sl is not None and open_px >= self.active_sl:
                        exit_px = open_px + self._slip(open_px)
                        reason = "Stop Loss"
                        exited = True
                    elif self.active_sl is not None and high_px >= self.active_sl:
                        exit_px = self.active_sl + self._slip(self.active_sl)
                        reason = "Stop Loss"
                        exited = True
                    else:
                        if not self.tp1_hit and self.active_tp1 is not None:
                            if check_open_gap and open_px <= self.active_tp1:
                                self._close_partial(self.bar_idx, close_time_ms, open_px, self.qty * self.tp1_fraction, "Take Profit 1 (1:1)")
                                self.tp1_hit = True
                                self.active_tp1 = None
                            elif low_px <= self.active_tp1:
                                self._close_partial(self.bar_idx, close_time_ms, self.active_tp1, self.qty * self.tp1_fraction, "Take Profit 1 (1:1)")
                                self.tp1_hit = True
                                self.active_tp1 = None
                        if self.pos_side != 0 and self.active_tp is not None:
                            if check_open_gap and open_px <= self.active_tp:
                                exit_px = open_px
                                reason = "Take Profit 2 (1:2)" if self.tp1_hit else "Take Profit"
                                exited = True
                            elif low_px <= self.active_tp:
                                exit_px = self.active_tp
                                reason = "Take Profit 2 (1:2)" if self.tp1_hit else "Take Profit"
                                exited = True

                if exited:
                    self._close_position(self.bar_idx, close_time_ms, exit_px, reason)
                    best_eq = max(best_eq, self.cash) if reason == "Stop Loss" else self.cash
                    worst_eq = min(worst_eq, self.cash)

        # 4. Apply any funding events occurring within (open_time_ms, close_time_ms]
        self._apply_funding_up_to(close_time_ms, close_px, inclusive=True)

        # 5. Record close & intrabar equity
        if self.pos_side == 0:
            eq_c = self.cash
            best_eq = max(best_eq, eq_c)
            worst_eq = min(worst_eq, eq_c)
        elif self.pos_side == 1:
            eq_c = self.cash + (close_px - self.entry_price) * self.qty
        else:
            eq_c = self.cash + (self.entry_price - close_px) * self.qty

        self.equity_close.append(eq_c)
        self.equity_high.append(best_eq)
        self.equity_low.append(worst_eq)
        self.bar_times_ms.append(open_time_ms)

        # 6. Evaluate strategy on bar close (fills on next bar open / pending stop!)
        if hasattr(self.strategy, "set_bar_context"):
            self.strategy.set_bar_context(open_time_ms, self.tick_size)
        sig = self.strategy.on_bar(open_px, high_px, low_px, close_px, volume, self.pos_side)
        if sig.cancel_pending:
            self.queued_entry = None
        if self.pos_side == 0 and sig.entry_side is not None and not sig.cancel_pending:
            if sig.entry_stop_price is not None or (sig.sl_price is not None and (sig.tp_price is not None or sig.tp1_rr is not None)):
                self.queued_entry = (
                    sig.entry_side,
                    sig.entry_stop_price,
                    sig.sl_price,
                    sig.tp_price,
                    sig.exit_active_on_entry_bar,
                    max(1, sig.entry_cancel_bars),
                    sig.tp1_rr,
                    sig.tp2_rr,
                    sig.tp1_fraction,
                    sig.require_positive_risk,
                )
        elif self.pos_side == 1:
            if sig.sl_price is not None:
                self.active_sl = sig.sl_price if self.active_sl is None else max(self.active_sl, sig.sl_price)
            if sig.opp_close_long:
                self.queued_close_reason = sig.close_reason or "Opposite Bearish Signal"
                self.exit_orders_active = False
            else:
                self.exit_orders_active = True
        elif self.pos_side == -1:
            if sig.sl_price is not None:
                self.active_sl = sig.sl_price if self.active_sl is None else min(self.active_sl, sig.sl_price)
            if sig.opp_close_short:
                self.queued_close_reason = sig.close_reason or "Opposite Bullish Signal"
                self.exit_orders_active = False
            else:
                self.exit_orders_active = True


def compute_combo_metrics(
    strategy_id: str,
    symbol: str,
    timeframe: str,
    sim: LiveSimulator,
) -> dict:
    """Compute all Stage 1 / Stage 4 quantitative metrics from a finished LiveSimulator."""
    trades = sim.trades
    eq_c = np.asarray(sim.equity_close, dtype=np.float64)
    eq_h = np.asarray(sim.equity_high, dtype=np.float64)
    eq_l = np.asarray(sim.equity_low, dtype=np.float64)
    ot = np.asarray(sim.bar_times_ms, dtype=np.int64)
    n_bars = len(eq_c)

    # Intrabar max drawdown
    peak_i = np.maximum.accumulate(np.maximum(eq_c, eq_h))
    trough_i = np.minimum(eq_c, eq_l)
    dd_pct_arr = np.where(peak_i > 0, ((trough_i - peak_i) / peak_i) * 100.0, 0.0)
    max_dd_pct = float(dd_pct_arr.min()) if n_bars else 0.0

    # Daily equity Sharpe (annualized sqrt(365) for 24/7 crypto)
    if n_bars > 2:
        eq_s = pd.Series(eq_c, index=pd.to_datetime(ot, unit="ms", utc=True))
        daily_eq = eq_s.resample("1D").last().dropna()
        daily_ret = daily_eq.pct_change().dropna()
        std = float(daily_ret.std())
        sharpe = float((daily_ret.mean() / std) * math.sqrt(365.0)) if std > 0 else 0.0
    else:
        sharpe = 0.0

    wins = [t for t in trades if t.net_pnl_usd > 0]
    losses = [t for t in trades if t.net_pnl_usd <= 0]
    gp = sum(t.net_pnl_usd for t in wins)
    gl = sum(t.net_pnl_usd for t in losses)
    net_closed = sum(t.net_pnl_usd for t in trades)
    pf = gp / abs(gl) if gl < 0 else (999.0 if gp > 0 else 0.0)

    avg_win = gp / len(wins) if wins else 0.0
    avg_loss = gl / len(losses) if losses else 0.0
    avg_win_avg_loss = abs(avg_win / avg_loss) if avg_loss < 0 else (999.0 if avg_win > 0 else 0.0)

    total_fees = sum(t.fees_usd for t in trades)
    total_funding = sum(t.funding_paid_usd for t in trades)
    gross_before_costs = sum(max(0.0, t.gross_pnl_usd) for t in trades)
    fee_drag_pct = (100.0 * total_fees / gross_before_costs) if gross_before_costs > 0 else 0.0

    long_pnl = sum(t.net_pnl_usd for t in trades if t.side == "Long")
    short_pnl = sum(t.net_pnl_usd for t in trades if t.side == "Short")

    # Top-5 winning trades removed
    sorted_wins = sorted((t.net_pnl_usd for t in trades if t.net_pnl_usd > 0), reverse=True)
    top5_sum = sum(sorted_wins[:5])
    pnl_ex_top5 = net_closed - top5_sum

    # Per-year PnL breakdown (based on trade exit year)
    per_year: dict[int, float] = {}
    if n_bars:
        for yr in sorted(set(pd.to_datetime(ot, unit="ms", utc=True).year)):
            per_year[int(yr)] = 0.0
    for t in trades:
        yr = int(pd.Timestamp(t.exit_time_ms, unit="ms", tz="UTC").year)
        per_year[yr] = round(per_year.get(yr, 0.0) + t.net_pnl_usd, 2)

    pct_pos_years = (
        sum(1 for v in per_year.values() if v > 0) / len(per_year)
        if per_year
        else 0.0
    )

    net_ret_pct = (net_closed / sim.initial_capital) * 100.0
    ret_over_dd = (net_ret_pct / abs(max_dd_pct)) if max_dd_pct < 0 else (999.0 if net_ret_pct > 0 else 0.0)
    exposure_pct = (100.0 * sim.bars_in_position / n_bars) if n_bars else 0.0

    return {
        "strategy": strategy_id,
        "symbol": symbol,
        "timeframe": timeframe,
        "bars": n_bars,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100.0 * len(wins) / len(trades), 2) if trades else 0.0,
        "net_profit_usd": round(net_closed, 2),
        "net_return_pct": round(net_ret_pct, 2),
        "gross_profit_usd": round(gp, 2),
        "gross_loss_usd": round(gl, 2),
        "profit_factor": round(pf, 4),
        "avg_win_usd": round(avg_win, 2),
        "avg_loss_usd": round(avg_loss, 2),
        "avg_win_avg_loss": round(avg_win_avg_loss, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "return_over_maxdd": round(ret_over_dd, 3),
        "sharpe": round(sharpe, 3),
        "exposure_pct": round(exposure_pct, 2),
        "long_pnl_usd": round(long_pnl, 2),
        "short_pnl_usd": round(short_pnl, 2),
        "fees_usd": round(total_fees, 2),
        "fee_drag_pct_gross_profit": round(fee_drag_pct, 2),
        "funding_paid_usd": round(total_funding, 2),
        "pnl_ex_top5_usd": round(pnl_ex_top5, 2),
        "pct_positive_years": round(pct_pos_years, 4),
        "per_year_pnl": per_year,
    }


def run_backtest_df(
    strategy_id: str,
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    tick_size: float,
    slippage_bps: float,
    taker_fee_rate: float = 0.00045,
    initial_capital: float = 10_000.0,
    slippage_mult: float = 1.0,
    funding_times_ms: np.ndarray | None = None,
    funding_rates: np.ndarray | None = None,
    warmup_bars: int = 0,
) -> tuple[dict, LiveSimulator]:
    """Run one (strategy, symbol, timeframe) backtest on DataFrame."""
    ot = ((df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    ct = ((df["close_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    sim = LiveSimulator(
        strategy=make_strategy(strategy_id),
        tick_size=tick_size,
        slippage_bps=slippage_bps,
        taker_fee_rate=taker_fee_rate,
        initial_capital=initial_capital,
        slippage_mult=slippage_mult,
        funding_times_ms=funding_times_ms,
        funding_rates=funding_rates,
    )
    n = len(c)
    for i in range(n):
        sim.step_bar(int(ot[i]), int(ct[i]), float(o[i]), float(h[i]), float(l[i]), float(c[i]), float(v[i]), warmup_only=(i < warmup_bars))

    metrics = compute_combo_metrics(strategy_id, symbol, timeframe, sim)
    return metrics, sim
