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


class ForceIndexStreamer:
    """Exact incremental Pine Script v5 'Force Index Divergence Reversal'."""

    def __init__(self) -> None:
        self.sma_period = 50
        self.fi_period = 13
        self.pivot_left = 5
        self.pivot_right = 3
        self.min_bar_dist = 5
        self.max_bar_dist = 60
        self.max_wait_bars = 20
        self.sl_buffer_pct = 0.15
        self.rr_ratio = 2.0
        self.exit_on_opp_div = True
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        self.prev_close: float | None = None
        self.close_win: deque[float] = deque(maxlen=self.sma_period)
        self.close_sum = 0.0
        self.fi_win: deque[float] = deque(maxlen=self.fi_period)
        self.fi_sum = 0.0

        win_len = self.pivot_left + 1 + self.pivot_right
        self.low_win: deque[float] = deque(maxlen=win_len)
        self.high_win: deque[float] = deque(maxlen=win_len)
        self.fi_sma_win: deque[float] = deque(maxlen=win_len)

        self.prev_low_price: float | None = None
        self.prev_low_fi: float | None = None
        self.prev_low_bar: int | None = None

        self.prev_high_price: float | None = None
        self.prev_high_fi: float | None = None
        self.prev_high_bar: int | None = None

        self.bull_div_pending = False
        self.bull_div_pivot_low = 0.0
        self.bull_wait_counter = 0

        self.bear_div_pending = False
        self.bear_div_pivot_high = 0.0
        self.bear_wait_counter = 0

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

        # SMA(50)
        if len(self.close_win) == self.sma_period:
            self.close_sum -= self.close_win[0]
        self.close_win.append(close_px)
        self.close_sum += close_px
        sma_val = (
            self.close_sum / self.sma_period
            if len(self.close_win) == self.sma_period
            else math.nan
        )

        # Force Index SMA(13)
        fi_sma = math.nan
        if self.prev_close is not None:
            raw_fi = (close_px - self.prev_close) * volume
            if len(self.fi_win) == self.fi_period:
                self.fi_sum -= self.fi_win[0]
            self.fi_win.append(raw_fi)
            self.fi_sum += raw_fi
            if len(self.fi_win) == self.fi_period:
                fi_sma = self.fi_sum / self.fi_period
        self.prev_close = close_px

        self.low_win.append(low_px)
        self.high_win.append(high_px)
        self.fi_sma_win.append(fi_sma)

        new_bull_div = False
        new_bear_div = False

        # Confirmed pivots acting strictly on bar_idx (pivot_right bars after pivot center)
        req_len = self.pivot_left + 1 + self.pivot_right
        if len(self.low_win) == req_len:
            c_idx = self.pivot_left
            c_low = self.low_win[c_idx]
            is_pl = True
            for j in range(req_len):
                if j != c_idx and c_low >= self.low_win[j]:
                    is_pl = False
                    break
            if is_pl:
                c_fi = self.fi_sma_win[c_idx]
                c_bar = self.bar_idx - self.pivot_right
                if (
                    self.prev_low_price is not None
                    and self.prev_low_fi is not None
                    and not math.isnan(c_fi)
                    and not math.isnan(self.prev_low_fi)
                ):
                    bar_dist = c_bar - self.prev_low_bar
                    if (
                        self.min_bar_dist <= bar_dist <= self.max_bar_dist
                        and c_low < self.prev_low_price
                        and c_fi > self.prev_low_fi
                    ):
                        self.bull_div_pending = True
                        self.bull_div_pivot_low = c_low
                        self.bull_wait_counter = self.max_wait_bars
                        new_bull_div = True
                self.prev_low_price = c_low
                self.prev_low_fi = c_fi
                self.prev_low_bar = c_bar

            c_high = self.high_win[c_idx]
            is_ph = True
            for j in range(req_len):
                if j != c_idx and c_high <= self.high_win[j]:
                    is_ph = False
                    break
            if is_ph:
                c_fi = self.fi_sma_win[c_idx]
                c_bar = self.bar_idx - self.pivot_right
                if (
                    self.prev_high_price is not None
                    and self.prev_high_fi is not None
                    and not math.isnan(c_fi)
                    and not math.isnan(self.prev_high_fi)
                ):
                    bar_dist = c_bar - self.prev_high_bar
                    if (
                        self.min_bar_dist <= bar_dist <= self.max_bar_dist
                        and c_high > self.prev_high_price
                        and c_fi < self.prev_high_fi
                    ):
                        self.bear_div_pending = True
                        self.bear_div_pivot_high = c_high
                        self.bear_wait_counter = self.max_wait_bars
                        new_bear_div = True
                self.prev_high_price = c_high
                self.prev_high_fi = c_fi
                self.prev_high_bar = c_bar

        long_confirm = (
            self.bull_div_pending
            and not math.isnan(sma_val)
            and close_px > sma_val
            and close_px > open_px
        )
        short_confirm = (
            self.bear_div_pending
            and not math.isnan(sma_val)
            and close_px < sma_val
            and close_px < open_px
        )

        sig = BarSignal(
            opp_close_long=(self.exit_on_opp_div and new_bear_div),
            opp_close_short=(self.exit_on_opp_div and new_bull_div),
            # Pine Force Index places strategy.exit inside `if strategy.position_size > 0`
            # so SL/TP takes effect one bar after entry bar (from i+2).
            exit_active_on_entry_bar=False,
        )

        if long_confirm and position_side == 0:
            sl_px = self.bull_div_pivot_low * (1.0 - self.sl_buffer_pct / 100.0)
            risk_dist = close_px - sl_px
            if risk_dist > 0.0:
                sig.entry_side = "Long"
                sig.sl_price = sl_px
                sig.tp_price = close_px + risk_dist * self.rr_ratio
            self.bull_div_pending = False

        if short_confirm and position_side == 0:
            sl_px = self.bear_div_pivot_high * (1.0 + self.sl_buffer_pct / 100.0)
            risk_dist = sl_px - close_px
            if risk_dist > 0.0:
                sig.entry_side = "Short"
                sig.sl_price = sl_px
                sig.tp_price = close_px - risk_dist * self.rr_ratio
            self.bear_div_pending = False

        if self.bull_div_pending:
            self.bull_wait_counter -= 1
            if self.bull_wait_counter <= 0 or low_px < self.bull_div_pivot_low:
                self.bull_div_pending = False

        if self.bear_div_pending:
            self.bear_wait_counter -= 1
            if self.bear_wait_counter <= 0 or high_px > self.bear_div_pivot_high:
                self.bear_div_pending = False

        return sig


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


class PVOMACDStreamer:
    """Exact incremental Pine Script v5 'PVO-MACD Strategy'."""

    def __init__(self) -> None:
        self.pvo_fast = 12
        self.pvo_slow = 26
        self.pvo_sig = 9
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_sig = 9
        self.sync_bars = 2
        self.swing_len = 10
        self.sl_buffer_pct = 0.15
        self.rr_ratio = 2.0
        self.exit_on_opp = True
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        self.ema_vf = _PineEMA(self.pvo_fast)
        self.ema_vs = _PineEMA(self.pvo_slow)
        self.ema_pvo_sig = _PineEMA(self.pvo_sig)
        self.ema_mf = _PineEMA(self.macd_fast)
        self.ema_ms = _PineEMA(self.macd_slow)
        self.ema_macd_sig = _PineEMA(self.macd_sig)

        self.prev_pvo = math.nan
        self.prev_pvo_sig = math.nan
        self.prev_macd = math.nan
        self.prev_macd_sig = math.nan

        self.last_pvo_up = -1
        self.last_pvo_dn = -1
        self.last_macd_up = -1
        self.last_macd_dn = -1

        self.low_win: deque[float] = deque(maxlen=self.swing_len)
        self.high_win: deque[float] = deque(maxlen=self.swing_len)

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
        self.low_win.append(low_px)
        self.high_win.append(high_px)

        vf = self.ema_vf.update(volume)
        vs = self.ema_vs.update(volume)
        pvo = ((vf - vs) / vs) * 100.0 if (not math.isnan(vf) and not math.isnan(vs) and vs != 0.0) else (0.0 if (not math.isnan(vf) and not math.isnan(vs)) else math.nan)
        pvo_sig = self.ema_pvo_sig.update(pvo)

        mf = self.ema_mf.update(close_px)
        ms = self.ema_ms.update(close_px)
        macd = (mf - ms) if (not math.isnan(mf) and not math.isnan(ms)) else math.nan
        macd_sig = self.ema_macd_sig.update(macd)

        pvo_up = False
        pvo_dn = False
        if not (math.isnan(pvo) or math.isnan(pvo_sig) or math.isnan(self.prev_pvo) or math.isnan(self.prev_pvo_sig)):
            pvo_up = pvo > pvo_sig and self.prev_pvo <= self.prev_pvo_sig
            pvo_dn = pvo < pvo_sig and self.prev_pvo >= self.prev_pvo_sig

        macd_up = False
        macd_dn = False
        if not (math.isnan(macd) or math.isnan(macd_sig) or math.isnan(self.prev_macd) or math.isnan(self.prev_macd_sig)):
            macd_up = macd > macd_sig and self.prev_macd <= self.prev_macd_sig
            macd_dn = macd < macd_sig and self.prev_macd >= self.prev_macd_sig

        self.prev_pvo = pvo
        self.prev_pvo_sig = pvo_sig
        self.prev_macd = macd
        self.prev_macd_sig = macd_sig

        if pvo_up:
            self.last_pvo_up = self.bar_idx
        if pvo_dn:
            self.last_pvo_dn = self.bar_idx
        if macd_up:
            self.last_macd_up = self.bar_idx
        if macd_dn:
            self.last_macd_dn = self.bar_idx

        bs_pvo_up = (self.bar_idx - self.last_pvo_up) if self.last_pvo_up >= 0 else -1
        bs_macd_up = (self.bar_idx - self.last_macd_up) if self.last_macd_up >= 0 else -1
        bs_pvo_dn = (self.bar_idx - self.last_pvo_dn) if self.last_pvo_dn >= 0 else -1
        bs_macd_dn = (self.bar_idx - self.last_macd_dn) if self.last_macd_dn >= 0 else -1

        buy_cond = (
            (pvo_up or macd_up)
            and bs_pvo_up >= 0
            and bs_macd_up >= 0
            and bs_pvo_up <= self.sync_bars
            and bs_macd_up <= self.sync_bars
            and not math.isnan(pvo)
            and not math.isnan(pvo_sig)
            and not math.isnan(macd)
            and not math.isnan(macd_sig)
            and pvo > pvo_sig
            and macd > macd_sig
        )
        sell_cond = (
            (pvo_dn or macd_dn)
            and bs_pvo_dn >= 0
            and bs_macd_dn >= 0
            and bs_pvo_dn <= self.sync_bars
            and bs_macd_dn <= self.sync_bars
            and not math.isnan(pvo)
            and not math.isnan(pvo_sig)
            and not math.isnan(macd)
            and not math.isnan(macd_sig)
            and pvo < pvo_sig
            and macd < macd_sig
        )

        sig = BarSignal(
            opp_close_long=(self.exit_on_opp and sell_cond),
            opp_close_short=(self.exit_on_opp and buy_cond),
            exit_active_on_entry_bar=True,
        )

        if position_side == 0 and len(self.low_win) == self.swing_len:
            if buy_cond:
                sl_px = min(self.low_win) * (1.0 - self.sl_buffer_pct / 100.0)
                risk_dist = close_px - sl_px
                if risk_dist > 0.0:
                    sig.entry_side = "Long"
                    sig.sl_price = sl_px
                    sig.tp_price = close_px + risk_dist * self.rr_ratio
            elif sell_cond:
                sl_px = max(self.high_win) * (1.0 + self.sl_buffer_pct / 100.0)
                risk_dist = sl_px - close_px
                if risk_dist > 0.0:
                    sig.entry_side = "Short"
                    sig.sl_price = sl_px
                    sig.tp_price = close_px - risk_dist * self.rr_ratio

        return sig


class VODivergenceStreamer:
    """Exact incremental Pine Script v5 'VO Divergence Strategy'."""

    def __init__(self) -> None:
        self.vo_fast_len = 5
        self.vo_slow_len = 10
        self.vo_mode = "Percentage"
        self.pivot_left = 5
        self.pivot_right = 3
        self.min_bar_dist = 5
        self.max_bar_dist = 60
        self.confirm_window = 15
        self.sr_lookback = 15
        self.swing_len = 10
        self.sl_buffer_pct = 0.15
        self.rr_ratio = 2.0
        self.exit_on_opp_div = True
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        self.ema_vf = _PineEMA(self.vo_fast_len)
        self.ema_vs = _PineEMA(self.vo_slow_len)

        win_len = self.pivot_left + 1 + self.pivot_right
        self.low_win: deque[float] = deque(maxlen=win_len)
        self.high_win: deque[float] = deque(maxlen=win_len)
        self.vo_win: deque[float] = deque(maxlen=win_len)

        self.sr_low_win: deque[float] = deque(maxlen=self.sr_lookback)
        self.sr_high_win: deque[float] = deque(maxlen=self.sr_lookback)
        self.swing_low_win: deque[float] = deque(maxlen=self.swing_len)
        self.swing_high_win: deque[float] = deque(maxlen=self.swing_len)

        self.prev_low_price: float | None = None
        self.prev_low_vo: float | None = None
        self.prev_low_bar: int | None = None

        self.prev_high_price: float | None = None
        self.prev_high_vo: float | None = None
        self.prev_high_bar: int | None = None

        self.bull_div_pending = False
        self.bull_div_pivot_low = 0.0
        self.bull_key_res = 0.0
        self.bull_wait_counter = 0

        self.bear_div_pending = False
        self.bear_div_pivot_high = 0.0
        self.bear_key_sup = 0.0
        self.bear_wait_counter = 0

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

        vf = self.ema_vf.update(volume)
        vs = self.ema_vs.update(volume)
        if math.isnan(vf) or math.isnan(vs):
            vo_val = math.nan
        elif self.vo_mode == "Percentage":
            vo_val = ((vf - vs) / vs) * 100.0 if vs != 0.0 else 0.0
        else:
            vo_val = vf - vs

        self.low_win.append(low_px)
        self.high_win.append(high_px)
        self.vo_win.append(vo_val)
        self.sr_low_win.append(low_px)
        self.sr_high_win.append(high_px)
        self.swing_low_win.append(low_px)
        self.swing_high_win.append(high_px)

        new_bull_div = False
        new_bear_div = False

        req_len = self.pivot_left + 1 + self.pivot_right
        if len(self.low_win) == req_len:
            c_idx = self.pivot_left

            c_low = self.low_win[c_idx]
            is_pl = True
            for j in range(req_len):
                if j != c_idx and c_low >= self.low_win[j]:
                    is_pl = False
                    break
            if is_pl:
                c_vo = self.vo_win[c_idx]
                c_bar = self.bar_idx - self.pivot_right
                if (
                    self.prev_low_price is not None
                    and self.prev_low_vo is not None
                    and not math.isnan(c_vo)
                    and not math.isnan(self.prev_low_vo)
                ):
                    bar_dist = c_bar - self.prev_low_bar
                    if (
                        self.min_bar_dist <= bar_dist <= self.max_bar_dist
                        and c_low < self.prev_low_price
                        and c_vo > self.prev_low_vo
                    ):
                        self.bull_div_pending = True
                        self.bull_div_pivot_low = c_low
                        self.bull_key_res = max(self.sr_high_win)
                        self.bull_wait_counter = self.confirm_window
                        new_bull_div = True
                self.prev_low_price = c_low
                self.prev_low_vo = c_vo
                self.prev_low_bar = c_bar

            c_high = self.high_win[c_idx]
            is_ph = True
            for j in range(req_len):
                if j != c_idx and c_high <= self.high_win[j]:
                    is_ph = False
                    break
            if is_ph:
                c_vo = self.vo_win[c_idx]
                c_bar = self.bar_idx - self.pivot_right
                if (
                    self.prev_high_price is not None
                    and self.prev_high_vo is not None
                    and not math.isnan(c_vo)
                    and not math.isnan(self.prev_high_vo)
                ):
                    bar_dist = c_bar - self.prev_high_bar
                    if (
                        self.min_bar_dist <= bar_dist <= self.max_bar_dist
                        and c_high > self.prev_high_price
                        and c_vo < self.prev_high_vo
                    ):
                        self.bear_div_pending = True
                        self.bear_div_pivot_high = c_high
                        self.bear_key_sup = min(self.sr_low_win)
                        self.bear_wait_counter = self.confirm_window
                        new_bear_div = True
                self.prev_high_price = c_high
                self.prev_high_vo = c_vo
                self.prev_high_bar = c_bar

        recent_swing_low = min(self.swing_low_win)
        recent_swing_high = max(self.swing_high_win)

        buy_cond = self.bull_div_pending and close_px > self.bull_key_res and close_px > open_px
        sell_cond = self.bear_div_pending and close_px < self.bear_key_sup and close_px < open_px

        sig = BarSignal(
            opp_close_long=(self.exit_on_opp_div and new_bear_div),
            opp_close_short=(self.exit_on_opp_div and new_bull_div),
            exit_active_on_entry_bar=True,
        )

        if buy_cond and position_side == 0:
            sl_px = min(recent_swing_low, self.bull_div_pivot_low) * (1.0 - self.sl_buffer_pct / 100.0)
            risk_dist = close_px - sl_px
            if risk_dist > 0.0:
                sig.entry_side = "Long"
                sig.sl_price = sl_px
                sig.tp_price = close_px + risk_dist * self.rr_ratio
            self.bull_div_pending = False

        if sell_cond and position_side == 0:
            sl_px = max(recent_swing_high, self.bear_div_pivot_high) * (1.0 + self.sl_buffer_pct / 100.0)
            risk_dist = sl_px - close_px
            if risk_dist > 0.0:
                sig.entry_side = "Short"
                sig.sl_price = sl_px
                sig.tp_price = close_px - risk_dist * self.rr_ratio
            self.bear_div_pending = False

        if self.bull_div_pending:
            self.bull_wait_counter -= 1
            if self.bull_wait_counter <= 0 or low_px < self.bull_div_pivot_low:
                self.bull_div_pending = False

        if self.bear_div_pending:
            self.bear_wait_counter -= 1
            if self.bear_wait_counter <= 0 or high_px > self.bear_div_pivot_high:
                self.bear_div_pending = False

        return sig


class VOMACDStreamer:
    """Exact incremental Pine Script v5 'VO-MACD Strategy'."""

    def __init__(self) -> None:
        self.vo_fast_len = 5
        self.vo_slow_len = 10
        self.vo_mode = "Percentage"
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_sig = 9
        self.sync_bars = 2
        self.swing_len = 10
        self.sl_buffer_pct = 0.15
        self.rr_ratio = 2.0
        self.exit_on_opp = True
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        self.ema_vf = _PineEMA(self.vo_fast_len)
        self.ema_vs = _PineEMA(self.vo_slow_len)
        self.ema_mf = _PineEMA(self.macd_fast)
        self.ema_ms = _PineEMA(self.macd_slow)
        self.ema_macd_sig = _PineEMA(self.macd_sig)

        self.prev_vo = math.nan
        self.prev_macd = math.nan
        self.prev_macd_sig = math.nan

        self.last_vo_up = -1
        self.last_vo_dn = -1
        self.last_macd_up = -1
        self.last_macd_dn = -1

        self.low_win: deque[float] = deque(maxlen=self.swing_len)
        self.high_win: deque[float] = deque(maxlen=self.swing_len)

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
        self.low_win.append(low_px)
        self.high_win.append(high_px)

        vf = self.ema_vf.update(volume)
        vs = self.ema_vs.update(volume)
        if math.isnan(vf) or math.isnan(vs):
            vo = math.nan
        elif self.vo_mode == "Percentage":
            vo = ((vf - vs) / vs) * 100.0 if vs != 0.0 else 0.0
        else:
            vo = vf - vs

        mf = self.ema_mf.update(close_px)
        ms = self.ema_ms.update(close_px)
        macd = (mf - ms) if (not math.isnan(mf) and not math.isnan(ms)) else math.nan
        macd_sig = self.ema_macd_sig.update(macd)

        vo_up = False
        vo_dn = False
        if not (math.isnan(vo) or math.isnan(self.prev_vo)):
            vo_up = vo > 0.0 and self.prev_vo <= 0.0
            vo_dn = vo < 0.0 and self.prev_vo >= 0.0

        macd_up = False
        macd_dn = False
        if not (math.isnan(macd) or math.isnan(macd_sig) or math.isnan(self.prev_macd) or math.isnan(self.prev_macd_sig)):
            macd_up = macd > macd_sig and self.prev_macd <= self.prev_macd_sig
            macd_dn = macd < macd_sig and self.prev_macd >= self.prev_macd_sig

        self.prev_vo = vo
        self.prev_macd = macd
        self.prev_macd_sig = macd_sig

        if vo_up:
            self.last_vo_up = self.bar_idx
        if vo_dn:
            self.last_vo_dn = self.bar_idx
        if macd_up:
            self.last_macd_up = self.bar_idx
        if macd_dn:
            self.last_macd_dn = self.bar_idx

        bs_vo_up = (self.bar_idx - self.last_vo_up) if self.last_vo_up >= 0 else -1
        bs_macd_up = (self.bar_idx - self.last_macd_up) if self.last_macd_up >= 0 else -1
        bs_vo_dn = (self.bar_idx - self.last_vo_dn) if self.last_vo_dn >= 0 else -1
        bs_macd_dn = (self.bar_idx - self.last_macd_dn) if self.last_macd_dn >= 0 else -1

        buy_cond = (
            (vo_up or macd_up)
            and bs_vo_up >= 0
            and bs_macd_up >= 0
            and bs_vo_up <= self.sync_bars
            and bs_macd_up <= self.sync_bars
            and not math.isnan(vo)
            and not math.isnan(macd)
            and not math.isnan(macd_sig)
            and vo > 0.0
            and macd > macd_sig
        )
        sell_cond = (
            (vo_dn or macd_dn)
            and bs_vo_dn >= 0
            and bs_macd_dn >= 0
            and bs_vo_dn <= self.sync_bars
            and bs_macd_dn <= self.sync_bars
            and not math.isnan(vo)
            and not math.isnan(macd)
            and not math.isnan(macd_sig)
            and vo < 0.0
            and macd < macd_sig
        )

        sig = BarSignal(
            opp_close_long=(self.exit_on_opp and sell_cond),
            opp_close_short=(self.exit_on_opp and buy_cond),
            exit_active_on_entry_bar=True,
        )

        if position_side == 0 and len(self.low_win) == self.swing_len:
            if buy_cond:
                sl_px = min(self.low_win) * (1.0 - self.sl_buffer_pct / 100.0)
                risk_dist = close_px - sl_px
                if risk_dist > 0.0:
                    sig.entry_side = "Long"
                    sig.sl_price = sl_px
                    sig.tp_price = close_px + risk_dist * self.rr_ratio
            elif sell_cond:
                sl_px = max(self.high_win) * (1.0 + self.sl_buffer_pct / 100.0)
                risk_dist = sl_px - close_px
                if risk_dist > 0.0:
                    sig.entry_side = "Short"
                    sig.sl_price = sl_px
                    sig.tp_price = close_px - risk_dist * self.rr_ratio

        return sig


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


class CommodityCorrPart1Streamer:
    """Exact Pine Script v5 'Commodity Correlation Part 1 (+ 2x ATR, 1:3 R:R)' applied per asset."""

    def __init__(self) -> None:
        self.sr_lookback = 30
        self.min_touches = 2
        self.touch_tol_pct = 0.50
        self.atr_period = 14
        self.atr_mult_sl = 2.0
        self.rr_ratio = 3.0
        self.reset()

    def reset(self) -> None:
        self.bar_idx = -1
        self.prev_close: float | None = None
        self.rma_tr = _PineRMA(self.atr_period)
        self.prior_highs: deque[float] = deque(maxlen=self.sr_lookback)
        self.prior_lows: deque[float] = deque(maxlen=self.sr_lookback)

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

        if self.prev_close is None:
            tr = high_px - low_px
        else:
            tr = max(
                high_px - low_px,
                abs(high_px - self.prev_close),
                abs(low_px - self.prev_close),
            )
        atr_val = self.rma_tr.update(tr)

        sig = BarSignal(exit_active_on_entry_bar=True)

        if (
            self.prev_close is not None
            and len(self.prior_highs) == self.sr_lookback
            and not math.isnan(atr_val)
            and atr_val > 0.0
        ):
            res = max(self.prior_highs)
            sup = min(self.prior_lows)
            height = res - sup
            if height > 0.0:
                if close_px > res and self.prev_close <= res and close_px > open_px:
                    res_tol = res * (self.touch_tol_pct / 100.0)
                    sup_tol = sup * (self.touch_tol_pct / 100.0)
                    res_touches = sum(1 for h in self.prior_highs if abs(h - res) <= res_tol)
                    if res_touches >= self.min_touches:
                        sup_touches = sum(1 for l in self.prior_lows if abs(l - sup) <= sup_tol)
                        if sup_touches >= self.min_touches and position_side == 0:
                            sl_dist = atr_val * self.atr_mult_sl
                            tp_dist = sl_dist * self.rr_ratio
                            sig.entry_side = "Long"
                            sig.sl_price = close_px - sl_dist
                            sig.tp_price = close_px + tp_dist
                elif close_px < sup and self.prev_close >= sup and close_px < open_px:
                    res_tol = res * (self.touch_tol_pct / 100.0)
                    sup_tol = sup * (self.touch_tol_pct / 100.0)
                    res_touches = sum(1 for h in self.prior_highs if abs(h - res) <= res_tol)
                    if res_touches >= self.min_touches:
                        sup_touches = sum(1 for l in self.prior_lows if abs(l - sup) <= sup_tol)
                        if sup_touches >= self.min_touches and position_side == 0:
                            sl_dist = atr_val * self.atr_mult_sl
                            tp_dist = sl_dist * self.rr_ratio
                            sig.entry_side = "Short"
                            sig.sl_price = close_px + sl_dist
                            sig.tp_price = close_px - tp_dist

        self.prior_highs.append(high_px)
        self.prior_lows.append(low_px)
        self.prev_close = close_px
        return sig


def make_strategy(strategy_id: str) -> StrategyStreamer:
    """Factory for supported frozen strategies."""
    if strategy_id == "force_index":
        return ForceIndexStreamer()
    if strategy_id == "pvo_macd":
        return PVOMACDStreamer()
    if strategy_id == "vo_div":
        return VODivergenceStreamer()
    if strategy_id == "vo_macd":
        return VOMACDStreamer()
    if strategy_id == "commodity_corr_p1":
        return CommodityCorrPart1Streamer()
    raise ValueError(f"Unknown strategy_id: {strategy_id}")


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
        self.exit_orders_active = False

        self.queued_entry: tuple[str, float, float, bool] | None = None
        self.queued_close_reason: str | None = None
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
            )
        )
        self.pos_side = 0
        self.qty = 0.0
        self.active_sl = None
        self.active_tp = None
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
            self.strategy.on_bar(open_px, high_px, low_px, close_px, volume, 0)
            return

        # Advance past any funding before bar open
        self._apply_funding_up_to(open_time_ms, open_px, inclusive=False)

        # 1. Execute queued opposite-signal market close at bar open
        if self.pos_side != 0 and self.queued_close_reason is not None:
            slip = self._slip(open_px)
            exit_px = max(EPS, open_px - slip) if self.pos_side == 1 else open_px + slip
            self._close_position(self.bar_idx, open_time_ms, exit_px, self.queued_close_reason)
            self.queued_close_reason = None

        # 2. Execute queued entry at bar open (1x notional of equity, no leverage)
        if self.pos_side == 0 and self.queued_entry is not None:
            side_str, sl_px, tp_px, exit_imm = self.queued_entry
            self.queued_entry = None
            if self.cash > 0.0 and open_px > 0.0:
                slip = self._slip(open_px)
                fill_px = open_px + slip if side_str == "Long" else max(EPS, open_px - slip)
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
                self.active_tp = tp_px
                self.exit_orders_active = exit_imm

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

            if self.exit_orders_active and self.active_sl is not None and self.active_tp is not None:
                exited = False
                exit_px = 0.0
                reason = ""
                if self.pos_side == 1:
                    if open_px <= self.active_sl:
                        exit_px = max(EPS, open_px - self._slip(open_px))
                        reason = "Stop Loss"
                        exited = True
                    elif open_px >= self.active_tp:
                        exit_px = open_px
                        reason = "Take Profit"
                        exited = True
                    elif low_px <= self.active_sl:
                        exit_px = max(EPS, self.active_sl - self._slip(self.active_sl))
                        reason = "Stop Loss"
                        exited = True
                    elif high_px >= self.active_tp:
                        exit_px = self.active_tp
                        reason = "Take Profit"
                        exited = True
                else:
                    if open_px >= self.active_sl:
                        exit_px = open_px + self._slip(open_px)
                        reason = "Stop Loss"
                        exited = True
                    elif open_px <= self.active_tp:
                        exit_px = open_px
                        reason = "Take Profit"
                        exited = True
                    elif high_px >= self.active_sl:
                        exit_px = self.active_sl + self._slip(self.active_sl)
                        reason = "Stop Loss"
                        exited = True
                    elif low_px <= self.active_tp:
                        exit_px = self.active_tp
                        reason = "Take Profit"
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

        # 6. Evaluate strategy on bar close (fills on next bar open!)
        sig = self.strategy.on_bar(open_px, high_px, low_px, close_px, volume, self.pos_side)
        if self.pos_side == 0 and sig.entry_side is not None and sig.sl_price is not None and sig.tp_price is not None:
            self.queued_entry = (sig.entry_side, sig.sl_price, sig.tp_price, sig.exit_active_on_entry_bar)
        elif self.pos_side == 1:
            if sig.opp_close_long:
                self.queued_close_reason = "Opposite Bearish Signal"
                self.exit_orders_active = False
            else:
                self.exit_orders_active = True
        elif self.pos_side == -1:
            if sig.opp_close_short:
                self.queued_close_reason = "Opposite Bullish Signal"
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
