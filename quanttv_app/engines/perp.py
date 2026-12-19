"""Unified perpetual futures simulator (causal next-bar fills, funding, intrabar stop-first SL/TP & liquidation)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quanttv_app.core.formatters import fmt_utc_timestamp
from quanttv_app.engines.costs import CostConfig, compute_perp_cost
from quanttv_app.engines.metrics import (
    EngineRunResult,
    EngineTrade,
    EquityPoint,
    compute_unified_metrics,
)


class PerpSimulator:
    """Strictly causal perpetual futures backtester.

    Signals generated at bar `t` close are executed at bar `t + 1` open (+ slippage).
    Supports single TP or dual TP1/TP2 partial scaling, conservative intrabar stop-first
    resolution, historical funding rate cashflows, and intrabar liquidation checks.
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        leverage: float = 1.0,
        maint_margin_rate: float = 0.005,
        cost_config: CostConfig | None = None,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.leverage = max(0.1, float(leverage))
        self.maint_margin_rate = float(maint_margin_rate)
        self.cost_config = cost_config or CostConfig.preset("base")

    def run(
        self,
        df: pd.DataFrame,
        signals_df: pd.DataFrame,
        symbol: str = "BTCUSDT",
        timeframe: str = "4h",
        strategy_id: str = "",
        plot_series: dict[str, list[dict[str, Any]]] | None = None,
    ) -> EngineRunResult:
        """Simulate causal perp fills over `df` (`open_time, open, high, low, close, volume[, funding_rate]`)."""
        if df.empty:
            return EngineRunResult(
                strategy_id=strategy_id,
                asset=symbol,
                timeframe=timeframe,
                instrument_class="perp",
                cost_mode=self.cost_config.mode,
                status="no_trades",
                warnings=["Empty market data frame"],
            )

        bars = df.copy().reset_index(drop=True)
        sigs = signals_df.reindex(df.index).reset_index(drop=True)
        sig_col = (
            sigs["signal"].fillna(0).to_numpy(dtype=float)
            if "signal" in sigs.columns
            else np.zeros(len(bars), dtype=float)
        )
        exit_col = (
            sigs["exit"].fillna(False).to_numpy(dtype=bool)
            if "exit" in sigs.columns
            else np.zeros(len(bars), dtype=bool)
        )
        stop_col = (
            sigs["stop_price"].to_numpy(dtype=float)
            if "stop_price" in sigs.columns
            else np.full(len(bars), np.nan)
        )
        tp_col = (
            sigs["tp_price"].to_numpy(dtype=float)
            if "tp_price" in sigs.columns
            else np.full(len(bars), np.nan)
        )
        tp1_col = (
            sigs["tp1_price"].to_numpy(dtype=float)
            if "tp1_price" in sigs.columns
            else np.full(len(bars), np.nan)
        )
        tp2_col = (
            sigs["tp2_price"].to_numpy(dtype=float)
            if "tp2_price" in sigs.columns
            else np.full(len(bars), np.nan)
        )
        reason_col = (
            sigs["reason"].fillna("").astype(str).tolist()
            if "reason" in sigs.columns
            else [""] * len(bars)
        )
        has_funding = "funding_rate" in bars.columns and self.cost_config.funding_enabled

        opens = bars["open"].to_numpy(dtype=float)
        highs = bars["high"].to_numpy(dtype=float)
        lows = bars["low"].to_numpy(dtype=float)
        closes = bars["close"].to_numpy(dtype=float)
        times = [fmt_utc_timestamp(v) for v in bars["open_time"]]
        funding_rates = (
            bars["funding_rate"].fillna(0.0).to_numpy(dtype=float)
            if has_funding
            else np.zeros(len(bars), dtype=float)
        )

        cash = self.initial_capital
        bh_start_price = float(opens[0]) if opens[0] > 0 else float(closes[0])

        # Open position state
        pos_side = 0  # +1 long, -1 short
        pos_qty_init = 0.0
        pos_qty_rem = 0.0
        raw_entry_px = 0.0
        entry_px = 0.0
        entry_time = ""
        entry_fee = 0.0
        entry_slip = 0.0
        entry_reason = ""
        stop_px: float | None = None
        tp1_px: float | None = None
        tp2_px: float | None = None
        tp1_done = False
        realized_partial_gross = 0.0
        realized_partial_fees = 0.0
        realized_partial_slip = 0.0
        acc_funding = 0.0
        liq_px: float | None = None
        mae_pct = 0.0
        mfe_pct = 0.0

        trades: list[EngineTrade] = []
        equity_curve: list[EquityPoint] = []
        peak_eq = self.initial_capital
        open_bars_count = 0
        trade_seq = 0

        def _slip_adjusted_fill(raw_px: float, side_mult: int, is_entry: bool) -> float:
            _, slip_usd = compute_perp_cost(raw_px, symbol, self.cost_config)
            slip_frac = slip_usd / max(raw_px, 1e-9)
            direction = side_mult if is_entry else -side_mult
            return raw_px * (1.0 + direction * slip_frac)

        def _close_position(
            exit_t: str,
            raw_exit_px: float,
            exit_reason: str,
            qty_fraction: float = 1.0,
            is_liq: bool = False,
            apply_slip: bool = True,
        ) -> None:
            nonlocal cash, pos_side, pos_qty_init, pos_qty_rem, realized_partial_gross
            nonlocal realized_partial_fees, realized_partial_slip, acc_funding, trade_seq
            nonlocal tp1_done, peak_eq

            close_qty = pos_qty_rem * qty_fraction
            exec_exit_px = (
                _slip_adjusted_fill(raw_exit_px, pos_side, is_entry=False)
                if apply_slip and not is_liq
                else raw_exit_px
            )
            exec_gross = (exec_exit_px - entry_px) * pos_side * close_qty
            exit_fee, _ = compute_perp_cost(abs(raw_exit_px * close_qty), symbol, self.cost_config)
            raw_gross = (raw_exit_px - raw_entry_px) * pos_side * close_qty
            exit_slip_recorded = abs(raw_exit_px - exec_exit_px) * close_qty if (apply_slip and not is_liq) else 0.0

            cash += exec_gross - exit_fee

            if qty_fraction < 0.9999:
                realized_partial_gross += raw_gross
                realized_partial_fees += exit_fee
                realized_partial_slip += exit_slip_recorded
                pos_qty_rem -= close_qty
                tp1_done = True
                return

            total_raw_gross = realized_partial_gross + raw_gross
            total_fees = entry_fee + realized_partial_fees + exit_fee
            total_slip = entry_slip + realized_partial_slip + exit_slip_recorded
            net_pnl = total_raw_gross + acc_funding - total_fees - total_slip

            notional = abs(entry_px * pos_qty_init)
            ret_pct = (net_pnl / max(1.0, notional / self.leverage)) * 100.0
            risk_usd = (
                abs(entry_px - stop_px) * pos_qty_init
                if stop_px is not None and abs(entry_px - stop_px) > 1e-9
                else None
            )
            r_mult = (net_pnl / risk_usd) if risk_usd is not None else None
            hold_hrs = self._hours_between(entry_time, exit_t)

            trade_seq += 1
            equity_after = cash
            trades.append(
                EngineTrade(
                    trade_id=trade_seq,
                    asset=symbol,
                    instrument_class="perp",
                    side="long" if pos_side > 0 else "short",
                    qty=round(pos_qty_init, 6),
                    entry_time=entry_time,
                    exit_time=exit_t,
                    entry_price=round(entry_px, 6),
                    exit_price=round(raw_exit_px, 6),
                    stop_price=round(stop_px, 6) if stop_px is not None else None,
                    tp_price=round(tp2_px, 6) if tp2_px is not None else None,
                    notional_usd=round(notional, 2),
                    gross_pnl_usd=round(total_raw_gross, 4),
                    fee_usd=round(total_fees, 4),
                    slippage_usd=round(total_slip, 4),
                    funding_usd=round(acc_funding, 4),
                    net_pnl_usd=round(net_pnl, 4),
                    return_pct=round(ret_pct, 4),
                    r_multiple=round(r_mult, 4) if r_mult is not None else None,
                    holding_hours=round(hold_hrs, 2),
                    mae_pct=round(mae_pct, 4),
                    mfe_pct=round(mfe_pct, 4),
                    margin_used_usd=round(notional / self.leverage, 2),
                    liquidated=is_liq,
                    exit_reason=exit_reason,
                    entry_reason=entry_reason,
                    equity_after_usd=round(equity_after, 4),
                )
            )
            pos_side = 0
            pos_qty_init = 0.0
            pos_qty_rem = 0.0
            realized_partial_gross = 0.0
            realized_partial_fees = 0.0
            realized_partial_slip = 0.0
            acc_funding = 0.0
            tp1_done = False

        n = len(bars)
        for i in range(n):
            t_cur = times[i]
            o_px, h_px, l_px, c_px = opens[i], highs[i], lows[i], closes[i]

            # 1) Execute causal signal decided at close of bar (i - 1) on open of bar i
            if i > 0:
                prev_sig = sig_col[i - 1]
                prev_exit = bool(exit_col[i - 1])
                desired_side = 1 if prev_sig > 0 else (-1 if prev_sig < 0 else 0)

                if pos_side != 0 and (prev_exit or (desired_side != 0 and desired_side != pos_side)):
                    _close_position(t_cur, o_px, "signal_flip" if desired_side != 0 else "signal_exit")

                if pos_side == 0 and desired_side != 0 and cash > 1.0:
                    raw_entry = o_px
                    fill_entry = _slip_adjusted_fill(raw_entry, desired_side, is_entry=True)
                    notional = cash * self.leverage
                    qty = notional / max(fill_entry, 1e-9)
                    e_fee, _ = compute_perp_cost(notional, symbol, self.cost_config)
                    cash -= e_fee
                    pos_side = desired_side
                    pos_qty_init = qty
                    pos_qty_rem = qty
                    raw_entry_px = raw_entry
                    entry_px = fill_entry
                    entry_time = t_cur
                    entry_fee = e_fee
                    entry_slip = abs(fill_entry - raw_entry) * qty
                    entry_reason = reason_col[i - 1]
                    st_v = stop_col[i - 1]
                    stop_px = float(st_v) if not np.isnan(st_v) else None
                    t1_v = tp1_col[i - 1]
                    t2_v = tp2_col[i - 1]
                    tp_v = tp_col[i - 1]
                    tp1_px = float(t1_v) if not np.isnan(t1_v) else None
                    tp2_px = (
                        float(t2_v)
                        if not np.isnan(t2_v)
                        else (float(tp_v) if not np.isnan(tp_v) else None)
                    )
                    tp1_done = False
                    realized_partial_gross = 0.0
                    realized_partial_fees = 0.0
                    realized_partial_slip = 0.0
                    acc_funding = 0.0
                    mae_pct = 0.0
                    mfe_pct = 0.0
                    # Liquidation price for isolated 1x..Nx position
                    margin_frac = max(0.0, (1.0 / self.leverage) - self.maint_margin_rate)
                    if self.leverage > 1.0 or margin_frac < 0.99:
                        liq_px = (
                            entry_px * (1.0 - margin_frac)
                            if pos_side > 0
                            else entry_px * (1.0 + margin_frac)
                        )
                    else:
                        liq_px = None

            # 2) Track intrabar extremes & conservative stop-first SL / TP / Liquidation on bar i
            if pos_side != 0:
                open_bars_count += 1
                bar_ret_fav = ((h_px - entry_px) / entry_px * 100.0) if pos_side > 0 else ((entry_px - l_px) / entry_px * 100.0)
                bar_ret_adv = ((l_px - entry_px) / entry_px * 100.0) if pos_side > 0 else ((entry_px - h_px) / entry_px * 100.0)
                mfe_pct = max(mfe_pct, bar_ret_fav)
                mae_pct = min(mae_pct, bar_ret_adv)

                # Liquidation check takes highest precedence
                liq_hit = False
                if liq_px is not None:
                    liq_hit = (pos_side > 0 and l_px <= liq_px) or (pos_side < 0 and h_px >= liq_px)
                if liq_hit and liq_px is not None:
                    _close_position(t_cur, liq_px, "liquidation", qty_fraction=1.0, is_liq=True, apply_slip=False)
                else:
                    # Conservative SL-first before TP on same bar
                    sl_hit = False
                    if stop_px is not None:
                        sl_hit = (pos_side > 0 and l_px <= stop_px) or (
                            pos_side < 0 and h_px >= stop_px
                        )
                    if sl_hit and stop_px is not None:
                        _close_position(t_cur, stop_px, "stop_loss", qty_fraction=1.0)
                    else:
                        if tp1_px is not None and not tp1_done:
                            tp1_hit = (pos_side > 0 and h_px >= tp1_px) or (
                                pos_side < 0 and l_px <= tp1_px
                            )
                            if tp1_hit:
                                _close_position(t_cur, tp1_px, "take_profit_1", qty_fraction=0.5)
                        if pos_side != 0 and tp2_px is not None:
                            tp2_hit = (pos_side > 0 and h_px >= tp2_px) or (
                                pos_side < 0 and l_px <= tp2_px
                            )
                            if tp2_hit:
                                _close_position(t_cur, tp2_px, "take_profit", qty_fraction=1.0)

            # 3) Apply funding on bar close if still open
            if pos_side != 0 and funding_rates[i] != 0.0:
                notional_now = abs(c_px * pos_qty_rem)
                # Positive funding: longs pay (-), shorts receive (+)
                f_cash = -pos_side * notional_now * funding_rates[i]
                cash += f_cash
                acc_funding += f_cash

            # 4) Close open position on final bar if still open for clean MTM ledger parity
            if i == n - 1 and pos_side != 0:
                _close_position(t_cur, c_px, "end_of_window", qty_fraction=1.0)

            unrealized = (
                (c_px - entry_px) * pos_side * pos_qty_rem if pos_side != 0 else 0.0
            )
            cur_eq = cash + unrealized
            peak_eq = max(peak_eq, cur_eq)
            dd_pct = ((cur_eq - peak_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
            bh_eq = self.initial_capital * (c_px / max(bh_start_price, 1e-9))
            equity_curve.append(
                EquityPoint(
                    time=t_cur,
                    equity=round(cur_eq, 4),
                    drawdown_pct=round(dd_pct, 4),
                    buy_hold_equity=round(bh_eq, 4),
                    margin_used_usd=round(abs(c_px * pos_qty_rem) / self.leverage, 2)
                    if pos_side != 0
                    else 0.0,
                )
            )

        metrics = compute_unified_metrics(
            trades=trades,
            equity_curve=equity_curve,
            initial_capital=self.initial_capital,
            timeframe=timeframe,
            open_bars=open_bars_count,
            total_bars=n,
        )
        return EngineRunResult(
            strategy_id=strategy_id,
            asset=symbol,
            timeframe=timeframe,
            instrument_class="perp",
            cost_mode=self.cost_config.mode,
            status=metrics.status,
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
            plot_series=plot_series or {},
        )

    @staticmethod
    def _hours_between(t1: str, t2: str) -> float:
        from datetime import datetime

        try:
            dt1 = datetime.strptime(t1, "%Y-%m-%d %H:%M")
            dt2 = datetime.strptime(t2, "%Y-%m-%d %H:%M")
            return max(0.0, (dt2 - dt1).total_seconds() / 3600.0)
        except ValueError:
            return 0.0
