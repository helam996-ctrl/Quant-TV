"""Spot asset simulator: unlevered spot execution with fee + daily short borrow cost."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quanttv_app.core.formatters import fmt_utc_timestamp
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import (
    EngineRunResult,
    EngineTrade,
    EquityPoint,
    compute_unified_metrics,
)


class SpotSimulator:
    """Strictly causal spot simulator (next-bar open fills + spot fees + borrow APR for shorts)."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        cost_config: CostConfig | None = None,
        allow_short: bool = True,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.cost_config = cost_config or CostConfig.preset("base")
        self.allow_short = allow_short

    def run(
        self,
        df: pd.DataFrame,
        signals: pd.Series | list[int],
        symbol: str = "BTCUSD",
        timeframe: str = "4h",
        strategy_id: str = "",
    ) -> EngineRunResult:
        if df.empty:
            return EngineRunResult(
                strategy_id=strategy_id,
                asset=symbol,
                timeframe=timeframe,
                instrument_class="spot",
                cost_mode=self.cost_config.mode,
                status="no_trades",
            )

        bars = df.reset_index(drop=True)
        sig_arr = np.asarray(signals, dtype=float)
        mult = self.cost_config.effective_multiplier()
        fee_rate = (self.cost_config.spot_fee_bps_per_side / 10_000.0) * mult
        borrow_hourly_rate = (self.cost_config.spot_borrow_apr / (365.25 * 24.0)) * mult

        opens = bars["open"].to_numpy(dtype=float)
        closes = bars["close"].to_numpy(dtype=float)
        times = [fmt_utc_timestamp(v) for v in bars["open_time"]]

        cash = self.initial_capital
        bh_start = float(opens[0]) if opens[0] > 0 else float(closes[0])
        pos_side = 0
        qty = 0.0
        entry_px = 0.0
        entry_time = ""
        entry_fee = 0.0
        peak_eq = self.initial_capital
        open_bars = 0
        trades: list[EngineTrade] = []
        equity_curve: list[EquityPoint] = []
        seq = 0

        for i in range(len(bars)):
            t_cur = times[i]
            o_px = float(opens[i])
            c_px = float(closes[i])

            if i > 0:
                desired = int(np.sign(sig_arr[i - 1]))
                if desired < 0 and not self.allow_short:
                    desired = 0

                if pos_side != 0 and desired != pos_side:
                    notional_out = qty * o_px
                    exit_fee = notional_out * fee_rate
                    gross = (o_px - entry_px) * pos_side * qty
                    hold_h = self._hours_between(entry_time, t_cur)
                    borrow_cost = (
                        entry_px * qty * borrow_hourly_rate * hold_h if pos_side < 0 else 0.0
                    )
                    cash += gross - exit_fee - borrow_cost
                    net = gross - entry_fee - exit_fee - borrow_cost
                    seq += 1
                    trades.append(
                        EngineTrade(
                            trade_id=seq,
                            asset=symbol,
                            instrument_class="spot",
                            side="long" if pos_side > 0 else "short",
                            qty=round(qty, 6),
                            entry_time=entry_time,
                            exit_time=t_cur,
                            entry_price=round(entry_px, 6),
                            exit_price=round(o_px, 6),
                            notional_usd=round(entry_px * qty, 2),
                            gross_pnl_usd=round(gross, 4),
                            fee_usd=round(entry_fee + exit_fee, 4),
                            borrow_usd=round(borrow_cost, 4),
                            net_pnl_usd=round(net, 4),
                            return_pct=round(net / max(1.0, entry_px * qty) * 100.0, 4),
                            holding_hours=round(hold_h, 2),
                            exit_reason="signal",
                            equity_after_usd=round(cash, 4),
                        )
                    )
                    pos_side = 0
                    qty = 0.0

                if pos_side == 0 and desired != 0 and cash > 1.0:
                    entry_px = o_px
                    notional_in = cash / (1.0 + fee_rate)
                    qty = notional_in / max(entry_px, 1e-9)
                    entry_fee = notional_in * fee_rate
                    cash -= entry_fee
                    pos_side = desired
                    entry_time = t_cur

            if pos_side != 0:
                open_bars += 1
                if i == len(bars) - 1:
                    notional_out = qty * c_px
                    exit_fee = notional_out * fee_rate
                    gross = (c_px - entry_px) * pos_side * qty
                    hold_h = self._hours_between(entry_time, t_cur)
                    borrow_cost = (
                        entry_px * qty * borrow_hourly_rate * hold_h if pos_side < 0 else 0.0
                    )
                    cash += gross - exit_fee - borrow_cost
                    net = gross - entry_fee - exit_fee - borrow_cost
                    seq += 1
                    trades.append(
                        EngineTrade(
                            trade_id=seq,
                            asset=symbol,
                            instrument_class="spot",
                            side="long" if pos_side > 0 else "short",
                            qty=round(qty, 6),
                            entry_time=entry_time,
                            exit_time=t_cur,
                            entry_price=round(entry_px, 6),
                            exit_price=round(c_px, 6),
                            notional_usd=round(entry_px * qty, 2),
                            gross_pnl_usd=round(gross, 4),
                            fee_usd=round(entry_fee + exit_fee, 4),
                            borrow_usd=round(borrow_cost, 4),
                            net_pnl_usd=round(net, 4),
                            return_pct=round(net / max(1.0, entry_px * qty) * 100.0, 4),
                            holding_hours=round(hold_h, 2),
                            exit_reason="end_of_window",
                            equity_after_usd=round(cash, 4),
                        )
                    )
                    pos_side = 0
                    qty = 0.0

            unreal = (c_px - entry_px) * pos_side * qty if pos_side != 0 else 0.0
            cur_eq = cash + unreal
            peak_eq = max(peak_eq, cur_eq)
            dd = ((cur_eq - peak_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
            bh = self.initial_capital * (c_px / max(bh_start, 1e-9))
            equity_curve.append(
                EquityPoint(
                    time=t_cur,
                    equity=round(cur_eq, 4),
                    drawdown_pct=round(dd, 4),
                    buy_hold_equity=round(bh, 4),
                )
            )

        metrics = compute_unified_metrics(
            trades=trades,
            equity_curve=equity_curve,
            initial_capital=self.initial_capital,
            timeframe=timeframe,
            open_bars=open_bars,
            total_bars=len(bars),
        )
        return EngineRunResult(
            strategy_id=strategy_id,
            asset=symbol,
            timeframe=timeframe,
            instrument_class="spot",
            cost_mode=self.cost_config.mode,
            status=metrics.status,
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
        )

    @staticmethod
    def _hours_between(t1: str, t2: str) -> float:
        from datetime import datetime

        try:
            d1 = datetime.strptime(t1, "%Y-%m-%d %H:%M")
            d2 = datetime.strptime(t2, "%Y-%m-%d %H:%M")
            return max(0.0, (d2 - d1).total_seconds() / 3600.0)
        except ValueError:
            return 0.0
