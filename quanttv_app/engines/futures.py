"""Dated futures simulator: basis tracking and 08:00 UTC spot index settlement at expiry."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel

from quanttv_app.core.formatters import fmt_utc_timestamp
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import (
    EngineRunResult,
    EngineTrade,
    EquityPoint,
    compute_unified_metrics,
)


class DatedFutureContract(BaseModel):
    symbol: str
    expiry_utc: str


class FuturesSimulator:
    """Dated futures engine: models basis convergence to spot index at contract expiry."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        cost_config: CostConfig | None = None,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.cost_config = cost_config or CostConfig.preset("base")

    def run(
        self,
        df: pd.DataFrame,
        signals: list[int],
        contract: DatedFutureContract,
        timeframe: str = "4h",
        strategy_id: str = "",
    ) -> EngineRunResult:
        """Expect `df` with columns: `open_time, spot_price, future_price`."""
        if df.empty:
            return EngineRunResult(
                strategy_id=strategy_id,
                asset=contract.symbol,
                timeframe=timeframe,
                instrument_class="futures",
                cost_mode=self.cost_config.mode,
                status="no_trades",
            )

        bars = df.reset_index(drop=True)
        mult = self.cost_config.effective_multiplier()
        fee_rate = (self.cost_config.futures_fee_bps_per_side / 10_000.0) * mult
        slip_rate = (self.cost_config.futures_slippage_bps / 10_000.0) * mult

        times = [fmt_utc_timestamp(v) for v in bars["open_time"]]
        exp_fmt = fmt_utc_timestamp(contract.expiry_utc)
        spots = bars["spot_price"].to_numpy(dtype=float)
        futs = bars["future_price"].to_numpy(dtype=float)

        cash = self.initial_capital
        peak_eq = self.initial_capital
        pos_side = 0
        qty = 0.0
        entry_px = 0.0
        entry_time = ""
        entry_fee = 0.0
        entry_slip = 0.0
        open_bars = 0
        trades: list[EngineTrade] = []
        equity_curve: list[EquityPoint] = []
        seq = 0

        for i in range(len(bars)):
            t_cur = times[i]
            sp = float(spots[i])
            fp = float(futs[i])
            at_expiry = t_cur >= exp_fmt

            if i > 0 and not at_expiry:
                desired = int(signals[i - 1])
                if pos_side != 0 and desired != pos_side:
                    notional_out = qty * fp
                    ex_fee = notional_out * fee_rate
                    ex_slip = notional_out * slip_rate
                    gross = (fp - entry_px) * pos_side * qty
                    cash += gross - ex_fee - ex_slip
                    net = gross - entry_fee - entry_slip - ex_fee - ex_slip
                    seq += 1
                    trades.append(
                        EngineTrade(
                            trade_id=seq,
                            asset=contract.symbol,
                            instrument_class="futures",
                            side="long" if pos_side > 0 else "short",
                            qty=round(qty, 6),
                            entry_time=entry_time,
                            exit_time=t_cur,
                            entry_price=round(entry_px, 4),
                            exit_price=round(fp, 4),
                            notional_usd=round(entry_px * qty, 2),
                            gross_pnl_usd=round(gross, 4),
                            fee_usd=round(entry_fee + ex_fee, 4),
                            slippage_usd=round(entry_slip + ex_slip, 4),
                            net_pnl_usd=round(net, 4),
                            return_pct=round(net / max(1.0, entry_px * qty) * 100.0, 4),
                            exit_reason="signal",
                            equity_after_usd=round(cash, 4),
                        )
                    )
                    pos_side = 0

                if pos_side == 0 and desired != 0 and cash > 1.0:
                    entry_px = fp
                    qty = cash / max(fp, 1e-9)
                    notional_in = qty * fp
                    entry_fee = notional_in * fee_rate
                    entry_slip = notional_in * slip_rate
                    cash -= entry_fee + entry_slip
                    pos_side = desired
                    entry_time = t_cur

            if pos_side != 0:
                open_bars += 1
                if at_expiry or i == len(bars) - 1:
                    # Converge and settle against spot index at expiry!
                    settle_px = sp if at_expiry else fp
                    notional_out = qty * settle_px
                    ex_fee = notional_out * fee_rate if not at_expiry else 0.0
                    ex_slip = 0.0
                    gross = (settle_px - entry_px) * pos_side * qty
                    cash += gross - ex_fee
                    net = gross - entry_fee - entry_slip - ex_fee
                    seq += 1
                    trades.append(
                        EngineTrade(
                            trade_id=seq,
                            asset=contract.symbol,
                            instrument_class="futures",
                            side="long" if pos_side > 0 else "short",
                            qty=round(qty, 6),
                            entry_time=entry_time,
                            exit_time=t_cur,
                            entry_price=round(entry_px, 4),
                            exit_price=round(settle_px, 4),
                            notional_usd=round(entry_px * qty, 2),
                            gross_pnl_usd=round(gross, 4),
                            fee_usd=round(entry_fee + ex_fee, 4),
                            slippage_usd=round(entry_slip + ex_slip, 4),
                            net_pnl_usd=round(net, 4),
                            return_pct=round(net / max(1.0, entry_px * qty) * 100.0, 4),
                            exit_reason="expiry_settlement" if at_expiry else "end_of_window",
                            equity_after_usd=round(cash, 4),
                        )
                    )
                    pos_side = 0
                    qty = 0.0

            unreal = (fp - entry_px) * pos_side * qty if pos_side != 0 else 0.0
            cur_eq = cash + unreal
            peak_eq = max(peak_eq, cur_eq)
            dd = ((cur_eq - peak_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
            bh = self.initial_capital * (sp / max(float(spots[0]), 1e-9))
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
            asset=contract.symbol,
            timeframe=timeframe,
            instrument_class="futures",
            cost_mode=self.cost_config.mode,
            status=metrics.status,
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
        )
