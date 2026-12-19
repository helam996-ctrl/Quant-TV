"""Cross-instrument simulator (cash-and-carry spot + dated future, or paired hedged books)."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel

from quanttv_app.core.formatters import fmt_utc_timestamp
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import (
    EngineRunResult,
    EngineTrade,
    EquityPoint,
    OptionLegRecord,
    compute_unified_metrics,
)


class CrossLeg(BaseModel):
    instrument_name: str
    leg_class: str  # "spot" | "future" | "perp"
    side: int  # +1 long, -1 short


class CrossInstrumentSimulator:
    """Combines Spot + Dated Futures / Perp legs in a single synchronized portfolio curve."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        cost_config: CostConfig | None = None,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.cost_config = cost_config or CostConfig.preset("base")

    def run_cash_and_carry(
        self,
        df: pd.DataFrame,
        underlying: str = "BTC",
        expiry_utc: str = "",
        timeframe: str = "4h",
        strategy_id: str = "cash_and_carry",
    ) -> EngineRunResult:
        """Simulate Long Spot + Short Dated Future basis convergence trade over `df`.

        `df` requires `open_time`, `spot_price`, `future_price`.
        """
        if df.empty or len(df) < 2:
            return EngineRunResult(
                strategy_id=strategy_id,
                asset=f"{underlying}-C&C",
                timeframe=timeframe,
                instrument_class="cross",
                cost_mode=self.cost_config.mode,
                status="no_trades",
            )

        bars = df.reset_index(drop=True)
        mult = self.cost_config.effective_multiplier()
        spot_fee_r = (self.cost_config.spot_fee_bps_per_side / 10_000.0) * mult
        fut_fee_r = (self.cost_config.futures_fee_bps_per_side / 10_000.0) * mult

        times = [fmt_utc_timestamp(v) for v in bars["open_time"]]
        s0 = float(bars["spot_price"].iloc[0])
        f0 = float(bars["future_price"].iloc[0])
        qty = (self.initial_capital * 0.5) / max(s0, 1e-9)

        spot_fee_in = qty * s0 * spot_fee_r
        fut_fee_in = qty * f0 * fut_fee_r

        exp_t = fmt_utc_timestamp(expiry_utc) if expiry_utc else times[-1]
        equity_curve: list[EquityPoint] = []
        peak_eq = self.initial_capital

        exit_idx = len(bars) - 1
        for i in range(len(bars)):
            t_cur = times[i]
            sp = float(bars["spot_price"].iloc[i])
            fp = float(bars["future_price"].iloc[i])
            at_exp = t_cur >= exp_t
            if at_exp:
                fp = sp  # future converges to spot at expiry
            spot_u = (sp - s0) * qty
            fut_u = (f0 - fp) * qty
            eq_now = self.initial_capital - spot_fee_in - fut_fee_in + spot_u + fut_u
            peak_eq = max(peak_eq, eq_now)
            dd = ((eq_now - peak_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
            equity_curve.append(
                EquityPoint(
                    time=t_cur,
                    equity=round(eq_now, 4),
                    drawdown_pct=round(dd, 4),
                    buy_hold_equity=round(self.initial_capital * (sp / max(s0, 1e-9)), 4),
                )
            )
            if at_exp:
                exit_idx = i
                break

        s_ex = float(bars["spot_price"].iloc[exit_idx])
        f_ex = s_ex if times[exit_idx] >= exp_t else float(bars["future_price"].iloc[exit_idx])
        t_ex = times[exit_idx]

        spot_gross = (s_ex - s0) * qty
        fut_gross = (f0 - f_ex) * qty
        spot_fee_out = qty * s_ex * spot_fee_r
        fut_fee_out = 0.0 if times[exit_idx] >= exp_t else qty * f_ex * fut_fee_r

        total_gross = spot_gross + fut_gross
        total_fees = spot_fee_in + fut_fee_in + spot_fee_out + fut_fee_out
        net_pnl = total_gross - total_fees
        final_eq = self.initial_capital + net_pnl
        equity_curve[-1].equity = round(final_eq, 4)

        legs = [
            OptionLegRecord(
                leg_id="spot_long",
                instrument_name=f"{underlying}-SPOT",
                underlying=underlying,
                option_type="SPOT",
                side="long",
                qty=round(qty, 6),
                entry_time=times[0],
                exit_time=t_ex,
                entry_price_usd=round(s0, 4),
                exit_price_usd=round(s_ex, 4),
                underlying_spot_entry=s0,
                underlying_spot_exit=s_ex,
                source_flag="real_trade",
                fee_usd=round(spot_fee_in + spot_fee_out, 4),
                gross_pnl_usd=round(spot_gross, 4),
                net_pnl_usd=round(spot_gross - spot_fee_in - spot_fee_out, 4),
            ),
            OptionLegRecord(
                leg_id="future_short",
                instrument_name=f"{underlying}-DATED-FUT",
                underlying=underlying,
                option_type="FUTURE",
                side="short",
                expiry_utc=exp_t,
                qty=round(qty, 6),
                entry_time=times[0],
                exit_time=t_ex,
                entry_price_usd=round(f0, 4),
                exit_price_usd=round(f_ex, 4),
                underlying_spot_entry=s0,
                underlying_spot_exit=s_ex,
                source_flag="real_trade",
                fee_usd=round(fut_fee_in + fut_fee_out, 4),
                gross_pnl_usd=round(fut_gross, 4),
                net_pnl_usd=round(fut_gross - fut_fee_in - fut_fee_out, 4),
            ),
        ]
        trade = EngineTrade(
            trade_id=1,
            asset=f"{underlying}-C&C",
            instrument_class="cross",
            side="spread",
            qty=round(qty, 6),
            entry_time=times[0],
            exit_time=t_ex,
            entry_price=round(f0 - s0, 4),
            exit_price=round(f_ex - s_ex, 4),
            notional_usd=round(qty * s0 * 2.0, 2),
            gross_pnl_usd=round(total_gross, 4),
            fee_usd=round(total_fees, 4),
            net_pnl_usd=round(net_pnl, 4),
            return_pct=round(net_pnl / self.initial_capital * 100.0, 4),
            exit_reason="basis_convergence" if times[exit_idx] >= exp_t else "end_of_window",
            equity_after_usd=round(final_eq, 4),
            legs=legs,
        )
        metrics = compute_unified_metrics(
            trades=[trade],
            equity_curve=equity_curve,
            initial_capital=self.initial_capital,
            timeframe=timeframe,
            open_bars=len(equity_curve),
            total_bars=len(equity_curve),
        )
        return EngineRunResult(
            strategy_id=strategy_id,
            asset=f"{underlying}-C&C",
            timeframe=timeframe,
            instrument_class="cross",
            cost_mode=self.cost_config.mode,
            status="ok",
            metrics=metrics,
            trades=[trade],
            equity_curve=equity_curve,
        )
