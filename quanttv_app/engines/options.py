"""Unified multi-leg options simulator: inverse/linear settlement, fees/caps, margin, and Black-76 attribution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel

from quanttv_app.core.formatters import fmt_utc_timestamp
from quanttv_app.data.black76 import black76_greeks
from quanttv_app.engines.costs import CostConfig, compute_option_fee, compute_perp_cost
from quanttv_app.engines.metrics import (
    EngineRunResult,
    EngineTrade,
    EquityPoint,
    HourlyGreeksPoint,
    OptionLegRecord,
    compute_unified_metrics,
)


class OptionOrder(BaseModel):
    """Order specification for an option or hedge leg."""

    leg_id: str
    underlying: str
    instrument_name: str
    option_type: Literal["C", "P"]
    side: Literal["long", "short"]
    strike: float
    expiry_utc: str
    qty: float
    entry_time: str
    entry_spot: float
    entry_mark_usd: float
    entry_bid_usd: float | None = None
    entry_ask_usd: float | None = None
    entry_iv: float = 0.60
    source_flag: Literal["real_trade", "quoted_mark", "interpolated", "missing", "synthetic"] = (
        "real_trade"
    )
    data_age_sec: float = 0.0
    is_maker: bool = False
    reason: str = ""


class OptionExit(BaseModel):
    """Explicit close event or automatic expiry resolution."""

    leg_id: str
    exit_time: str
    exit_spot: float
    exit_mark_usd: float | None = None
    exit_bid_usd: float | None = None
    exit_ask_usd: float | None = None
    exit_iv: float | None = None
    is_expiry: bool = False
    is_maker: bool = False
    exit_reason: str = "close"


@dataclass
class _MarketMark:
    timestamp: str
    spot: float
    iv: float


class OptionsSimulator:
    """Multi-leg crypto options simulator supporting BTC/ETH inverse and SOL linear settlement."""

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        cost_config: CostConfig | None = None,
        fill_mode: Literal["cross_spread", "mark", "maker"] = "cross_spread",
        delta_hedge_threshold: float | None = None,
    ) -> None:
        self.initial_capital = float(initial_capital)
        self.cost_config = cost_config or CostConfig.preset("deribit" if fill_mode != "mark" else "base")
        self.fill_mode = fill_mode
        self.delta_hedge_threshold = delta_hedge_threshold

    @staticmethod
    def settlement_currency(underlying: str) -> Literal["BTC", "ETH", "USDC"]:
        u = underlying.upper().replace("USDT", "").replace("USD", "")
        if u == "BTC":
            return "BTC"
        if u == "ETH":
            return "ETH"
        return "USDC"

    def _fill_price(
        self,
        side: Literal["long", "short"],
        is_entry: bool,
        mark_usd: float,
        bid_usd: float | None,
        ask_usd: float | None,
    ) -> tuple[float, float]:
        """Return (executed_price_usd, explicit_spread_cost_usd_per_unit)."""
        if mark_usd <= 0.0:
            return 0.0, 0.0
        buying = (side == "long" and is_entry) or (side == "short" and not is_entry)
        mult = self.cost_config.effective_multiplier()

        if self.fill_mode == "mark" or self.fill_mode == "maker" or self.cost_config.options_maker_fills:
            return mark_usd, 0.0

        # Cross spread: use explicit bid/ask if provided, otherwise half-spread around mark
        if buying and ask_usd is not None and ask_usd > 0.0:
            spread_delta = max(0.0, ask_usd - mark_usd) * mult
            return mark_usd + spread_delta, spread_delta
        if (not buying) and bid_usd is not None and bid_usd > 0.0:
            spread_delta = max(0.0, mark_usd - bid_usd) * mult
            return max(0.0, mark_usd - spread_delta), spread_delta

        half_spread = mark_usd * self.cost_config.options_spread_half_pct * mult
        px = mark_usd + half_spread if buying else max(0.0, mark_usd - half_spread)
        return px, half_spread

    @staticmethod
    def _years_to_expiry(ts_str: str, expiry_str: str) -> float:
        try:
            t0 = datetime.fromisoformat(ts_str.replace("Z", "+00:00").replace(" ", "T"))
            if t0.tzinfo is None:
                t0 = t0.replace(tzinfo=timezone.utc)
            exp = datetime.fromisoformat(expiry_str.replace("Z", "+00:00").replace(" ", "T"))
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
            return max(0.0, (exp - t0).total_seconds() / (365.25 * 86400.0))
        except ValueError:
            return 0.0

    @staticmethod
    def short_option_margin_usd(
        spot: float, strike: float, option_type: Literal["C", "P"], mark_usd: float, qty: float
    ) -> float:
        """Deribit-style short option initial margin in USD."""
        otm = (
            max(0.0, strike - spot)
            if option_type == "C"
            else max(0.0, spot - strike)
        )
        per_unit = max(0.15 * spot - otm, 0.10 * spot) + max(0.0, mark_usd)
        return float(per_unit * qty)

    def simulate_trades(
        self,
        structures: list[dict[str, Any]],
        underlying: str = "BTC",
        timeframe: str = "5m",
        strategy_id: str = "",
        initial_spot_series: list[tuple[str, float]] | None = None,
    ) -> EngineRunResult:
        """Simulate pre-built option trade structures with optional MTM/Greek paths.

        Each structure dict contains:
        - `structure_type`: str ("call", "put", "straddle", "strangle", "calendar", "spread")
        - `entry_time`, `exit_time`: UTC str
        - `legs`: list of `(OptionOrder, OptionExit)` pairs
        - `mtm_path`: optional list of `{"time", "spot", "ivs": {leg_id: iv}}` dicts
        - `delta_hedge`: optional bool (apply periodic perp delta hedge across `mtm_path`)
        """
        if not structures:
            return EngineRunResult(
                strategy_id=strategy_id,
                asset=underlying,
                timeframe=timeframe,
                instrument_class="options",
                cost_mode=self.cost_config.mode,
                status="no_trades",
                warnings=["No option trades generated"],
            )

        cash = self.initial_capital
        peak_eq = self.initial_capital
        settle_ccy = self.settlement_currency(underlying)
        trades: list[EngineTrade] = []
        equity_curve: list[EquityPoint] = []
        hourly_greeks: list[HourlyGreeksPoint] = []
        skipped_quotes: list[dict[str, Any]] = []

        spot0 = initial_spot_series[0][1] if initial_spot_series else 0.0
        for idx, st in enumerate(structures, start=1):
            leg_pairs: list[tuple[OptionOrder, OptionExit]] = st["legs"]
            struct_type = st.get("structure_type", "strangle")
            mtm_path: list[dict[str, Any]] = st.get("mtm_path", [])
            apply_hedge = bool(st.get("delta_hedge", False)) and self.delta_hedge_threshold is not None

            valid_legs: list[tuple[OptionOrder, OptionExit]] = []
            for ord_obj, ex_obj in leg_pairs:
                if ord_obj.entry_mark_usd <= 0.0 or ord_obj.entry_spot <= 0.0:
                    skipped_quotes.append(
                        {
                            "time": ord_obj.entry_time,
                            "instrument_name": ord_obj.instrument_name,
                            "reason": "missing_or_zero_mark",
                        }
                    )
                    continue
                valid_legs.append((ord_obj, ex_obj))

            if not valid_legs:
                continue

            leg_records: list[OptionLegRecord] = []
            total_gross = 0.0
            total_fee = 0.0
            total_slip = 0.0
            total_deliv = 0.0
            total_cap_hits = 0
            total_delta_pnl = 0.0
            total_gamma_pnl = 0.0
            total_vega_pnl = 0.0
            total_theta_pnl = 0.0
            total_margin = 0.0
            total_notional = 0.0
            liquidated = False

            # Optional perp delta hedge state over mtm_path
            hedge_qty = 0.0
            hedge_entry_px = 0.0
            hedge_pnl_gross = 0.0
            hedge_fee_total = 0.0
            hedge_slip_total = 0.0

            for ord_obj, ex_obj in valid_legs:
                side_sign = 1.0 if ord_obj.side == "long" else -1.0
                if spot0 <= 0:
                    spot0 = ord_obj.entry_spot

                t_exp_entry = self._years_to_expiry(ord_obj.entry_time, ord_obj.expiry_utc)
                g_entry = black76_greeks(
                    ord_obj.entry_spot,
                    ord_obj.strike,
                    t_exp_entry,
                    ord_obj.entry_iv,
                    ord_obj.option_type,
                )

                exec_entry_usd, slip_in = self._fill_price(
                    ord_obj.side,
                    is_entry=True,
                    mark_usd=ord_obj.entry_mark_usd,
                    bid_usd=ord_obj.entry_bid_usd,
                    ask_usd=ord_obj.entry_ask_usd,
                )
                fee_in, cap_in, _ = compute_option_fee(
                    ord_obj.underlying,
                    ord_obj.entry_spot,
                    ord_obj.entry_mark_usd,
                    ord_obj.qty,
                    ord_obj.is_maker or (self.fill_mode == "maker"),
                    False,
                    self.cost_config,
                )

                # Exit pricing: either expiry settlement (08:00 UTC) or early close
                is_itm = False
                if ex_obj.is_expiry:
                    if ord_obj.option_type == "C":
                        intrinsic = max(0.0, ex_obj.exit_spot - ord_obj.strike)
                        is_itm = ex_obj.exit_spot > ord_obj.strike
                    else:
                        intrinsic = max(0.0, ord_obj.strike - ex_obj.exit_spot)
                        is_itm = ord_obj.strike > ex_obj.exit_spot
                    raw_exit_mark = intrinsic
                    exec_exit_usd = intrinsic
                    slip_out = 0.0
                    fee_out, cap_out, deliv_out = compute_option_fee(
                        ord_obj.underlying,
                        ex_obj.exit_spot,
                        intrinsic,
                        ord_obj.qty,
                        False,
                        is_delivery_itm=is_itm,
                        config=self.cost_config,
                    )
                else:
                    raw_exit_mark = (
                        ex_obj.exit_mark_usd
                        if ex_obj.exit_mark_usd is not None
                        else black76_greeks(
                            ex_obj.exit_spot,
                            ord_obj.strike,
                            self._years_to_expiry(ex_obj.exit_time, ord_obj.expiry_utc),
                            ex_obj.exit_iv or ord_obj.entry_iv,
                            ord_obj.option_type,
                        ).price_usd
                    )
                    exec_exit_usd, slip_out = self._fill_price(
                        ord_obj.side,
                        is_entry=False,
                        mark_usd=raw_exit_mark,
                        bid_usd=ex_obj.exit_bid_usd,
                        ask_usd=ex_obj.exit_ask_usd,
                    )
                    fee_out, cap_out, deliv_out = compute_option_fee(
                        ord_obj.underlying,
                        ex_obj.exit_spot,
                        raw_exit_mark,
                        ord_obj.qty,
                        ex_obj.is_maker or (self.fill_mode == "maker"),
                        False,
                        self.cost_config,
                    )

                gross_mark = side_sign * (raw_exit_mark - ord_obj.entry_mark_usd) * ord_obj.qty
                slip_total_leg = (slip_in + slip_out) * ord_obj.qty
                fee_total_leg = fee_in + fee_out
                net_leg = gross_mark - slip_total_leg - fee_total_leg - deliv_out

                # Margin requirement (for short legs or max loss for long legs)
                if ord_obj.side == "short":
                    leg_margin = self.short_option_margin_usd(
                        ord_obj.entry_spot,
                        ord_obj.strike,
                        ord_obj.option_type,
                        ord_obj.entry_mark_usd,
                        ord_obj.qty,
                    )
                else:
                    leg_margin = exec_entry_usd * ord_obj.qty

                # Black-76 PnL decomposition across mtm_path (or direct entry->exit step)
                d_pnl = g_pnl = v_pnl = t_pnl = 0.0
                steps: list[tuple[str, float, float]] = [
                    (ord_obj.entry_time, ord_obj.entry_spot, ord_obj.entry_iv)
                ]
                for mp in mtm_path:
                    mp_ivs = mp.get("ivs", {})
                    steps.append(
                        (
                            str(mp["time"]),
                            float(mp["spot"]),
                            float(mp_ivs.get(ord_obj.leg_id, ord_obj.entry_iv)),
                        )
                    )
                steps.append(
                    (
                        ex_obj.exit_time,
                        ex_obj.exit_spot,
                        ex_obj.exit_iv if ex_obj.exit_iv is not None else ord_obj.entry_iv,
                    )
                )

                for j in range(1, len(steps)):
                    t0_s, s0, iv0 = steps[j - 1]
                    t1_s, s1, iv1 = steps[j]
                    te = self._years_to_expiry(t0_s, ord_obj.expiry_utc)
                    gr = black76_greeks(s0, ord_obj.strike, te, iv0, ord_obj.option_type)
                    ds = s1 - s0
                    div = (iv1 - iv0) * 100.0
                    dt_days = self._days_between(t0_s, t1_s)
                    d_pnl += side_sign * ord_obj.qty * gr.delta * ds
                    g_pnl += side_sign * ord_obj.qty * 0.5 * gr.gamma * (ds * ds)
                    v_pnl += side_sign * ord_obj.qty * gr.vega * div
                    t_pnl += side_sign * ord_obj.qty * gr.theta_daily_usd * dt_days

                # Check margin liquidation if adverse short loss exhausts capital
                if ord_obj.side == "short" and cash + net_leg <= 0.05 * leg_margin and leg_margin > 0:
                    liquidated = True

                total_gross += gross_mark
                total_fee += fee_total_leg
                total_slip += slip_total_leg
                total_deliv += deliv_out
                total_cap_hits += int(cap_in) + int(cap_out)
                total_delta_pnl += d_pnl
                total_gamma_pnl += g_pnl
                total_vega_pnl += v_pnl
                total_theta_pnl += t_pnl
                total_margin += leg_margin
                total_notional += ord_obj.entry_spot * ord_obj.qty

                entry_coin = (
                    ord_obj.entry_mark_usd / ord_obj.entry_spot
                    if settle_ccy in {"BTC", "ETH"} and ord_obj.entry_spot > 0
                    else ord_obj.entry_mark_usd
                )
                exit_coin = (
                    raw_exit_mark / ex_obj.exit_spot
                    if settle_ccy in {"BTC", "ETH"} and ex_obj.exit_spot > 0
                    else raw_exit_mark
                )

                leg_records.append(
                    OptionLegRecord(
                        leg_id=ord_obj.leg_id,
                        instrument_name=ord_obj.instrument_name,
                        underlying=ord_obj.underlying,
                        option_type=ord_obj.option_type,
                        side=ord_obj.side,
                        strike=ord_obj.strike,
                        expiry_utc=ord_obj.expiry_utc,
                        qty=ord_obj.qty,
                        entry_time=fmt_utc_timestamp(ord_obj.entry_time),
                        exit_time=fmt_utc_timestamp(ex_obj.exit_time),
                        entry_price_usd=round(exec_entry_usd, 4),
                        exit_price_usd=round(exec_exit_usd, 4),
                        entry_price_coin=round(entry_coin, 6),
                        exit_price_coin=round(exit_coin, 6),
                        underlying_spot_entry=ord_obj.entry_spot,
                        underlying_spot_exit=ex_obj.exit_spot,
                        entry_iv=ord_obj.entry_iv,
                        exit_iv=ex_obj.exit_iv or ord_obj.entry_iv,
                        entry_delta=round(g_entry.delta * side_sign, 4),
                        entry_gamma=round(g_entry.gamma * side_sign, 6),
                        entry_vega=round(g_entry.vega * side_sign, 4),
                        entry_theta=round(g_entry.theta_daily_usd * side_sign, 4),
                        source_flag=ord_obj.source_flag,
                        data_age_sec=ord_obj.data_age_sec,
                        settlement_currency=settle_ccy,
                        fee_usd=round(fee_total_leg, 4),
                        spread_cost_usd=round(slip_total_leg, 4),
                        delivery_fee_usd=round(deliv_out, 4),
                        cap_hit=bool(cap_in or cap_out),
                        gross_pnl_usd=round(gross_mark, 4),
                        net_pnl_usd=round(net_leg, 4),
                    )
                )

            # Optional Perp delta hedge rebalancing across mtm_path
            if apply_hedge and self.delta_hedge_threshold is not None:
                perp_sym = f"{underlying.upper()}USDT"
                for mp in mtm_path:
                    mp_t = str(mp["time"])
                    mp_spot = float(mp["spot"])
                    mp_ivs = mp.get("ivs", {})
                    port_delta = hedge_qty
                    port_gamma = 0.0
                    port_vega = 0.0
                    port_theta = 0.0
                    for ord_obj, _ in valid_legs:
                        ss = 1.0 if ord_obj.side == "long" else -1.0
                        te = self._years_to_expiry(mp_t, ord_obj.expiry_utc)
                        gr = black76_greeks(
                            mp_spot,
                            ord_obj.strike,
                            te,
                            float(mp_ivs.get(ord_obj.leg_id, ord_obj.entry_iv)),
                            ord_obj.option_type,
                        )
                        port_delta += ss * ord_obj.qty * gr.delta
                        port_gamma += ss * ord_obj.qty * gr.gamma
                        port_vega += ss * ord_obj.qty * gr.vega
                        port_theta += ss * ord_obj.qty * gr.theta_daily_usd

                    if abs(port_delta) >= self.delta_hedge_threshold:
                        delta_adjust = -port_delta
                        if abs(hedge_qty) > 1e-9:
                            hedge_pnl_gross += (mp_spot - hedge_entry_px) * hedge_qty
                        hf, hs = compute_perp_cost(abs(delta_adjust * mp_spot), perp_sym, self.cost_config)
                        hedge_fee_total += hf
                        hedge_slip_total += hs
                        hedge_qty += delta_adjust
                        hedge_entry_px = mp_spot

                    hourly_greeks.append(
                        HourlyGreeksPoint(
                            time=fmt_utc_timestamp(mp_t),
                            spot=round(mp_spot, 2),
                            net_delta=round(port_delta, 4),
                            net_gamma=round(port_gamma, 6),
                            net_vega=round(port_vega, 4),
                            net_theta=round(port_theta, 4),
                            equity=round(cash + hedge_pnl_gross, 4),
                        )
                    )

                if abs(hedge_qty) > 1e-9:
                    exit_sp = valid_legs[0][1].exit_spot
                    hedge_pnl_gross += (exit_sp - hedge_entry_px) * hedge_qty
                    hf, hs = compute_perp_cost(abs(hedge_qty * exit_sp), perp_sym, self.cost_config)
                    hedge_fee_total += hf
                    hedge_slip_total += hs

            elif mtm_path:
                # Populate hourly_greeks even without delta hedge so Inspector Tab 5 renders
                for mp in mtm_path:
                    mp_t = str(mp["time"])
                    mp_spot = float(mp["spot"])
                    mp_ivs = mp.get("ivs", {})
                    pd_sum = pg_sum = pv_sum = pt_sum = 0.0
                    for ord_obj, _ in valid_legs:
                        ss = 1.0 if ord_obj.side == "long" else -1.0
                        te = self._years_to_expiry(mp_t, ord_obj.expiry_utc)
                        gr = black76_greeks(
                            mp_spot,
                            ord_obj.strike,
                            te,
                            float(mp_ivs.get(ord_obj.leg_id, ord_obj.entry_iv)),
                            ord_obj.option_type,
                        )
                        pd_sum += ss * ord_obj.qty * gr.delta
                        pg_sum += ss * ord_obj.qty * gr.gamma
                        pv_sum += ss * ord_obj.qty * gr.vega
                        pt_sum += ss * ord_obj.qty * gr.theta_daily_usd
                    hourly_greeks.append(
                        HourlyGreeksPoint(
                            time=fmt_utc_timestamp(mp_t),
                            spot=round(mp_spot, 2),
                            net_delta=round(pd_sum, 4),
                            net_gamma=round(pg_sum, 6),
                            net_vega=round(pv_sum, 4),
                            net_theta=round(pt_sum, 4),
                            equity=round(cash, 4),
                        )
                    )

            total_gross += hedge_pnl_gross
            total_fee += hedge_fee_total
            total_slip += hedge_slip_total
            net_pnl = total_gross - total_fee - total_slip - total_deliv
            residual_pnl = total_gross - (
                total_delta_pnl + total_gamma_pnl + total_vega_pnl + total_theta_pnl + hedge_pnl_gross
            )
            cash += net_pnl
            peak_eq = max(peak_eq, cash)
            dd_pct = ((cash - peak_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0

            first_ord, first_ex = valid_legs[0]
            ent_t = fmt_utc_timestamp(first_ord.entry_time)
            ex_t = fmt_utc_timestamp(first_ex.exit_time)
            bh_eq = self.initial_capital * (first_ex.exit_spot / max(spot0, 1e-9))

            equity_curve.append(
                EquityPoint(
                    time=ex_t,
                    equity=round(cash, 4),
                    drawdown_pct=round(dd_pct, 4),
                    buy_hold_equity=round(bh_eq, 4),
                    margin_used_usd=round(total_margin, 2),
                )
            )
            trades.append(
                EngineTrade(
                    trade_id=idx,
                    asset=f"{underlying.upper()}-OPTIONS",
                    instrument_class="options",
                    side=struct_type,
                    qty=round(sum(o.qty for o, _ in valid_legs), 4),
                    entry_time=ent_t,
                    exit_time=ex_t,
                    entry_price=round(first_ord.entry_mark_usd, 4),
                    exit_price=round(leg_records[0].exit_price_usd, 4),
                    notional_usd=round(total_notional, 2),
                    gross_pnl_usd=round(total_gross, 4),
                    fee_usd=round(total_fee, 4),
                    slippage_usd=round(total_slip, 4),
                    delivery_fee_usd=round(total_deliv, 4),
                    net_pnl_usd=round(net_pnl, 4),
                    return_pct=round(
                        (net_pnl / max(1.0, total_margin if total_margin > 0 else self.initial_capital))
                        * 100.0,
                        4,
                    ),
                    holding_hours=round(self._days_between(ent_t, ex_t) * 24.0, 2),
                    delta_pnl_usd=round(total_delta_pnl, 4),
                    gamma_pnl_usd=round(total_gamma_pnl, 4),
                    vega_pnl_usd=round(total_vega_pnl, 4),
                    theta_pnl_usd=round(total_theta_pnl, 4),
                    residual_pnl_usd=round(residual_pnl, 4),
                    margin_used_usd=round(total_margin, 2),
                    cap_hits=total_cap_hits,
                    liquidated=liquidated,
                    exit_reason="liquidation" if liquidated else first_ex.exit_reason,
                    entry_reason=first_ord.reason,
                    equity_after_usd=round(cash, 4),
                    legs=leg_records,
                )
            )

        metrics = compute_unified_metrics(
            trades=trades,
            equity_curve=equity_curve,
            initial_capital=self.initial_capital,
            timeframe=timeframe,
        )
        return EngineRunResult(
            strategy_id=strategy_id,
            asset=f"{underlying.upper()}-OPTIONS",
            timeframe=timeframe,
            instrument_class="options",
            cost_mode=self.cost_config.mode,
            status=metrics.status,
            metrics=metrics,
            trades=trades,
            equity_curve=equity_curve,
            hourly_greeks=hourly_greeks,
            skipped_quotes=skipped_quotes,
        )

    @staticmethod
    def _days_between(t1: str, t2: str) -> float:
        try:
            d1 = datetime.fromisoformat(t1.replace("Z", "+00:00").replace(" ", "T"))
            d2 = datetime.fromisoformat(t2.replace("Z", "+00:00").replace(" ", "T"))
            return max(0.0, (d2 - d1).total_seconds() / 86400.0)
        except ValueError:
            return 0.0
