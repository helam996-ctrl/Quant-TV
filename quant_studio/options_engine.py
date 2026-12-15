import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from quant_studio.config import BYBIT_OPTIONS_FEES, resolve_cost_settings

ROOT_DIR = Path(__file__).resolve().parent.parent
OPTIONS_NORM_DIR = ROOT_DIR / "data" / "options_normalized"
_INST_EXPIRY_RE = re.compile(r"^[A-Z0-9]+-(\d{1,2}[A-Z]{3}\d{2})-")


def parse_instrument_expiry_ms(instrument_name: str) -> Optional[int]:
    m = _INST_EXPIRY_RE.match(str(instrument_name))
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group(1), "%d%b%y").replace(hour=8, minute=0, second=0, tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def black76_greeks(forward: float, strike: float, t_years: float, iv: float, option_type: str) -> Dict[str, float]:
    if forward <= 0 or strike <= 0 or t_years <= 0 or iv <= 0:
        return {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
    sqt = math.sqrt(t_years)
    d1 = (math.log(forward / strike) + 0.5 * iv * iv * t_years) / (iv * sqt)
    d2 = d1 - iv * sqt
    pdf = norm.pdf(d1)
    delta = float(norm.cdf(d1)) if option_type == "C" else float(norm.cdf(d1) - 1.0)
    gamma = float(pdf / (forward * iv * sqt))
    vega = float(forward * pdf * sqt / 100.0)
    theta = float(-(forward * pdf * iv) / (2.0 * sqt) / 365.0)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def compute_bybit_trading_fee(
    underlying_index_price: float,
    option_price_usd: float,
    qty: float,
    maker_fills: bool = False,
    fee_mult: float = 1.0,
    rate_override: Optional[float] = None,
) -> Tuple[float, bool]:
    if qty <= 0 or underlying_index_price <= 0:
        return 0.0, False
    rate = rate_override if rate_override is not None else (
        BYBIT_OPTIONS_FEES["maker_fee_rate"] if maker_fills else BYBIT_OPTIONS_FEES["taker_fee_rate"]
    )
    rate *= fee_mult
    raw_fee = rate * underlying_index_price * qty
    cap_fee = BYBIT_OPTIONS_FEES["fee_cap_pct"] * max(option_price_usd, 0.0) * qty
    cap_hit = raw_fee > cap_fee
    return min(raw_fee, cap_fee), cap_hit


def compute_bybit_delivery_fee(
    underlying: str,
    settlement_spot: float,
    strike: float,
    option_type: str,
    qty: float,
    fee_mult: float = 1.0,
) -> float:
    itm = (settlement_spot > strike) if option_type == "C" else (settlement_spot < strike)
    if not itm or qty <= 0 or settlement_spot <= 0:
        return 0.0
    rate = BYBIT_OPTIONS_FEES["delivery_fee_rates"].get(underlying.upper(), 0.0002) * fee_mult
    return rate * settlement_spot * qty


@dataclass
class OptionRow:
    timestamp: int
    instrument_name: str
    underlying: str
    expiry: int
    strike: float
    option_type: str
    bid_price_usd: float
    ask_price_usd: float
    mark_price_usd: float
    mark_iv: float
    index_price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    open_interest: float
    volume_24h: float
    dte: float

    def to_raw_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "instrument_name": self.instrument_name,
            "expiry": self.expiry,
            "strike": self.strike,
            "option_type": self.option_type,
            "bid_price_usd": self.bid_price_usd,
            "ask_price_usd": self.ask_price_usd,
            "mark_price_usd": self.mark_price_usd,
            "mark_iv": self.mark_iv,
            "index_price": self.index_price,
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "open_interest": self.open_interest,
            "volume_24h": self.volume_24h,
            "dte": round(self.dte, 3),
        }


class ChainView:
    def __init__(self, rows: List[OptionRow], spot: float, iv_hist: List[float]) -> None:
        self._rows = rows
        self._spot = spot
        self._iv_hist = iv_hist
        self._by_name = {r.instrument_name: r for r in rows}

    def all(self) -> List[OptionRow]:
        return list(self._rows)

    def get(self, name: str) -> Optional[OptionRow]:
        return self._by_name.get(name)

    def expiries(self) -> List[int]:
        return sorted({r.expiry for r in self._rows if r.dte > 0})

    def filter(
        self,
        type: Optional[str] = None,
        expiry: Optional[int] = None,
        min_dte: Optional[float] = None,
        max_dte: Optional[float] = None,
        option_type: Optional[str] = None,
        dte_min: Optional[float] = None,
        dte_max: Optional[float] = None,
    ) -> List[OptionRow]:
        raw_t = type or option_type
        t = raw_t.upper()[0] if raw_t else None
        lo = min_dte if min_dte is not None else dte_min
        hi = max_dte if max_dte is not None else dte_max
        return [
            r for r in self._rows
            if (not t or r.option_type == t)
            and (expiry is None or r.expiry == expiry)
            and (lo is None or r.dte >= lo)
            and (hi is None or r.dte <= hi)
        ]

    def pick(self, type: str = "C", dte: float = 7.0, delta: Optional[float] = None, strike: Optional[float] = None) -> Optional[OptionRow]:
        t = type.upper()[0]
        cands = [r for r in self._rows if r.option_type == t and r.dte > 0.05 and r.mark_price_usd > 0]
        if not cands:
            return None
        target_exp = min({(abs(r.dte - dte), r.expiry) for r in cands})[1]
        sub = [r for r in cands if r.expiry == target_exp]
        if delta is not None:
            valid = [r for r in sub if math.isfinite(r.delta)]
            return min(valid, key=lambda r: abs(r.delta - delta)) if valid else None
        if strike is not None:
            return min(sub, key=lambda r: abs(r.strike - strike))
        return min(sub, key=lambda r: abs(r.strike - self._spot))

    def atm(self, dte: float = 7.0, type: str = "C") -> Optional[OptionRow]:
        return self.pick(type=type, dte=dte, strike=self._spot)

    def iv_rank(self, lookback: int = 30) -> float:
        if len(self._iv_hist) < 2:
            return 50.0
        w = self._iv_hist[-max(2, lookback):]
        lo, hi = min(w), max(w)
        return round(100.0 * (w[-1] - lo) / (hi - lo), 2) if hi > lo else 50.0


@dataclass
class OpenLeg:
    row: OptionRow
    side: int
    qty: float
    entry_time: int
    entry_spot: float
    entry_fill_usd: float
    entry_fee: float
    entry_cap_hit: bool
    margin_used: float
    entry_snapshot: List[Dict[str, Any]]
    entry_regime: int
    tag: str


class OptionsContext:
    def __init__(self, engine: "BybitOptionsEngine") -> None:
        self._engine = engine
        self.time: datetime = datetime.now(timezone.utc)
        self.timestamp_ms: int = 0
        self.spot: float = 0.0
        self.equity: float = 0.0
        self.cash: float = 0.0
        self.iv: float = 0.0
        self.regime: int = -1
        self.chain: ChainView = ChainView([], 0.0, [])
        self.positions: List[OpenLeg] = []
        self.greeks: Dict[str, float] = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0}

    def _resolve_contract(self, contract: Any) -> Optional[OptionRow]:
        return self.chain.get(contract) if isinstance(contract, str) else contract

    def long(self, contract: Any, qty: float = 1.0, tag: str = "long") -> bool:
        row = self._resolve_contract(contract)
        return self._engine._open_leg(row, 1, qty, tag) if row is not None else False

    def short(self, contract: Any, qty: float = 1.0, tag: str = "short") -> bool:
        row = self._resolve_contract(contract)
        return self._engine._open_leg(row, -1, qty, tag) if row is not None else False

    def buy(self, contract: Any, qty: float = 1.0, tag: str = "long") -> bool:
        return self.long(contract, qty=qty, tag=tag)

    def sell(self, contract: Any, qty: float = 1.0, tag: str = "short") -> bool:
        return self.short(contract, qty=qty, tag=tag)

    def close(self, leg: Optional[OpenLeg] = None, reason: str = "strategy_close") -> float:
        return self._engine._close_legs([leg] if leg else list(self._engine.open_legs), reason)


class BybitOptionsEngine:
    def __init__(
        self,
        df: pd.DataFrame,
        cost_cfg: Optional[Dict[str, Any]] = None,
        initial_capital: float = 10_000.0,
        regime_map: Optional[Dict[int, int]] = None,
    ) -> None:
        self.df = df
        self.costs = resolve_cost_settings(cost_cfg)
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.equity = float(initial_capital)
        self.open_legs: List[OpenLeg] = []
        self.closed_trades: List[Dict[str, Any]] = []
        self.equity_series: List[Dict[str, Any]] = []
        self._cur_ts = 0
        self._cur_spot = 0.0
        self._cur_regime = -1
        self._cur_chain: Optional[ChainView] = None
        self._iv_hist: List[float] = []
        self._regime_map = regime_map or {}

    def _fill_bid_ask(self, r: OptionRow, side: int) -> Optional[float]:
        px = r.ask_price_usd if side > 0 else r.bid_price_usd
        if not math.isfinite(px) or px <= 0:
            return None
        spread_mult = float(self.costs["spread_mult"])
        if spread_mult != 1.0 and r.mark_price_usd > 0:
            half = abs(px - r.mark_price_usd) * spread_mult
            px = r.mark_price_usd + half if side > 0 else max(0.01, r.mark_price_usd - half)
        return px

    def _margin_for_leg(self, r: OptionRow, side: int, qty: float, spot: float) -> float:
        if side > 0:
            return 0.0
        otm = max(0.0, r.strike - spot) if r.option_type == "C" else max(0.0, spot - r.strike)
        unit_m = max(
            BYBIT_OPTIONS_FEES["short_otm_floor_pct"] * spot + r.mark_price_usd,
            BYBIT_OPTIONS_FEES["short_max_pct"] * spot - otm + r.mark_price_usd,
        )
        return unit_m * qty

    def _open_leg(self, r: OptionRow, side: int, qty: float, tag: str) -> bool:
        fill_usd = self._fill_bid_ask(r, side)
        if fill_usd is None or qty <= 0:
            return False
        fee, cap_hit = compute_bybit_trading_fee(
            r.index_price,
            fill_usd,
            qty,
            maker_fills=bool(self.costs["maker_fills"]),
            fee_mult=float(self.costs["fee_mult"]),
            rate_override=self.costs.get("opt_taker_fee"),
        )
        m_req = self._margin_for_leg(r, side, qty, self._cur_spot)
        cur_m = sum(l.margin_used for l in self.open_legs)
        if cur_m + m_req > max(0.0, self.equity):
            return False
        self.cash -= side * fill_usd * qty + fee
        snap = [x.to_raw_dict() for x in (self._cur_chain.all() if self._cur_chain else []) if x.expiry == r.expiry][:20]
        self.open_legs.append(OpenLeg(
            row=r,
            side=side,
            qty=float(qty),
            entry_time=self._cur_ts,
            entry_spot=self._cur_spot,
            entry_fill_usd=fill_usd,
            entry_fee=fee,
            entry_cap_hit=cap_hit,
            margin_used=m_req,
            entry_snapshot=snap,
            entry_regime=self._cur_regime,
            tag=tag,
        ))
        return True

    def _close_legs(self, legs: List[OpenLeg], reason: str, expiry_spot: Optional[float] = None) -> float:
        tot_net = 0.0
        is_exp = expiry_spot is not None
        for l in legs:
            if l not in self.open_legs:
                continue
            r_now = self._cur_chain.get(l.row.instrument_name) if self._cur_chain else None
            if is_exp:
                s_ex = float(expiry_spot)
                exit_usd = max(s_ex - l.row.strike, 0.0) if l.row.option_type == "C" else max(l.row.strike - s_ex, 0.0)
                exit_fee, exit_cap = 0.0, False
                deliv_fee = compute_bybit_delivery_fee(l.row.underlying, s_ex, l.row.strike, l.row.option_type, l.qty, float(self.costs["fee_mult"]))
            else:
                px = self._fill_bid_ask(r_now, -l.side) if r_now else None
                exit_usd = px if px is not None else l.row.mark_price_usd
                exit_fee, exit_cap = compute_bybit_trading_fee(
                    self._cur_spot,
                    exit_usd,
                    l.qty,
                    maker_fills=bool(self.costs["maker_fills"]),
                    fee_mult=float(self.costs["fee_mult"]),
                )
                deliv_fee = 0.0

            self.cash += l.side * exit_usd * l.qty - exit_fee - deliv_fee
            gross = l.side * (exit_usd - l.entry_fill_usd) * l.qty
            tot_fee = l.entry_fee + exit_fee + deliv_fee
            net = gross - tot_fee
            tot_net += net
            rom = (net / l.margin_used * 100.0) if l.margin_used > 0 else 0.0
            exit_snap = [x.to_raw_dict() for x in (self._cur_chain.all() if self._cur_chain else []) if x.expiry == l.row.expiry][:20]
            self.closed_trades.append({
                "trade_id": len(self.closed_trades) + 1,
                "instrument_name": l.row.instrument_name,
                "side": "Long" if l.side > 0 else "Short",
                "qty": l.qty,
                "entry_time": l.entry_time // 1000,
                "exit_time": self._cur_ts // 1000,
                "entry_price": round(l.entry_fill_usd, 4),
                "exit_price": round(exit_usd, 4),
                "fee": round(l.entry_fee + exit_fee, 4),
                "fees_usd": round(l.entry_fee + exit_fee, 4),
                "cap_hit": l.entry_cap_hit or exit_cap,
                "delivery_fee": round(deliv_fee, 4),
                "delivery_fee_usd": round(deliv_fee, 4),
                "margin_used": round(l.margin_used, 2),
                "margin_used_usd": round(l.margin_used, 2),
                "return_on_margin_pct": round(rom, 2),
                "gross_pnl_usd": round(gross, 2),
                "net_pnl_usd": round(net, 2),
                "hmm_regime": l.entry_regime,
                "exit_reason": reason,
                "loss_cause": "profit" if net >= 0 else ("fees" if tot_fee > abs(gross) * 0.5 else ("expiry_assignment" if is_exp else "adverse_spot_move")),
                "entry_chain_snapshot": l.entry_snapshot,
                "exit_chain_snapshot": exit_snap,
            })
            self.open_legs.remove(l)
        return tot_net

    def run(self, on_bar_fn) -> Dict[str, Any]:
        ctx = OptionsContext(self)
        for ts_ms, grp in self.df.groupby("timestamp", sort=True):
            self._cur_ts = int(ts_ms)
            self._cur_spot = float(grp["index_price"].median())
            self._cur_regime = int(self._regime_map.get(self._cur_ts, -1))
            rows: List[OptionRow] = []
            for r in grp.itertuples(index=False):
                dte = float(r.dte)
                iv = float(r.mark_iv) if math.isfinite(r.mark_iv) else 0.6
                delta, gamma, vega, theta = float(r.delta), float(r.gamma), float(r.vega), float(r.theta)
                if not math.isfinite(delta) and dte > 0:
                    g = black76_greeks(self._cur_spot, float(r.strike), dte / 365.0, iv, str(r.option_type))
                    delta, gamma, vega, theta = g["delta"], g["gamma"], g["vega"], g["theta"]
                rows.append(OptionRow(
                    timestamp=self._cur_ts,
                    instrument_name=str(r.instrument_name),
                    underlying=str(r.underlying),
                    expiry=int(r.expiry),
                    strike=float(r.strike),
                    option_type=str(r.option_type),
                    bid_price_usd=float(r.bid_price_usd),
                    ask_price_usd=float(r.ask_price_usd),
                    mark_price_usd=float(r.mark_price_usd),
                    mark_iv=iv,
                    index_price=self._cur_spot,
                    delta=delta,
                    gamma=gamma,
                    vega=vega,
                    theta=theta,
                    open_interest=float(r.open_interest),
                    volume_24h=float(r.volume_24h),
                    dte=dte,
                ))
            self._cur_chain = ChainView(rows, self._cur_spot, self._iv_hist)
            atm_c = self._cur_chain.atm(dte=7.0, type="C")
            if atm_c:
                self._iv_hist.append(atm_c.mark_iv)

            expiring = [l for l in self.open_legs if self._cur_ts >= l.row.expiry]
            if expiring:
                self._close_legs(expiring, "expiry_settlement", expiry_spot=self._cur_spot)

            opt_mtm = sum(
                l.side * (self._cur_chain.get(l.row.instrument_name).mark_price_usd if self._cur_chain.get(l.row.instrument_name) else l.row.mark_price_usd) * l.qty
                for l in self.open_legs
            )
            self.equity = self.cash + opt_mtm

            ctx.timestamp_ms = self._cur_ts
            ctx.time = datetime.fromtimestamp(self._cur_ts / 1000.0, tz=timezone.utc)
            ctx.spot = self._cur_spot
            ctx.equity = self.equity
            ctx.cash = self.cash
            ctx.iv = atm_c.mark_iv if atm_c else 0.0
            ctx.regime = self._cur_regime
            ctx.chain = self._cur_chain
            ctx.positions = list(self.open_legs)
            ctx.greeks = {
                "delta": sum(l.side * l.row.delta * l.qty for l in self.open_legs),
                "gamma": sum(l.side * l.row.gamma * l.qty for l in self.open_legs),
                "vega": sum(l.side * l.row.vega * l.qty for l in self.open_legs),
                "theta": sum(l.side * l.row.theta * l.qty for l in self.open_legs),
            }
            on_bar_fn(ctx)
            self.equity_series.append({"time": self._cur_ts // 1000, "equity": round(self.equity, 2), "value": round(self.equity, 2)})

        if self.open_legs:
            self._close_legs(list(self.open_legs), "end_of_backtest")
        return {"trades": self.closed_trades, "equity": self.equity_series}
