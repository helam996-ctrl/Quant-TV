"""Backtest Engine for 'Unconventional Weekly Hedged Calendar Spread' on Deribit Options.

Strict Rules:
1. Entry Timing & Frequency:
   - Enter once per weekly cycle (Friday 12:00 UTC using causal 08:00-12:00 UTC chain & DVOL).
   - Hold through current-week Friday 08:00 UTC expiry.
2. Strike Selection & 4-Leg Setup:
   - Target Premium = DVOL * 2.0 (in USD).
   - Sell 1 current-week OTM Call & 1 current-week OTM Put closest to Target Premium.
   - Buy 1 next-week OTM Call & 1 next-week OTM Put with premium slightly higher than sold leg.
3. Range-Breach Adjustments (at most once per cycle, >= 2h before expiry):
   - Upside Breach (Spot > Short Call strike): close both Put legs; sell 1 next-week Put matching Long Call price.
   - Downside Breach (Spot < Short Put strike): close both Call legs; buy 1 additional next-week Put.
4. Exit & Strict Stop-Loss Rules:
   - 75% Max-Loss Hard Stop: compute upfront defined max loss; exit all remaining legs immediately if P&L <= -0.75 * max_loss.
   - Normal Expiry Exit: settle remaining legs at current-week expiry (08:00 UTC).

Runs Base and 2x Stress cost models, Split-Half stability (Y1 vs Y2), Ex-Top-5 winners,
and 1,000-shuffle Monte Carlo (5th percentile return & 95th percentile drawdown).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

ROOT_DIR = Path(__file__).resolve().parent.parent
DERIBIT_DIR = ROOT_DIR / "data" / "deribit"
OUTPUT_JSON = ROOT_DIR / "outputs" / "options_strategy_results.json"

SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)
MS_PER_HOUR = 3_600_000
MS_PER_YEAR = 365.25 * 86_400_000.0
INITIAL_CAPITAL = 10_000.0


def black76_price(F: float, K: float, T_years: float, sigma: float, opt_type: str) -> float:
    """European Black-76 option USD value (r = 0 for Deribit crypto forward)."""
    if F <= 0.0 or K <= 0.0:
        return 0.0
    if T_years <= 0.0:
        return max(F - K, 0.0) if opt_type == "C" else max(K - F, 0.0)
    if sigma <= 1e-6:
        return max(F - K, 0.0) if opt_type == "C" else max(K - F, 0.0)
    sqt = math.sqrt(T_years)
    vsqt = sigma * sqt
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T_years) / vsqt
    d2 = d1 - vsqt
    nd1 = float(ndtr(d1))
    nd2 = float(ndtr(d2))
    if opt_type == "C":
        return max(0.0, F * nd1 - K * nd2)
    return max(0.0, K * (1.0 - nd2) - F * (1.0 - nd1))


def black76_delta(F: float, K: float, T_years: float, sigma: float, opt_type: str) -> float:
    if F <= 0.0 or K <= 0.0 or T_years <= 0.0 or sigma <= 1e-6:
        if opt_type == "C":
            return 1.0 if F > K else 0.0
        return -1.0 if F < K else 0.0
    vsqt = sigma * math.sqrt(T_years)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T_years) / vsqt
    nd1 = float(ndtr(d1))
    return nd1 if opt_type == "C" else nd1 - 1.0


@dataclass
class Leg:
    name: str
    side: int  # +1 long, -1 short
    expiry: date
    exp_ms: int
    strike: float
    option_type: str
    entry_price_usd: float
    entry_iv: float
    qty: float
    tag: str
    is_open: bool = True
    exit_price_usd: float = 0.0
    entry_cost_usd: float = 0.0
    exit_cost_usd: float = 0.0


class HourlyOptionMarket:
    """Fast, strictly causal hourly market state built from validated Deribit Parquets."""

    def __init__(self, asset: str) -> None:
        self.asset = asset
        self.spot_by_hr: dict[int, float] = {}
        self.dvol_by_hr: dict[int, float] = {}
        # (hr_ms, expiry, option_type, strike) -> (vwap_usd, iv, vol)
        self.quotes: dict[tuple[int, date, str, float], tuple[float, float, float]] = {}
        # (hr_ms, expiry) -> [(delta_eq, iv)] sorted by delta_eq
        self.smiles: dict[tuple[int, date], tuple[np.ndarray, np.ndarray]] = {}
        # date -> sorted list of Friday expiries available
        self.fridays: list[date] = []
        self._load()

    def _load(self) -> None:
        # 1. Load hourly DVOL
        dv_df = pd.read_parquet(DERIBIT_DIR / "dvol" / f"{self.asset}_dvol_hourly.parquet")
        for r in dv_df.itertuples(index=False):
            hr_ms = (int(r.timestamp) // MS_PER_HOUR) * MS_PER_HOUR
            self.dvol_by_hr[hr_ms] = float(r.close)

        # 2. Load option trades month-by-month -> aggregate strictly causal 1H bars
        t_root = DERIBIT_DIR / "trades" / self.asset
        month_dirs = sorted(p for p in t_root.glob("*/*") if p.is_dir())
        spot_acc: dict[int, list[float]] = defaultdict(list)
        raw_smiles: dict[tuple[int, date], list[tuple[float, float]]] = defaultdict(list)

        cols = ["timestamp", "expiry", "strike", "option_type", "price", "amount", "iv", "delta", "index_price"]
        for mdir in month_dirs:
            files = list(mdir.glob("*.parquet"))
            if not files:
                continue
            df = pd.read_parquet(files, columns=cols, engine="pyarrow")
            if df.empty:
                continue
            df = df[df["iv"].between(0.01, 50.0, inclusive="both") & (df["price"] > 0.0) & (df["amount"] > 0.0) & (df["index_price"] > 0.0)].copy()
            if df.empty:
                continue

            # Floor trade timestamp into the closed hour bar it completes at: ceil to next hour boundary
            # i.e. trades in (h - 1h, h] belong to bar closing at h!
            ts_arr = df["timestamp"].to_numpy(dtype=np.int64)
            hr_close = ((ts_arr + MS_PER_HOUR - 1) // MS_PER_HOUR) * MS_PER_HOUR
            df["hr_ms"] = hr_close
            df["usd_px"] = df["price"] * df["index_price"]
            df["w_usd"] = df["usd_px"] * df["amount"]
            df["w_iv"] = df["iv"] * df["amount"]
            df["w_idx"] = df["index_price"] * df["amount"]

            grp = df.groupby(["hr_ms", "expiry", "option_type", "strike"], as_index=False).agg(
                w_usd=("w_usd", "sum"),
                w_iv=("w_iv", "sum"),
                w_idx=("w_idx", "sum"),
                amt=("amount", "sum"),
                delta=("delta", "mean"),
            )
            grp["vwap_usd"] = grp["w_usd"] / grp["amt"]
            grp["iv_vwap"] = grp["w_iv"] / grp["amt"]
            grp["idx_vwap"] = grp["w_idx"] / grp["amt"]

            for row in grp.itertuples(index=False):
                hm = int(row.hr_ms)
                exp = row.expiry
                ot = str(row.option_type)
                k = float(row.strike)
                v_usd = float(row.vwap_usd)
                iv_v = float(row.iv_vwap)
                amt_v = float(row.amt)
                idx_v = float(row.idx_vwap)
                d_v = float(row.delta)
                self.quotes[(hm, exp, ot, k)] = (v_usd, iv_v, amt_v)
                spot_acc[hm].append(idx_v)
                if math.isfinite(d_v):
                    deq = d_v if ot == "C" else (1.0 + d_v)
                    raw_smiles[(hm, exp)].append((deq, iv_v))

        for hm, vals in spot_acc.items():
            self.spot_by_hr[hm] = float(np.median(vals))

        # Fill any missing hour spots linearly up to 6h or from perpetual daily if needed
        idx_df = pd.read_parquet(DERIBIT_DIR / "index_price" / f"{self.asset}_index_daily.parquet")
        for r in idx_df.itertuples(index=False):
            day_hr = (int(r.timestamp) // MS_PER_HOUR) * MS_PER_HOUR
            self.spot_by_hr.setdefault(day_hr, float(r.close))

        for key, pts in raw_smiles.items():
            pts_sorted = sorted(pts, key=lambda x: x[0])
            xs = np.asarray([p[0] for p in pts_sorted], dtype=np.float64)
            ys = np.asarray([p[1] for p in pts_sorted], dtype=np.float64)
            self.smiles[key] = (xs, ys)

        all_exps = sorted({k[1] for k in self.quotes.keys()})
        self.fridays = [e for e in all_exps if pd.Timestamp(e).weekday() == 4]

    def get_spot(self, hr_ms: int) -> float | None:
        if hr_ms in self.spot_by_hr:
            return self.spot_by_hr[hr_ms]
        for back in range(1, 25):
            px = self.spot_by_hr.get(hr_ms - back * MS_PER_HOUR)
            if px is not None:
                return px
        return None

    def get_dvol(self, hr_ms: int) -> float | None:
        if hr_ms in self.dvol_by_hr:
            return self.dvol_by_hr[hr_ms]
        for back in range(1, 7):
            v = self.dvol_by_hr.get(hr_ms - back * MS_PER_HOUR)
            if v is not None:
                return v
        return None

    def get_chain_window(self, end_hr_ms: int, hours_back: int, expiry: date) -> dict[tuple[str, float], tuple[float, float, float]]:
        """Collect latest traded VWAP USD price per (option_type, strike) over (end_hr - hours_back, end_hr]."""
        out: dict[tuple[str, float], tuple[float, float, float]] = {}
        if not hasattr(self, "_by_hr_exp"):
            bhe: dict[tuple[int, date], list[tuple[str, float, float, float, float]]] = defaultdict(list)
            for (hm, exp, ot, k), (px, iv, vol) in self.quotes.items():
                bhe[(hm, exp)].append((ot, k, px, iv, vol))
            self._by_hr_exp = bhe

        for h_off in range(hours_back - 1, -1, -1):
            hm = end_hr_ms - h_off * MS_PER_HOUR
            for ot, k, px, iv, vol in self._by_hr_exp.get((hm, expiry), []):
                out[(ot, k)] = (px, iv, vol)
        return out

    def price_leg_mtm(self, hr_ms: int, leg: Leg, spot: float) -> tuple[float, float, bool]:
        """Return (usd_price, iv_used, from_real_trade) at closed hour hr_ms."""
        q = self.quotes.get((hr_ms, leg.expiry, leg.option_type, leg.strike))
        if q is not None:
            return q[0], q[1], True

        # Fallback: Black-76 using time-hr_ms expiry smile IV (or DVOL / entry_iv)
        T_yr = max(0.0, (leg.exp_ms - hr_ms) / MS_PER_YEAR)
        if T_yr <= 0.0:
            intr = max(spot - leg.strike, 0.0) if leg.option_type == "C" else max(leg.strike - spot, 0.0)
            return intr, leg.entry_iv, False

        iv_est = leg.entry_iv
        sm = self.smiles.get((hr_ms, leg.expiry))
        if sm is not None:
            xs, ys = sm
            approx_d = black76_delta(spot, leg.strike, T_yr, leg.entry_iv, leg.option_type)
            deq = approx_d if leg.option_type == "C" else (1.0 + approx_d)
            iv_est = float(np.interp(deq, xs, ys))
        else:
            dv = self.get_dvol(hr_ms)
            if dv is not None and dv > 1.0:
                iv_est = 0.5 * leg.entry_iv + 0.5 * (dv / 100.0)

        px = black76_price(spot, leg.strike, T_yr, iv_est, leg.option_type)
        return px, iv_est, False


def _leg_cost(opt_usd: float, spot: float, qty: float, stress: bool, is_settlement: bool = False) -> float:
    if qty <= 0.0 or spot <= 0.0:
        return 0.0
    mult = 2.0 if stress else 1.0
    if is_settlement:
        if opt_usd <= 0.0:
            return 0.0
        fee_unit = min(0.00015 * spot, 0.125 * opt_usd) * mult
        return fee_unit * qty
    fee_unit = min(0.0003 * spot, 0.125 * max(opt_usd, 1e-6)) * mult
    slip_unit = max(0.015 * opt_usd, 0.0001 * spot) * mult
    return (fee_unit + slip_unit) * qty


def _compute_defined_max_loss_unit(
    S0: float,
    legs: list[Leg],
    cur_exp_ms: int,
) -> float:
    """Compute conservative upfront 1-unit Defined Max Loss across scenario grid + wing bounds."""
    net_debit = sum(l.side * l.entry_price_usd for l in legs)
    sc = next(l for l in legs if l.tag == "SHORT_CUR_CALL")
    sp = next(l for l in legs if l.tag == "SHORT_CUR_PUT")
    lc = next(l for l in legs if l.tag == "LONG_NXT_CALL")
    lp = next(l for l in legs if l.tag == "LONG_NXT_PUT")

    # Asymptotic worst-case loss at cur_exp when K_lc >= K_sc or K_lp <= K_sp
    asymp_upside = max(0.0, lc.strike - sc.strike) + net_debit
    asymp_downside = max(0.0, sp.strike - lp.strike) + net_debit

    T_nxt_at_cur = max((lc.exp_ms - cur_exp_ms) / MS_PER_YEAR, 1.0 / 365.25)
    grid_s = sorted(
        set(list(np.linspace(0.45 * S0, 1.75 * S0, 65)) + [sp.strike, lp.strike, sc.strike, lc.strike, S0])
    )
    worst_grid_loss = 0.0
    for s_val in grid_s:
        val_sc = -max(s_val - sc.strike, 0.0)
        val_sp = -max(sp.strike - s_val, 0.0)
        val_lc = black76_price(float(s_val), lc.strike, T_nxt_at_cur, lc.entry_iv, "C")
        val_lp = black76_price(float(s_val), lp.strike, T_nxt_at_cur, lp.entry_iv, "P")
        pnl_u = (val_sc + val_sp + val_lc + val_lp) - net_debit
        if -pnl_u > worst_grid_loss:
            worst_grid_loss = -pnl_u

    return max(1e-6, asymp_upside, asymp_downside, worst_grid_loss)


def run_asset_backtest(mkt: HourlyOptionMarket, stress: bool = False) -> dict[str, Any]:
    """Run all weekly Friday cycles cleanly on one asset (BTC or ETH)."""
    equity = INITIAL_CAPITAL
    cycles: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    hourly_spot_marks: list[dict[str, Any]] = []

    fridays_set = set(mkt.fridays)
    # Build sorted list of consecutive weekly cycles (Fri_t -> cur_exp = Fri_t + 7d, nxt_exp = Fri_t + 14d)
    min_hr = min(mkt.quotes.keys(), key=lambda x: x[0])[0]
    max_hr = max(mkt.quotes.keys(), key=lambda x: x[0])[0]
    start_fri = pd.Timestamp(min_hr, unit="ms", tz="UTC").date()
    while pd.Timestamp(start_fri).weekday() != 4:
        start_fri = (pd.Timestamp(start_fri) + pd.Timedelta(days=1)).date()

    all_cycle_fridays: list[date] = []
    cur_f = start_fri
    end_limit = pd.Timestamp(max_hr, unit="ms", tz="UTC").date()
    while (pd.Timestamp(cur_f) + pd.Timedelta(days=7)).date() <= end_limit:
        cur_exp = (pd.Timestamp(cur_f) + pd.Timedelta(days=7)).date()
        nxt_exp = (pd.Timestamp(cur_f) + pd.Timedelta(days=14)).date()
        if cur_exp in fridays_set and nxt_exp in fridays_set:
            all_cycle_fridays.append(cur_f)
        cur_f = cur_exp

    skipped_cycles = 0
    for wk_idx, entry_date in enumerate(all_cycle_fridays, 1):
        cur_exp = (pd.Timestamp(entry_date) + pd.Timedelta(days=7)).date()
        nxt_exp = (pd.Timestamp(entry_date) + pd.Timedelta(days=14)).date()

        # Enter at Friday 12:00 UTC strictly using causal [08:00, 12:00] morning window + DVOL at 12:00 UTC
        entry_hr_ms = int(pd.Timestamp(year=entry_date.year, month=entry_date.month, day=entry_date.day, hour=12, tz="UTC").timestamp() * 1000)
        cur_exp_ms = int(pd.Timestamp(year=cur_exp.year, month=cur_exp.month, day=cur_exp.day, hour=8, tz="UTC").timestamp() * 1000)
        nxt_exp_ms = int(pd.Timestamp(year=nxt_exp.year, month=nxt_exp.month, day=nxt_exp.day, hour=8, tz="UTC").timestamp() * 1000)

        S0 = mkt.get_spot(entry_hr_ms)
        dvol = mkt.get_dvol(entry_hr_ms)
        if S0 is None or dvol is None or equity <= 0.0:
            skipped_cycles += 1
            continue

        cur_chain = mkt.get_chain_window(entry_hr_ms, 5, cur_exp)
        nxt_chain = mkt.get_chain_window(entry_hr_ms, 5, nxt_exp)

        cur_calls = [(k, px, iv) for (ot, k), (px, iv, _) in cur_chain.items() if ot == "C" and k > S0]
        cur_puts = [(k, px, iv) for (ot, k), (px, iv, _) in cur_chain.items() if ot == "P" and k < S0]
        nxt_calls = [(k, px, iv) for (ot, k), (px, iv, _) in nxt_chain.items() if ot == "C" and k > S0]
        nxt_puts = [(k, px, iv) for (ot, k), (px, iv, _) in nxt_chain.items() if ot == "P" and k < S0]

        if not (cur_calls and cur_puts and nxt_calls and nxt_puts):
            skipped_cycles += 1
            continue

        target_prem = dvol * 2.0

        # Rule 2.2: Current-week OTM Call & Put closest to VIX * 2
        sc_k, sc_px, sc_iv = min(cur_calls, key=lambda x: abs(x[1] - target_prem))
        sp_k, sp_px, sp_iv = min(cur_puts, key=lambda x: abs(x[1] - target_prem))

        # Rule 2.3: Next-week OTM Call & Put with premium slightly higher than sold leg
        higher_calls = [x for x in nxt_calls if x[1] > sc_px]
        lc_k, lc_px, lc_iv = (
            min(higher_calls, key=lambda x: x[1])
            if higher_calls
            else max(nxt_calls, key=lambda x: x[1])
        )
        higher_puts = [x for x in nxt_puts if x[1] > sp_px]
        lp_k, lp_px, lp_iv = (
            min(higher_puts, key=lambda x: x[1])
            if higher_puts
            else max(nxt_puts, key=lambda x: x[1])
        )

        # Size 1x underlying notional of equity per leg (zero leverage)
        qty = equity / S0

        legs: list[Leg] = [
            Leg(f"{mkt.asset}-{cur_exp}-C-{sc_k:g}", -1, cur_exp, cur_exp_ms, sc_k, "C", sc_px, sc_iv, qty, "SHORT_CUR_CALL"),
            Leg(f"{mkt.asset}-{cur_exp}-P-{sp_k:g}", -1, cur_exp, cur_exp_ms, sp_k, "P", sp_px, sp_iv, qty, "SHORT_CUR_PUT"),
            Leg(f"{mkt.asset}-{nxt_exp}-C-{lc_k:g}", +1, nxt_exp, nxt_exp_ms, lc_k, "C", lc_px, lc_iv, qty, "LONG_NXT_CALL"),
            Leg(f"{mkt.asset}-{nxt_exp}-P-{lp_k:g}", +1, nxt_exp, nxt_exp_ms, lp_k, "P", lp_px, lp_iv, qty, "LONG_NXT_PUT"),
        ]

        total_costs = 0.0
        for l in legs:
            c_ent = _leg_cost(l.entry_price_usd, S0, l.qty, stress=stress, is_settlement=False)
            l.entry_cost_usd = c_ent
            total_costs += c_ent

        max_loss_u = _compute_defined_max_loss_unit(S0, legs, cur_exp_ms)
        max_loss_usd = max_loss_u * qty
        stop_threshold_usd = -0.75 * max_loss_usd

        adjusted = False
        adj_type = "NONE"
        adj_time_ms: int | None = None
        adj_detail = ""
        exit_reason = "Normal Expiry Exit"
        exit_hr_ms = cur_exp_ms
        realized_gross = 0.0
        last_spot = S0

        # Step hourly strictly forward from entry_hr + 1h through cur_exp_ms
        cur_t = entry_hr_ms + MS_PER_HOUR
        while cur_t <= cur_exp_ms:
            spot_t = mkt.get_spot(cur_t) or last_spot
            last_spot = spot_t

            # Check unrealized + realized before adjustment
            unr_gross = 0.0
            for l in legs:
                if not l.is_open:
                    continue
                px_t, _, _ = mkt.price_leg_mtm(cur_t, l, spot_t)
                unr_gross += l.side * (px_t - l.entry_price_usd) * l.qty

            pnl_now = realized_gross + unr_gross - total_costs
            if pnl_now <= stop_threshold_usd:
                # 75% Max-Loss Hard Stop triggered -> close ALL remaining open legs immediately
                for l in legs:
                    if not l.is_open:
                        continue
                    px_t, _, _ = mkt.price_leg_mtm(cur_t, l, spot_t)
                    c_ex = _leg_cost(px_t, spot_t, l.qty, stress=stress, is_settlement=(cur_t == cur_exp_ms and l.expiry == cur_exp))
                    l.exit_price_usd = px_t
                    l.exit_cost_usd = c_ex
                    l.is_open = False
                    realized_gross += l.side * (px_t - l.entry_price_usd) * l.qty
                    total_costs += c_ex
                exit_reason = "75% Max-Loss Stop"
                exit_hr_ms = cur_t
                break

            # Range-breach adjustment check (>= 2h remaining in week, once per cycle)
            if (not adjusted) and (cur_t <= cur_exp_ms - 2 * MS_PER_HOUR):
                if spot_t > sc_k:
                    # UPSIDE BREACH: Close both Put legs, sell 1 next-week Put matching Long Call current price
                    for l in legs:
                        if l.is_open and l.option_type == "P":
                            px_t, _, _ = mkt.price_leg_mtm(cur_t, l, spot_t)
                            c_ex = _leg_cost(px_t, spot_t, l.qty, stress=stress, is_settlement=False)
                            l.exit_price_usd = px_t
                            l.exit_cost_usd = c_ex
                            l.is_open = False
                            realized_gross += l.side * (px_t - l.entry_price_usd) * l.qty
                            total_costs += c_ex

                    lc_leg = next(l for l in legs if l.tag == "LONG_NXT_CALL")
                    lc_curr_px, _, _ = mkt.price_leg_mtm(cur_t, lc_leg, spot_t)

                    # Find next-week Put matching lc_curr_px (real traded chain first, else theoretical strike near lc_curr_px)
                    nxt_win = mkt.get_chain_window(cur_t, 3, nxt_exp)
                    nxt_put_cands = [(k, px, iv) for (ot, k), (px, iv, _) in nxt_win.items() if ot == "P" and k <= spot_t * 1.15]
                    if nxt_put_cands:
                        sp2_k, sp2_px, sp2_iv = min(nxt_put_cands, key=lambda x: abs(x[1] - lc_curr_px))
                    else:
                        # Black-76 match near Long Call price using ATM/nearest IV
                        T_rem = max((nxt_exp_ms - cur_t) / MS_PER_YEAR, 1.0 / 365.25)
                        iv_use = lc_leg.entry_iv
                        sm = mkt.smiles.get((cur_t, nxt_exp))
                        if sm is not None:
                            iv_use = float(np.median(sm[1]))
                        step = 1000.0 if mkt.asset == "BTC" else 50.0
                        cands = []
                        for mult_i in range(-15, 6):
                            k_try = max(step, round((spot_t + mult_i * step) / step) * step)
                            px_try = black76_price(spot_t, k_try, T_rem, iv_use, "P")
                            cands.append((k_try, px_try, iv_use))
                        sp2_k, sp2_px, sp2_iv = min(cands, key=lambda x: abs(x[1] - lc_curr_px))

                    new_leg = Leg(
                        f"{mkt.asset}-{nxt_exp}-P-{sp2_k:g}", -1, nxt_exp, nxt_exp_ms, sp2_k, "P", sp2_px, sp2_iv, qty, "ADJ_SHORT_NXT_PUT"
                    )
                    c_ent = _leg_cost(sp2_px, spot_t, qty, stress=stress, is_settlement=False)
                    new_leg.entry_cost_usd = c_ent
                    total_costs += c_ent
                    legs.append(new_leg)
                    adjusted = True
                    adj_type = "UPSIDE_BREACH"
                    adj_time_ms = cur_t
                    adj_detail = f"Spot ${spot_t:,.0f} > SC ${sc_k:,.0f}: closed Puts, sold Nxt Put {sp2_k:g} @ ${sp2_px:.2f} (LC=${lc_curr_px:.2f})"

                elif spot_t < sp_k:
                    # DOWNSIDE BREACH: Close both Call legs, buy 1 additional next-week Put
                    for l in legs:
                        if l.is_open and l.option_type == "C":
                            px_t, _, _ = mkt.price_leg_mtm(cur_t, l, spot_t)
                            c_ex = _leg_cost(px_t, spot_t, l.qty, stress=stress, is_settlement=False)
                            l.exit_price_usd = px_t
                            l.exit_cost_usd = c_ex
                            l.is_open = False
                            realized_gross += l.side * (px_t - l.entry_price_usd) * l.qty
                            total_costs += c_ex

                    lp_leg = next(l for l in legs if l.tag == "LONG_NXT_PUT")
                    lp_curr_px, lp_curr_iv, _ = mkt.price_leg_mtm(cur_t, lp_leg, spot_t)
                    new_leg = Leg(
                        f"{mkt.asset}-{nxt_exp}-P-{lp_leg.strike:g}", +1, nxt_exp, nxt_exp_ms, lp_leg.strike, "P", lp_curr_px, lp_curr_iv, qty, "ADJ_EXTRA_LONG_NXT_PUT"
                    )
                    c_ent = _leg_cost(lp_curr_px, spot_t, qty, stress=stress, is_settlement=False)
                    new_leg.entry_cost_usd = c_ent
                    total_costs += c_ent
                    legs.append(new_leg)
                    adjusted = True
                    adj_type = "DOWNSIDE_BREACH"
                    adj_time_ms = cur_t
                    adj_detail = f"Spot ${spot_t:,.0f} < SP ${sp_k:,.0f}: closed Calls, bought extra Nxt Put {lp_leg.strike:g} @ ${lp_curr_px:.2f}"

            # Normal expiry exit at cur_exp_ms
            if cur_t == cur_exp_ms:
                for l in legs:
                    if not l.is_open:
                        continue
                    is_settle = l.expiry == cur_exp
                    px_t, _, _ = mkt.price_leg_mtm(cur_t, l, spot_t)
                    c_ex = _leg_cost(px_t, spot_t, l.qty, stress=stress, is_settlement=is_settle)
                    l.exit_price_usd = px_t
                    l.exit_cost_usd = c_ex
                    l.is_open = False
                    realized_gross += l.side * (px_t - l.entry_price_usd) * l.qty
                    total_costs += c_ex
                exit_reason = "Normal Expiry Exit"
                exit_hr_ms = cur_t
                break

            cur_t += MS_PER_HOUR

        net_pnl = realized_gross - total_costs
        prev_eq = equity
        equity = max(0.0, equity + net_pnl)
        ret_pct = (net_pnl / prev_eq) * 100.0 if prev_eq > 0 else 0.0

        cycles.append({
            "week": len(cycles) + 1,
            "underlying": mkt.asset,
            "entry_time": int(entry_hr_ms // 1000),
            "exit_time": int(exit_hr_ms // 1000),
            "entry_date": str(entry_date),
            "cur_expiry": str(cur_exp),
            "nxt_expiry": str(nxt_exp),
            "spot_entry": round(S0, 2),
            "spot_exit": round(last_spot, 2),
            "dvol_entry": round(dvol, 2),
            "target_prem_usd": round(target_prem, 2),
            "short_call_strike": sc_k,
            "short_call_prem": round(sc_px, 2),
            "short_put_strike": sp_k,
            "short_put_prem": round(sp_px, 2),
            "long_call_strike": lc_k,
            "long_call_prem": round(lc_px, 2),
            "long_put_strike": lp_k,
            "long_put_prem": round(lp_px, 2),
            "qty_underlying": round(qty, 5),
            "defined_max_loss_usd": round(max_loss_usd, 2),
            "stop_75_trigger_usd": round(stop_threshold_usd, 2),
            "adjusted": adjusted,
            "adjustment_type": adj_type,
            "adjustment_detail": adj_detail,
            "exit_reason": exit_reason,
            "gross_pnl_usd": round(realized_gross, 2),
            "costs_usd": round(total_costs, 2),
            "net_pnl_usd": round(net_pnl, 2),
            "return_pct": round(ret_pct, 2),
            "equity_after": round(equity, 2),
        })
        equity_curve.append({"time": int(exit_hr_ms // 1000), "value": round(equity, 2)})

    # Build summary stats + Monte Carlo + Split-half stability
    pnls = np.asarray([c["net_pnl_usd"] for c in cycles], dtype=np.float64)
    rets = np.asarray([c["return_pct"] / 100.0 for c in cycles], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(losses.sum()) if len(losses) else 0.0
    pf = gp / abs(gl) if gl < 0 else (999.0 if gp > 0 else 0.0)

    eq_arr = np.asarray([INITIAL_CAPITAL] + [c["equity_after"] for c in cycles], dtype=np.float64)
    pk = np.maximum.accumulate(eq_arr)
    dd_pct_arr = np.where(pk > 0, ((eq_arr - pk) / pk) * 100.0, 0.0)
    max_dd_pct = float(abs(dd_pct_arr.min())) if len(dd_pct_arr) else 0.0
    max_dd_usd = float(abs((eq_arr - pk).min())) if len(eq_arr) else 0.0

    sharpe = float((rets.mean() / rets.std()) * math.sqrt(52.0)) if len(rets) > 1 and rets.std() > 0 else 0.0

    sorted_wins = sorted(wins.tolist(), reverse=True)
    net_total = float(pnls.sum()) if len(pnls) else 0.0
    ex_top5_usd = net_total - sum(sorted_wins[:5])

    # Split-half Y1 vs Y2
    mid = len(cycles) // 2
    h1_pnls = pnls[:mid]
    h2_pnls = pnls[mid:]
    def _half_pf(arr: np.ndarray) -> float:
        w = arr[arr > 0].sum()
        l = arr[arr <= 0].sum()
        return round(float(w / abs(l)) if l < 0 else (999.0 if w > 0 else 0.0), 3)

    # 1,000-shuffle Monte Carlo on trade return fractions
    rng = np.random.default_rng(SEED)
    mc_rets: list[float] = []
    mc_dds: list[float] = []
    if len(rets) > 0:
        for _ in range(1000):
            perm = rng.permutation(rets)
            eq_p = INITIAL_CAPITAL * np.cumprod(1.0 + perm)
            eq_full = np.concatenate(([INITIAL_CAPITAL], eq_p))
            pk_p = np.maximum.accumulate(eq_full)
            dd_p = abs(float(np.min((eq_full - pk_p) / pk_p))) * 100.0
            ret_p = ((float(eq_full[-1]) - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0
            mc_rets.append(ret_p)
            mc_dds.append(dd_p)
    mc_p5_ret = float(np.percentile(mc_rets, 5)) if mc_rets else 0.0
    mc_p95_dd = float(np.percentile(mc_dds, 95)) if mc_dds else 0.0

    # Daily/hourly underlying spot reference bars for dashboard chart
    daily_spot = []
    idx_df = pd.read_parquet(DERIBIT_DIR / "index_price" / f"{mkt.asset}_index_daily.parquet")
    min_c_ms = min(c["entry_time"] for c in cycles) if cycles else 0
    for r in idx_df.itertuples(index=False):
        t_sec = int(r.timestamp // 1000)
        if t_sec >= min_c_ms - 86400:
            daily_spot.append({
                "time": t_sec,
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": float(r.volume),
            })

    summary = {
        "underlying": mkt.asset,
        "stress": stress,
        "cycles_tested": len(cycles),
        "cycles_skipped_missing_chain": skipped_cycles,
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate_pct": round(100.0 * len(wins) / len(cycles), 2) if cycles else 0.0,
        "net_profit_usd": round(net_total, 2),
        "net_return_pct": round(((equity - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100.0, 2),
        "final_equity_usd": round(equity, 2),
        "profit_factor": round(pf, 3),
        "sharpe_annualized": round(sharpe, 3),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "total_fees_and_slippage_usd": round(sum(c["costs_usd"] for c in cycles), 2),
        "ex_top5_winners_usd": round(ex_top5_usd, 2),
        "exits_normal_expiry": sum(1 for c in cycles if c["exit_reason"] == "Normal Expiry Exit"),
        "exits_75_max_loss_sl": sum(1 for c in cycles if c["exit_reason"] == "75% Max-Loss Stop"),
        "adjustments_upside_breach": sum(1 for c in cycles if c["adjustment_type"] == "UPSIDE_BREACH"),
        "adjustments_downside_breach": sum(1 for c in cycles if c["adjustment_type"] == "DOWNSIDE_BREACH"),
        "half1_net_usd": round(float(h1_pnls.sum()), 2) if len(h1_pnls) else 0.0,
        "half1_pf": _half_pf(h1_pnls),
        "half2_net_usd": round(float(h2_pnls.sum()), 2) if len(h2_pnls) else 0.0,
        "half2_pf": _half_pf(h2_pnls),
        "mc_1000_p5_return_pct": round(mc_p5_ret, 2),
        "mc_1000_p95_max_dd_pct": round(mc_p95_dd, 2),
    }
    return {
        "summary": summary,
        "cycles": cycles,
        "equity_curve": [{"time": cycles[0]["entry_time"], "value": INITIAL_CAPITAL}] + equity_curve if cycles else [],
        "candles": daily_spot,
    }


def _evaluate_verdict(base_res: dict[str, dict], stress_res: dict[str, dict]) -> dict[str, Any]:
    assets = list(base_res.keys())
    passing_assets = []
    reasons = []
    for a in assets:
        sb = base_res[a]["summary"]
        ss = stress_res[a]["summary"]
        checks = {
            "net_positive_base": sb["net_profit_usd"] > 0 and sb["profit_factor"] >= 1.1,
            "net_positive_stress": ss["net_profit_usd"] > 0 and ss["profit_factor"] > 1.0,
            "ex_top5_positive": sb["ex_top5_winners_usd"] > 0,
            "both_halves_positive": sb["half1_net_usd"] > 0 and sb["half2_net_usd"] > 0,
        }
        if all(checks.values()):
            passing_assets.append(a)
        else:
            failed = [k for k, v in checks.items() if not v]
            reasons.append(
                f"{a}: PF={sb['profit_factor']:.2f} (Stress {ss['profit_factor']:.2f}), Net={sb['net_profit_usd']:+.2f}, Ex-Top5={sb['ex_top5_winners_usd']:+.2f}, H1/H2={sb['half1_net_usd']:+.0f}/{sb['half2_net_usd']:+.0f} — failed {', '.join(failed)}"
            )

    passed_all = len(passing_assets) == len(assets) and len(assets) > 0
    return {
        "id": "weekly_hedged_calendar_spread",
        "name": "Unconventional Weekly Hedged Calendar Spread (DVOL x 2)",
        "status": "PASS" if passed_all else "FAIL",
        "headline": (
            f"PASSED OPTIONS SUITE — {len(passing_assets)}/{len(assets)} assets profitable after Base & 2x Stress costs, Ex-Top-5, and Split-Half OOS"
            if passed_all
            else f"FAILED ROBUSTNESS GATES — {len(passing_assets)}/{len(assets)} assets cleared Base + 2x Stress + Ex-Top-5 + Split-Half checks"
        ),
        "passing_assets": passing_assets,
        "reasons": reasons if reasons else ["Cleared Base >=1.1 PF, 2x Stress >1.0 PF, positive Ex-Top-5 winners, and positive H1/H2 stability across BTC and ETH."],
        "notes": [
            "SOL excluded from Target Premium = DVOL * 2 test because Deribit does not publish SOL DVOL and SOL spot (~$150) is below 2x annualized volatility points.",
            "Every weekly cycle enters Friday 12:00 UTC using strictly causal 08:00-12:00 UTC trade VWAPs + DVOL, monitors hourly MTM with Black-76 smile fallback, enforces single range-breach adjustment, and exits on 75% upfront max-loss hard stop or Friday 08:00 UTC expiry.",
        ],
    }


def main() -> int:
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    base_res: dict[str, Any] = {}
    stress_res: dict[str, Any] = {}

    for asset in ["BTC", "ETH"]:
        print(f"=== Loading hourly Deribit option chain for {asset} ===", flush=True)
        mkt = HourlyOptionMarket(asset)
        print(f"[{asset}] Loaded {len(mkt.quotes):,} hourly option quotes across {len(mkt.fridays)} Fridays.", flush=True)
        base_res[asset] = run_asset_backtest(mkt, stress=False)
        stress_res[asset] = run_asset_backtest(mkt, stress=True)
        sb = base_res[asset]["summary"]
        ss = stress_res[asset]["summary"]
        print(
            f"[{asset}] BASE: cycles={sb['cycles_tested']} net=${sb['net_profit_usd']:+,.2f} ({sb['net_return_pct']:+.2f}%) PF={sb['profit_factor']} WR={sb['win_rate_pct']}% DD=-{sb['max_drawdown_pct']}% Adj(U/D)={sb['adjustments_upside_breach']}/{sb['adjustments_downside_breach']} SL75={sb['exits_75_max_loss_sl']}",
            flush=True,
        )
        print(
            f"[{asset}] STRESS 2x: net=${ss['net_profit_usd']:+,.2f} ({ss['net_return_pct']:+.2f}%) PF={ss['profit_factor']} WR={ss['win_rate_pct']}% DD=-{ss['max_drawdown_pct']}%",
            flush=True,
        )

    verdict = _evaluate_verdict(base_res, stress_res)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "strategy": {
            "id": "weekly_hedged_calendar_spread",
            "name": "Unconventional Weekly Hedged Calendar Spread (DVOL x 2)",
            "entry_rule": "Weekly Friday 12:00 UTC (causal 08:00-12:00 UTC chain); Current-week OTM Call/Put closest to DVOL*2 USD; Next-week OTM Call/Put with slightly higher premium",
            "adjustment_rule": "Max 1 adjustment/cycle (>=2h pre-expiry): Upside Breach closes Puts & sells 1 Nxt Put matching Long Call price; Downside Breach closes Calls & buys 1 extra Nxt Put",
            "exit_rule": "75% Upfront Defined Max-Loss Hard Stop OR Normal Friday 08:00 UTC Expiry Exit",
            "sizing_and_costs": "Initial $10,000, 1x underlying notional/leg, Deribit taker/settlement fees + 1.5% option spread slippage (2x in Stress)",
        },
        "verdict": verdict,
        "assets": {
            asset: {
                "base": base_res[asset],
                "stress": stress_res[asset],
            }
            for asset in ["BTC", "ETH"]
        },
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("VERDICT:", json.dumps(verdict, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
