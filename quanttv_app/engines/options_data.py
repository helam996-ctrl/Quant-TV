"""Causal spot + DVOL + normalized Deribit quote provider for options strategies."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from quanttv_app.data.black76 import black76_greeks
from quanttv_app.data.store import ROOT_DIR

_DERIBIT_MONTHS = {
    1: "JAN",
    2: "FEB",
    3: "MAR",
    4: "APR",
    5: "MAY",
    6: "JUN",
    7: "JUL",
    8: "AUG",
    9: "SEP",
    10: "OCT",
    11: "NOV",
    12: "DEC",
}


def format_deribit_instrument(underlying: str, expiry_dt: datetime, strike: float, opt_type: Literal["C", "P"]) -> str:
    mon = _DERIBIT_MONTHS[expiry_dt.month]
    yr = f"{expiry_dt.year % 100:02d}"
    k_str = str(int(round(strike))) if strike >= 100 else f"{strike:.1f}".rstrip("0").rstrip(".")
    return f"{underlying.upper()}-{expiry_dt.day}{mon}{yr}-{k_str}-{opt_type}"


def strike_step(underlying: str, spot: float) -> float:
    u = underlying.upper()
    if u == "BTC":
        return 1000.0 if spot >= 40_000 else 500.0
    if u == "ETH":
        return 50.0 if spot >= 1500 else 25.0
    return 5.0


def round_strike(underlying: str, spot: float) -> float:
    step = strike_step(underlying, spot)
    return max(step, round(spot / step) * step)


@lru_cache(maxsize=6)
def load_dvol_hourly(underlying: str, base_dir: Path | None = None) -> pd.DataFrame:
    root = base_dir or ROOT_DIR
    u = underlying.upper()
    p = root / "data" / "deribit" / "dvol" / f"{u}_dvol_hourly.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["open_time", "dvol"])
    df = pd.read_parquet(p).copy()
    t_col = "datetime" if "datetime" in df.columns else "timestamp"
    df["open_time"] = pd.to_datetime(df[t_col], utc=True).dt.as_unit("ns")
    df["dvol"] = pd.to_numeric(df["close"], errors="coerce") / 100.0
    return df[["open_time", "dvol"]].dropna().sort_values("open_time").reset_index(drop=True)


@lru_cache(maxsize=12)
def load_options_spot_series(
    underlying: str,
    timeframe: str = "5m",
    start_date: str = "2024-11-21",
    end_date: str = "2026-12-09",
    base_dir: Path | None = None,
) -> pd.DataFrame:
    """Load UTC spot OHLCV merged causally with Deribit hourly DVOL (or 24h RV fallback for SOL)."""
    root = base_dir or ROOT_DIR
    sym = f"{underlying.upper()}USDT"
    tf_path = root / "data" / "binance" / sym / f"{sym}_{timeframe.lower()}.parquet"
    if not tf_path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(tf_path).copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True).dt.as_unit("ns")
    sd = pd.Timestamp(start_date, tz="UTC")
    ed = pd.Timestamp(end_date, tz="UTC")
    df = df[(df["open_time"] >= sd) & (df["open_time"] <= ed)].sort_values("open_time").reset_index(drop=True)
    if df.empty:
        return df

    dvol = load_dvol_hourly(underlying, root)
    if not dvol.empty:
        df = pd.merge_asof(df, dvol, on="open_time", direction="backward")
        df["iv"] = df["dvol"].bfill().fillna(0.60).clip(0.15, 2.5)
    else:
        # Causal trailing realized volatility fallback (e.g. SOL has no DVOL file)
        rets = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
        bars_per_day = 288 if timeframe == "5m" else (96 if timeframe == "15m" else (24 if timeframe == "1h" else 1))
        win = max(12, bars_per_day * 3)
        rv = rets.rolling(win, min_periods=6).std() * np.sqrt(bars_per_day * 365.25)
        df["iv"] = rv.bfill().fillna(0.85).clip(0.25, 2.5)
    return df


@lru_cache(maxsize=4)
def _normalized_btc_monthly_lookup(base_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compact hourly ATM IV numpy arrays from local `options_normalized/BTC`."""
    root = base_dir or ROOT_DIR
    norm_dir = root / "data" / "options_normalized" / "BTC"
    if not norm_dir.exists():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    files = sorted(norm_dir.glob("*.parquet"))
    if not files:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    con = duckdb.connect()
    try:
        glob = str(norm_dir / "*.parquet").replace("\\", "/")
        q = f"""
        SELECT
            CAST(floor(timestamp / 3600000) * 3600000 AS BIGINT) AS hour_ms,
            AVG(mark_iv) / 100.0 AS norm_iv
        FROM read_parquet('{glob}')
        WHERE mark_iv > 5 AND mark_price_usd > 0 AND ABS(strike - underlying_price) / NULLIF(underlying_price, 0) < 0.05
        GROUP BY 1
        ORDER BY 1
        """
        df = con.execute(q).fetchdf()
        return df["hour_ms"].to_numpy(dtype=np.int64), df["norm_iv"].to_numpy(dtype=np.float64)
    except Exception:  # noqa: BLE001
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    finally:
        con.close()


def price_option_causal(
    underlying: str,
    spot: float,
    strike: float,
    ts_dt: datetime,
    expiry_dt: datetime,
    iv: float,
    opt_type: Literal["C", "P"],
    base_dir: Path | None = None,
) -> tuple[float, Literal["quoted_mark", "interpolated"], float]:
    """Price option causally using normalized Deribit ATM IV calibration when present, else DVOL Black-76."""
    t_yrs = max(1e-6, (expiry_dt - ts_dt).total_seconds() / (365.25 * 86400.0))
    source_flag: Literal["quoted_mark", "interpolated"] = "interpolated"
    eff_iv = iv

    if underlying.upper() == "BTC":
        hour_arr, iv_arr = _normalized_btc_monthly_lookup(base_dir)
        if len(hour_arr) > 0:
            ts_ms = int(ts_dt.timestamp() * 1000)
            pos = int(np.searchsorted(hour_arr, ts_ms, side="right")) - 1
            if 0 <= pos < len(hour_arr):
                age = (ts_ms - int(hour_arr[pos])) / 1000.0
                if age <= 7200:
                    niv = float(iv_arr[pos])
                    if 0.1 <= niv <= 2.5:
                        eff_iv = niv
                        source_flag = "quoted_mark"

    g = black76_greeks(spot, strike, t_yrs, eff_iv, opt_type)
    return float(g.price_usd), source_flag, eff_iv


def next_expiry_at_0800(ts_dt: datetime, min_hours: float = 12.0) -> datetime:
    """Return earliest 08:00 UTC expiry at least `min_hours` ahead of `ts_dt`."""
    cand = ts_dt.replace(hour=8, minute=0, second=0, microsecond=0)
    while (cand - ts_dt).total_seconds() < min_hours * 3600.0:
        cand += timedelta(days=1)
    return cand


def next_friday_0800(ts_dt: datetime, weeks_ahead: int = 1) -> datetime:
    """Return Friday 08:00 UTC expiry `weeks_ahead` cycles forward."""
    days_to_fri = (4 - ts_dt.weekday()) % 7
    fri = (ts_dt + timedelta(days=days_to_fri)).replace(hour=8, minute=0, second=0, microsecond=0)
    if fri <= ts_dt:
        fri += timedelta(days=7)
    return fri + timedelta(days=7 * (weeks_ahead - 1))


def utc_str(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
