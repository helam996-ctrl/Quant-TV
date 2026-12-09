"""Unified Query Interface for Validated Deribit Historical Options Data.

Provides four core query functions backed by partitioned Parquet storage under
`data/deribit/`:
  - get_options_data(...)
  - get_iv_surface(...)
  - get_dvol(...)
  - get_open_interest(...)

Usage Examples:
    >>> from query_interface import (
    ...     get_options_data,
    ...     get_iv_surface,
    ...     get_dvol,
    ...     get_open_interest,
    ... )
    >>> df = get_options_data(
    ...     underlying="BTC",
    ...     start_date="2025-10-01",
    ...     end_date="2025-10-03",
    ...     option_type="C",
    ...     min_dte=7,
    ...     max_dte=45,
    ...     min_delta=0.20,
    ...     max_delta=0.40,
    ... )
    >>> surf = get_iv_surface("BTC", "2025-10-01")
    >>> dvol = get_dvol("BTC", "2025-01-01", "2025-01-31")
    >>> oi = get_open_interest("BTC", "2026-12-09")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DERIBIT_ROOT = Path(__file__).resolve().parent / "data" / "deribit"
STANDARD_DELTA_GRID = [0.1, 0.25, 0.5, 0.75, 0.9]
VALID_UNDERLYINGS = ("BTC", "ETH", "SOL")


def _normalize_underlying(underlying: str) -> str:
    u = str(underlying).strip().upper()
    if u not in VALID_UNDERLYINGS:
        raise ValueError(f"Unsupported underlying {underlying!r}; expected one of {VALID_UNDERLYINGS}")
    return u


def _iter_month_dirs(asset: str, start_date: str, end_date: str) -> list[Path]:
    t_root = DERIBIT_ROOT / "trades" / asset
    if not t_root.exists():
        return []
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC")
    if end_ts < start_ts:
        return []
    cur = pd.Timestamp(year=start_ts.year, month=start_ts.month, day=1, tz="UTC")
    end_m = pd.Timestamp(year=end_ts.year, month=end_ts.month, day=1, tz="UTC")
    dirs: list[Path] = []
    while cur <= end_m:
        mdir = t_root / f"{cur.year:04d}" / f"{cur.month:02d}"
        if mdir.exists():
            dirs.append(mdir)
        cur = cur + pd.DateOffset(months=1)
    return dirs


def get_options_data(
    underlying: str,          # "BTC", "ETH", "SOL"
    start_date: str,          # "YYYY-MM-DD"
    end_date: str,
    option_type: str = None,  # "C", "P", or None for both
    min_dte: int = None,      # minimum days to expiry at trade time
    max_dte: int = None,
    min_strike: float = None,
    max_strike: float = None,
    min_delta: float = None,
    max_delta: float = None,
    fields: list = None,      # subset of columns, None = all
) -> pd.DataFrame:
    """Query historical Deribit option trades with partition pruning and filters.

    Parameters
    ----------
    underlying : str
        Asset ticker: "BTC", "ETH", or "SOL".
    start_date, end_date : str
        Inclusive UTC date bounds in "YYYY-MM-DD" format.
    option_type : str | None
        "C" (calls), "P" (puts), or None for both.
    min_dte, max_dte : int | None
        Minimum / maximum days to expiry at trade execution time
        (computed against contract 08:00 UTC expiry timestamp).
    min_strike, max_strike : float | None
        Inclusive strike price bounds.
    min_delta, max_delta : float | None
        Inclusive Black-76 delta bounds.
    fields : list[str] | None
        Optional column subset to return; None returns all 17 schema columns.

    Returns
    -------
    pd.DataFrame
        Filtered option trades sorted by ``timestamp``.
    """
    asset = _normalize_underlying(underlying)
    month_dirs = _iter_month_dirs(asset, start_date, end_date)
    if not month_dirs:
        return pd.DataFrame(columns=fields) if fields else pd.DataFrame()

    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    start_ms = int(start_ts.timestamp() * 1000)
    end_ms = int(end_ts.timestamp() * 1000)

    req_cols: list[str] | None = None
    if fields is not None:
        needed = set(fields) | {"timestamp"}
        if option_type is not None:
            needed.add("option_type")
        if min_dte is not None or max_dte is not None:
            needed.update({"datetime", "expiry"})
        if min_strike is not None or max_strike is not None:
            needed.add("strike")
        if min_delta is not None or max_delta is not None:
            needed.add("delta")
        req_cols = sorted(needed)

    opt_filter = str(option_type).strip().upper()[0] if option_type is not None else None
    if opt_filter is not None and opt_filter not in ("C", "P"):
        raise ValueError(f"Invalid option_type {option_type!r}; expected 'C', 'P', or None")

    chunks: list[pd.DataFrame] = []
    for mdir in month_dirs:
        files = list(mdir.glob("*.parquet"))
        if not files:
            continue
        # Quick filename pre-filter when option_type or exact strike bounds can exclude contracts upfront
        selected: list[Path] = []
        for f in files:
            stem = f.stem
            if opt_filter is not None and not stem.endswith(f"-{opt_filter}"):
                continue
            selected.append(f)
        if not selected:
            continue

        df_m = pd.read_parquet(selected, columns=req_cols, engine="pyarrow")
        if df_m.empty:
            continue

        mask = (df_m["timestamp"] >= start_ms) & (df_m["timestamp"] <= end_ms)
        if opt_filter is not None:
            mask &= df_m["option_type"] == opt_filter
        if min_strike is not None:
            mask &= df_m["strike"] >= float(min_strike)
        if max_strike is not None:
            mask &= df_m["strike"] <= float(max_strike)
        if min_delta is not None:
            mask &= df_m["delta"] >= float(min_delta)
        if max_delta is not None:
            mask &= df_m["delta"] <= float(max_delta)
        if min_dte is not None or max_dte is not None:
            exp_ts = pd.to_datetime(df_m["expiry"], utc=True) + pd.Timedelta(hours=8)
            dte_days = (exp_ts - df_m["datetime"]).dt.total_seconds() / 86400.0
            if min_dte is not None:
                mask &= dte_days >= float(min_dte)
            if max_dte is not None:
                mask &= dte_days <= float(max_dte)

        sub = df_m.loc[mask]
        if not sub.empty:
            chunks.append(sub)

    if not chunks:
        return pd.DataFrame(columns=fields) if fields else pd.DataFrame()

    out = pd.concat(chunks, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    if fields is not None:
        out = out[list(fields)]
    return out


def get_iv_surface(underlying: str, date: str) -> pd.DataFrame:
    """Return an expiry x standard-delta IV matrix for a given UTC date.

    Aggregates volume-weighted valid option IVs (`0.01 <= iv <= 50.0`) on ``date``,
    converts Put deltas via put-call equivalence (`delta_call_eq = 1 + delta_put`),
    and linearly interpolates across each expiry onto the standard delta grid:
    ``[0.1, 0.25, 0.5, 0.75, 0.9]``.

    Parameters
    ----------
    underlying : str
        "BTC", "ETH", or "SOL".
    date : str
        UTC date in "YYYY-MM-DD" format.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``expiry`` with float columns ``[0.1, 0.25, 0.5, 0.75, 0.9]``.
    """
    df = get_options_data(
        underlying=underlying,
        start_date=date,
        end_date=date,
        fields=["expiry", "strike", "option_type", "amount", "iv", "delta"],
    )
    if df.empty:
        return pd.DataFrame(columns=STANDARD_DELTA_GRID)

    df = df[df["iv"].between(0.01, 50.0, inclusive="both") & df["delta"].notna() & (df["amount"] > 0.0)].copy()
    if df.empty:
        return pd.DataFrame(columns=STANDARD_DELTA_GRID)

    # Map every contract onto unified call-equivalent delta in [0, 1]
    df["delta_eq"] = np.where(df["option_type"] == "C", df["delta"], 1.0 + df["delta"])
    df["w_iv"] = df["iv"] * df["amount"]
    df["w_de"] = df["delta_eq"] * df["amount"]

    # Collapse per (expiry, strike) node using VWAP IV & VWAP call-eq delta
    nodes = df.groupby(["expiry", "strike"], as_index=False).agg(
        w_iv=("w_iv", "sum"),
        w_de=("w_de", "sum"),
        amount=("amount", "sum"),
    )
    nodes["iv_vwap"] = nodes["w_iv"] / nodes["amount"]
    nodes["delta_eq"] = nodes["w_de"] / nodes["amount"]

    rows: list[dict] = []
    for exp_val, grp in nodes.groupby("expiry"):
        # Sort by delta_eq ascending and deduplicate identical deltas via mean IV
        smile = grp.groupby("delta_eq", as_index=False)["iv_vwap"].mean().sort_values("delta_eq")
        x = smile["delta_eq"].to_numpy(dtype=np.float64)
        y = smile["iv_vwap"].to_numpy(dtype=np.float64)
        if len(x) < 2:
            interp_vals = np.full(len(STANDARD_DELTA_GRID), np.nan, dtype=np.float64)
            if len(x) == 1:
                nearest_idx = int(np.argmin(np.abs(np.asarray(STANDARD_DELTA_GRID) - x[0])))
                if abs(STANDARD_DELTA_GRID[nearest_idx] - x[0]) <= 0.15:
                    interp_vals[nearest_idx] = y[0]
        else:
            interp_vals = np.interp(STANDARD_DELTA_GRID, x, y, left=np.nan, right=np.nan)
        row = {"expiry": exp_val}
        for d_tgt, val in zip(STANDARD_DELTA_GRID, interp_vals):
            row[d_tgt] = round(float(val), 6) if np.isfinite(val) else np.nan
        rows.append(row)

    surf = pd.DataFrame(rows).sort_values("expiry").set_index("expiry")
    surf = surf[STANDARD_DELTA_GRID]
    surf.attrs["underlying"] = _normalize_underlying(underlying)
    surf.attrs["date"] = date
    return surf


def get_dvol(underlying: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Return hourly DVOL index OHLC for BTC or ETH over [start_date, end_date]."""
    asset = _normalize_underlying(underlying)
    dvol_path = DERIBIT_ROOT / "dvol" / f"{asset}_dvol_hourly.parquet"
    if not dvol_path.exists():
        raise FileNotFoundError(
            f"No DVOL parquet at {dvol_path}. Deribit publishes DVOL only for BTC and ETH."
        )
    df = pd.read_parquet(dvol_path, engine="pyarrow")
    start_ms = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
    end_ms = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)).timestamp() * 1000)
    sub = df[(df["timestamp"] >= start_ms) & (df["timestamp"] <= end_ms)].sort_values("timestamp").reset_index(drop=True)
    return sub


def get_open_interest(underlying: str, date: str) -> pd.DataFrame:
    """Return strike x expiry open interest matrix for a given UTC date.

    Note: Deribit public REST exposes current live OI snapshots only (no historical
    daily OI history for expired contracts). If ``date`` matches a stored snapshot,
    returns that snapshot; otherwise returns the nearest stored snapshot and sets
    ``df.attrs['snapshot_date']``.
    """
    asset = _normalize_underlying(underlying)
    oi_root = DERIBIT_ROOT / "open_interest" / asset
    if not oi_root.exists():
        return pd.DataFrame()
    files = sorted(oi_root.rglob("*.parquet"))
    if not files:
        return pd.DataFrame()

    target_dt = pd.Timestamp(date).date()
    df = pd.concat([pd.read_parquet(p, engine="pyarrow") for p in files], ignore_index=True)
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"]).dt.date
    exact = df[df["date"] == target_dt]
    if not exact.empty:
        chosen_dt = target_dt
        sub = exact
    else:
        avail_dates = sorted(df["date"].unique())
        chosen_dt = min(avail_dates, key=lambda d: abs((d - target_dt).days))
        sub = df[df["date"] == chosen_dt]

    mat = sub.pivot_table(
        index="strike",
        columns="expiry",
        values="open_interest",
        aggfunc="sum",
        fill_value=0.0,
    ).sort_index()
    mat = mat.reindex(sorted(mat.columns), axis=1)
    mat.attrs["underlying"] = asset
    mat.attrs["requested_date"] = str(target_dt)
    mat.attrs["snapshot_date"] = str(chosen_dt)
    return mat


if __name__ == "__main__":
    btc_trades = get_options_data(
        underlying="BTC",
        start_date="2025-10-01",
        end_date="2025-10-02",
        option_type="C",
        min_dte=7,
        max_dte=45,
        min_delta=0.2,
        max_delta=0.4,
    )
    print(f"get_options_data sample rows: {len(btc_trades)}")
    surf = get_iv_surface("BTC", "2025-10-01")
    print(f"get_iv_surface shape: {surf.shape}\n{surf.head()}")
    dvol = get_dvol("BTC", "2025-10-01", "2025-10-05")
    print(f"get_dvol rows: {len(dvol)}")
    oi = get_open_interest("BTC", "2026-12-09")
    print(f"get_open_interest shape: {oi.shape} (snapshot={oi.attrs.get('snapshot_date')})")
