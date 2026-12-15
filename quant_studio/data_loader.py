from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import yaml

from quant_studio.options_engine import parse_instrument_expiry_ms
from research.guard import HoldoutAccessError, get_config, log_ledger

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_CONFIG_PATH = ROOT_DIR / "data_config.yaml"

_TF_RESAMPLE_MAP = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "45m": "45min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
}

_TF_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "45m": 2700,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
}

_LAST_ERRORS: Dict[str, Optional[str]] = {
    "binance_perp": None,
    "deribit_options": None,
}


class EmptyWindowError(ValueError):
    """Raised when no market data exists for the requested asset/date window."""


def load_data_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or DATA_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing data_config.yaml at {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key in ("binance_perp", "deribit_options"):
        if key not in cfg or "folder" not in cfg[key]:
            raise KeyError(f"data_config.yaml missing required section '{key}.folder'")
        folder = ROOT_DIR / cfg[key]["folder"]
        if not folder.exists():
            raise FileNotFoundError(f"Configured data folder for '{key}' does not exist: {folder}")
    return cfg


DATA_CONFIG = load_data_config()


def _to_utc_ts(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    num = pd.to_numeric(series, errors="coerce")
    unit = "ms" if num.dropna().median() > 10_000_000_000 else "s"
    return pd.to_datetime(num, unit=unit, utc=True)


def _validate_perp_df(df: pd.DataFrame, timeframe: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if df.empty:
        return df, {"rows": 0, "duplicates_dropped": 0, "gaps_flagged": 0, "bad_ticks_flagged": 0}
    df = df.copy()
    df["open_time"] = _to_utc_ts(df["open_time"])
    df = df.dropna(subset=["open_time"]).sort_values("open_time")
    before = len(df)
    df = df.drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
    dups = before - len(df)

    bad_mask = (
        (df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)
        | (df["high"] < df["low"]) | (df["volume"] < 0)
    )
    bad_ticks = int(bad_mask.sum())
    if bad_ticks > 0:
        df = df[~bad_mask].reset_index(drop=True)

    step_s = _TF_SECONDS.get(timeframe, 60)
    diffs = df["open_time"].diff().dt.total_seconds().fillna(step_s)
    gaps = int((diffs > step_s * 1.5).sum())
    return df, {"rows": len(df), "duplicates_dropped": dups, "gaps_flagged": gaps, "bad_ticks_flagged": bad_ticks}


def _build_perp_tf_cache(symbol: str, timeframe: str) -> Path:
    cfg = DATA_CONFIG["binance_perp"]
    cache_dir = ROOT_DIR / cfg["cache_folder"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{symbol}_{timeframe}.parquet"
    if cache_path.exists():
        return cache_path

    base_1m = ROOT_DIR / cfg["folder"] / symbol / f"{symbol}_1m.parquet"
    res_tf = ROOT_DIR / cfg.get("research_folder", "data/research") / symbol / f"{symbol}_{timeframe}.parquet"
    if base_1m.exists():
        df_1m = pq.read_table(base_1m).to_pandas()
        df_1m, _ = _validate_perp_df(df_1m, "1m")
        if timeframe == "1m":
            out = df_1m
        else:
            rule = _TF_RESAMPLE_MAP[timeframe]
            indexed = df_1m.set_index("open_time")
            agg = indexed.resample(rule, label="left", closed="left").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
            })
            counts = indexed["close"].resample(rule, label="left", closed="left").count()
            expected_n = max(1, _TF_SECONDS[timeframe] // 60)
            agg = agg[counts > 0].dropna(subset=["open", "high", "low", "close"])
            if len(agg) > 1 and counts.iloc[-1] < expected_n:
                agg = agg.iloc[:-1]
            out = agg.reset_index()
    elif res_tf.exists():
        out = pq.read_table(res_tf).to_pandas()
        out, _ = _validate_perp_df(out, timeframe)
    else:
        raise FileNotFoundError(f"No Binance perp data found for {symbol} ({timeframe})")

    fund_path = ROOT_DIR / cfg["folder"] / symbol / f"{symbol}_funding.parquet"
    if fund_path.exists() and not out.empty:
        fdf = pq.read_table(fund_path).to_pandas()
        fdf["funding_time"] = _to_utc_ts(fdf["funding_time"])
        fdf = fdf.dropna(subset=["funding_time"]).sort_values("funding_time").drop_duplicates(subset=["funding_time"])
        out = out.sort_values("open_time").reset_index(drop=True)
        merged = pd.merge_asof(out, fdf[["funding_time", "funding_rate"]], left_on="open_time", right_on="funding_time", direction="backward")
        merged["funding_rate"] = merged["funding_rate"].where(
            merged["funding_time"].notna() & (merged["funding_time"] != merged["funding_time"].shift(1)), 0.0
        ).fillna(0.0)
        out = merged.drop(columns=["funding_time"])
    elif "funding_rate" not in out.columns:
        out["funding_rate"] = 0.0

    out.to_parquet(cache_path, index=False)
    return cache_path


def load_perp_ohlcv_and_funding(
    symbol: str,
    timeframe: str,
    split: str = "selection",
    allow_holdout: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    stage: str = "S1",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    try:
        cache_path = _build_perp_tf_cache(symbol, timeframe)
        df = pq.read_table(cache_path).to_pandas()
        df, report = _validate_perp_df(df, timeframe)

        rcfg = get_config()
        sel_end = pd.Timestamp(rcfg["data_split"]["selection_end_utc"])
        hold_start = pd.Timestamp(rcfg["data_split"]["holdout_start_utc"])
        hold_end = pd.Timestamp(rcfg["data_split"]["holdout_end_utc"])

        if split == "selection":
            df = df[df["open_time"] <= sel_end].reset_index(drop=True)
        elif split in ("holdout", "oos"):
            if not allow_holdout:
                log_ledger(stage=stage, event="HOLDOUT_ACCESS_BLOCKED", details={"symbol": symbol, "timeframe": timeframe, "split": split})
                raise HoldoutAccessError(f"Blocked unauthorized holdout read for {symbol} {timeframe} in stage={stage}")
            log_ledger(stage=stage, event="HOLDOUT_ACCESS_GRANTED", details={"symbol": symbol, "timeframe": timeframe, "split": split})
            df = df[(df["open_time"] >= hold_start) & (df["open_time"] <= hold_end)].reset_index(drop=True)

        if start_date:
            df = df[df["open_time"] >= pd.Timestamp(start_date, tz="UTC")].reset_index(drop=True)
        if end_date:
            df = df[df["open_time"] <= pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)].reset_index(drop=True)

        if df.empty:
            raise EmptyWindowError(f"No data for {symbol} ({timeframe}, {split}) in this window")

        report["date_range"] = f"{df['open_time'].iloc[0].strftime('%Y-%m-%d')} .. {df['open_time'].iloc[-1].strftime('%Y-%m-%d')}"
        report["rows"] = len(df)
        _LAST_ERRORS["binance_perp"] = None
        return df, report
    except Exception as exc:
        _LAST_ERRORS["binance_perp"] = str(exc)
        raise


def load_options_chain_data(underlying: str, start_date: str, end_date: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    try:
        cfg = DATA_CONFIG["deribit_options"]
        base_dir = ROOT_DIR / cfg["folder"]
        adir = base_dir / underlying.upper()
        if not adir.exists():
            avail = sorted([p.name for p in base_dir.iterdir() if p.is_dir() and not p.name.startswith("_")])
            raise FileNotFoundError(f"No Deribit options chain snapshots for '{underlying.upper()}'. Available: {avail}.")

        start_ms = int(pd.Timestamp(start_date, tz="UTC").timestamp() * 1000)
        end_ms = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)).timestamp() * 1000)
        cur = pd.Timestamp(start_date, tz="UTC").replace(day=1)
        end_m = pd.Timestamp(end_date, tz="UTC").replace(day=1)
        files: List[str] = []
        while cur <= end_m:
            f = adir / f"{cur.year:04d}-{cur.month:02d}.parquet"
            if f.exists():
                files.append(str(f).replace("\\", "/"))
            cur += pd.DateOffset(months=1)
        if not files:
            raise EmptyWindowError(f"No data for {underlying}-OPTIONS in this window ({start_date}..{end_date})")

        con = duckdb.connect(":memory:")
        files_sql = "[" + ", ".join(f"'{p}'" for p in files) + "]"
        df = con.execute(
            f"SELECT * FROM read_parquet({files_sql}) WHERE timestamp >= {start_ms} AND timestamp <= {end_ms} ORDER BY timestamp, instrument_name"
        ).fetchdf()
        if df.empty:
            raise EmptyWindowError(f"No data for {underlying}-OPTIONS in this window ({start_date}..{end_date})")

        before = len(df)
        df = df.drop_duplicates(subset=["timestamp", "instrument_name"], keep="last").reset_index(drop=True)
        if (df["expiry"] < 1_000_000_000_000).any():
            cache = {n: parse_instrument_expiry_ms(str(n)) for n in df["instrument_name"].unique()}
            mapped = df["instrument_name"].astype(str).map(cache)
            mask = mapped.notna()
            df.loc[mask, "expiry"] = mapped[mask].astype("int64")
            df["dte"] = (df["expiry"] - df["timestamp"]) / 86_400_000.0

        d0 = pd.to_datetime(int(df["timestamp"].min()), unit="ms", utc=True).strftime("%Y-%m-%d")
        d1 = pd.to_datetime(int(df["timestamp"].max()), unit="ms", utc=True).strftime("%Y-%m-%d")
        _LAST_ERRORS["deribit_options"] = None
        return df, {"rows": len(df), "duplicates_dropped": before - len(df), "date_range": f"{d0} .. {d1}"}
    except Exception as exc:
        _LAST_ERRORS["deribit_options"] = str(exc)
        raise


def get_data_health() -> Dict[str, Any]:
    sources: List[Dict[str, Any]] = []
    b_cfg = DATA_CONFIG["binance_perp"]
    b_dir = ROOT_DIR / b_cfg["folder"]
    b_rows, b_syms, b_min, b_max = 0, [], None, None
    for sym_dir in sorted(b_dir.iterdir()):
        if not sym_dir.is_dir():
            continue
        f1m = sym_dir / f"{sym_dir.name}_1m.parquet"
        if f1m.exists():
            b_syms.append(sym_dir.name)
            b_rows += int(pq.read_metadata(f1m).num_rows)
            if sym_dir.name == "BTCUSDT":
                con = duckdb.connect(":memory:")
                mm = con.execute(f"SELECT MIN(open_time), MAX(open_time) FROM read_parquet('{str(f1m).replace(chr(92), '/')}')").fetchone()
                b_min, b_max = str(mm[0])[:10], str(mm[1])[:10]
    sources.append({
        "source": "Binance Perp (OHLCV + Funding)",
        "folder": b_cfg["folder"],
        "format": b_cfg["format"],
        "symbols": b_syms,
        "row_count": b_rows,
        "date_range": f"{b_min} .. {b_max}" if b_min else "Unknown",
        "last_error": _LAST_ERRORS["binance_perp"],
        "status": "ok" if b_rows > 0 else "error",
    })

    o_cfg = DATA_CONFIG["deribit_options"]
    o_dir = ROOT_DIR / o_cfg["folder"]
    o_rows, o_syms, o_min, o_max = 0, [], None, None
    for sym_dir in sorted(o_dir.iterdir()):
        if not sym_dir.is_dir() or sym_dir.name.startswith("_"):
            continue
        o_syms.append(sym_dir.name)
        for pf in sorted(sym_dir.glob("*.parquet")):
            o_rows += int(pq.read_metadata(pf).num_rows)
        con = duckdb.connect(":memory:")
        mm = con.execute(f"SELECT MIN(timestamp), MAX(timestamp) FROM read_parquet('{str(sym_dir / '*.parquet').replace(chr(92), '/')}')").fetchone()
        if mm and mm[0] is not None:
            o_min = int(mm[0]) if o_min is None else min(o_min, int(mm[0]))
            o_max = int(mm[1]) if o_max is None else max(o_max, int(mm[1]))
    o_range = (
        f"{pd.to_datetime(o_min, unit='ms', utc=True).strftime('%Y-%m-%d')} .. {pd.to_datetime(o_max, unit='ms', utc=True).strftime('%Y-%m-%d')}"
        if o_min is not None else "Empty"
    )
    sources.append({
        "source": "Deribit Options (Normalized Chains)",
        "folder": o_cfg["folder"],
        "format": o_cfg["format"],
        "symbols": o_syms,
        "row_count": o_rows,
        "date_range": o_range,
        "last_error": _LAST_ERRORS["deribit_options"],
        "status": "ok" if o_rows > 0 else "error",
    })
    return {"config_path": str(DATA_CONFIG_PATH), "sources": sources}
