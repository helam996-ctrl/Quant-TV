"""Audit 1m Binance perpetual data and build closed-bar research timeframes.

Builds 5m, 15m, 30m, 45m, 1h, 2h, 4h strictly from closed 1m bars,
labeled by bucket open_time, with zero peeking into forming bars.
Checks and logs gaps, duplicates, OHLC envelope anomalies, and bad ticks.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RESEARCH_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "ZECUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "BNBUSDT",
    "1000PEPEUSDT",
    "NEARUSDT",
    "SUIUSDT",
]

TIMEFRAMES = {
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "45m": 2_700_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
}

OUT_SCHEMA = pa.schema(
    [
        ("open_time", pa.timestamp("ms", tz="UTC")),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("close_time", pa.timestamp("ms", tz="UTC")),
        ("quote_volume", pa.float64()),
        ("count", pa.int64()),
        ("taker_buy_volume", pa.float64()),
        ("taker_buy_quote_volume", pa.float64()),
    ]
)


def audit_and_clean_1m(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, dict]:
    """Check duplicates, gaps, non-positive prices, OHLC envelope, and extreme spikes."""
    raw_rows = len(df)
    ot_ms = (
        (df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC"))
        // pd.Timedelta(milliseconds=1)
    ).to_numpy(dtype=np.int64)

    dup_count = int(len(ot_ms) - len(np.unique(ot_ms)))
    if dup_count > 0:
        df = df.drop_duplicates(subset=["open_time"], keep="last").sort_values("open_time").reset_index(drop=True)
        ot_ms = (
            (df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC"))
            // pd.Timedelta(milliseconds=1)
        ).to_numpy(dtype=np.int64)
    elif not df["open_time"].is_monotonic_increasing:
        df = df.sort_values("open_time").reset_index(drop=True)
        ot_ms = (
            (df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC"))
            // pd.Timedelta(milliseconds=1)
        ).to_numpy(dtype=np.int64)

    diffs = np.diff(ot_ms)
    gap_mask = diffs > 60_000
    gap_count = int(gap_mask.sum())
    max_gap_mins = int((diffs[gap_mask].max() // 60_000) - 1) if gap_count > 0 else 0

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    non_pos_px = int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).sum())
    neg_vol = int((v < 0).sum())
    nan_ohlcv = int(df[["open", "high", "low", "close", "volume"]].isna().sum().sum())

    # Check OHLC envelope integrity
    bad_high = int((h < np.maximum(o, c)).sum())
    bad_low = int((l > np.minimum(o, c)).sum())
    if bad_high > 0 or bad_low > 0:
        df["high"] = np.maximum.reduce([h, o, c])
        df["low"] = np.minimum.reduce([l, o, c])

    # Detect single-minute isolated >50% reversion spikes (flag & audit; do not alter genuine market moves unless inverted envelope)
    prev_c = np.roll(c, 1)
    next_c = np.roll(c, -1)
    prev_c[0] = c[0]
    next_c[-1] = c[-1]
    spike_up = (h / np.maximum(prev_c, 1e-12) > 1.50) & (np.abs(next_c - prev_c) / np.maximum(prev_c, 1e-12) < 0.05)
    spike_dn = (l / np.maximum(prev_c, 1e-12) < 0.50) & (np.abs(next_c - prev_c) / np.maximum(prev_c, 1e-12) < 0.05)
    bad_spike_count = int((spike_up | spike_dn).sum())

    audit = {
        "symbol": symbol,
        "raw_1m_rows": raw_rows,
        "clean_1m_rows": len(df),
        "start_utc": df["open_time"].iloc[0].isoformat(),
        "end_utc": df["open_time"].iloc[-1].isoformat(),
        "duplicates_removed": dup_count,
        "gaps_gt_1m": gap_count,
        "max_gap_minutes": max_gap_mins,
        "non_positive_prices": non_pos_px,
        "negative_volumes": neg_vol,
        "nan_ohlcv": nan_ohlcv,
        "ohlc_envelope_repaired": bad_high + bad_low,
        "isolated_50pct_spikes_flagged": bad_spike_count,
    }
    return df, audit


def build_timeframe_from_1m(df_1m: pd.DataFrame, step_ms: int) -> pd.DataFrame:
    """Aggregate 1m bars into closed higher-timeframe bars labeled by bucket open_time."""
    ot_ms = (
        (df_1m["open_time"] - pd.Timestamp("1970-01-01", tz="UTC"))
        // pd.Timedelta(milliseconds=1)
    ).to_numpy(dtype=np.int64)

    max_1m_close_boundary = int(ot_ms[-1]) + 60_000
    buckets = (ot_ms // step_ms) * step_ms

    work = df_1m.copy()
    work["_bucket"] = buckets

    agg = (
        work.groupby("_bucket", sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            quote_volume=("quote_volume", "sum"),
            count=("count", "sum"),
            taker_buy_volume=("taker_buy_volume", "sum"),
            taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
        )
        .reset_index()
    )

    # Drop any forming/incomplete trailing bar where bucket close exceeds last closed 1m bar
    agg = agg[agg["_bucket"] + step_ms <= max_1m_close_boundary].copy()
    # Also drop incomplete leading partial bucket on listing day? Keep only if first 1m bar is at bucket start or listing partial?
    # Conservative: drop leading partial bar if listing occurred mid-bucket so every bar has clean OHLC structure,
    # except keeping full closed bars (Wait: Binance native 1h starts mid-hour only if listing is at :00 or :30;
    # keeping buckets whose close <= max_1m_close_boundary guarantees zero future peeking).
    agg["open_time"] = pd.to_datetime(agg["_bucket"], unit="ms", utc=True)
    agg["close_time"] = pd.to_datetime(agg["_bucket"] + step_ms - 1, unit="ms", utc=True)
    agg = agg[
        [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_volume",
            "count",
            "taker_buy_volume",
            "taker_buy_quote_volume",
        ]
    ]
    return agg


def main() -> int:
    src_dir = Path("data/binance")
    out_dir = Path("data/research")
    out_dir.mkdir(parents=True, exist_ok=True)

    audits = []
    t0 = time.time()
    for sym in RESEARCH_SYMBOLS:
        ts = time.time()
        df_1m = pq.read_table(src_dir / sym / f"{sym}_1m.parquet").to_pandas()
        df_1m, audit = audit_and_clean_1m(df_1m, sym)

        sym_out = out_dir / sym
        sym_out.mkdir(parents=True, exist_ok=True)
        t_1m = pa.Table.from_pandas(df_1m, schema=OUT_SCHEMA, preserve_index=False)
        pq.write_table(t_1m, sym_out / f"{sym}_1m.parquet", compression="zstd", compression_level=3)

        tf_counts = {}
        for tf, step_ms in TIMEFRAMES.items():
            df_tf = build_timeframe_from_1m(df_1m, step_ms)
            t_tf = pa.Table.from_pandas(df_tf, schema=OUT_SCHEMA, preserve_index=False)
            pq.write_table(t_tf, sym_out / f"{sym}_{tf}.parquet", compression="zstd", compression_level=3)
            tf_counts[tf] = len(df_tf)

        audit["timeframe_rows"] = tf_counts
        audits.append(audit)
        print(
            f"[{sym:12s}] ({time.time()-ts:.1f}s) 1m={audit['clean_1m_rows']:,} "
            f"dups={audit['duplicates_removed']} gaps={audit['gaps_gt_1m']} spikes={audit['isolated_50pct_spikes_flagged']} | "
            f"5m={tf_counts['5m']:,} 45m={tf_counts['45m']:,} 1h={tf_counts['1h']:,} 4h={tf_counts['4h']:,}",
            flush=True,
        )

    (out_dir / "data_quality_audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(f"\nBuilt research datasets for {len(RESEARCH_SYMBOLS)} assets in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
