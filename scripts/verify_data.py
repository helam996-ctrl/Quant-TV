"""Verify integrity, schemas, ordering, and coverage of perpetual-only Parquet files."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
}

EXPECTED_COLUMNS = [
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


def verify_file(path: Path) -> dict:
    """Validate a single perpetual-only Parquet dataset and return summary metrics."""
    stem = path.stem
    symbol, interval = stem.rsplit("_", 1)
    step_ms = INTERVAL_MS[interval]

    df = pq.read_table(path).to_pandas()
    assert not df.empty, f"{path}: empty dataset"
    assert list(df.columns) == EXPECTED_COLUMNS, f"{path}: unexpected columns {list(df.columns)}"
    assert df["open_time"].is_monotonic_increasing, f"{path}: open_time not sorted"
    assert df["open_time"].is_unique, f"{path}: duplicate open_time"

    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    nan_count = int(df[ohlcv_cols].isna().sum().sum())
    assert nan_count == 0, f"{path}: {nan_count} NaNs in OHLCV"

    ot_ms = (df["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)
    diffs = ot_ms.diff().dropna()
    gap_count = int((diffs != step_ms).sum())
    expected_span_bars = int((ot_ms.iloc[-1] - ot_ms.iloc[0]) // step_ms) + 1
    completeness_pct = round(100.0 * len(df) / expected_span_bars, 4)

    return {
        "symbol": symbol,
        "interval": interval,
        "rows": len(df),
        "start_utc": df["open_time"].iloc[0].strftime("%Y-%m-%d %H:%M"),
        "end_utc": df["open_time"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
        "gaps": gap_count,
        "completeness_pct": completeness_pct,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify perpetual-only Binance Parquet datasets.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/binance"))
    args = parser.parse_args()

    files = sorted(args.data_dir.glob("*/*.parquet"))
    if not files:
        print(f"No parquet files found under {args.data_dir}", file=sys.stderr)
        return 1

    results = [verify_file(f) for f in files]
    summary = pd.DataFrame(results).sort_values(["symbol", "interval"])
    print(summary.to_string(index=False))
    total_rows = int(summary["rows"].sum())
    total_mb = round(float(summary["size_mb"].sum()), 2)
    print(f"\nVerified {len(summary)} Parquet files | {total_rows:,} total rows | {total_mb} MB total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
