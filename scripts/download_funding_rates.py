"""Download historical Binance USDT-M perpetual funding rates for the 10 research assets.

Combines Binance Vision monthly fundingRate archives with Binance FAPI
`/fapi/v1/fundingRate` for pre-Vision 2019 history and recent tail dates.
Audits and logs any funding schedule gaps.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_binance_history import VISION_BASE_URL, get_session, list_vision_zips  # noqa: E402

FAPI_FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"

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

FUNDING_SCHEMA = pa.schema(
    [
        ("funding_time", pa.timestamp("ms", tz="UTC")),
        ("funding_rate", pa.float64()),
        ("funding_interval_hours", pa.int64()),
    ]
)


def download_vision_funding_zip(key: str) -> pd.DataFrame:
    """Download and parse one Binance Vision fundingRate monthly ZIP."""
    sess = get_session()
    resp = sess.get(f"{VISION_BASE_URL}/{key}", timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        raw = zf.read(zf.namelist()[0])
    if not raw.strip():
        return pd.DataFrame(columns=["funding_time", "funding_rate", "funding_interval_hours"])
    df = pd.read_csv(io.BytesIO(raw))
    df = df.rename(
        columns={
            "calc_time": "funding_time",
            "last_funding_rate": "funding_rate",
        }
    )
    out = pd.DataFrame(
        {
            "funding_time": pd.to_numeric(df["funding_time"], errors="coerce").astype("int64"),
            "funding_rate": pd.to_numeric(df["funding_rate"], errors="coerce").astype("float64"),
            "funding_interval_hours": pd.to_numeric(
                df.get("funding_interval_hours", 8), errors="coerce"
            )
            .fillna(8)
            .astype("int64"),
        }
    )
    return out


def fetch_fapi_funding(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch funding rates via Binance FAPI in [start_ms, end_ms)."""
    sess = get_session()
    rows: list[dict] = []
    cursor = start_ms
    while cursor < end_ms:
        resp = sess.get(
            FAPI_FUNDING_URL,
            params={"symbol": symbol, "startTime": cursor, "endTime": end_ms - 1, "limit": 1000},
            timeout=30,
        )
        if resp.status_code == 429:
            time.sleep(3)
            continue
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_t = int(batch[-1]["fundingTime"])
        if last_t + 1 <= cursor:
            break
        cursor = last_t + 1
        if len(batch) < 1000:
            break
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["funding_time", "funding_rate", "funding_interval_hours"])

    df = pd.DataFrame(
        {
            "funding_time": [int(r["fundingTime"]) for r in rows],
            "funding_rate": [float(r["fundingRate"]) for r in rows],
            "funding_interval_hours": [8 for _ in rows],
        }
    )
    return df


def download_symbol_funding(symbol: str, out_dir: Path) -> dict:
    """Download, stitch, audit, and save historical funding rates for symbol."""
    sym_dir = out_dir / symbol
    sym_dir.mkdir(parents=True, exist_ok=True)
    final_path = sym_dir / f"{symbol}_funding.parquet"

    keys = list_vision_zips(f"data/futures/um/monthly/fundingRate/{symbol}/")
    frames = [download_vision_funding_zip(k) for k in keys]
    frames = [f for f in frames if not f.empty]

    # Pre-Vision funding (e.g. 2019..2020) and recent tail via FAPI
    earliest_fapi_probe = fetch_fapi_funding(symbol, 1546300800000, int(time.time() * 1000) if not frames else int(frames[0]["funding_time"].min()))
    if not earliest_fapi_probe.empty:
        frames.append(earliest_fapi_probe)

    if frames:
        max_existing = max(int(f["funding_time"].max()) for f in frames)
        now_ms = int(time.time() * 1000)
        if max_existing < now_ms:
            tail_df = fetch_fapi_funding(symbol, max_existing + 1, now_ms)
            if not tail_df.empty:
                frames.append(tail_df)

    df = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["funding_time"], keep="last")
        .sort_values("funding_time")
        .reset_index(drop=True)
    )

    # Audit gaps relative to expected 8h/4h interval (flag anything > 8h + 5m)
    diffs_ms = df["funding_time"].diff().dropna()
    # Binance normalizes fundingTime to exact hour (occasionally +/- a few seconds in old records)
    df["funding_time"] = ((df["funding_time"] + 30_000) // 60_000) * 60_000
    df = df.drop_duplicates(subset=["funding_time"], keep="last").sort_values("funding_time").reset_index(drop=True)
    diffs_ms = df["funding_time"].diff().dropna()
    gap_count = int((diffs_ms > 8 * 3_600_000 + 60_000).sum())

    df["funding_time"] = pd.to_datetime(df["funding_time"], unit="ms", utc=True)
    table = pa.Table.from_pandas(df, schema=FUNDING_SCHEMA, preserve_index=False)
    pq.write_table(table, final_path, compression="zstd", compression_level=3)

    return {
        "symbol": symbol,
        "rows": len(df),
        "start_utc": df["funding_time"].iloc[0].isoformat(),
        "end_utc": df["funding_time"].iloc[-1].isoformat(),
        "gaps_gt_8h": gap_count,
        "mean_rate_bps": round(float(df["funding_rate"].mean() * 10_000), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download historical Binance USDT-M funding rates.")
    parser.add_argument("--symbols", nargs="+", default=RESEARCH_SYMBOLS)
    parser.add_argument("--out-dir", type=Path, default=Path("data/binance"))
    args = parser.parse_args()

    summary = []
    for sym in args.symbols:
        info = download_symbol_funding(sym, args.out_dir)
        summary.append(info)
        print(
            f"[{sym:12s}] rows={info['rows']:,} | {info['start_utc'][:10]} -> {info['end_utc'][:10]} | "
            f"gaps(>8h)={info['gaps_gt_8h']} | mean={info['mean_rate_bps']} bps",
            flush=True,
        )

    (args.out_dir / "funding_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
