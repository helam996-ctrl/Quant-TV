"""Download full Binance USDT-M perpetual futures historical klines.

Outputs compressed Apache Parquet files organized as:
    data/binance/{SYMBOL}/{SYMBOL}_{INTERVAL}.parquet

Each dataset contains pure Binance USDT-M perpetual futures history from the
contract listing date through the latest closed candle, combining:
1. Binance Vision S3 monthly & daily archives (``data.binance.vision``)
2. Binance Futures REST API (``fapi.binance.com``) for any pre-Vision
   2019 perpetual history and post-archive recent candles.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

S3_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION_BASE_URL = "https://data.binance.vision"
FAPI_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"

DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "NEARUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
]

# Native Binance intervals matching the requested set
DEFAULT_INTERVALS = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"]

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

KLINE_COLUMNS = [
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
    "ignore",
]

PARQUET_SCHEMA = pa.schema(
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

_thread_local = threading.local()


def get_session() -> requests.Session:
    """Return a thread-local HTTP session configured with retries and pooling."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def list_vision_zips(prefix: str) -> list[str]:
    """List all .zip S3 keys under a Binance Vision prefix."""
    sess = get_session()
    keys: list[str] = []
    token: str | None = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        resp = sess.get(S3_LIST_URL, params=params, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for node in root.findall("s3:Contents", ns):
            key_el = node.find("s3:Key", ns)
            if key_el is not None and key_el.text and key_el.text.endswith(".zip"):
                keys.append(key_el.text)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            next_el = root.find("s3:NextContinuationToken", ns)
            token = next_el.text if next_el is not None else None
            if not token:
                break
        else:
            break

    return sorted(keys)


def _normalize_epoch_ms(series: pd.Series) -> pd.Series:
    """Convert epoch timestamps (ms or us) to UTC ms."""
    vals = pd.to_numeric(series, errors="coerce").astype("int64")
    return vals.where(vals < 100_000_000_000_000, vals // 1000)


def download_vision_zip(key: str) -> pd.DataFrame:
    """Download and parse a single Binance Vision kline ZIP into a DataFrame."""
    sess = get_session()
    url = f"{VISION_BASE_URL}/{key}"
    resp = sess.get(url, timeout=60)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_name = zf.namelist()[0]
        raw = zf.read(csv_name)

    if not raw.strip():
        return pd.DataFrame(columns=KLINE_COLUMNS[:-1])

    first_line = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    has_header = first_line.lower().startswith("open_time")

    df = pd.read_csv(
        io.BytesIO(raw),
        header=0 if has_header else None,
        names=None if has_header else KLINE_COLUMNS,
        dtype={
            "open_time": "int64",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "close_time": "int64",
            "quote_volume": "float64",
            "count": "int64",
            "taker_buy_volume": "float64",
            "taker_buy_quote_volume": "float64",
        },
        usecols=list(range(11)),
    )
    if df.empty:
        return df

    df["open_time"] = _normalize_epoch_ms(df["open_time"])
    df["close_time"] = _normalize_epoch_ms(df["close_time"])
    return df


def fetch_fapi_range(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    """Fetch USDT-M perpetual klines via Binance Futures REST API in [start_ms, end_ms)."""
    if start_ms >= end_ms:
        return pd.DataFrame(columns=KLINE_COLUMNS[:-1])

    sess = get_session()
    step_ms = INTERVAL_MS[interval]
    rows: list[list] = []
    cursor = start_ms

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms - 1,
            "limit": 1500,
        }
        resp = sess.get(FAPI_KLINES_URL, params=params, timeout=30)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", "5"))
            time.sleep(max(retry_after, 2))
            continue
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        next_cursor = last_open + step_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < 1500:
            break
        time.sleep(0.06)

    if not rows:
        return pd.DataFrame(columns=KLINE_COLUMNS[:-1])

    df = pd.DataFrame(rows, columns=KLINE_COLUMNS).iloc[:, :11]
    for c in ["open_time", "close_time", "count"]:
        df[c] = df[c].astype("int64")
    for c in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    ]:
        df[c] = df[c].astype("float64")
    return df


def find_first_fapi_open_time(symbol: str) -> int | None:
    """Return the earliest USDT-M perpetual open_time (UTC ms) for symbol."""
    sess = get_session()
    resp = sess.get(
        FAPI_KLINES_URL,
        params={"symbol": symbol, "interval": "1m", "startTime": 1546300800000, "limit": 1},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data:
        return None
    return int(data[0][0])


def _extract_year_month(key: str) -> tuple[int, int]:
    """Parse (year, month) from a monthly Vision key."""
    stem = key.rsplit("/", 1)[-1].removesuffix(".zip")
    parts = stem.split("-")
    return int(parts[-2]), int(parts[-1])


def _extract_date_str(key: str) -> str:
    """Parse YYYY-MM-DD from a daily Vision key."""
    stem = key.rsplit("/", 1)[-1].removesuffix(".zip")
    parts = stem.split("-")
    return f"{parts[-3]}-{parts[-2]}-{parts[-1]}"


def download_many_zips(keys: list[str], workers: int, label: str) -> list[pd.DataFrame]:
    """Download multiple Binance Vision ZIPs concurrently."""
    if not keys:
        return []
    frames: list[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(download_vision_zip, k): k for k in keys}
        done = 0
        total = len(keys)
        for fut in as_completed(future_map):
            df = fut.result()
            if not df.empty:
                frames.append(df)
            done += 1
            if done % 25 == 0 or done == total:
                print(f"    [{label}] {done}/{total} archives", flush=True)
    return frames


def build_symbol_interval(
    symbol: str,
    interval: str,
    out_dir: Path,
    workers: int,
    force: bool = False,
    first_perp_ms_cache: dict[str, int | None] | None = None,
) -> dict:
    """Download, validate, and save USDT-M perpetual Parquet for one (symbol, interval)."""
    sym_dir = out_dir / symbol
    sym_dir.mkdir(parents=True, exist_ok=True)
    final_path = sym_dir / f"{symbol}_{interval}.parquet"
    tmp_path = sym_dir / f"{symbol}_{interval}.parquet.tmp"

    if final_path.exists() and not force:
        meta = pq.read_metadata(final_path)
        print(f"  [SKIP] {symbol} {interval} already exists ({meta.num_rows:,} rows)", flush=True)
        ot = pq.read_table(final_path, columns=["open_time"])["open_time"].to_pandas()
        return {
            "symbol": symbol,
            "interval": interval,
            "rows": int(meta.num_rows),
            "start_utc": ot.min().isoformat() if len(ot) else None,
            "end_utc": ot.max().isoformat() if len(ot) else None,
            "file": str(final_path),
            "size_mb": round(final_path.stat().st_size / (1024 * 1024), 2),
        }

    print(f"\n==> Processing {symbol} [{interval}]", flush=True)

    um_monthly_keys = list_vision_zips(f"data/futures/um/monthly/klines/{symbol}/{interval}/")
    um_daily_keys = list_vision_zips(f"data/futures/um/daily/klines/{symbol}/{interval}/")

    if not um_monthly_keys:
        raise RuntimeError(f"No UM monthly archives found for {symbol} {interval}")

    first_um_y, first_um_m = _extract_year_month(um_monthly_keys[0])
    last_um_y, last_um_m = _extract_year_month(um_monthly_keys[-1])
    last_monthly_ym = f"{last_um_y:04d}-{last_um_m:02d}"
    um_daily_needed = [k for k in um_daily_keys if _extract_date_str(k)[:7] > last_monthly_ym]

    if first_perp_ms_cache is not None and symbol in first_perp_ms_cache:
        first_fapi_ms = first_perp_ms_cache[symbol]
    else:
        first_fapi_ms = find_first_fapi_open_time(symbol)
        if first_perp_ms_cache is not None:
            first_perp_ms_cache[symbol] = first_fapi_ms

    first_um_month_ms = int(
        datetime(first_um_y, first_um_m, 1, tzinfo=timezone.utc).timestamp() * 1000
    )

    um_frames = download_many_zips(
        um_monthly_keys + um_daily_needed,
        workers=workers,
        label=f"{symbol} {interval} UM",
    )

    # Fill any pre-Vision 2019 perpetual history via FAPI
    if first_fapi_ms is not None and first_fapi_ms < first_um_month_ms:
        pre_start_ms = max(0, first_fapi_ms - 86_400_000)
        print(
            f"    [{symbol} {interval} FAPI pre-Vision] "
            f"{datetime.fromtimestamp(first_fapi_ms/1000, timezone.utc).date()} -> "
            f"{datetime.fromtimestamp(first_um_month_ms/1000, timezone.utc).date()}",
            flush=True,
        )
        pre_df = fetch_fapi_range(symbol, interval, pre_start_ms, first_um_month_ms)
        if not pre_df.empty:
            um_frames.append(pre_df)

    # Fill post-archive recent days up to the latest closed candle via FAPI
    step_ms = INTERVAL_MS[interval]
    now_ms = int(time.time() * 1000)
    latest_closed_open_ms = ((now_ms // step_ms) - 1) * step_ms
    um_df = pd.concat(um_frames, ignore_index=True)
    max_um_ms = int(um_df["open_time"].max())
    if max_um_ms < latest_closed_open_ms:
        tail_start = max_um_ms + step_ms
        print(
            f"    [{symbol} {interval} FAPI tail] "
            f"{datetime.fromtimestamp(tail_start/1000, timezone.utc).isoformat()} -> latest closed",
            flush=True,
        )
        tail_df = fetch_fapi_range(symbol, interval, tail_start, latest_closed_open_ms + step_ms)
        if not tail_df.empty:
            um_df = pd.concat([um_df, tail_df], ignore_index=True)

    um_df = (
        um_df.drop_duplicates(subset=["open_time"], keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )

    # Repair any truncated Binance Vision monthly archives via FAPI
    ot = um_df["open_time"].to_numpy()
    gap_idx = [i for i in range(1, len(ot)) if ot[i] - ot[i - 1] > step_ms]
    if gap_idx:
        gap_frames = []
        for idx in gap_idx:
            g_start = int(ot[idx - 1]) + step_ms
            g_end = int(ot[idx])
            print(
                f"    [{symbol} {interval} FAPI gap fill] "
                f"{datetime.fromtimestamp(g_start/1000, timezone.utc).isoformat()} -> "
                f"{datetime.fromtimestamp(g_end/1000, timezone.utc).isoformat()}",
                flush=True,
            )
            g_df = fetch_fapi_range(symbol, interval, g_start, g_end)
            if not g_df.empty:
                gap_frames.append(g_df)
        if gap_frames:
            um_df = (
                pd.concat([um_df, *gap_frames], ignore_index=True)
                .drop_duplicates(subset=["open_time"], keep="last")
                .sort_values("open_time")
                .reset_index(drop=True)
            )

    um_df["open_time"] = pd.to_datetime(um_df["open_time"], unit="ms", utc=True)
    um_df["close_time"] = pd.to_datetime(um_df["close_time"], unit="ms", utc=True)

    table = pa.Table.from_pandas(um_df, schema=PARQUET_SCHEMA, preserve_index=False)
    pq.write_table(table, tmp_path, compression="zstd", compression_level=3)
    tmp_path.replace(final_path)

    size_mb = round(final_path.stat().st_size / (1024 * 1024), 2)
    start_iso = um_df["open_time"].iloc[0].isoformat()
    end_iso = um_df["open_time"].iloc[-1].isoformat()

    print(
        f"  [DONE] {symbol} {interval}: {len(um_df):,} rows | "
        f"{start_iso[:10]} -> {end_iso[:10]} | {size_mb} MB",
        flush=True,
    )

    return {
        "symbol": symbol,
        "interval": interval,
        "rows": len(um_df),
        "start_utc": start_iso,
        "end_utc": end_iso,
        "file": str(final_path),
        "size_mb": size_mb,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Binance USDT-M perpetual historical klines.")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--intervals", nargs="+", default=DEFAULT_INTERVALS)
    parser.add_argument("--out-dir", type=Path, default=Path("data/binance"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    first_perp_cache: dict[str, int | None] = {}
    manifest: list[dict] = []

    t0 = time.time()
    for sym in args.symbols:
        for interval in args.intervals:
            entry = build_symbol_interval(
                symbol=sym,
                interval=interval,
                out_dir=args.out_dir,
                workers=args.workers,
                force=args.force,
                first_perp_ms_cache=first_perp_cache,
            )
            manifest.append(entry)

    manifest_json = args.out_dir / "manifest.json"
    manifest_csv = args.out_dir / "manifest.csv"
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(manifest).to_csv(manifest_csv, index=False)

    elapsed = time.time() - t0
    total_rows = sum(m["rows"] for m in manifest)
    total_mb = round(sum(m["size_mb"] for m in manifest), 2)
    print(f"\nALL COMPLETE in {elapsed:.1f}s | {len(manifest)} datasets | {total_rows:,} rows | {total_mb} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
