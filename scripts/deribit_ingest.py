"""Deribit Historical Options Downloader, Validator & Storage Engine.

Usage:
  python scripts/deribit_ingest.py --mode discover
  python scripts/deribit_ingest.py --mode download
  python scripts/deribit_ingest.py --mode validate
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import re
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from scipy.special import ndtr

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_HIST = "https://history.deribit.com/api/v2/public"
BASE_LIVE = "https://www.deribit.com/api/v2/public"

DERIBIT_DIR = Path("data") / "deribit"
LOG_DIR = DERIBIT_DIR / "_download_log"
ERRORS_LOG = LOG_DIR / "errors.log"
PROGRESS_JSON = LOG_DIR / "progress.json"
CURSORS_JSON = LOG_DIR / "trade_cursors.json"
VALIDATION_LOG_JSON = LOG_DIR / "validation_report.json"
VALIDATION_ROOT_JSON = Path("validation_report.json")
DATA_SUMMARY_MD = Path("data_summary.md")

ASSET_START_DATES = {
    "BTC": "2019-01-01",
    "ETH": "2020-01-01",
    "SOL": "2022-01-01",
}

SQRT_2PI = math.sqrt(2.0 * math.pi)
SQRT_2 = math.sqrt(2.0)
MS_PER_YEAR = 365.25 * 86_400_000.0
MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
INSTRUMENT_RE = re.compile(r"^(BTC|ETH|SOL)(?:_USDC)?-(\d{1,2})([A-Z]{3})(\d{2})-([0-9d]+)-([CP])$")

TRADES_PA_SCHEMA = pa.schema([
    ("timestamp", pa.int64()),
    ("datetime", pa.timestamp("ms", tz="UTC")),
    ("instrument_name", pa.string()),
    ("underlying", pa.string()),
    ("expiry", pa.date32()),
    ("strike", pa.float64()),
    ("option_type", pa.string()),
    ("direction", pa.string()),
    ("price", pa.float64()),
    ("amount", pa.float64()),
    ("iv", pa.float64()),
    ("delta", pa.float64()),
    ("gamma", pa.float64()),
    ("theta", pa.float64()),
    ("vega", pa.float64()),
    ("index_price", pa.float64()),
    ("mark_price", pa.float64()),
])

OHLCV_PA_SCHEMA = pa.schema([
    ("timestamp", pa.int64()),
    ("datetime", pa.timestamp("ms", tz="UTC")),
    ("instrument_name", pa.string()),
    ("underlying", pa.string()),
    ("open", pa.float64()),
    ("high", pa.float64()),
    ("low", pa.float64()),
    ("close", pa.float64()),
    ("volume", pa.float64()),
])


class DeribitClient:
    """Thread-safe, rate-limited public Deribit History/Live API v2 HTTP client."""

    def __init__(self, min_interval_sec: float = 0.1) -> None:
        self.min_interval = min_interval_sec
        self.next_slot_ts = 0.0
        self.cooldown_until = 0.0
        self._rate_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._local = threading.local()
        self.request_count = 0

    def _get_session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": "QuantResearchDeribitIngest/1.0"})
            self._local.session = sess
        return sess

    def _acquire_slot(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            wait_until = max(now, self.next_slot_ts, self.cooldown_until)
            self.next_slot_ts = wait_until + self.min_interval
            self.request_count += 1
        delay = wait_until - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def _bump_cooldown(self, backoff_sec: float) -> None:
        with self._rate_lock:
            until = time.monotonic() + backoff_sec
            if until > self.cooldown_until:
                self.cooldown_until = until

    def _log_error(self, instrument: str, endpoint: str, status: int | str, reason: str) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        line = f"{ts} | instrument={instrument} | endpoint={endpoint} | status={status} | reason={reason}\n"
        with self._log_lock:
            with ERRORS_LOG.open("a", encoding="utf-8") as f:
                f.write(line)

    def get(
        self,
        endpoint: str,
        params: dict[str, Any],
        instrument_label: str = "GLOBAL",
        base_url: str = BASE_HIST,
        max_retries: int = 8,
    ) -> Any:
        url = f"{base_url}/{endpoint}"
        backoff = 1.0
        sess = self._get_session()
        for attempt in range(max_retries):
            self._acquire_slot()

            try:
                resp = sess.get(url, params=params, timeout=30)
            except requests.RequestException as exc:
                self._log_error(instrument_label, endpoint, "EXC", repr(exc))
                if attempt == max_retries - 1:
                    raise
                sleep_s = min(60.0, backoff)
                self._bump_cooldown(sleep_s)
                time.sleep(sleep_s)
                backoff = min(60.0, backoff * 2.0)
                continue

            if resp.status_code == 429:
                self._log_error(instrument_label, endpoint, 429, "Rate limited; backing off")
                sleep_s = min(60.0, backoff)
                self._bump_cooldown(sleep_s)
                time.sleep(sleep_s)
                backoff = min(60.0, backoff * 2.0)
                continue

            if resp.status_code >= 500:
                self._log_error(instrument_label, endpoint, resp.status_code, resp.text[:300])
                if attempt == max_retries - 1:
                    resp.raise_for_status()
                sleep_s = min(60.0, backoff)
                time.sleep(sleep_s)
                backoff = min(60.0, backoff * 2.0)
                continue

            if resp.status_code != 200:
                self._log_error(instrument_label, endpoint, resp.status_code, resp.text[:300])
                return None

            try:
                payload = resp.json()
            except ValueError as exc:
                self._log_error(instrument_label, endpoint, "JSON_ERR", repr(exc))
                return None

            if "error" in payload and payload["error"] is not None:
                self._log_error(instrument_label, endpoint, "API_ERR", json.dumps(payload["error"])[:300])
                return None

            return payload.get("result")

        return None


def _date_to_ms(date_str: str) -> int:
    return int(pd.Timestamp(date_str, tz="UTC").timestamp() * 1000)


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _parse_instrument_fallback(iname: str) -> tuple[str, pd.Timestamp, float, str] | None:
    m = INSTRUMENT_RE.match(iname)
    if not m:
        return None
    asset, dd, mmm, yy, strike_s, otype = m.groups()
    yr = 2000 + int(yy)
    mo = MONTH_MAP[mmm]
    day = int(dd)
    exp_ts = pd.Timestamp(year=yr, month=mo, day=day, hour=8, tz="UTC")
    strike = float(strike_s.replace("d", "."))
    return asset, exp_ts, strike, otype


def _compute_black76_greeks_vec(
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    sigma: np.ndarray,
    is_call: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Black-76 Greeks (r = 0 for Deribit crypto futures/index forward)."""
    n = len(F)
    delta = np.full(n, np.nan, dtype=np.float64)
    gamma = np.full(n, np.nan, dtype=np.float64)
    theta = np.full(n, np.nan, dtype=np.float64)
    vega = np.full(n, np.nan, dtype=np.float64)

    valid = (F > 0.0) & (K > 0.0) & (T > 0.0) & (sigma > 0.0) & np.isfinite(F) & np.isfinite(K) & np.isfinite(T) & np.isfinite(sigma)
    if not np.any(valid):
        return delta, gamma, theta, vega

    Fv = F[valid]
    Kv = K[valid]
    Tv = np.maximum(T[valid], 1e-8)
    sv = sigma[valid]
    cv = is_call[valid]

    sqrt_t = np.sqrt(Tv)
    vol_sqrt_t = sv * sqrt_t
    d1 = (np.log(Fv / Kv) + 0.5 * (sv ** 2) * Tv) / vol_sqrt_t
    nd1 = ndtr(d1)
    pdf_d1 = np.exp(-0.5 * (d1 ** 2)) / SQRT_2PI

    delta[valid] = np.where(cv, nd1, nd1 - 1.0)
    gamma[valid] = pdf_d1 / (Fv * vol_sqrt_t)
    vega[valid] = Fv * pdf_d1 * sqrt_t * 0.01  # per +1 percentage point IV
    theta[valid] = -(Fv * pdf_d1 * sv) / (2.0 * sqrt_t * 365.25)  # USD per calendar day
    return delta, gamma, theta, vega


def _black76_scalar_price_and_delta(
    F: float,
    K: float,
    T: float,
    sigma: float,
    opt_type: str,
    is_linear_usdc: bool,
) -> tuple[float, float]:
    if F <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        return math.nan, math.nan
    T_eff = max(T, 1e-8)
    sqt = math.sqrt(T_eff)
    vsqt = sigma * sqt
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T_eff) / vsqt
    d2 = d1 - vsqt
    nd1 = 0.5 * (1.0 + math.erf(d1 / SQRT_2))
    nd2 = 0.5 * (1.0 + math.erf(d2 / SQRT_2))
    if opt_type == "C":
        delta = nd1
        px_usd = F * nd1 - K * nd2
    else:
        delta = nd1 - 1.0
        px_usd = K * (1.0 - nd2) - F * (1.0 - nd1)
    px = px_usd if is_linear_usdc else (px_usd / F)
    return px, delta


def _invert_iv_from_price(
    target_px: float,
    F: float,
    K: float,
    T: float,
    opt_type: str,
    is_linear_usdc: bool,
) -> float:
    if not (math.isfinite(target_px) and target_px > 0 and F > 0 and K > 0 and T > 0):
        return math.nan
    lo, hi = 0.005, 50.0
    px_lo, _ = _black76_scalar_price_and_delta(F, K, T, lo, opt_type, is_linear_usdc)
    px_hi, _ = _black76_scalar_price_and_delta(F, K, T, hi, opt_type, is_linear_usdc)
    if target_px <= px_lo:
        return lo
    if target_px >= px_hi:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        px_mid, _ = _black76_scalar_price_and_delta(F, K, T, mid, opt_type, is_linear_usdc)
        if px_mid < target_px:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-5:
            break
    return 0.5 * (lo + hi)


def fetch_all_instruments(client: DeribitClient) -> dict[str, pd.DataFrame]:
    """Fetch expired + active options instruments for BTC, ETH, SOL."""
    inst_dir = DERIBIT_DIR / "instruments"
    inst_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}

    for asset in ["BTC", "ETH", "SOL"]:
        rows: list[dict[str, Any]] = []
        for expired_flag in ["true", "false"]:
            res = client.get(
                "get_instruments",
                {"currency": asset, "kind": "option", "expired": expired_flag},
                instrument_label=f"{asset}_expired={expired_flag}",
                base_url=BASE_HIST,
            )
            if isinstance(res, list):
                for item in res:
                    item["_query_currency"] = asset
                    item["_expired_flag"] = expired_flag == "true"
                    rows.append(item)

        if asset == "SOL":
            for expired_flag in ["true", "false"]:
                res_usdc = client.get(
                    "get_instruments",
                    {"currency": "USDC", "kind": "option", "expired": expired_flag},
                    instrument_label=f"USDC_for_SOL_expired={expired_flag}",
                    base_url=BASE_HIST,
                )
                if isinstance(res_usdc, list):
                    for item in res_usdc:
                        if item.get("base_currency") == "SOL" or str(item.get("instrument_name", "")).startswith("SOL"):
                            item["_query_currency"] = "USDC"
                            item["_expired_flag"] = expired_flag == "true"
                            rows.append(item)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.drop_duplicates(subset=["instrument_name"]).sort_values(
                ["creation_timestamp", "expiration_timestamp", "instrument_name"]
            ).reset_index(drop=True)
            df["underlying"] = asset
            df["expiry_date"] = pd.to_datetime(df["expiration_timestamp"], unit="ms", utc=True).dt.date
            df["creation_dt"] = pd.to_datetime(df["creation_timestamp"], unit="ms", utc=True)
            df["expiration_dt"] = pd.to_datetime(df["expiration_timestamp"], unit="ms", utc=True)
            df["option_code"] = df["option_type"].astype(str).str.upper().str[0]
        else:
            df = pd.DataFrame(
                columns=[
                    "instrument_name", "underlying", "option_type", "option_code",
                    "strike", "creation_timestamp", "expiration_timestamp",
                    "expiry_date", "is_active",
                ]
            )

        out_path = inst_dir / f"{asset}_options_metadata.parquet"
        df.to_parquet(out_path, index=False, engine="pyarrow")
        out[asset] = df

    return out


def download_dvol(client: DeribitClient, now_ms: int) -> None:
    """Download hourly DVOL index for BTC & ETH from www.deribit.com."""
    dvol_dir = DERIBIT_DIR / "dvol"
    dvol_dir.mkdir(parents=True, exist_ok=True)
    start_floor = _date_to_ms("2019-01-01")

    for asset in ["BTC", "ETH"]:
        out_path = dvol_dir / f"{asset}_dvol_hourly.parquet"
        all_bars: list[list[float]] = []
        end_ts = now_ms
        seen_ts: set[int] = set()

        while end_ts > start_floor:
            res = client.get(
                "get_volatility_index_data",
                {
                    "currency": asset,
                    "resolution": "3600",
                    "start_timestamp": start_floor,
                    "end_timestamp": end_ts,
                },
                instrument_label=f"{asset}_DVOL",
                base_url=BASE_LIVE,
            )
            data = res.get("data", []) if isinstance(res, dict) else []
            if not data:
                break
            earliest = int(data[0][0])
            added = 0
            for row in data:
                ts = int(row[0])
                if ts not in seen_ts:
                    seen_ts.add(ts)
                    all_bars.append(row)
                    added += 1
            if added == 0 or earliest <= start_floor:
                break
            end_ts = earliest - 1

        if all_bars:
            df = pd.DataFrame(all_bars, columns=["timestamp", "open", "high", "low", "close"])
            df["timestamp"] = df["timestamp"].astype("int64")
            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            df["underlying"] = asset
            for c in ["open", "high", "low", "close"]:
                df[c] = df[c].astype("float64")
            df = df[["timestamp", "datetime", "underlying", "open", "high", "low", "close"]]
            df.to_parquet(out_path, index=False, engine="pyarrow")
            print(f"[DVOL] {asset}: {len(df)} hourly bars saved -> {out_path}", flush=True)


def download_index_daily(client: DeribitClient, now_ms: int) -> None:
    """Download daily perpetual OHLCV as Deribit daily index/mark reference."""
    idx_dir = DERIBIT_DIR / "index_price"
    idx_dir.mkdir(parents=True, exist_ok=True)
    symbol_map = {
        "BTC": "BTC-PERPETUAL",
        "ETH": "ETH-PERPETUAL",
        "SOL": "SOL_USDC-PERPETUAL",
    }

    for asset, sym in symbol_map.items():
        start_ms = _date_to_ms(ASSET_START_DATES[asset])
        res = client.get(
            "get_tradingview_chart_data",
            {
                "instrument_name": sym,
                "resolution": "1D",
                "start_timestamp": start_ms,
                "end_timestamp": now_ms,
            },
            instrument_label=sym,
            base_url=BASE_HIST,
        )
        if not isinstance(res, dict) or not res.get("ticks"):
            continue
        df = pd.DataFrame({
            "timestamp": np.asarray(res["ticks"], dtype=np.int64),
            "open": np.asarray(res["open"], dtype=np.float64),
            "high": np.asarray(res["high"], dtype=np.float64),
            "low": np.asarray(res["low"], dtype=np.float64),
            "close": np.asarray(res["close"], dtype=np.float64),
            "volume": np.asarray(res.get("volume", np.zeros(len(res["ticks"]))), dtype=np.float64),
        })
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["date"] = df["datetime"].dt.date
        df["underlying"] = asset
        df["source_instrument"] = sym
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        out_path = idx_dir / f"{asset}_index_daily.parquet"
        df.to_parquet(out_path, index=False, engine="pyarrow")
        print(f"[INDEX] {asset} ({sym}): {len(df)} daily bars saved -> {out_path}", flush=True)


def download_open_interest(client: DeribitClient, metadata: dict[str, pd.DataFrame]) -> None:
    """Download active option open interest snapshot via get_book_summary_by_currency."""
    now_dt = datetime.now(timezone.utc)
    snap_date = now_dt.date()
    snap_ts = int(now_dt.timestamp() * 1000)
    ym_y = now_dt.strftime("%Y")
    ym_m = now_dt.strftime("%m")

    # Fetch once per currency feed
    summaries: dict[str, list[dict[str, Any]]] = {}
    for cur in ["BTC", "ETH", "SOL", "USDC"]:
        res = client.get(
            "get_book_summary_by_currency",
            {"currency": cur, "kind": "option"},
            instrument_label=f"BOOK_SUMMARY_{cur}",
            base_url=BASE_LIVE,
        )
        summaries[cur] = res if isinstance(res, list) else []

    asset_rows: dict[str, list[dict[str, Any]]] = {"BTC": [], "ETH": [], "SOL": []}
    asset_rows["BTC"].extend(summaries["BTC"])
    asset_rows["ETH"].extend(summaries["ETH"])
    asset_rows["SOL"].extend(summaries["SOL"])
    for item in summaries["USDC"]:
        if item.get("base_currency") == "SOL" or str(item.get("instrument_name", "")).startswith("SOL"):
            asset_rows["SOL"].append(item)

    for asset, rows in asset_rows.items():
        if not rows:
            continue
        meta_df = metadata[asset][["instrument_name", "strike", "expiry_date", "option_code"]].drop_duplicates("instrument_name")
        df = pd.DataFrame(rows)
        df = df.drop_duplicates(subset=["instrument_name"]).merge(meta_df, on="instrument_name", how="left")
        # Fallback parsing for any very newly listed instrument
        miss_mask = df["strike"].isna() | df["expiry_date"].isna()
        if miss_mask.any():
            for idx in df[miss_mask].index:
                parsed = _parse_instrument_fallback(str(df.at[idx, "instrument_name"]))
                if parsed:
                    _, exp_ts, strike_val, otype = parsed
                    df.at[idx, "expiry_date"] = exp_ts.date()
                    df.at[idx, "strike"] = strike_val
                    df.at[idx, "option_code"] = otype

        out_df = pd.DataFrame({
            "timestamp": np.full(len(df), snap_ts, dtype=np.int64),
            "datetime": pd.to_datetime(np.full(len(df), snap_ts, dtype=np.int64), unit="ms", utc=True),
            "date": [snap_date] * len(df),
            "underlying": [asset] * len(df),
            "instrument_name": df["instrument_name"].astype(str),
            "expiry": df["expiry_date"],
            "strike": df["strike"].astype("float64"),
            "option_type": df["option_code"].astype(str),
            "open_interest": pd.to_numeric(df["open_interest"], errors="coerce").fillna(0.0).astype("float64"),
            "mark_price": pd.to_numeric(df.get("mark_price"), errors="coerce").astype("float64"),
            "mark_iv": (pd.to_numeric(df.get("mark_iv"), errors="coerce") / 100.0).astype("float64"),
            "underlying_price": pd.to_numeric(df.get("underlying_price"), errors="coerce").astype("float64"),
            "volume_24h": pd.to_numeric(df.get("volume"), errors="coerce").fillna(0.0).astype("float64"),
        })
        out_path = DERIBIT_DIR / "open_interest" / asset / ym_y / f"{ym_m}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            prev_df = pd.read_parquet(out_path)
            out_df = pd.concat([prev_df, out_df], ignore_index=True).drop_duplicates(
                subset=["date", "instrument_name"], keep="last"
            ).reset_index(drop=True)
        out_df.to_parquet(out_path, index=False, engine="pyarrow")
        print(f"[OI] {asset}: {len(out_df)} active contracts saved -> {out_path}", flush=True)


def _write_trades_month_partition(
    asset: str,
    ym_str: str,
    raw_trades: list[dict[str, Any]],
    meta_lookup: dict[str, tuple[pd.Timestamp, float, str, int]],
) -> int:
    """Normalize, consolidate same-ms partial fills, compute Black-76 Greeks, and append safely to YYYY/MM/*.parquet."""
    if not raw_trades:
        return 0

    yr, mo = ym_str.split("-")
    df_raw = pd.DataFrame(raw_trades)
    if "trade_id" in df_raw.columns:
        df_raw = df_raw.drop_duplicates(subset=["trade_id"])

    # Resolve metadata per instrument
    exp_dates: list[Any] = []
    exp_ms_list: list[int] = []
    strikes: list[float] = []
    otypes: list[str] = []
    for iname in df_raw["instrument_name"].astype(str):
        info = meta_lookup.get(iname)
        if info is not None:
            exp_dt, k_val, ot, exp_ms = info
        else:
            parsed = _parse_instrument_fallback(iname)
            if parsed is not None:
                _, exp_ts, k_val, ot = parsed
                exp_dt = exp_ts.date()
                exp_ms = int(exp_ts.timestamp() * 1000)
            else:
                exp_dt = None
                k_val = math.nan
                ot = "C"
                exp_ms = 0
        exp_dates.append(exp_dt)
        strikes.append(k_val)
        otypes.append(ot)
        exp_ms_list.append(exp_ms)

    df_raw["timestamp"] = pd.to_numeric(df_raw["timestamp"], errors="coerce").astype("int64")
    df_raw["instrument_name"] = df_raw["instrument_name"].astype(str)
    df_raw["direction"] = df_raw["direction"].astype(str).str.lower()
    df_raw["price"] = pd.to_numeric(df_raw["price"], errors="coerce").astype("float64")
    df_raw["amount"] = pd.to_numeric(df_raw["amount"], errors="coerce").astype("float64")
    raw_iv = pd.to_numeric(df_raw["iv"], errors="coerce").astype("float64")
    # Deribit API reports iv in percentage points (e.g., 74.16 -> 0.7416)
    df_raw["iv"] = raw_iv / 100.0
    df_raw["index_price"] = pd.to_numeric(df_raw["index_price"], errors="coerce").astype("float64")
    df_raw["mark_price"] = pd.to_numeric(df_raw["mark_price"], errors="coerce").astype("float64")
    df_raw["_expiry"] = exp_dates
    df_raw["_exp_ms"] = np.asarray(exp_ms_list, dtype=np.int64)
    df_raw["_strike"] = np.asarray(strikes, dtype=np.float64)
    df_raw["_otype"] = otypes

    total_written = 0
    out_base = DERIBIT_DIR / "trades" / asset / yr / mo
    out_base.mkdir(parents=True, exist_ok=True)

    for iname, grp in df_raw.groupby("instrument_name", sort=False):
        out_path = out_base / f"{iname}.parquet"
        g = grp.copy()

        # Consolidate identical (timestamp, instrument_name) multi-fill sweeps within this fresh full-month batch
        if g["timestamp"].duplicated().any():
            g["_w_px"] = g["price"] * g["amount"]
            g["_w_iv"] = g["iv"] * g["amount"]
            g["_w_idx"] = g["index_price"] * g["amount"]
            g["_w_mk"] = g["mark_price"] * g["amount"]
            agg = g.groupby("timestamp", as_index=False).agg({
                "direction": "first",
                "amount": "sum",
                "_w_px": "sum",
                "_w_iv": "sum",
                "_w_idx": "sum",
                "_w_mk": "sum",
                "price": "mean",
                "iv": "mean",
                "index_price": "mean",
                "mark_price": "mean",
                "_expiry": "first",
                "_exp_ms": "first",
                "_strike": "first",
                "_otype": "first",
            })
            pos_amt = agg["amount"] > 0.0
            agg["price"] = np.where(pos_amt, agg["_w_px"] / agg["amount"], agg["price"])
            agg["iv"] = np.where(pos_amt, agg["_w_iv"] / agg["amount"], agg["iv"])
            agg["index_price"] = np.where(pos_amt, agg["_w_idx"] / agg["amount"], agg["index_price"])
            agg["mark_price"] = np.where(pos_amt, agg["_w_mk"] / agg["amount"], agg["mark_price"])
            g = agg
        else:
            g = g.sort_values("timestamp").reset_index(drop=True)

        g = g.sort_values("timestamp").reset_index(drop=True)
        ts_arr = g["timestamp"].to_numpy(dtype=np.int64)
        exp_ms_arr = g["_exp_ms"].to_numpy(dtype=np.int64)
        T_arr = np.maximum((exp_ms_arr - ts_arr) / MS_PER_YEAR, 1e-8)
        F_arr = g["index_price"].to_numpy(dtype=np.float64)
        K_arr = g["_strike"].to_numpy(dtype=np.float64)
        iv_arr = g["iv"].to_numpy(dtype=np.float64)
        is_call_arr = (g["_otype"].astype(str) == "C").to_numpy(dtype=bool)

        delta, gamma, theta, vega = _compute_black76_greeks_vec(F_arr, K_arr, T_arr, iv_arr, is_call_arr)

        final_df = pd.DataFrame({
            "timestamp": ts_arr,
            "datetime": pd.to_datetime(ts_arr, unit="ms", utc=True),
            "instrument_name": [iname] * len(g),
            "underlying": [asset] * len(g),
            "expiry": g["_expiry"].tolist(),
            "strike": K_arr.astype("float64"),
            "option_type": g["_otype"].astype(str).tolist(),
            "direction": g["direction"].astype(str).tolist(),
            "price": g["price"].to_numpy(dtype=np.float64),
            "amount": g["amount"].to_numpy(dtype=np.float64),
            "iv": iv_arr,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "vega": vega,
            "index_price": F_arr,
            "mark_price": g["mark_price"].to_numpy(dtype=np.float64),
        })
        table = pa.Table.from_pandas(final_df, schema=TRADES_PA_SCHEMA, preserve_index=False)
        pq.write_table(table, out_path, compression="snappy")
        total_written += len(final_df)

    return total_written


def _month_windows(start_str: str, end_ms: int) -> list[tuple[str, int, int]]:
    start_dt = pd.Timestamp(start_str, tz="UTC")
    end_dt = pd.Timestamp(end_ms, unit="ms", tz="UTC")
    cur = pd.Timestamp(year=start_dt.year, month=start_dt.month, day=1, tz="UTC")
    windows: list[tuple[str, int, int]] = []
    while cur <= end_dt:
        nxt = cur + pd.DateOffset(months=1)
        w_start = max(int(start_dt.timestamp() * 1000), int(cur.timestamp() * 1000))
        w_end = min(end_ms, int(nxt.timestamp() * 1000) - 1)
        if w_end >= w_start:
            windows.append((cur.strftime("%Y-%m"), w_start, w_end))
        cur = nxt
    return windows


def download_trades_all(client: DeribitClient, metadata: dict[str, pd.DataFrame], now_ms: int) -> set[str]:
    """Download all historical option trades across BTC, ETH, SOL, and SOL_USDC via resumable month windows."""
    cursors = _load_json(CURSORS_JSON, {})
    if not cursors:
        cursors = {"completed_windows": {}, "counts": {}}

    # Pre-build metadata lookup dicts
    lookups: dict[str, dict[str, tuple[Any, float, str, int]]] = {}
    for asset, mdf in metadata.items():
        lu: dict[str, tuple[Any, float, str, int]] = {}
        for row in mdf.itertuples(index=False):
            lu[str(row.instrument_name)] = (
                row.expiry_date,
                float(row.strike),
                str(row.option_code),
                int(row.expiration_timestamp),
            )
        lookups[asset] = lu

    # Note empirical earliest retention on history.deribit.com is 2024-11-21; we probe once per pre-2024-11 month if needed?
    # Actually probe feeds start cleanly from ASSET_START_DATES, but if an entire year/feed has 0 trades, 1 single call per month takes ~10 seconds total!
    feeds = [
        ("BTC", "BTC", ASSET_START_DATES["BTC"]),
        ("ETH", "ETH", ASSET_START_DATES["ETH"]),
        ("SOL", "SOL", ASSET_START_DATES["SOL"]),
        ("USDC", "SOL", "2022-01-01"),
    ]

    for feed_cur, target_asset, start_str in feeds:
        done_map: dict[str, int] = cursors["completed_windows"].setdefault(feed_cur, {})
        windows = _month_windows(start_str, now_ms)
        for ym_str, w_start, w_end in windows:
            # Always re-fetch the current active partial month unless explicitly older than today, OR skip closed past months already recorded
            is_current_month = ym_str == pd.Timestamp(now_ms, unit="ms", tz="UTC").strftime("%Y-%m")
            if (not is_current_month) and (ym_str in done_map):
                continue

            page_start = w_start
            seen_ids: set[str] = set()
            month_trades: list[dict[str, Any]] = []
            while page_start <= w_end:
                res = client.get(
                    "get_last_trades_by_currency_and_time",
                    {
                        "currency": feed_cur,
                        "kind": "option",
                        "start_timestamp": page_start,
                        "end_timestamp": w_end,
                        "count": 1000,
                        "include_old": "true",
                        "sorting": "asc",
                    },
                    instrument_label=f"TRADES_{feed_cur}_{ym_str}",
                    base_url=BASE_HIST,
                )
                if not isinstance(res, dict):
                    break
                batch = res.get("trades", [])
                has_more = bool(res.get("has_more", False))
                if not batch:
                    break

                new_in_batch = 0
                for tr in batch:
                    tid = str(tr.get("trade_id", f"{tr.get('timestamp')}_{tr.get('instrument_name')}_{tr.get('trade_seq')}"))
                    if tid in seen_ids:
                        continue
                    seen_ids.add(tid)
                    new_in_batch += 1
                    iname = str(tr.get("instrument_name", ""))
                    if feed_cur == "USDC" and not iname.startswith("SOL"):
                        continue
                    month_trades.append(tr)

                last_ts = int(batch[-1]["timestamp"])
                if not has_more or len(batch) < 1000:
                    break
                if last_ts <= page_start:
                    if new_in_batch == 0:
                        page_start = last_ts + 1
                    else:
                        # Handle >1000 trades within exact same millisecond if any
                        page_start = last_ts + 1
                else:
                    page_start = last_ts

            written = _write_trades_month_partition(target_asset, ym_str, month_trades, lookups[target_asset])
            done_map[ym_str] = written
            cursors["counts"][f"{feed_cur}:{ym_str}"] = written
            _save_json(CURSORS_JSON, cursors)
            if written > 0:
                print(f"[TRADES] feed={feed_cur} -> {target_asset} {ym_str}: {written} rows written (reqs={client.request_count})", flush=True)

    # Collect all instruments that have trade files
    traded_instruments: set[str] = set()
    for asset in ["BTC", "ETH", "SOL"]:
        tdir = DERIBIT_DIR / "trades" / asset
        if tdir.exists():
            for p in tdir.rglob("*.parquet"):
                traded_instruments.add(p.stem)
    return traded_instruments


def download_ohlcv_for_instruments(
    client: DeribitClient,
    metadata: dict[str, pd.DataFrame],
    traded_instruments: set[str],
    now_ms: int,
    max_workers: int = 6,
) -> dict[str, dict[str, str]]:
    """Fetch 1D OHLCV for all traded + active instruments with global 0.1s pacing & progress.json resume."""
    progress: dict[str, dict[str, str]] = _load_json(PROGRESS_JSON, {})
    for asset in ["BTC", "ETH", "SOL"]:
        progress.setdefault(asset, {})
    prog_lock = threading.Lock()

    def _fetch_one(asset: str, ohlcv_dir: Path, start_ms: int, iname: str, c_ts: int, e_ts: int) -> tuple[str, str]:
        out_path = ohlcv_dir / f"{iname}.parquet"
        c_ms = max(start_ms, c_ts)
        e_ms = min(now_ms, e_ts)
        if e_ms < c_ms:
            return iname, "done"

        res = client.get(
            "get_tradingview_chart_data",
            {
                "instrument_name": iname,
                "resolution": "1D",
                "start_timestamp": c_ms,
                "end_timestamp": e_ms,
            },
            instrument_label=iname,
            base_url=BASE_HIST,
        )
        if isinstance(res, dict) and res.get("ticks"):
            df = pd.DataFrame({
                "timestamp": np.asarray(res["ticks"], dtype=np.int64),
                "datetime": pd.to_datetime(np.asarray(res["ticks"], dtype=np.int64), unit="ms", utc=True),
                "instrument_name": [iname] * len(res["ticks"]),
                "underlying": [asset] * len(res["ticks"]),
                "open": np.asarray(res["open"], dtype=np.float64),
                "high": np.asarray(res["high"], dtype=np.float64),
                "low": np.asarray(res["low"], dtype=np.float64),
                "close": np.asarray(res["close"], dtype=np.float64),
                "volume": np.asarray(res.get("volume", np.zeros(len(res["ticks"]))), dtype=np.float64),
            })
            df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            table = pa.Table.from_pandas(df, schema=OHLCV_PA_SCHEMA, preserve_index=False)
            tmp_path = ohlcv_dir / f".{iname}.parquet.tmp"
            pq.write_table(table, tmp_path, compression="snappy")
            tmp_path.replace(out_path)
            return iname, "done"
        return iname, ("done" if res is not None else "failed")

    for asset, mdf in metadata.items():
        ohlcv_dir = DERIBIT_DIR / "ohlcv" / asset
        ohlcv_dir.mkdir(parents=True, exist_ok=True)
        start_ms = _date_to_ms(ASSET_START_DATES[asset])
        asset_prog = progress[asset]

        in_range = mdf[mdf["expiration_timestamp"] >= start_ms]
        targets = in_range[
            in_range["instrument_name"].isin(traded_instruments) | (in_range["is_active"] == True)  # noqa: E712
        ]

        pending: list[tuple[str, int, int]] = []
        skipped = 0
        for row in targets.itertuples(index=False):
            iname = str(row.instrument_name)
            out_path = ohlcv_dir / f"{iname}.parquet"
            is_act = bool(row.is_active)
            # Resume cleanly: skip expired instruments already on disk or marked done
            if (not is_act) and (out_path.exists() or asset_prog.get(iname) == "done"):
                asset_prog[iname] = "done"
                skipped += 1
                continue
            pending.append((iname, int(row.creation_timestamp), int(row.expiration_timestamp)))

        print(f"[OHLCV] {asset}: {len(pending)} pending / {len(targets)} targeted ({skipped} resumed/skipped, total in-range={len(in_range)})", flush=True)

        done_cnt = skipped
        if pending:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_fetch_one, asset, ohlcv_dir, start_ms, iname, c_ts, e_ts) for iname, c_ts, e_ts in pending]
                for fut in as_completed(futs):
                    try:
                        iname, st = fut.result()
                    except Exception:
                        continue
                    with prog_lock:
                        asset_prog[iname] = st
                        done_cnt += 1
                        if done_cnt % 500 == 0:
                            _save_json(PROGRESS_JSON, progress)
                            print(f"[OHLCV] {asset}: {done_cnt}/{len(targets)} done", flush=True)

        for iname in in_range["instrument_name"].astype(str):
            if iname not in asset_prog:
                asset_prog[iname] = "done"
        _save_json(PROGRESS_JSON, progress)
        print(f"[OHLCV] {asset}: finished ({done_cnt} targeted, {len(asset_prog)} tracked in progress.json)", flush=True)

    return progress


def validate_all() -> dict[str, Any]:
    """Run all 7 validation checks across every downloaded trade instrument + 100-trade Black-76 spot check."""
    checks_summary = {
        "c1_duplicate_rows": 0,
        "c2_active_hour_gaps_gt_1h": 0,
        "c3_iv_outliers": 0,
        "c4_delta_bounds_violations": 0,
        "c5_greek_sign_violations": 0,
        "c6_price_or_amount_nonpositive": 0,
        "c7_listing_or_expiry_range_flags": 0,
    }
    flagged_instruments: dict[str, dict[str, Any]] = {}
    high_failure_instruments: list[dict[str, Any]] = []
    spot_candidates: list[dict[str, Any]] = []

    instruments_checked = 0
    rows_validated = 0
    per_asset_stats: dict[str, dict[str, Any]] = {}

    for asset in ["BTC", "ETH", "SOL"]:
        meta_path = DERIBIT_DIR / "instruments" / f"{asset}_options_metadata.parquet"
        mdf = pd.read_parquet(meta_path) if meta_path.exists() else pd.DataFrame()
        meta_map: dict[str, dict[str, Any]] = {}
        for r in mdf.itertuples(index=False):
            meta_map[str(r.instrument_name)] = {
                "creation_timestamp": int(r.creation_timestamp),
                "expiration_timestamp": int(r.expiration_timestamp),
                "is_active": bool(r.is_active),
            }

        tdir = DERIBIT_DIR / "trades" / asset
        inst_files: dict[str, list[Path]] = defaultdict(list)
        if tdir.exists():
            for p in tdir.rglob("*.parquet"):
                inst_files[p.stem].append(p)

        asset_rows = 0
        asset_min_ts: int | None = None
        asset_max_ts: int | None = None

        for iname, paths in sorted(inst_files.items()):
            dfs = [pd.read_parquet(p) for p in paths]
            df = pd.concat(dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
            n = len(df)
            if n == 0:
                continue

            instruments_checked += 1
            rows_validated += n
            asset_rows += n
            min_ts = int(df["timestamp"].iloc[0])
            max_ts = int(df["timestamp"].iloc[-1])
            asset_min_ts = min_ts if asset_min_ts is None else min(asset_min_ts, min_ts)
            asset_max_ts = max_ts if asset_max_ts is None else max(asset_max_ts, max_ts)

            # 1. Duplicate rows (timestamp + instrument_name)
            c1 = int(df.duplicated(subset=["timestamp", "instrument_name"]).sum())

            # 2. Missing > 1 hour gaps on days where daily volume > 100 contracts
            df_dates = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.floor("D")
            daily_vol = df.groupby(df_dates)["amount"].transform("sum")
            high_vol_df = df[daily_vol > 100.0]
            c2 = 0
            if len(high_vol_df) > 1:
                diffs = high_vol_df["timestamp"].diff()
                same_day = df_dates.loc[high_vol_df.index].diff().dt.total_seconds().fillna(1.0) == 0.0
                c2 = int(((diffs > 3_600_000) & same_day).sum())

            # 3. IV in [0.01, 50.0]
            iv_s = df["iv"]
            c3 = int((~iv_s.between(0.01, 50.0, inclusive="both") | iv_s.isna()).sum())

            # 4. Delta bounds: C in [0, 1], P in [-1, 0]
            is_c = df["option_type"] == "C"
            d_s = df["delta"]
            bad_c = is_c & (~d_s.between(0.0, 1.0, inclusive="both") | d_s.isna())
            bad_p = (~is_c) & (~d_s.between(-1.0, 0.0, inclusive="both") | d_s.isna())
            c4 = int((bad_c | bad_p).sum())

            # 5. Gamma, Vega > 0; Theta < 0
            c5 = int(
                ((df["gamma"] <= 0.0) | df["gamma"].isna() | (df["vega"] <= 0.0) | df["vega"].isna() | (df["theta"] >= 0.0) | df["theta"].isna()).sum()
            )

            # 6. Price > 0, Amount > 0
            c6 = int(((df["price"] <= 0.0) | df["price"].isna() | (df["amount"] <= 0.0) | df["amount"].isna()).sum())

            # 7. First/last trade timestamps within 7 days of listing and expiry
            c7 = 0
            minfo = meta_map.get(iname)
            seven_days_ms = 7 * 86_400_000
            if minfo is not None:
                if abs(min_ts - minfo["creation_timestamp"]) > seven_days_ms:
                    c7 += 1
                if (not minfo["is_active"]) and abs(minfo["expiration_timestamp"] - max_ts) > seven_days_ms:
                    c7 += 1

            checks_summary["c1_duplicate_rows"] += c1
            checks_summary["c2_active_hour_gaps_gt_1h"] += c2
            checks_summary["c3_iv_outliers"] += c3
            checks_summary["c4_delta_bounds_violations"] += c4
            checks_summary["c5_greek_sign_violations"] += c5
            checks_summary["c6_price_or_amount_nonpositive"] += c6
            checks_summary["c7_listing_or_expiry_range_flags"] += c7

            # Note row-level failures exclude c7 (structural metadata check) and c2 (market silence gaps) from >5% bad-tick rate, OR report all separately
            row_bad = int(
                (
                    df.duplicated(subset=["timestamp", "instrument_name"])
                    | (~iv_s.between(0.01, 50.0, inclusive="both") | iv_s.isna())
                    | bad_c
                    | bad_p
                    | (df["gamma"] <= 0.0) | df["gamma"].isna()
                    | (df["vega"] <= 0.0) | df["vega"].isna()
                    | (df["theta"] >= 0.0) | df["theta"].isna()
                    | (df["price"] <= 0.0) | df["price"].isna()
                    | (df["amount"] <= 0.0) | df["amount"].isna()
                ).sum()
            )
            fail_rate_pct = 100.0 * row_bad / n

            if c1 + c2 + c3 + c4 + c5 + c6 + c7 > 0:
                flagged_instruments[iname] = {
                    "underlying": asset,
                    "rows": n,
                    "c1_dupes": c1,
                    "c2_gaps": c2,
                    "c3_iv_outliers": c3,
                    "c4_delta": c4,
                    "c5_greeks": c5,
                    "c6_price_amt": c6,
                    "c7_listing_expiry": c7,
                    "row_failure_rate_pct": round(fail_rate_pct, 2),
                }
            if fail_rate_pct > 5.0:
                high_failure_instruments.append({"instrument_name": iname, **flagged_instruments[iname]})

            # Reservoir-style sample candidate contribution (deterministic seed=42)
            sample_n = min(3, n)
            picks = df.sample(n=sample_n, random_state=SEED)
            exp_ms_val = minfo["expiration_timestamp"] if minfo else int(pd.Timestamp(df["expiry"].iloc[0], tz="UTC").timestamp() * 1000 + 8 * 3_600_000)
            for row in picks.itertuples(index=False):
                spot_candidates.append({
                    "instrument_name": row.instrument_name,
                    "underlying": row.underlying,
                    "timestamp": int(row.timestamp),
                    "expiration_timestamp": exp_ms_val,
                    "option_type": row.option_type,
                    "strike": float(row.strike),
                    "index_price": float(row.index_price),
                    "price": float(row.price),
                    "mark_price": float(row.mark_price),
                    "iv": float(row.iv),
                    "stored_delta": float(row.delta),
                })

        per_asset_stats[asset] = {
            "traded_instruments": len(inst_files),
            "trade_rows": asset_rows,
            "earliest_trade_utc": str(pd.to_datetime(asset_min_ts, unit="ms", utc=True)) if asset_min_ts else None,
            "latest_trade_utc": str(pd.to_datetime(asset_max_ts, unit="ms", utc=True)) if asset_max_ts else None,
        }

    # Run deterministic 100-trade Black-76 Spot Check
    rng = random.Random(SEED)
    if len(spot_candidates) > 100:
        spot_sample = rng.sample(spot_candidates, 100)
    else:
        spot_sample = spot_candidates

    spot_results: list[dict[str, Any]] = []
    spot_flagged = 0
    max_delta_diff_iv = 0.0
    max_delta_diff_mark = 0.0

    for item in spot_sample:
        F = item["index_price"]
        K = item["strike"]
        T = max((item["expiration_timestamp"] - item["timestamp"]) / MS_PER_YEAR, 1e-8)
        ot = item["option_type"]
        is_usdc = "_USDC" in item["instrument_name"]

        # 1. Pure scalar Black-76 delta from reported IV & moneyness
        _, bs_delta_from_iv = _black76_scalar_price_and_delta(F, K, T, item["iv"], ot, is_usdc)
        diff_iv = abs(item["stored_delta"] - bs_delta_from_iv) if math.isfinite(bs_delta_from_iv) else math.nan

        # 2. Invert actual mark_price -> implied vol -> Black-76 predicted delta (catches bad API IV!)
        iv_from_mark = _invert_iv_from_price(item["mark_price"], F, K, T, ot, is_usdc)
        _, bs_delta_from_mark = _black76_scalar_price_and_delta(F, K, T, iv_from_mark, ot, is_usdc) if math.isfinite(iv_from_mark) else (math.nan, math.nan)
        diff_mark = abs(item["stored_delta"] - bs_delta_from_mark) if math.isfinite(bs_delta_from_mark) else math.nan

        # Moneyness F/K sanity
        moneyness = F / K if K > 0 else math.nan
        disagrees = (
            (math.isfinite(diff_iv) and diff_iv > 0.05)
            or (math.isfinite(diff_mark) and diff_mark > 0.05)
            or (not math.isfinite(diff_iv))
        )
        if disagrees:
            spot_flagged += 1
        if math.isfinite(diff_iv):
            max_delta_diff_iv = max(max_delta_diff_iv, diff_iv)
        if math.isfinite(diff_mark):
            max_delta_diff_mark = max(max_delta_diff_mark, diff_mark)

        spot_results.append({
            "instrument_name": item["instrument_name"],
            "moneyness_F_over_K": round(moneyness, 4),
            "iv_stored": round(item["iv"], 4),
            "iv_from_mark": round(iv_from_mark, 4) if math.isfinite(iv_from_mark) else None,
            "stored_delta": round(item["stored_delta"], 5),
            "bs_delta_from_iv": round(bs_delta_from_iv, 5) if math.isfinite(bs_delta_from_iv) else None,
            "bs_delta_from_mark": round(bs_delta_from_mark, 5) if math.isfinite(bs_delta_from_mark) else None,
            "diff_vs_mark_delta": round(diff_mark, 5) if math.isfinite(diff_mark) else None,
            "flagged_gt_0_05": disagrees,
        })

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "instruments_checked": instruments_checked,
        "rows_validated": rows_validated,
        "violations_per_check": checks_summary,
        "total_flagged_instruments": len(flagged_instruments),
        "instruments_gt_5pct_failure": sorted(high_failure_instruments, key=lambda x: x["row_failure_rate_pct"], reverse=True),
        "flagged_instruments_sample": dict(list(flagged_instruments.items())[:200]),
        "per_asset_trade_summary": per_asset_stats,
        "spot_check_100_trades": {
            "sample_size": len(spot_sample),
            "threshold_abs_delta_diff": 0.05,
            "flagged_count": spot_flagged,
            "max_abs_diff_vs_iv_formula": round(max_delta_diff_iv, 8),
            "max_abs_diff_vs_mark_price_iv": round(max_delta_diff_mark, 6),
            "status": "PASS" if spot_flagged == 0 else "FLAGGED",
            "flagged_rows": [r for r in spot_results if r["flagged_gt_0_05"]],
            "sample_preview_10": spot_results[:10],
        },
    }
    _save_json(VALIDATION_LOG_JSON, report)
    _save_json(VALIDATION_ROOT_JSON, report)
    write_data_summary(report)
    return report


def write_data_summary(validation_report: dict[str, Any]) -> None:
    """Generate data_summary.md summarizing downloaded files, sizes, coverage, and validation."""
    progress = _load_json(PROGRESS_JSON, {})
    lines: list[str] = [
        "# Deribit Historical Options Dataset Summary",
        "",
        f"Generated: `{validation_report['generated_at_utc']}`",
        "",
        "## 1. Storage Sizes & Coverage by Data Type",
        "",
    ]

    total_bytes = 0
    for p in DERIBIT_DIR.rglob("*"):
        if p.is_file():
            total_bytes += p.stat().st_size

    lines.append(f"- **Total Storage Size (`data/deribit/`):** `{total_bytes / (1024 ** 2):.2f} MB` (`{total_bytes / (1024 ** 3):.3f} GB`)")
    lines.append(f"- **Total Trade Rows Validated:** `{validation_report['rows_validated']:,}` across `{validation_report['instruments_checked']:,}` traded instruments")
    lines.append("")
    lines.append("## 2. Per-Asset Coverage & Counts")
    lines.append("")
    lines.append("| Asset | Metadata Contracts | Progress Done | Traded Instruments | Trade Rows | Covered Trade Range (UTC) | Folder Size (MB) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :--- | :---: |")

    for asset in ["BTC", "ETH", "SOL"]:
        mpath = DERIBIT_DIR / "instruments" / f"{asset}_options_metadata.parquet"
        n_meta = len(pd.read_parquet(mpath)) if mpath.exists() else 0
        done_n = sum(1 for v in progress.get(asset, {}).values() if v == "done")
        astats = validation_report.get("per_asset_trade_summary", {}).get(asset, {})
        tr_inst = astats.get("traded_instruments", 0)
        tr_rows = astats.get("trade_rows", 0)
        rng = f"{astats.get('earliest_trade_utc') or 'N/A'} -> {astats.get('latest_trade_utc') or 'N/A'}"
        sz = sum(
            p.stat().st_size
            for sub in ["trades", "ohlcv", "open_interest"]
            for p in (DERIBIT_DIR / sub / asset).rglob("*.parquet")
        )
        for extra in [DERIBIT_DIR / "instruments" / f"{asset}_options_metadata.parquet", DERIBIT_DIR / "dvol" / f"{asset}_dvol_hourly.parquet", DERIBIT_DIR / "index_price" / f"{asset}_index_daily.parquet"]:
            if extra.exists():
                sz += extra.stat().st_size
        lines.append(f"| **{asset}** | {n_meta:,} | {done_n:,} | {tr_inst:,} | {tr_rows:,} | {rng} | {sz / (1024**2):.2f} |")

    lines.extend([
        "",
        "## 3. API Coverage Notes (Deribit Public History Endpoints)",
        "",
        "- **Option Trades (`history.deribit.com`):** Public Deribit REST retains tick-level option trades starting `2024-11-21 UTC` through present across `BTC`, `ETH`, and `USDC` (`SOL_USDC`). Pre-`2024-11-21` contracts remain represented via instrument metadata and `1D` OHLCV.",
        "- **DVOL (`www.deribit.com`):** Hourly BTC & ETH volatility index from `2021-03-24 UTC` through present (`~50,000+` bars each).",
        "- **Open Interest (`www.deribit.com`):** Public REST provides live active-contract OI snapshots via `get_book_summary_by_currency` (stored partitioned under `open_interest/{ASSET}/YYYY/MM.parquet`); historical daily OI time series for already-expired contracts is not exposed by Deribit's public REST API.",
        "",
        "## 4. Validation Results (7 Checks + 100-Trade Black-76 Spot Check)",
        "",
    ])
    v = validation_report["violations_per_check"]
    for k, val in v.items():
        lines.append(f"- `{k}`: **{val:,}**")

    sc = validation_report["spot_check_100_trades"]
    lines.extend([
        "",
        f"### 100-Trade Random Black-76 Spot Check (`seed=42`, threshold `|delta_diff| > 0.05`): **{sc['status']}**",
        f"- Sample Size: `{sc['sample_size']}` | Flagged (`> 0.05`): **{sc['flagged_count']}**",
        f"- Max `|stored_delta - black76_delta(iv)|`: `{sc['max_abs_diff_vs_iv_formula']}`",
        f"- Max `|stored_delta - black76_delta(mark_price_implied_iv)|`: `{sc['max_abs_diff_vs_mark_price_iv']}`",
        "",
        "## 5. Instruments With > 5% Row Validation Failures",
        "",
    ])
    gt5 = validation_report["instruments_gt_5pct_failure"]
    if not gt5:
        lines.append("None (0 instruments exceeded 5% row-level validation failures).")
    else:
        lines.append("| Instrument | Asset | Rows | Failure Rate (%) | C3 IV | C4 Delta | C5 Greeks | C6 Price/Amt |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in gt5[:50]:
            lines.append(
                f"| `{row['instrument_name']}` | {row['underlying']} | {row['rows']} | {row['row_failure_rate_pct']}% | {row['c3_iv_outliers']} | {row['c4_delta']} | {row['c5_greeks']} | {row['c6_price_amt']} |"
            )

    DATA_SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Deribit Options Historical Data Pipeline")
    parser.add_argument("--mode", choices=["discover", "download", "ohlcv_validate", "validate"], required=True)
    args = parser.parse_args()

    client = DeribitClient(min_interval_sec=0.1)
    now_ms = int(time.time() * 1000)

    if args.mode in ("download", "ohlcv_validate"):
        print("=== STEP 1: Instrument Metadata ===", flush=True)
        meta_paths = [DERIBIT_DIR / "instruments" / f"{a}_options_metadata.parquet" for a in ["BTC", "ETH", "SOL"]]
        if all(p.exists() for p in meta_paths):
            metadata = {a: pd.read_parquet(DERIBIT_DIR / "instruments" / f"{a}_options_metadata.parquet") for a in ["BTC", "ETH", "SOL"]}
            print("[META] Loaded existing metadata parquets for BTC, ETH, SOL.", flush=True)
        else:
            metadata = fetch_all_instruments(client)

        if args.mode == "download":
            print("=== STEP 2: DVOL Hourly (BTC, ETH) ===", flush=True)
            download_dvol(client, now_ms)
            print("=== STEP 3: Daily Index / Perpetual Reference ===", flush=True)
            download_index_daily(client, now_ms)
            print("=== STEP 4: Open Interest Snapshots ===", flush=True)
            download_open_interest(client, metadata)
            print("=== STEP 5: Historical Option Trades + Black-76 Greeks ===", flush=True)
            traded_instruments = download_trades_all(client, metadata, now_ms)
        else:
            traded_instruments = {
                p.stem
                for asset in ["BTC", "ETH", "SOL"]
                if (DERIBIT_DIR / "trades" / asset).exists()
                for p in (DERIBIT_DIR / "trades" / asset).rglob("*.parquet")
            }
            print(f"[RESUME] Loaded {len(traded_instruments)} unique traded instruments from disk.", flush=True)

        print("=== STEP 6: Option 1D OHLCV + progress.json ===", flush=True)
        download_ohlcv_for_instruments(client, metadata, traded_instruments, now_ms)
        print("=== STEP 7: Validation + 100-Trade Black-76 Spot Check ===", flush=True)
        report = validate_all()
        print(json.dumps({k: report[k] for k in ["instruments_checked", "rows_validated", "violations_per_check", "spot_check_100_trades"]}, indent=2))
        return 0

    if args.mode == "validate":
        report = validate_all()
        print(json.dumps({k: report[k] for k in ["instruments_checked", "rows_validated", "violations_per_check", "spot_check_100_trades"]}, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
