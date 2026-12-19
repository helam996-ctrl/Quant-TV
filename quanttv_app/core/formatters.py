"""Strict sign-first tabular number & UTC timestamp formatters (fixes v1 $-14.10 and --61.21% bugs)."""

from __future__ import annotations

import math
from datetime import datetime, timezone


def fmt_signed_usd(value: float | None, decimals: int = 2) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    v = float(value)
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    return f"{sign}${abs(v):,.{decimals}f}"


def fmt_signed_pct(value: float | None, decimals: int = 2, signed: bool = True) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    v = float(value)
    if abs(v) < 0.5 * (10.0 ** (-decimals)):
        v = 0.0
    if v < 0:
        return f"-{abs(v):.{decimals}f}%"
    if signed and v > 0:
        return f"+{v:.{decimals}f}%"
    return f"{v:.{decimals}f}%"


def fmt_utc_timestamp(ts_val: int | float | str | datetime | None) -> str:
    """Format epoch sec/ms, ISO string, or datetime as UTC `YYYY-MM-DD HH:mm`."""
    if ts_val is None:
        return "—"
    if isinstance(ts_val, datetime):
        dt = ts_val if ts_val.tzinfo else ts_val.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
    if isinstance(ts_val, str):
        s = ts_val.strip()
        if not s:
            return "—"
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            try:
                num = float(s)
                sec = num / 1000.0 if abs(num) > 1e11 else num
                return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            except ValueError:
                return s[:16]
    if not math.isfinite(float(ts_val)):
        return "—"
    sec = float(ts_val) / 1000.0 if abs(float(ts_val)) > 1e11 else float(ts_val)
    return datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
