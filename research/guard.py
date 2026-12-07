"""Holdout data guard and immutable run ledger logger."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Literal

import pandas as pd
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
LEDGER_PATH = ROOT_DIR / "outputs" / "run_ledger.log"


def get_config() -> dict:
    """Load the frozen pre-registered research config."""
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def get_config_hash() -> str:
    """Return SHA-256 hex digest of research/config.json."""
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def get_git_commit() -> str:
    """Return current HEAD git commit hash or 'NO_GIT'."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "NO_GIT"


def log_ledger(stage: str, event: str, details: dict | None = None) -> None:
    """Append a structured audit line to outputs/run_ledger.log."""
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "event": event,
        "config_sha256": get_config_hash(),
        "git_commit": get_git_commit(),
        "details": details or {},
    }
    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


class HoldoutAccessError(PermissionError):
    """Raised when holdout data (2024-2025) is accessed without Stage 4 authorization."""


def load_guarded_market_data(
    symbol: str,
    timeframe: str,
    split: Literal["selection", "holdout", "full_up_to_2025"],
    allow_holdout: bool = False,
    stage: str = "UNKNOWN",
) -> pd.DataFrame:
    """Load research market data while enforcing strict Stage 4 Holdout Guard.

    Any attempt to load holdout rows (2024-01-01..2025-12-31) without
    `allow_holdout=True` in Stage 4/5 is blocked and logged to run_ledger.log.
    """
    cfg = get_config()
    sel_end = pd.Timestamp(cfg["data_split"]["selection_end_utc"])
    hold_start = pd.Timestamp(cfg["data_split"]["holdout_start_utc"])
    hold_end = pd.Timestamp(cfg["data_split"]["holdout_end_utc"])

    path = ROOT_DIR / "data" / "research" / symbol / f"{symbol}_{timeframe}.parquet"
    df = pq.read_table(path).to_pandas()

    if split == "selection":
        out = df[df["open_time"] <= sel_end].reset_index(drop=True)
        return out

    if not allow_holdout:
        log_ledger(
            stage=stage,
            event="HOLDOUT_ACCESS_BLOCKED",
            details={"symbol": symbol, "timeframe": timeframe, "split": split},
        )
        raise HoldoutAccessError(
            f"Blocked unauthorized holdout read for {symbol} {timeframe} in stage={stage}"
        )

    log_ledger(
        stage=stage,
        event="HOLDOUT_ACCESS_GRANTED",
        details={"symbol": symbol, "timeframe": timeframe, "split": split},
    )
    if split == "holdout":
        return df[(df["open_time"] >= hold_start) & (df["open_time"] <= hold_end)].reset_index(drop=True)
    if split == "full_up_to_2025":
        return df[df["open_time"] <= hold_end].reset_index(drop=True)
    raise ValueError(f"Unknown split: {split}")
