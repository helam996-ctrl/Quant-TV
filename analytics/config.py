import json
from pathlib import Path
from typing import Any, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
CRITERIA_PATH = Path(__file__).resolve().parent / "criteria_config.json"

PERP_DEFAULT_TAKER_FEE = 0.00045  # 0.045% per side

BYBIT_OPTIONS_FEES = {
    "taker_fee_rate": 0.0003,
    "maker_fee_rate": 0.0002,
    "fee_cap_pct": 0.07,
    "delivery_fee_rates": {
        "BTC": 0.00015,
        "ETH": 0.00015,
        "SOL": 0.0002,
        "MNT": 0.0002,
        "XRP": 0.0002,
        "DOGE": 0.0002,
    },
    "short_otm_floor_pct": 0.10,
    "short_max_pct": 0.15,
}

BARS_PER_YEAR = {
    "1m": 525_600,
    "5m": 105_120,
    "15m": 35_040,
    "30m": 17_520,
    "45m": 11_680,
    "1h": 8_760,
    "2h": 4_380,
    "4h": 2_190,
    "1d": 365,
}

COST_PRESETS: Dict[str, Dict[str, Any]] = {
    "1x": {
        "preset": "1x",
        "fee_mult": 1.0,
        "slip_mult": 1.0,
        "spread_mult": 1.0,
        "funding_on": True,
        "funding_mult": 1.0,
        "maker_fills": False,
    },
    "2x": {
        "preset": "2x",
        "fee_mult": 2.0,
        "slip_mult": 2.0,
        "spread_mult": 2.0,
        "funding_on": True,
        "funding_mult": 1.0,
        "maker_fills": False,
    },
}


def resolve_cost_settings(cost_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = dict(cost_cfg or {})
    preset_name = str(cfg.get("preset", "1x")).lower()
    base = dict(COST_PRESETS.get(preset_name, COST_PRESETS["1x"]))
    for k in ("fee_mult", "slip_mult", "spread_mult", "funding_on", "funding_mult", "maker_fills", "perp_taker_fee", "opt_taker_fee"):
        if k in cfg and cfg[k] is not None:
            base[k] = cfg[k]
    base["preset"] = preset_name
    return base


def get_pre_registered_criteria() -> Dict[str, Any]:
    return json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))


def lock_pre_registered_criteria() -> None:
    c = get_pre_registered_criteria()
    if not c.get("locked"):
        c["locked"] = True
        CRITERIA_PATH.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")

