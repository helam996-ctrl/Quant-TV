from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional

from strategies import (
    ch6_5_vwap_straddle,
    ch6_7_expiry_decay,
    ch6_8_combined_sl_strangle,
    ch6_9_theta_reentry,
    ch6_12_momentum_selling,
)

STRATEGIES: Dict[str, Dict[str, Any]] = {
    "ch6_5_vwap_straddle": {
        "id": "ch6_5_vwap_straddle",
        "name": "6.5 Combined Option + VWAP Straddle",
        "asset_class": "options",
        "module": "strategies/ch6_5_vwap_straddle.py",
        "default_params": {"vwap_discount_pct": 0.03, "max_trades_per_session": 3},
        "fn": ch6_5_vwap_straddle.on_bar,
        "source": inspect.getsource(ch6_5_vwap_straddle),
    },
    "ch6_7_expiry_decay": {
        "id": "ch6_7_expiry_decay",
        "name": "6.7 Expiry Decay (2-Day OTM Strangle)",
        "asset_class": "options",
        "module": "strategies/ch6_7_expiry_decay.py",
        "default_params": {"sl_pct": 0.90, "iv_rank_max": 80},
        "fn": ch6_7_expiry_decay.on_bar,
        "source": inspect.getsource(ch6_7_expiry_decay),
    },
    "ch6_8_combined_sl_strangle": {
        "id": "ch6_8_combined_sl_strangle",
        "name": "6.8 Combined Stoploss Strangle (+40% SL)",
        "asset_class": "options",
        "module": "strategies/ch6_8_combined_sl_strangle.py",
        "default_params": {"combined_sl_mult": 1.40, "iv_rank_max": 80},
        "fn": ch6_8_combined_sl_strangle.on_bar,
        "source": inspect.getsource(ch6_8_combined_sl_strangle),
    },
    "ch6_9_theta_reentry": {
        "id": "ch6_9_theta_reentry",
        "name": "6.9 Theta Decay + 25% SL Re-Entry",
        "asset_class": "options",
        "module": "strategies/ch6_9_theta_reentry.py",
        "default_params": {"leg_sl_mult": 1.25, "max_trades_per_session": 3},
        "fn": ch6_9_theta_reentry.on_bar,
        "source": inspect.getsource(ch6_9_theta_reentry),
    },
    "ch6_12_momentum_selling": {
        "id": "ch6_12_momentum_selling",
        "name": "6.12 Momentum Selling (-10% Entry + Cross BE)",
        "asset_class": "options",
        "module": "strategies/ch6_12_momentum_selling.py",
        "default_params": {"entry_drop_pct": 0.10, "leg_sl_mult": 1.40},
        "fn": ch6_12_momentum_selling.on_bar,
        "source": inspect.getsource(ch6_12_momentum_selling),
    },
}


def list_strategies(asset_class: Optional[str] = None) -> List[Dict[str, Any]]:
    out = []
    for v in STRATEGIES.values():
        if asset_class and v["asset_class"] != asset_class:
            continue
        out.append({
            "id": v["id"],
            "name": v["name"],
            "asset_class": v["asset_class"],
            "module": v["module"],
            "default_params": v["default_params"],
        })
    return out


def get_strategy(strategy_id: str) -> Optional[Dict[str, Any]]:
    return STRATEGIES.get(strategy_id)


def remove_strategy(strategy_id: str) -> bool:
    return STRATEGIES.pop(strategy_id, None) is not None
