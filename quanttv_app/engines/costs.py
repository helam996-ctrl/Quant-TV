"""Unified transaction, spread, funding, borrow, and delivery fee models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ASSET_SLIPPAGE_BPS: dict[str, float] = {
    "BTCUSDT": 1.0,
    "ETHUSDT": 1.2,
    "SOLUSDT": 1.5,
    "BNBUSDT": 1.3,
    "XRPUSDT": 1.5,
    "DOGEUSDT": 1.8,
    "ADAUSDT": 1.8,
    "AVAXUSDT": 2.0,
    "LINKUSDT": 2.0,
    "SUIUSDT": 2.2,
}

NSE_US_UNAVAILABLE: dict[str, dict[str, str]] = {
    "nse_options": {
        "status": "not_available",
        "reason": "NSE options dataset not present in local workspace",
    },
    "us_equities": {
        "status": "not_available",
        "reason": "US equities/options dataset not present in local workspace",
    },
}


class CostConfig(BaseModel):
    """Single source of truth for transaction, slippage, spread, funding, and borrow costs."""

    mode: Literal["base", "stress_2x", "custom"] = "base"
    multiplier: float = Field(default=1.0, ge=0.0, le=5.0)
    perp_fee_bps_per_side: float = Field(default=4.5, ge=0.0)
    perp_maker_bps_per_side: float = Field(default=2.0, ge=0.0)
    perp_slippage_bps: float | None = Field(default=None, ge=0.0)
    funding_enabled: bool = True

    options_profile: Literal["deribit", "bybit", "hyperliquid", "generic"] = "deribit"
    options_taker_rate: float = Field(default=0.0003, ge=0.0)
    options_maker_rate: float = Field(default=0.0002, ge=0.0)
    options_cap_pct: float = Field(default=0.125, ge=0.0)
    options_delivery_rate_btc_eth: float = Field(default=0.00015, ge=0.0)
    options_delivery_rate_other: float = Field(default=0.0002, ge=0.0)
    options_spread_half_pct: float = Field(default=0.005, ge=0.0)
    options_maker_fills: bool = False

    spot_fee_bps_per_side: float = Field(default=10.0, ge=0.0)
    spot_borrow_apr: float = Field(default=0.05, ge=0.0)
    futures_fee_bps_per_side: float = Field(default=4.0, ge=0.0)
    futures_slippage_bps: float = Field(default=1.0, ge=0.0)

    @classmethod
    def preset(cls, preset_name: str, **overrides: Any) -> CostConfig:
        """Build a standardized Base, 2x Stress, Bybit, or Custom CostConfig."""
        name = preset_name.lower()
        if name in {"stress", "stress_2x", "2x"}:
            base = cls(mode="stress_2x", multiplier=2.0)
        elif name == "bybit":
            base = cls(mode="base", multiplier=1.0, options_profile="bybit", options_cap_pct=0.07)
        elif name == "bybit_2x":
            base = cls(
                mode="stress_2x",
                multiplier=2.0,
                options_profile="bybit",
                options_cap_pct=0.07,
            )
        elif name == "hyperliquid":
            base = cls(
                mode="base",
                multiplier=1.0,
                perp_fee_bps_per_side=3.5,
                options_profile="hyperliquid",
            )
        elif name == "zero":
            base = cls(
                mode="custom",
                multiplier=0.0,
                perp_fee_bps_per_side=0.0,
                perp_slippage_bps=0.0,
                funding_enabled=False,
                options_spread_half_pct=0.0,
                spot_fee_bps_per_side=0.0,
                spot_borrow_apr=0.0,
                futures_fee_bps_per_side=0.0,
                futures_slippage_bps=0.0,
            )
        else:
            base = cls(mode="base", multiplier=1.0)
        if overrides:
            data = base.model_dump()
            data.update(overrides)
            return cls(**data)
        return base

    def effective_multiplier(self) -> float:
        if self.mode == "stress_2x" and self.multiplier == 1.0:
            return 2.0
        return self.multiplier


def compute_perp_cost(
    notional_usd: float,
    symbol: str,
    config: CostConfig,
    is_maker: bool = False,
) -> tuple[float, float]:
    """Return (fee_usd, slippage_usd) for one perp fill side."""
    mult = config.effective_multiplier()
    fee_bps = config.perp_maker_bps_per_side if is_maker else config.perp_fee_bps_per_side
    slip_bps = (
        config.perp_slippage_bps
        if config.perp_slippage_bps is not None
        else ASSET_SLIPPAGE_BPS.get(symbol.upper(), 1.5)
    )
    fee_usd = abs(notional_usd) * (fee_bps / 10_000.0) * mult
    slip_usd = 0.0 if is_maker else abs(notional_usd) * (slip_bps / 10_000.0) * mult
    return float(fee_usd), float(slip_usd)


def compute_option_fee(
    underlying: str,
    spot_price: float,
    option_price_usd: float,
    qty: float,
    is_maker: bool,
    is_delivery_itm: bool,
    config: CostConfig,
) -> tuple[float, bool, float]:
    """Compute option trading fee, cap-hit flag, and ITM settlement delivery fee.

    Rules:
    - Early close or entry: trading fee only = min(rate * spot * qty, cap_pct * opt_px_usd * qty) * mult.
    - ITM expiry settlement: delivery fee = delivery_rate * spot * qty * mult; OTM expiry = 0.
    """
    mult = config.effective_multiplier()
    if mult <= 0.0 or qty <= 0.0:
        return 0.0, False, 0.0

    u = underlying.upper().replace("USDT", "").replace("USD", "")
    if is_delivery_itm:
        deliv_rate = (
            config.options_delivery_rate_btc_eth
            if u in {"BTC", "ETH"}
            else config.options_delivery_rate_other
        )
        delivery_fee = abs(deliv_rate * spot_price * qty * mult)
        return 0.0, False, float(delivery_fee)

    use_maker = is_maker or config.options_maker_fills
    rate = config.options_maker_rate if use_maker else config.options_taker_rate
    if config.options_profile == "bybit" and config.options_cap_pct > 0.07:
        cap_pct = 0.07
    else:
        cap_pct = config.options_cap_pct

    raw_fee = rate * spot_price * qty
    cap_fee = cap_pct * max(0.0, option_price_usd) * qty
    cap_hit = raw_fee > cap_fee and cap_fee >= 0.0
    trading_fee = min(raw_fee, cap_fee) * mult
    return float(trading_fee), bool(cap_hit), 0.0
