"""QuantTV 2.0 Strategy SDK: causal data access, rule descriptions, intents, and lookahead check."""

from __future__ import annotations

import hashlib
import inspect
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class LookaheadViolationError(RuntimeError):
    """Raised when strategy code attempts to access future bars beyond index `t`."""


class RuleCard(BaseModel):
    title: str
    body: str


class StrategyDescribe(BaseModel):
    title: str
    subtitle: str
    badge_text: str = "READY"
    cards: list[RuleCard] = Field(default_factory=list)
    filter_pills: list[str] = Field(default_factory=lambda: ["All", "Winners", "Losers"])


class Intent(BaseModel):
    action: Literal["hold", "long", "short", "exit", "option_orders"] = "hold"
    stop_price: float | None = None
    tp_price: float | None = None
    tp1_price: float | None = None
    tp2_price: float | None = None
    reason: str = ""
    option_payload: dict[str, Any] = Field(default_factory=dict)


class CausalDataView:
    """Strictly causal view over OHLCV bars `[0..t]`. Reads past `t` raise LookaheadViolationError."""

    def __init__(self, df: pd.DataFrame, current_idx: int) -> None:
        self._df = df
        self._t = int(current_idx)

    @property
    def current_idx(self) -> int:
        return self._t

    def __len__(self) -> int:
        return self._t + 1

    def slice(self, lookback: int | None = None) -> pd.DataFrame:
        start = 0 if lookback is None else max(0, self._t + 1 - lookback)
        return self._df.iloc[start : self._t + 1]

    def get(self, column: str, offset: int = 0) -> Any:
        if offset > 0:
            raise LookaheadViolationError(
                f"Cannot access future bar offset +{offset} at bar {self._t}"
            )
        idx = self._t + offset
        if idx < 0:
            return np.nan
        return self._df[column].iloc[idx]

    @property
    def close(self) -> float:
        return float(self._df["close"].iloc[self._t])

    @property
    def open(self) -> float:
        return float(self._df["open"].iloc[self._t])

    @property
    def high(self) -> float:
        return float(self._df["high"].iloc[self._t])

    @property
    def low(self) -> float:
        return float(self._df["low"].iloc[self._t])

    @property
    def time(self) -> Any:
        return self._df["open_time"].iloc[self._t]


class CausalChainView:
    """Snapshot view of options contracts observable at bar `t` (never includes future quotes)."""

    def __init__(self, underlying: str, timestamp_utc: str, spot: float, contracts: list[dict[str, Any]]) -> None:
        self.underlying = underlying
        self.timestamp_utc = timestamp_utc
        self.spot = float(spot)
        self.contracts = contracts

    def select_atm(self, option_type: Literal["C", "P"], min_dte_hours: float = 12.0) -> dict[str, Any] | None:
        cands = [
            c
            for c in self.contracts
            if c.get("option_type") == option_type and float(c.get("dte_hours", 0.0)) >= min_dte_hours
        ]
        if not cands:
            return None
        return min(cands, key=lambda c: abs(float(c.get("strike", 0.0)) - self.spot))


class Strategy:
    """Base class for all migrated QuantTV backend strategy modules."""

    strategy_id: str = "base_strategy"
    name: str = "Base Strategy"
    group_id: str = "perp_futures"
    asset_class: Literal["perp", "options", "spot", "futures", "cross"] = "perp"
    default_assets: list[str] = ["BTCUSDT"]
    default_timeframes: list[str] = ["4h"]
    PARAMS: dict[str, Any] = {}
    DEFAULT_FILTERS: dict[str, bool] = {}

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        filters: dict[str, bool] | None = None,
    ) -> None:
        merged_p = dict(self.PARAMS)
        if params:
            merged_p.update(params)
        self.PARAMS = merged_p
        merged_f = dict(self.DEFAULT_FILTERS)
        if filters:
            merged_f.update(filters)
        self.filters = merged_f
        self._plots: dict[str, list[dict[str, Any]]] = {}
        self._last_reason: str = ""

    @property
    def parameters(self) -> dict[str, Any]:
        """Compatibility alias for `PARAMS`."""
        return self.PARAMS

    def describe(self) -> StrategyDescribe:
        return StrategyDescribe(
            title=self.name,
            subtitle=f"{self.asset_class.upper()} strategy ({self.strategy_id})",
        )

    def code_hash(self) -> str:
        """Deterministic SHA-256 prefix of the concrete strategy class source."""
        try:
            src = inspect.getsource(self.__class__)
        except OSError:
            src = self.__class__.__name__
        return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]

    def plot(self, name: str, time_val: str, value: float, pane: str = "overlay", color: str = "#2962ff") -> None:
        if np.isnan(value):
            return
        self._plots.setdefault(name, []).append(
            {"time": time_val, "value": round(float(value), 6), "pane": pane, "color": color}
        )

    def reason(self, text: str) -> str:
        self._last_reason = text
        return text

    def on_start(self, df: pd.DataFrame) -> None:  # noqa: ARG002
        return None

    def on_bar(self, data: CausalDataView, chain: CausalChainView | None = None) -> Intent:  # noqa: ARG002
        return Intent(action="hold")

    def on_expiry(self, data: CausalDataView, chain: CausalChainView | None = None) -> Intent | None:  # noqa: ARG002
        return None

    def on_end(self) -> None:
        return None

    def generate_perp_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Default causal bar-by-bar loop invoking `on_bar(CausalDataView(df, t))`.

        Vectorized subclasses can override this method while remaining verifiable via
        `verify_no_lookahead(...)`.
        """
        self._plots = {}
        self.on_start(df)
        rows: list[dict[str, Any]] = []
        for idx in range(len(df)):
            view = CausalDataView(df, idx)
            intent = self.on_bar(view)
            sig = 1 if intent.action == "long" else (-1 if intent.action == "short" else 0)
            rows.append(
                {
                    "signal": sig,
                    "exit": intent.action == "exit",
                    "stop_price": intent.stop_price if intent.stop_price is not None else np.nan,
                    "tp_price": intent.tp_price if intent.tp_price is not None else np.nan,
                    "tp1_price": intent.tp1_price if intent.tp1_price is not None else np.nan,
                    "tp2_price": intent.tp2_price if intent.tp2_price is not None else np.nan,
                    "reason": intent.reason or self._last_reason,
                }
            )
        self.on_end()
        return pd.DataFrame(rows, index=df.index)


def verify_no_lookahead(
    strategy_cls: type[Strategy],
    df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    filters: dict[str, bool] | None = None,
    sample_indices: list[int] | None = None,
) -> tuple[bool, list[str]]:
    """Run automated causal truncation check: signals at `t` on `df[:t+1]` must match full `df`."""
    if len(df) < 10:
        return True, []
    s_full = strategy_cls(params=params, filters=filters)
    sig_full = s_full.generate_perp_signals(df)

    if sample_indices is None:
        step = max(1, len(df) // 8)
        sample_indices = list(range(min(15, len(df) - 1), len(df), step))
        if (len(df) - 1) not in sample_indices:
            sample_indices.append(len(df) - 1)

    mismatches: list[str] = []
    for t in sample_indices:
        if t <= 0 or t >= len(df):
            continue
        sub_df = df.iloc[: t + 1].copy()
        s_trunc = strategy_cls(params=params, filters=filters)
        sig_trunc = s_trunc.generate_perp_signals(sub_df)
        for col in ["signal", "exit"]:
            v_full = sig_full[col].iloc[t]
            v_trunc = sig_trunc[col].iloc[t]
            if v_full != v_trunc:
                mismatches.append(f"bar={t} col={col}: full={v_full} trunc={v_trunc}")
    return len(mismatches) == 0, mismatches
