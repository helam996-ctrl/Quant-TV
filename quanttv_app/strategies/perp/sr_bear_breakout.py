"""Price Action Support/Resistance Bearish Breakout Strategy (Short-Only, Dual TP1/TP2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from quant_sdk import RuleCard, Strategy, StrategyDescribe
from quant_sdk.indicators import compute_adx


class SrBearBreakoutStrategy(Strategy):
    """Short-only consolidation S/R bearish breakout with 60% range SL and 1:1 / 1:2 dual targets.

    Rules:
    1. Identify a clear consolidation range using >= 2 causal swing highs (Resistance)
       and >= 2 causal swing lows (Support) within `range_lookback` bars.
    2. Wait for a candle closing cleanly below Support (`close < support`, prior close >= support).
    3. Enter short on next bar open (+ slippage) using 100% of available equity (`leverage = 1x`).
    4. Stop Loss = `Support + 0.60 * (Resistance - Support)`.
    5. Split position 50/50 across dual profit targets: `TP1 = Entry - Risk`, `TP2 = Entry - 2 * Risk`.
    6. Short-only (long breakouts ignored), pyramiding = 0.
    """

    strategy_id = "sr_bear_breakout"
    name = "S/R Bearish Breakout (Short-Only)"
    group_id = "perp_strategies"
    asset_class = "perp"
    default_assets = [
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
        "DOGEUSDT",
        "ADAUSDT",
        "AVAXUSDT",
        "LINKUSDT",
        "NEARUSDT",
    ]
    default_timeframes = ["5m", "15m", "30m", "45m"]
    PARAMS: dict[str, Any] = {
        "swing_left": 3,
        "swing_right": 2,
        "range_lookback": 60,
        "sl_range_frac": 0.60,
        "tp1_rr": 1.0,
        "tp2_rr": 2.0,
        "min_range_pct": 0.002,
    }
    DEFAULT_FILTERS: dict[str, bool] = {
        "adx_trend_filter": False,
        "bearish_candle_body_filter": False,
        "high_vol_regime_filter": False,
        "active_session_filter": False,
        "weekday_only_filter": False,
    }

    def describe(self) -> StrategyDescribe:
        return StrategyDescribe(
            title=self.name,
            subtitle=(
                "Pure price-action short-only breakdown below 2+ swing-low Support; "
                "SL at Support + 60% range height, 50/50 dual targets at 1R and 2R (100% equity, 0 pyramiding)."
            ),
            badge_text="SHORT ONLY | 5m/15m/30m/45m",
            cards=[
                RuleCard(
                    title="Consolidation Range & Entry",
                    body=(
                        "Tracks >= 2 causal swing highs (Resistance) and >= 2 causal swing lows (Support) "
                        "within lookback. Enters short on next-bar open only when candle closes cleanly below Support."
                    ),
                ),
                RuleCard(
                    title="Stop Loss & Dual 1:1 / 1:2 Targets",
                    body=(
                        "SL = Support + 0.60 * (Resistance - Support). Risk = SL - Entry. "
                        "Splits 50% exit at TP1 (Entry - 1*Risk) and 50% at TP2 (Entry - 2*Risk)."
                    ),
                ),
                RuleCard(
                    title="Execution & Filter Gates",
                    body=(
                        "Upside resistance breakouts ignored (0 longs). Pyramiding = 0. Optional causal ablation filters: "
                        "ADX(14)>=20, bearish close body, realized-vol regime, London/NY session, weekday-only."
                    ),
                ),
            ],
            filter_pills=["All", "Winners", "Losers"],
        )

    def generate_perp_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        if n == 0:
            return pd.DataFrame(
                {
                    "signal": np.zeros(0, dtype=int),
                    "exit": np.zeros(0, dtype=bool),
                    "stop_price": np.zeros(0, dtype=float),
                    "tp1_price": np.zeros(0, dtype=float),
                    "tp2_price": np.zeros(0, dtype=float),
                    "reason": [],
                },
                index=df.index,
            )

        left = max(1, int(self.PARAMS.get("swing_left", 3)))
        right = max(1, int(self.PARAMS.get("swing_right", 2)))
        lookback = max(left + right + 5, int(self.PARAMS.get("range_lookback", 60)))
        sl_frac = float(self.PARAMS.get("sl_range_frac", 0.60))
        tp1_rr = float(self.PARAMS.get("tp1_rr", 1.0))
        tp2_rr = float(self.PARAMS.get("tp2_rr", 2.0))
        min_rng_pct = float(self.PARAMS.get("min_range_pct", 0.002))

        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)

        w = left + right + 1
        is_sh = np.zeros(n, dtype=bool)
        is_sl = np.zeros(n, dtype=bool)
        if n >= w:
            h_win = np.lib.stride_tricks.sliding_window_view(highs, w)
            l_win = np.lib.stride_tricks.sliding_window_view(lows, w)
            piv_h = h_win[:, left]
            piv_l = l_win[:, left]
            sh_ok = (piv_h > np.max(h_win[:, :left], axis=1)) & (
                piv_h >= np.max(h_win[:, left + 1 :], axis=1)
            )
            sl_ok = (piv_l < np.min(l_win[:, :left], axis=1)) & (
                piv_l <= np.min(l_win[:, left + 1 :], axis=1)
            )
            is_sh[w - 1 :] = sh_ok
            is_sl[w - 1 :] = sl_ok

        # Precompute strictly causal filter masks
        filter_mask = np.ones(n, dtype=bool)
        if self.filters.get("adx_trend_filter"):
            adx = compute_adx(df["high"], df["low"], df["close"], length=14).fillna(0.0).to_numpy(dtype=float)
            filter_mask &= adx >= 20.0
        if self.filters.get("bearish_candle_body_filter"):
            candle_rng = np.maximum(highs - lows, 1e-9)
            close_pos = (closes - lows) / candle_rng
            filter_mask &= (closes < opens) & (close_pos <= 0.35)
        if self.filters.get("high_vol_regime_filter"):
            log_r = np.log(pd.Series(closes, index=df.index) / pd.Series(closes, index=df.index).shift(1)).fillna(0.0)
            rv = log_r.rolling(20, min_periods=5).std().fillna(0.0)
            rv_med = rv.rolling(200, min_periods=1).median().fillna(0.0)
            filter_mask &= rv.to_numpy(dtype=float) >= rv_med.to_numpy(dtype=float)
        if self.filters.get("active_session_filter") and "open_time" in df.columns:
            hrs = pd.to_datetime(df["open_time"], utc=True).dt.hour.to_numpy(dtype=int)
            filter_mask &= (hrs >= 8) & (hrs < 22)
        if self.filters.get("weekday_only_filter") and "open_time" in df.columns:
            dow = pd.to_datetime(df["open_time"], utc=True).dt.dayofweek.to_numpy(dtype=int)
            filter_mask &= dow < 5

        sig_out = np.zeros(n, dtype=int)
        exit_out = np.zeros(n, dtype=bool)
        stop_out = np.full(n, np.nan, dtype=float)
        tp1_out = np.full(n, np.nan, dtype=float)
        tp2_out = np.full(n, np.nan, dtype=float)
        reasons = [""] * n
        sup_plot: list[dict[str, Any]] = []

        # Track last 2 confirmed swing highs & swing lows causally
        sh1_idx, sh1_px, sh2_idx, sh2_px = -1, np.nan, -1, np.nan
        sl1_idx, sl1_px, sl2_idx, sl2_px = -1, np.nan, -1, np.nan
        times_str = (
            pd.to_datetime(df["open_time"], utc=True).dt.strftime("%Y-%m-%d %H:%M").tolist()
            if "open_time" in df.columns
            else [str(i) for i in range(n)]
        )
        plot_stride = max(1, n // 1500)

        for t in range(n):
            piv_idx = t - right
            if is_sh[t]:
                sh1_idx, sh1_px = sh2_idx, sh2_px
                sh2_idx, sh2_px = piv_idx, float(highs[piv_idx])
            if is_sl[t]:
                sl1_idx, sl1_px = sl2_idx, sl2_px
                sl2_idx, sl2_px = piv_idx, float(lows[piv_idx])

            if sh1_idx < 0 or sl1_idx < 0:
                continue
            if (t - sh1_idx) > lookback or (t - sl1_idx) > lookback:
                continue

            res_px = sh1_px if sh1_px >= sh2_px else sh2_px
            sup_px = sl1_px if sl1_px <= sl2_px else sl2_px
            rng_h = res_px - sup_px
            if sup_px <= 0.0 or rng_h / sup_px < min_rng_pct:
                continue

            if t % plot_stride == 0:
                sup_plot.append({"time": times_str[t], "value": round(sup_px, 4), "pane": "main", "color": "#2962ff"})

            if t == 0 or not filter_mask[t]:
                continue

            # Clean close breakdown below 2+ swing-low support (wick below is not enough)
            if closes[t - 1] >= sup_px and closes[t] < sup_px:
                sl_px = sup_px + sl_frac * rng_h
                risk = sl_px - closes[t]
                if risk > 1e-9:
                    tp1_px = closes[t] - tp1_rr * risk
                    tp2_px = closes[t] - tp2_rr * risk
                    if tp2_px > 0.0:
                        sig_out[t] = -1
                        stop_out[t] = sl_px
                        tp1_out[t] = tp1_px
                        tp2_out[t] = tp2_px
                        reasons[t] = "sr_bear_breakout"

        self._plots = {"support": sup_plot}
        return pd.DataFrame(
            {
                "signal": sig_out,
                "exit": exit_out,
                "stop_price": stop_out,
                "tp1_price": tp1_out,
                "tp2_price": tp2_out,
                "reason": reasons,
            },
            index=df.index,
        )
