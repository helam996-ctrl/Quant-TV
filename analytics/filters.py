from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

FILTER_CFG_PATH = Path(__file__).resolve().parent / "filter_config.json"


def get_filter_config() -> Dict[str, Any]:
    return json.loads(FILTER_CFG_PATH.read_text(encoding="utf-8"))


def compute_causal_adx(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    if len(df) < period + 2:
        return np.full(len(df), 25.0, dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)
    prev_cl = np.concatenate([[cl[0]], cl[:-1]])
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    up = np.diff(hi, prepend=hi[0])
    dn = -np.diff(lo, prepend=lo[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)

    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy()
    p_di = 100.0 * pd.Series(plus_dm).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy() / np.maximum(atr, 1e-9)
    m_di = 100.0 * pd.Series(minus_dm).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy() / np.maximum(atr, 1e-9)
    dx = 100.0 * np.abs(p_di - m_di) / np.maximum(p_di + m_di, 1e-9)
    adx = pd.Series(dx).ewm(alpha=1.0 / period, adjust=False).mean().fillna(20.0).to_numpy()
    return adx


def compute_perp_filter_mask(df: pd.DataFrame, filter_cfg: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Strictly causal boolean mask for Perp entry bars."""
    f = filter_cfg or {}
    cfg = get_filter_config()
    n = len(df)
    mask = np.ones(n, dtype=bool)
    if n == 0:
        return mask

    ts_col = "open_time" if "open_time" in df.columns else "timestamp"
    dt = pd.to_datetime(df[ts_col], utc=True)

    # 1. ADX (trend / range)
    adx_mode = str(f.get("adx", "all")).lower()
    if adx_mode in ("trend", "range"):
        adx = compute_causal_adx(df, int(cfg.get("adx_period", 14)))
        thr = float(cfg.get("adx_min", 20.0))
        mask &= (adx >= thr) if adx_mode == "trend" else (adx < thr)

    # 2. Session (Asia 00-08, London 08-16, NY 13-21 UTC)
    sess = str(f.get("session", "all")).lower()
    if sess != "all":
        hr = dt.dt.hour.to_numpy()
        if sess == "asia":
            mask &= (hr >= 0) & (hr < 8)
        elif sess == "london":
            mask &= (hr >= 8) & (hr < 16)
        elif sess == "ny":
            mask &= (hr >= 13) & (hr < 21)

    # 3. Volatility regime (causal rolling realized-vol terciles)
    vol_mode = str(f.get("vol_regime", "all")).lower()
    if vol_mode in ("low", "mid", "high"):
        rets = np.diff(np.log(np.maximum(df["close"].to_numpy(dtype=float), 1e-9)), prepend=0.0)
        rv = pd.Series(rets).rolling(int(cfg.get("vol_window", 14)), min_periods=2).std().fillna(0.0)
        lb = int(cfg.get("vol_lookback", 48))
        q33 = rv.rolling(lb, min_periods=10).quantile(0.333).bfill().to_numpy()
        q67 = rv.rolling(lb, min_periods=10).quantile(0.667).bfill().to_numpy()
        rv_a = rv.to_numpy()
        if vol_mode == "low":
            mask &= rv_a <= q33
        elif vol_mode == "mid":
            mask &= (rv_a > q33) & (rv_a <= q67)
        else:
            mask &= rv_a > q67

    # 4. Funding window
    fund_mode = str(f.get("funding_window", "all")).lower()
    if fund_mode != "all" and "funding_rate" in df.columns:
        fr = df["funding_rate"].to_numpy(dtype=float)
        if fund_mode == "exclude_funding":
            hr = dt.dt.hour.to_numpy()
            mn = dt.dt.minute.to_numpy()
            near_f = ((hr % 8 == 0) & (mn == 0))
            mask &= ~near_f
        elif fund_mode == "positive_only":
            mask &= fr >= 0.0
        elif fund_mode == "negative_only":
            mask &= fr <= 0.0

    # 5. Weekday / Weekend
    day_mode = str(f.get("weekday_weekend", "all")).lower()
    if day_mode in ("weekday", "weekend"):
        dow = dt.dt.dayofweek.to_numpy()
        mask &= (dow < 5) if day_mode == "weekday" else (dow >= 5)

    # 6. HMM Regime filter (already 1-bar lagged in df['regime'])
    hmm_mode = str(f.get("hmm_regime", "all")).lower()
    if hmm_mode != "all" and "regime" in df.columns:
        reg = df["regime"].to_numpy(dtype=int)
        if hmm_mode == "exclude_high_vol":
            mask &= (reg != 2)
        elif hmm_mode == "low_vol_only":
            mask &= (reg == 0)
        elif hmm_mode == "trend_only":
            mask &= (reg == 1)

    return mask


def options_bar_passes_filters(ctx: Any, filter_cfg: Optional[Dict[str, Any]] = None) -> bool:
    f = filter_cfg or {}
    hr = ctx.time.hour
    sess = str(f.get("session", "all")).lower()
    if sess == "asia" and not (0 <= hr < 8):
        return False
    if sess == "london" and not (8 <= hr < 16):
        return False
    if sess == "ny" and not (13 <= hr < 21):
        return False

    day_mode = str(f.get("weekday_weekend", "all")).lower()
    dow = ctx.time.weekday()
    if day_mode == "weekday" and dow >= 5:
        return False
    if day_mode == "weekend" and dow < 5:
        return False

    vol_mode = str(f.get("vol_regime", "all")).lower()
    if vol_mode in ("low", "mid", "high"):
        ivr = ctx.chain.iv_rank(30)
        if vol_mode == "low" and ivr > 33.3:
            return False
        if vol_mode == "mid" and not (33.3 < ivr <= 66.7):
            return False
        if vol_mode == "high" and ivr <= 66.7:
            return False

    hmm_mode = str(f.get("hmm_regime", "all")).lower()
    if hmm_mode == "exclude_high_vol" and ctx.regime == 2:
        return False
    if hmm_mode == "low_vol_only" and ctx.regime != 0:
        return False
    if hmm_mode == "trend_only" and ctx.regime != 1:
        return False

    return True

