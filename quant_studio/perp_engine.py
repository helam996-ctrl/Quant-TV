from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from quant_studio.config import PERP_DEFAULT_TAKER_FEE, resolve_cost_settings


def _compile_perp_signals_fn(code: str) -> Callable[[pd.DataFrame, Dict[str, Any]], Any]:
    ns: Dict[str, Any] = {"pd": pd, "np": np, "__builtins__": __builtins__}
    exec(compile(code, "<strategy>", "exec"), ns, ns)
    fn = ns.get("signals")
    if not callable(fn):
        raise ValueError("Perp strategy must define callable `signals(df, params)`.")
    return fn


def normalize_signals_output(raw: Any, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(raw, pd.DataFrame):
        d = raw
    elif isinstance(raw, dict):
        d = pd.DataFrame(raw)
    else:
        raise ValueError("signals(df, params) must return a DataFrame or dict with 'long', 'short', 'exit' boolean series.")
    for col in ("long", "short", "exit"):
        if col not in d.columns:
            d[col] = False
    return (
        d["long"].fillna(False).to_numpy(dtype=bool)[:n],
        d["short"].fillna(False).to_numpy(dtype=bool)[:n],
        d["exit"].fillna(False).to_numpy(dtype=bool)[:n],
    )


def check_perp_lookahead(code: str, df: pd.DataFrame, params: Optional[Dict[str, Any]] = None, check_indices: Optional[List[int]] = None) -> Dict[str, Any]:
    fn = _compile_perp_signals_fn(code)
    p = params or {}
    full_l, full_s, full_e = normalize_signals_output(fn(df.copy(), p), len(df))
    n = len(df)
    if check_indices is None:
        start = min(max(1, n // 3), max(1, n - 2))
        step = max(1, (n - start) // 6)
        check_indices = list(range(start, n - 1, step))[:6]
    for t in check_indices:
        sub_l, sub_s, sub_e = normalize_signals_output(fn(df.iloc[: t + 1].copy().reset_index(drop=True), p), t + 1)
        if bool(sub_l[t]) != bool(full_l[t]) or bool(sub_s[t]) != bool(full_s[t]) or bool(sub_e[t]) != bool(full_e[t]):
            raise AssertionError(f"Lookahead violation detected at bar {t}: truncated signal != full signal.")
    return {"passed": True, "checked_bars": len(check_indices)}


def _tag_perp_loss_cause(net: float, gross: float, fees: float, slip: float, fund: float, exit_reason: str) -> str:
    if net >= 0:
        return "profit"
    if exit_reason == "liquidation":
        return "stop_hit"
    if (fees + slip) > abs(gross) * 0.5 and (fees + slip) > 0:
        return "fees" if fees >= slip else "slippage"
    if fund > abs(net) * 0.35:
        return "funding"
    if exit_reason == "stop_hit":
        return "stop_hit"
    return "adverse_spot_move"


def run_perp_backtest(
    code: str,
    df: pd.DataFrame,
    params: Optional[Dict[str, Any]] = None,
    cost_cfg: Optional[Dict[str, Any]] = None,
    tick_size: float = 0.1,
    slippage_bps: float = 1.0,
    initial_capital: float = 10_000.0,
) -> Dict[str, Any]:
    if df.empty:
        return {"trades": [], "equity": [{"time": 0, "equity": initial_capital, "value": initial_capital}]}

    costs = resolve_cost_settings(cost_cfg)
    taker_rate = float(costs.get("perp_taker_fee", PERP_DEFAULT_TAKER_FEE)) * float(costs["fee_mult"])
    slip_bps = float(slippage_bps) * float(costs["slip_mult"])
    funding_on = bool(costs["funding_on"])
    funding_mult = float(costs["funding_mult"])

    fn = _compile_perp_signals_fn(code)
    sig_l, sig_s, sig_e = normalize_signals_output(fn(df.copy(), params or {}), len(df))

    open_arr = df["open"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    ts_col = "open_time" if "open_time" in df.columns else "timestamp"
    if pd.api.types.is_datetime64_any_dtype(df[ts_col]):
        ts_arr = (df[ts_col].astype("int64") // 10**9).to_numpy(dtype=np.int64)
    else:
        raw_ts = df[ts_col].to_numpy(dtype=np.int64)
        ts_arr = np.where(raw_ts > 10_000_000_000, raw_ts // 1000, raw_ts)
    fund_arr = df["funding_rate"].to_numpy(dtype=float) if "funding_rate" in df.columns else np.zeros(len(df))
    reg_arr = df["regime"].to_numpy(dtype=int) if "regime" in df.columns else np.full(len(df), -1, dtype=int)

    cash = float(initial_capital)
    pos_qty = 0.0
    entry_px = 0.0
    entry_bar = 0
    entry_ts = 0
    entry_fee = 0.0
    entry_slip = 0.0
    entry_reg = -1
    pos_fund = 0.0
    liq_px = 0.0

    trades: List[Dict[str, Any]] = []
    equity_curve: List[Dict[str, Any]] = []

    def _slip(px: float) -> float:
        return max(slip_bps * 1e-4 * px, tick_size)

    n = len(df)
    for t in range(n):
        ts = int(ts_arr[t])
        opx = open_arr[t]

        if t > 0:
            want_long = bool(sig_l[t - 1])
            want_short = bool(sig_s[t - 1])
            want_exit = bool(sig_e[t - 1])

            cur_side = 1 if pos_qty > 0 else (-1 if pos_qty < 0 else 0)
            target_side = 1 if want_long else (-1 if want_short else (0 if want_exit else cur_side))

            if target_side != cur_side:
                if pos_qty != 0.0:
                    s_cost = _slip(opx)
                    fill_x = opx - s_cost if pos_qty > 0 else opx + s_cost
                    gross = (fill_x - entry_px) * pos_qty
                    exit_fee = abs(pos_qty * fill_x) * taker_rate
                    exit_slip_usd = s_cost * abs(pos_qty)
                    tot_fees = entry_fee + exit_fee
                    tot_slip = entry_slip + exit_slip_usd
                    net = gross - tot_fees - pos_fund
                    cash += gross - exit_fee
                    reason = "exit_signal" if target_side == 0 else "flip"
                    trades.append({
                        "trade_id": len(trades) + 1,
                        "side": "Long" if pos_qty > 0 else "Short",
                        "entry_bar": entry_bar,
                        "exit_bar": t,
                        "entry_time": entry_ts,
                        "exit_time": ts,
                        "entry_price": round(entry_px, 4),
                        "exit_price": round(fill_x, 4),
                        "qty": round(abs(pos_qty), 6),
                        "fees_usd": round(tot_fees, 4),
                        "slippage_usd": round(tot_slip, 4),
                        "funding_paid_usd": round(pos_fund, 4),
                        "gross_pnl_usd": round(gross + tot_slip, 2),
                        "net_pnl_usd": round(net, 2),
                        "return_pct": round((net / max(initial_capital, 1e-9)) * 100.0, 2),
                        "bars_held": t - entry_bar,
                        "hmm_regime": entry_reg,
                        "exit_reason": reason,
                        "loss_cause": _tag_perp_loss_cause(net, gross + tot_slip, tot_fees, tot_slip, pos_fund, reason),
                    })
                    pos_qty = 0.0

                if target_side != 0 and cash > 0:
                    s_cost = _slip(opx)
                    fill_e = opx + s_cost if target_side > 0 else opx - s_cost
                    notional = cash
                    qty = (notional / fill_e) * target_side
                    fee = abs(qty * fill_e) * taker_rate
                    cash -= fee
                    pos_qty = qty
                    entry_px = fill_e
                    entry_bar = t
                    entry_ts = ts
                    entry_fee = fee
                    entry_slip = s_cost * abs(qty)
                    entry_reg = int(reg_arr[t - 1])
                    pos_fund = 0.0
                    liq_px = fill_e * 0.005 if target_side > 0 else fill_e * 1.995

        if pos_qty != 0.0:
            liquidated = (pos_qty > 0 and low_arr[t] <= liq_px) or (pos_qty < 0 and high_arr[t] >= liq_px)
            if liquidated:
                gross = (liq_px - entry_px) * pos_qty
                exit_fee = abs(pos_qty * liq_px) * taker_rate
                tot_fees = entry_fee + exit_fee
                net = gross - tot_fees - pos_fund
                cash = max(0.0, cash + gross - exit_fee)
                trades.append({
                    "trade_id": len(trades) + 1,
                    "side": "Long" if pos_qty > 0 else "Short",
                    "entry_bar": entry_bar,
                    "exit_bar": t,
                    "entry_time": entry_ts,
                    "exit_time": ts,
                    "entry_price": round(entry_px, 4),
                    "exit_price": round(liq_px, 4),
                    "qty": round(abs(pos_qty), 6),
                    "fees_usd": round(tot_fees, 4),
                    "slippage_usd": round(entry_slip, 4),
                    "funding_paid_usd": round(pos_fund, 4),
                    "gross_pnl_usd": round(gross + entry_slip, 2),
                    "net_pnl_usd": round(net, 2),
                    "return_pct": round((net / max(initial_capital, 1e-9)) * 100.0, 2),
                    "bars_held": t - entry_bar,
                    "hmm_regime": entry_reg,
                    "exit_reason": "liquidation",
                    "loss_cause": "stop_hit",
                })
                pos_qty = 0.0

        if pos_qty != 0.0 and funding_on and fund_arr[t] != 0.0:
            f_cost = pos_qty * close_arr[t] * fund_arr[t] * funding_mult
            cash -= f_cost
            pos_fund += f_cost

        mtm = cash + (close_arr[t] - entry_px) * pos_qty if pos_qty != 0.0 else cash
        equity_curve.append({"time": ts, "equity": round(mtm, 2), "value": round(mtm, 2)})

    return {"trades": trades, "equity": equity_curve}
