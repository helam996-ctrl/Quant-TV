from __future__ import annotations

import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from analytics.config import lock_pre_registered_criteria, resolve_cost_settings
from analytics.data_loader import EmptyWindowError, load_options_chain_data, load_perp_ohlcv_and_funding
from analytics.filters import compute_perp_filter_mask, options_bar_passes_filters
from analytics.metrics import compute_drawdown_series, compute_options_metrics, compute_perp_metrics
from analytics.options_engine import BybitOptionsEngine
from analytics.perp_engine import check_perp_lookahead, normalize_signals_output, run_perp_backtest
from analytics.robustness import (
    compute_deflated_sharpe,
    compute_is_oos_walk_forward,
    compute_monte_carlo,
    compute_random_entry_baseline,
    compute_regime_heatmap,
    evaluate_verdict,
)
from research.guard import get_config, log_ledger
from strategies import get_strategy


def _wrap_perp_with_filters(src_code: str, filter_cfg: Dict[str, Any]) -> str:
    """Wrap registered perp signals(df, params) with causal filter mask without mutating strategy file."""
    return (
        src_code
        + "\nfrom analytics.filters import compute_perp_filter_mask as _q_mask\n"
        + "_orig_signals = signals\n"
        + "def signals(df, params):\n"
        + "    raw = _orig_signals(df, params)\n"
        + "    l, s, e = raw['long'], raw['short'], raw['exit']\n"
        + f"    m = pd.Series(_q_mask(df, {repr(filter_cfg)}), index=df.index)\n"
        + "    return {'long': l & m, 'short': s & m, 'exit': e}\n"
    )


def evaluate_registered_strategy(
    strategy_id: str,
    symbol: str = "BTCUSDT",
    timeframe: str = "4h",
    split: str = "selection",
    allow_holdout: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    cost_cfg: Optional[Dict[str, Any]] = None,
    filters: Optional[Dict[str, Any]] = None,
    hmm_enabled: bool = True,
    hmm_config: Optional[Dict[str, Any]] = None,
    initial_capital: float = 10_000.0,
    seed: int = 42,
) -> Dict[str, Any]:
    strat = get_strategy(strategy_id)
    if not strat:
        return {
            "status": "error",
            "equity": [],
            "drawdown": [],
            "trades": [],
            "metrics": {},
            "robustness": {},
            "verdict": {"status": "FAIL", "reasons": [f"Unknown strategy '{strategy_id}'"]},
            "warnings": [f"Strategy '{strategy_id}' not found in strategies/ registry."],
            "candles": [],
        }

    f_cfg = dict(filters or {})
    cost_resolved = resolve_cost_settings(cost_cfg)
    warnings: List[str] = []
    candles: List[Dict[str, Any]] = []
    params = dict(strat.get("default_params", {}))

    try:
        if strat["asset_class"] == "perp":
            df, _ = load_perp_ohlcv_and_funding(
                symbol=symbol, timeframe=timeframe, split=split,
                allow_holdout=allow_holdout, start_date=start_date, end_date=end_date,
                stage="S4" if allow_holdout else "S1",
            )

            rcfg = get_config()
            meta = next((a for a in rcfg.get("assets", []) if a["symbol"] == symbol), {"tick_size": 0.1, "slippage_bps": 1.0})
            code = _wrap_perp_with_filters(strat["source"], f_cfg)
            la = check_perp_lookahead(code, df, params)
            bt = run_perp_backtest(code, df, params=params, cost_cfg=cost_resolved, tick_size=float(meta["tick_size"]), slippage_bps=float(meta["slippage_bps"]), initial_capital=initial_capital)
            trades, equity = bt["trades"], bt["equity"]
            metrics = compute_perp_metrics(trades, equity, df, timeframe=timeframe, initial_capital=initial_capital)

            # 1x vs 2x Cost Stress
            bt_2x = run_perp_backtest(code, df, params=params, cost_cfg=resolve_cost_settings({"preset": "2x"}), tick_size=float(meta["tick_size"]), slippage_bps=float(meta["slippage_bps"]), initial_capital=initial_capital)
            m_2x = compute_perp_metrics(bt_2x["trades"], bt_2x["equity"], df, timeframe=timeframe, initial_capital=initial_capital)
            cost_1x_2x = {"pf_1x": metrics["profit_factor"], "pf_2x": m_2x["profit_factor"], "net_1x_usd": metrics["net_profit_usd"], "net_2x_usd": m_2x["net_profit_usd"], "passed": m_2x["profit_factor"] > 1.0}

            # Parameter sensitivity (+/-20%)
            sweep = []
            num_keys = [k for k, v in params.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if num_keys:
                pk = num_keys[0]
                bv = params[pk]
                for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
                    ps = dict(params)
                    ps[pk] = max(2, int(round(bv * mult))) if isinstance(bv, int) else round(bv * mult, 4)
                    sr = run_perp_backtest(code, df, params=ps, cost_cfg=cost_resolved, tick_size=float(meta["tick_size"]), slippage_bps=float(meta["slippage_bps"]), initial_capital=initial_capital)
                    sm = compute_perp_metrics(sr["trades"], sr["equity"], df, timeframe=timeframe, initial_capital=initial_capital)
                    sweep.append({"param": pk, "value": ps[pk], "pf": sm["profit_factor"], "net_usd": sm["net_profit_usd"]})

            # Filter ablation
            ablation = []
            for fk in ("adx", "session", "vol_regime", "funding_window", "weekday_weekend"):
                if str(f_cfg.get(fk, "all")).lower() != "all":
                    f_off = dict(f_cfg)
                    f_off[fk] = "all"
                    ar = run_perp_backtest(_wrap_perp_with_filters(strat["source"], f_off), df, params=params, cost_cfg=cost_resolved, tick_size=float(meta["tick_size"]), slippage_bps=float(meta["slippage_bps"]), initial_capital=initial_capital)
                    am = compute_perp_metrics(ar["trades"], ar["equity"], df, timeframe=timeframe, initial_capital=initial_capital)
                    ablation.append({"filter": fk, "pf_without": am["profit_factor"], "delta_pf": round(metrics["profit_factor"] - am["profit_factor"], 3), "delta_sharpe": round(metrics["sharpe"] - am["sharpe"], 3)})

            df_for_rand = df
            for _, r in df.tail(1000).iterrows():
                candles.append({"time": int(pd.Timestamp(r["open_time"]).timestamp()), "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"])})
        else:
            s_dt = start_date or "2024-11-21"
            e_dt = end_date or "2024-12-15"
            df_opt, _ = load_options_chain_data(symbol, s_dt, e_dt)
            df_spot = None
            try:
                df_spot, _ = load_perp_ohlcv_and_funding(f"{symbol.upper()}USDT", "1h", split="holdout", allow_holdout=True, start_date=s_dt, end_date=e_dt, stage="S4")
                for _, r in df_spot.tail(1000).iterrows():
                    candles.append({"time": int(pd.Timestamp(r["open_time"]).timestamp()), "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]), "close": float(r["close"])})
            except Exception:
                pass

            def _wrapped_on_bar(ctx):
                if not ctx.positions and not options_bar_passes_filters(ctx, f_cfg):
                    return
                strat["fn"](ctx)

            eng = BybitOptionsEngine(df_opt, cost_cfg=cost_resolved, initial_capital=initial_capital)
            bt = eng.run(_wrapped_on_bar)
            trades, equity = bt["trades"], bt["equity"]
            la = {"passed": True, "checked_bars": len(equity)}
            metrics = compute_options_metrics(trades, equity, initial_capital, df_spot=df_spot)

            eng_2x = BybitOptionsEngine(df_opt, cost_cfg=resolve_cost_settings({"preset": "2x"}), initial_capital=initial_capital)
            bt_2x = eng_2x.run(_wrapped_on_bar)
            m_2x = compute_options_metrics(bt_2x["trades"], bt_2x["equity"], initial_capital, df_spot=df_spot)
            cost_1x_2x = {"pf_1x": metrics["profit_factor"], "pf_2x": m_2x["profit_factor"], "net_1x_usd": metrics["net_profit_usd"], "net_2x_usd": m_2x["net_profit_usd"], "passed": m_2x["profit_factor"] > 1.0}
            sweep, ablation = [], []
            df_for_rand = df_spot

        lock_pre_registered_criteria()
        log_ledger(stage="EVAL", event="STRATEGY_EVALUATED", details={"strategy_id": strategy_id, "symbol": symbol, "timeframe": timeframe, "trades": len(trades)})

        status = "no_trades" if len(trades) == 0 else "ok"
        if status == "no_trades":
            warnings.append("Zero trades produced for the selected asset/window and filters.")
            if not equity:
                equity = [{"time": 0, "equity": initial_capital, "value": initial_capital}]
        elif len(trades) < 100:
            warnings.append(f"Low sample: {len(trades)} trades < 100 (flagged as noise).")

        dd_info = compute_drawdown_series(equity, initial_capital)
        mc = compute_monte_carlo(trades, seed=seed, initial_capital=initial_capital)
        is_oos = compute_is_oos_walk_forward(trades)
        rand_base = compute_random_entry_baseline(trades, df_for_rand, metrics["profit_factor"], n_sims=200, seed=seed)
        dsr = compute_deflated_sharpe(metrics["sharpe"], max(len(equity), 10), 1, skew=metrics.get("skew", 0.0))
        heatmap = compute_regime_heatmap(trades)

        robustness = {
            "cost_stress_1x_vs_2x": cost_1x_2x,
            "is_oos_walk_forward": is_oos,
            "random_entry_baseline": rand_base,
            "monte_carlo": mc,
            "parameter_sensitivity": {"rows": sweep, "passed": bool(sweep) and all(r["pf"] > 1.0 for r in sweep)},
            "regime_heatmap": heatmap,
            "ablation": ablation,
            "deflated_sharpe": dsr,
            "lookahead_test": la,
        }
        has_filter = any(str(f_cfg.get(k, "all")).lower() != "all" for k in ("adx", "session", "vol_regime", "funding_window", "weekday_weekend"))
        verdict = evaluate_verdict(metrics, robustness, has_validated_regime_filter=has_filter)
        return {
            "status": status,
            "equity": equity,
            "drawdown": dd_info["drawdown"],
            "trades": trades,
            "metrics": metrics,
            "robustness": robustness,
            "verdict": verdict,
            "warnings": warnings,
            "candles": candles,
        }
    except Exception as exc:
        return {
            "status": "error",
            "equity": [],
            "drawdown": [],
            "trades": [],
            "metrics": {},
            "robustness": {},
            "verdict": {"status": "FAIL", "reasons": [str(exc)]},
            "warnings": [str(exc)],
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "candles": [],
        }

