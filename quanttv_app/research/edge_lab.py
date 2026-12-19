"""Edge Discovery & Ablation Lab, Parameter Plateau, Regime/Loss-Cause Breakdown, and Deflated Sharpe."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np

from quanttv_app.engines.costs import CostConfig
from quanttv_app.runner.store import get_trial_registry_summary
from quanttv_app.runner.worker import execute_strategy_run, get_registered_strategy, load_binance_perp_df


def compute_deflated_sharpe(
    sharpe_obs: float,
    n_bars: int,
    n_trials: int,
    bars_per_year: float = 2191.5,
) -> dict[str, Any]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio using persistent Trial Registry N."""
    trials = max(1, int(n_trials))
    years = max(0.5, float(n_bars) / max(1.0, bars_per_year))
    norm = NormalDist()

    # Variance of annualized Sharpe ratios across independent null trials scales with 1 / years
    std_sr_trials = math.sqrt(1.0 / years)
    if trials == 1:
        sr_zero = 0.0
    else:
        gamma = 0.5772156649
        z1 = norm.inv_cdf(1.0 - 1.0 / trials)
        z2 = norm.inv_cdf(1.0 - 1.0 / (trials * math.e))
        sr_zero = std_sr_trials * ((1.0 - gamma) * z1 + gamma * z2)

    se_sr = math.sqrt((1.0 + 0.5 * (sharpe_obs**2)) / max(1.0, years))
    z_stat = (sharpe_obs - sr_zero) / se_sr
    dsr_prob = norm.cdf(z_stat)
    return {
        "observed_sharpe": round(sharpe_obs, 3),
        "n_trials_persistent": trials,
        "expected_max_null_sharpe": round(sr_zero, 3),
        "dsr_probability": round(dsr_prob, 4),
        "passed": dsr_prob >= 0.95,
    }


def run_edge_lab(
    strategy_id: str,
    asset: str = "BTCUSDT",
    timeframe: str = "4h",
    start_date: str = "2019-01-01",
    end_date: str = "2023-12-31",
) -> dict[str, Any]:
    """Compute ablation table, parameter plateau, regime/loss-cause stats, and DSR."""
    cls = get_registered_strategy(strategy_id)
    if cls is None:
        raise ValueError(f"Unknown strategy_id: {strategy_id}")

    base_inst = cls()
    base_filters = dict(base_inst.filters)
    base_params = dict(base_inst.PARAMS)
    cfg = CostConfig.preset("base")

    _, base_res, _ = execute_strategy_run(
        cls,
        asset=asset,
        timeframe=timeframe,
        params=base_params,
        filters=base_filters,
        cost_config=cfg,
        start_date=start_date,
        end_date=end_date,
    )

    # 1. Component Ablation (toggle every filter on & off vs baseline)
    ablation_rows: list[dict[str, Any]] = [
        {
            "component": "Baseline (Default Config)",
            "state": "BASE",
            "trades_count": base_res.metrics.trades_count,
            "profit_factor": round(base_res.metrics.profit_factor, 3),
            "sharpe": round(base_res.metrics.sharpe, 3),
            "net_profit_usd": round(base_res.metrics.net_profit_usd, 2),
            "delta_pf": 0.0,
            "delta_sharpe": 0.0,
            "flag": "BASELINE",
        }
    ]

    for fname, default_val in base_filters.items():
        alt_filters = dict(base_filters)
        alt_filters[fname] = not default_val
        _, alt_res, _ = execute_strategy_run(
            cls,
            asset=asset,
            timeframe=timeframe,
            params=base_params,
            filters=alt_filters,
            cost_config=cfg,
            start_date=start_date,
            end_date=end_date,
        )
        # Measure impact of ENABLING the filter (on vs off)
        on_res = base_res if default_val else alt_res
        off_res = alt_res if default_val else base_res
        d_pf = on_res.metrics.profit_factor - off_res.metrics.profit_factor
        d_sr = on_res.metrics.sharpe - off_res.metrics.sharpe
        tr_cut_pct = (
            (off_res.metrics.trades_count - on_res.metrics.trades_count)
            / max(1, off_res.metrics.trades_count)
            * 100.0
        )
        # Detect filter that shrinks sample size without adding real risk-adjusted edge
        if tr_cut_pct > 20.0 and d_pf < 0.05 and d_sr < 0.10:
            flag = "FILTER_COUNT_CUTTER"
        elif d_pf >= 0.05 or d_sr >= 0.10:
            flag = "CONTRIBUTES_EDGE"
        else:
            flag = "NEUTRAL_OR_DRAG"

        ablation_rows.append(
            {
                "component": fname,
                "state": "ON" if not default_val else "OFF",
                "trades_count": alt_res.metrics.trades_count,
                "profit_factor": round(alt_res.metrics.profit_factor, 3),
                "sharpe": round(alt_res.metrics.sharpe, 3),
                "net_profit_usd": round(alt_res.metrics.net_profit_usd, 2),
                "delta_pf": round(alt_res.metrics.profit_factor - base_res.metrics.profit_factor, 3),
                "delta_sharpe": round(alt_res.metrics.sharpe - base_res.metrics.sharpe, 3),
                "flag": flag,
            }
        )

    # 2. Parameter Sensitivity Sweep (+/- 20-30% on primary numeric parameter)
    numeric_keys = [
        k for k, v in base_params.items() if isinstance(v, (int, float)) and k != "max_days"
    ]
    sweep_rows: list[dict[str, Any]] = []
    if numeric_keys:
        target_k = numeric_keys[0]
        base_v = base_params[target_k]
        is_int = isinstance(base_v, int)
        seen_vals: set[Any] = set()
        for mult in [0.7, 0.85, 1.0, 1.15, 1.3]:
            val = max(2, int(round(base_v * mult))) if is_int else round(float(base_v) * mult, 3)
            if val in seen_vals:
                continue
            seen_vals.add(val)
            sp = dict(base_params)
            sp[target_k] = val
            _, sres, _ = execute_strategy_run(
                cls,
                asset=asset,
                timeframe=timeframe,
                params=sp,
                filters=base_filters,
                cost_config=cfg,
                start_date=start_date,
                end_date=end_date,
            )
            sweep_rows.append(
                {
                    "param": target_k,
                    "value": val,
                    "is_default": val == base_v,
                    "trades_count": sres.metrics.trades_count,
                    "profit_factor": round(sres.metrics.profit_factor, 3),
                    "sharpe": round(sres.metrics.sharpe, 3),
                    "net_profit_usd": round(sres.metrics.net_profit_usd, 2),
                }
            )
    plateau_ratio = sum(1 for r in sweep_rows if r["profit_factor"] > 1.0) / max(1, len(sweep_rows))

    # 3. Causal Regime & Session Breakdown + Loss-Cause Aggregation
    df = load_binance_perp_df(asset, timeframe, start_date=start_date, end_date=end_date) if cls.asset_class == "perp" else None
    vol_map: dict[str, str] = {}
    if df is not None and len(df) > 30:
        rets = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
        rv = rets.rolling(20, min_periods=5).std().bfill()
        q33 = float(rv.quantile(0.33))
        q66 = float(rv.quantile(0.66))
        for t_val, rv_val in zip(df["open_time"].dt.strftime("%Y-%m-%d %H:%M"), rv, strict=True):
            vol_map[t_val] = "LOW_VOL" if rv_val <= q33 else ("HIGH_VOL" if rv_val >= q66 else "MED_VOL")

    regime_buckets: dict[str, list[float]] = {}
    loss_causes: dict[str, dict[str, Any]] = {}

    for tr in base_res.trades:
        hr = int(tr.entry_time[11:13]) if len(tr.entry_time) >= 13 else 0
        sess = "ASIA (00-08)" if hr < 8 else ("LONDON (08-16)" if hr < 16 else "NY (16-24)")
        vreg = vol_map.get(tr.entry_time, "ALL_VOL")
        regime_buckets.setdefault(f"Session: {sess}", []).append(tr.net_pnl_usd)
        if vol_map:
            regime_buckets.setdefault(f"Vol: {vreg}", []).append(tr.net_pnl_usd)

        lc = tr.loss_cause
        ent = loss_causes.setdefault(lc, {"cause": lc, "count": 0, "net_pnl_usd": 0.0})
        ent["count"] += 1
        ent["net_pnl_usd"] = round(float(ent["net_pnl_usd"]) + tr.net_pnl_usd, 2)

    regime_rows = []
    for rname, pnls in sorted(regime_buckets.items()):
        gp = sum(p for p in pnls if p > 0)
        gl = abs(sum(p for p in pnls if p <= 0))
        regime_rows.append(
            {
                "regime": rname,
                "trades": len(pnls),
                "win_rate_pct": round(sum(1 for p in pnls if p > 0) / max(1, len(pnls)) * 100.0, 1),
                "profit_factor": round(gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0), 3),
                "net_pnl_usd": round(sum(pnls), 2),
                "noise_flag": len(pnls) < 100,
            }
        )

    trial_summary = get_trial_registry_summary()
    n_obs = len(base_res.equity_curve)
    dsr = compute_deflated_sharpe(
        base_res.metrics.sharpe,
        n_bars=n_obs,
        n_trials=trial_summary["total_trials"],
    )

    return {
        "strategy_id": strategy_id,
        "asset": asset,
        "timeframe": timeframe,
        "ablation": ablation_rows,
        "sensitivity": {"rows": sweep_rows, "plateau_ratio": round(plateau_ratio, 2)},
        "regimes": regime_rows,
        "loss_causes": sorted(loss_causes.values(), key=lambda x: x["net_pnl_usd"]),
        "deflated_sharpe": dsr,
        "trial_registry": trial_summary,
    }
