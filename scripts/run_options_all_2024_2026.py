"""Run full 2024-11-21 .. 2026-12-09 options backtests (Base + 2x Stress) across BTC, ETH, SOL."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quanttv_app.engines.costs import CostConfig  # noqa: E402
from quanttv_app.runner.worker import execute_strategy_run, list_registered_strategies  # noqa: E402
from quanttv_app.strategies import register_all_strategies  # noqa: E402


def main() -> None:
    register_all_strategies(sync_db=True)
    opt_strats = [s for s in list_registered_strategies() if s.asset_class == "options"]
    print(f"=== FULL-PERIOD OPTIONS BACKTESTS (2024-11-21 .. 2026-12-09): {len(opt_strats)} strategies ===", flush=True)
    for cls in opt_strats:
        tf = cls.default_timeframes[0]
        for asset in cls.default_assets:
            base_cfg = CostConfig.preset("bybit" if cls.strategy_id.startswith("ch6_") else "deribit")
            stress_cfg = CostConfig.preset("bybit_2x" if cls.strategy_id.startswith("ch6_") else "stress_2x")
            _, r_base, _ = execute_strategy_run(cls, asset=asset, timeframe=tf, cost_config=base_cfg)
            _, r_stress, _ = execute_strategy_run(cls, asset=asset, timeframe=tf, cost_config=stress_cfg)
            m = r_base.metrics
            ms = r_stress.metrics
            yrs = sorted(m.yearly_pnl.keys())
            pass_gate = (
                m.trades_count >= 100
                and m.profit_factor >= 1.10
                and ms.profit_factor > 1.0
                and m.ex_top5_pnl_usd > 0
                and m.h1_pnl_usd > 0
                and m.h2_pnl_usd > 0
            )
            print(
                f"{cls.strategy_id:26s} | {asset:11s} {tf:3s} | yrs={yrs[0] if yrs else '-'}-{yrs[-1] if yrs else '-'} "
                f"| tr={m.trades_count:4d} | PF={m.profit_factor:5.3f} (2x={ms.profit_factor:5.3f}) "
                f"| Net={m.net_profit_usd:+9.2f} | DD={m.max_drawdown_pct:6.2f}% | ExT5={m.ex_top5_pnl_usd:+8.2f} "
                f"| {'PASS' if pass_gate else 'FAIL'}",
                flush=True,
            )


if __name__ == "__main__":
    main()
