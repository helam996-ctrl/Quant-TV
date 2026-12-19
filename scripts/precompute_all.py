"""Pre-compute default hash-cached runs across all registered strategies for instant dashboard display."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quanttv_app.engines.costs import CostConfig  # noqa: E402
from quanttv_app.runner.worker import execute_strategy_run, list_registered_strategies  # noqa: E402
from quanttv_app.strategies import register_all_strategies  # noqa: E402


def main() -> None:
    register_all_strategies(sync_db=True)
    for cls in list_registered_strategies():
        asset = cls.default_assets[0]
        tf = cls.default_timeframes[0]
        cfg = CostConfig.preset("bybit" if cls.strategy_id.startswith("ch6_") else "base")
        run_id, res, hit = execute_strategy_run(cls, asset=asset, timeframe=tf, cost_config=cfg)
        print(
            f"{cls.strategy_id:28s} | {asset:12s} {tf:3s} | trades={res.metrics.trades_count:4d} "
            f"| PF={res.metrics.profit_factor:5.3f} | Net={res.metrics.net_profit_usd:+9.2f} "
            f"| cache={'HIT' if hit else 'NEW'} | {run_id}"
        )


if __name__ == "__main__":
    main()
