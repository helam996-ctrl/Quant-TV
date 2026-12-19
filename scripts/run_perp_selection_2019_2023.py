"""Run Stage 1 (Selection 2019-2023), Stage 2 (200x Random Baseline), and Stage 3 (G1-G7 Gates) for all Perp strategies."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from quanttv_app.research.funnel import evaluate_perp_funnel  # noqa: E402
from quanttv_app.strategies import register_all_strategies  # noqa: E402


def main() -> None:
    register_all_strategies(sync_db=True)
    for sid in ["st_rsi_6040", "sr_bear_breakout"]:
        print(f"\n=== STAGE 1-3 PERP FUNNEL: {sid} (2019-01-01 .. 2023-12-31) ===")
        res = evaluate_perp_funnel(strategy_id=sid, scaling_mode="bar_count", seed=42)
        print(f"VERDICT: {res['verdict']} | WORKS ON: {res['works_on']} | FAILED GATES: {res['reason_codes']}")
        for g in res["gates"]:
            print(f"  {g['gate']} [{g['status']:12s}] {g['title']}: {g['value']}")
        print(f"  Random Baseline (200 sims): pct={res['random_baseline']['percentile']}% | med_pf={res['random_baseline']['median_pf']} | p95_pf={res['random_baseline']['p95_pf']}")
        print(f"  Monte Carlo (1000 shuffles): P5_ret={res['monte_carlo']['p5_return_pct']}% | P95_DD={res['monte_carlo']['p95_max_dd_pct']}% | ruin={res['monte_carlo']['ruin_prob_pct']}%")
        # Print 4h & 2h summary across all 10 assets
        for c in res["cells"]:
            if c["timeframe"] in {"4h", "2h"} or c["status"] in {"PASS", "FRAGILE"}:
                print(
                    f"    {c['asset']:10s} {c['timeframe']:3s} | trades={c['trades_count']:4d} | PF={c['profit_factor']:5.3f} "
                    f"| StressPF={c['stress_pf']:5.3f} | Net={c['net_profit_usd']:+9.2f} | DD={c['max_drawdown_pct']:6.2f}% | {c['status']}"
                )


if __name__ == "__main__":
    main()
