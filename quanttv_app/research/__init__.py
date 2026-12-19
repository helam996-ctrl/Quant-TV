"""Research Funnel v2, Holdout, 4-Scenario Compare, Yearly Live Sim, and TradingView Parity."""

from quanttv_app.research.funnel import (
    compare_cost_scenarios,
    compute_yearly_and_live_sim,
    evaluate_perp_funnel,
    get_holdout_status,
    load_gates_config,
    reconcile_tradingview_csv,
    run_monte_carlo,
    run_random_baseline,
    unlock_and_run_holdout,
)

__all__ = [
    "compare_cost_scenarios",
    "compute_yearly_and_live_sim",
    "evaluate_perp_funnel",
    "get_holdout_status",
    "load_gates_config",
    "reconcile_tradingview_csv",
    "run_monte_carlo",
    "run_random_baseline",
    "unlock_and_run_holdout",
]
