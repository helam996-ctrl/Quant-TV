"""QuantTV v2 strategy registry."""

from quanttv_app.runner.worker import register_strategy
from quanttv_app.strategies.perp.sr_bear_breakout import SrBearBreakoutStrategy


def register_all_strategies(sync_db: bool = True) -> None:
    """Register all active strategies."""
    register_strategy(SrBearBreakoutStrategy, sync_db=sync_db)
