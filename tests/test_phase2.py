"""Phase 2 known-answer unit tests for multi-asset simulation engines, costs, and metrics."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quanttv_app.data.black76 import black76_greeks
from quanttv_app.engines import (
    NSE_US_UNAVAILABLE,
    CostConfig,
    CrossInstrumentSimulator,
    DatedFutureContract,
    FuturesSimulator,
    OptionOrder,
    OptionsSimulator,
    PerpSimulator,
    SpotSimulator,
    compute_option_fee,
)
from quanttv_app.engines.options import OptionExit


def _make_bars(
    rows: list[tuple[float, float, float, float, float]],
    start: datetime | None = None,
    step_hours: int = 4,
) -> pd.DataFrame:
    t0 = start or datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    records = []
    for i, (o, h, lo, c, f) in enumerate(rows):
        records.append(
            {
                "open_time": t0 + timedelta(hours=step_hours * i),
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 1000.0,
                "funding_rate": f,
            }
        )
    return pd.DataFrame(records)


def test_perp_causal_fill_funding_and_stop_first() -> None:
    # Signal at bar 0 close -> enters Long at bar 1 open ($100)
    # Bar 1 has both SL ($95) and TP ($110) inside [94, 112] -> must hit STOP FIRST!
    df = _make_bars(
        [
            (100, 101, 99, 100, 0.0),
            (100, 112, 94, 105, 0.001),
            (105, 106, 104, 105, 0.0),
        ]
    )
    sigs = pd.DataFrame(
        {
            "signal": [1, 0, 0],
            "exit": [False, False, False],
            "stop_price": [95.0, float("nan"), float("nan")],
            "tp_price": [110.0, float("nan"), float("nan")],
            "reason": ["breakout", "", ""],
        }
    )
    sim = PerpSimulator(initial_capital=10_000.0, leverage=1.0, cost_config=CostConfig.preset("zero"))
    res = sim.run(df, sigs, symbol="BTCUSDT", timeframe="4h")
    assert res.status == "ok"
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.entry_price == pytest.approx(100.0)
    assert tr.exit_price == pytest.approx(95.0)
    assert tr.exit_reason == "stop_loss"
    assert tr.loss_cause in {"STOP_OUT_NOISE", "DIRECTIONAL_GAP"}


def test_perp_funding_and_liquidation_with_dual_tp() -> None:
    # Dual TP1/TP2 short trade + positive funding paid to short
    df = _make_bars(
        [
            (100, 102, 98, 100, 0.0),
            (100, 101, 89, 90, 0.01),  # drops to hit TP1=95 and TP2=90 on same bar -> closes full
            (90, 91, 89, 90, 0.0),
        ]
    )
    sigs = pd.DataFrame(
        {
            "signal": [-1, 0, 0],
            "stop_price": [110.0, float("nan"), float("nan")],
            "tp1_price": [95.0, float("nan"), float("nan")],
            "tp2_price": [90.0, float("nan"), float("nan")],
        }
    )
    sim = PerpSimulator(initial_capital=10_000.0, cost_config=CostConfig.preset("zero"))
    res = sim.run(df, sigs, symbol="ETHUSDT", timeframe="4h")
    assert len(res.trades) == 1
    # Half closed at 95 (+5% on half = +250) and half closed at 90 (+10% on half = +500) => +750
    assert res.trades[0].gross_pnl_usd == pytest.approx(750.0)

    # Liquidation test at 10x leverage: adverse spike above ~109.5% liquidates short
    df_liq = _make_bars(
        [
            (100, 101, 99, 100, 0.0),
            (100, 115, 99, 110, 0.0),
            (110, 111, 109, 110, 0.0),
        ]
    )
    sigs_liq = pd.DataFrame({"signal": [-1, 0, 0]})
    sim_liq = PerpSimulator(initial_capital=10_000.0, leverage=10.0, cost_config=CostConfig.preset("zero"))
    res_liq = sim_liq.run(df_liq, sigs_liq, symbol="BTCUSDT", timeframe="4h")
    assert res_liq.trades[0].liquidated is True
    assert res_liq.metrics.liquidations_count == 1
    assert res_liq.trades[0].loss_cause == "LIQUIDATION"


def test_options_settlement_fee_caps_inverse_vs_linear_and_b76_attribution() -> None:
    cfg_bybit = CostConfig.preset("bybit")
    # Fee cap hit on cheap option ($5 option price on $100k spot -> 7% cap = $0.35 vs 0.03%*100k = $30)
    fee, cap_hit, deliv = compute_option_fee("BTC", 100_000.0, 5.0, 1.0, False, False, cfg_bybit)
    assert cap_hit is True
    assert fee == pytest.approx(0.35)
    assert deliv == 0.0

    # Delivery fee applies only on ITM settlement (0.015% BTC/ETH, 0.02% SOL)
    fee_d, _, deliv_btc = compute_option_fee("BTC", 100_000.0, 2000.0, 1.0, False, True, cfg_bybit)
    _, _, deliv_sol = compute_option_fee("SOL", 200.0, 10.0, 10.0, False, True, cfg_bybit)
    assert fee_d == 0.0
    assert deliv_btc == pytest.approx(15.0)
    assert deliv_sol == pytest.approx(0.4)

    # OptionsSimulator full trade + attribution + zero mark skipped quote + perp hedge
    t_en = "2025-01-01 08:00"
    t_mid = "2025-01-02 08:00"
    t_ex = "2025-01-03 08:00"
    iv = 0.60
    g0 = black76_greeks(100_000.0, 100_000.0, 2.0 / 365.25, iv, "C")

    structures = [
        {
            "structure_type": "call",
            "delta_hedge": True,
            "legs": [
                (
                    OptionOrder(
                        leg_id="c1",
                        underlying="BTC",
                        instrument_name="BTC-03JAN25-100000-C",
                        option_type="C",
                        side="short",
                        strike=100_000.0,
                        expiry_utc=t_ex,
                        qty=1.0,
                        entry_time=t_en,
                        entry_spot=100_000.0,
                        entry_mark_usd=g0.price_usd,
                        entry_iv=iv,
                        reason="atm_short_call",
                    ),
                    OptionExit(
                        leg_id="c1",
                        exit_time=t_ex,
                        exit_spot=98_000.0,  # expires OTM! Zero delivery fee!
                        is_expiry=True,
                        exit_reason="expired_otm",
                    ),
                )
            ],
            "mtm_path": [{"time": t_mid, "spot": 99_000.0, "ivs": {"c1": 0.58}}],
        },
        {
            "structure_type": "put",
            "legs": [
                (
                    OptionOrder(
                        leg_id="bad_quote",
                        underlying="SOL",
                        instrument_name="SOL-03JAN25-180-P",
                        option_type="P",
                        side="short",
                        strike=180.0,
                        expiry_utc=t_ex,
                        qty=1.0,
                        entry_time=t_en,
                        entry_spot=200.0,
                        entry_mark_usd=0.0,  # triggers skipped_quotes!
                    ),
                    OptionExit(leg_id="bad_quote", exit_time=t_ex, exit_spot=200.0, is_expiry=True),
                )
            ],
        },
    ]
    osim = OptionsSimulator(initial_capital=10_000.0, cost_config=cfg_bybit, fill_mode="mark", delta_hedge_threshold=0.1)
    ores = osim.simulate_trades(structures, underlying="BTC", timeframe="5m", strategy_id="test_opt")
    assert ores.status == "ok"
    assert len(ores.trades) == 1
    assert len(ores.skipped_quotes) == 1
    assert ores.trades[0].delivery_fee_usd == 0.0  # OTM expiry
    assert ores.trades[0].legs[0].settlement_currency == "BTC"
    assert len(ores.hourly_greeks) == 1
    # Sum of B76 attribution + residual matches option gross
    tr = ores.trades[0]
    assert ores.metrics.theta_pnl_usd != 0.0
    assert tr.delta_pnl_usd + tr.gamma_pnl_usd + tr.vega_pnl_usd + tr.theta_pnl_usd + tr.residual_pnl_usd == pytest.approx(
        tr.legs[0].gross_pnl_usd, abs=1e-2
    )


def test_spot_futures_cross_and_unavailable_stubs() -> None:
    df = _make_bars(
        [
            (100, 101, 99, 100, 0.0),
            (100, 101, 99, 100, 0.0),
            (100, 101, 99, 100, 0.0),
        ],
        step_hours=24,
    )
    ss = SpotSimulator(initial_capital=10_000.0, cost_config=CostConfig.preset("base"))
    sres = ss.run(df, [-1, -1, 0], symbol="BTCUSD", timeframe="1d")
    assert sres.status == "ok"
    assert sres.trades[0].borrow_usd > 0.0

    t0 = datetime(2025, 1, 1, 8, 0, tzinfo=timezone.utc)
    fut_df = pd.DataFrame(
        {
            "open_time": [t0, t0 + timedelta(days=5), t0 + timedelta(days=10)],
            "spot_price": [100_000.0, 101_000.0, 102_000.0],
            "future_price": [101_000.0, 101_500.0, 102_500.0],  # 1,000 basis converges at expiry!
        }
    )
    csim = CrossInstrumentSimulator(initial_capital=10_000.0, cost_config=CostConfig.preset("zero"))
    cres = csim.run_cash_and_carry(
        fut_df, underlying="BTC", expiry_utc=(t0 + timedelta(days=10)).isoformat()
    )
    assert cres.status == "ok"
    assert cres.metrics.net_profit_usd == pytest.approx(50.0, rel=1e-3)  # $5k/100k * $1k basis = +$50

    fsim = FuturesSimulator(initial_capital=10_000.0, cost_config=CostConfig.preset("zero"))
    fres = fsim.run(
        fut_df,
        [-1, -1, 0],
        DatedFutureContract(symbol="BTC-11JAN25", expiry_utc=(t0 + timedelta(days=10)).isoformat()),
    )
    assert fres.trades[0].exit_reason == "expiry_settlement"
    assert fres.trades[0].exit_price == pytest.approx(102_000.0)

    # NSE/US unavailable status + zero-trade clean handling
    assert NSE_US_UNAVAILABLE["nse_options"]["status"] == "not_available"
    empty_res = ss.run(df, [0, 0, 0])
    assert empty_res.status == "no_trades"
    assert empty_res.metrics.noise_flag is True
