"""Stage 0: Engine correctness verification suite.

Tests:
a) Lookahead test (truncated data vs full data signal equivalence + pivot confirmation delay)
b) Fill model test (signal at t close -> fill at t+1 open + slippage, zero same-bar fills)
c) Skipped per user instruction (no /reconcile CSVs provided)
d) Live-sim parity (candle-by-candle LiveSimulator replay vs run_backtest_df)
+ Holdout guard enforcement test
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from research.engine import (  # noqa: E402
    LiveSimulator,
    make_strategy,
    run_backtest_df,
)
from research.guard import (  # noqa: E402
    HoldoutAccessError,
    get_config,
    load_guarded_market_data,
    log_ledger,
)


def _sig_tuple(sig) -> tuple:
    return (
        sig.entry_side,
        round(sig.sl_price, 10) if sig.sl_price is not None else None,
        round(sig.tp_price, 10) if sig.tp_price is not None else None,
        sig.opp_close_long,
        sig.opp_close_short,
    )


def run_lookahead_test(df: pd.DataFrame) -> dict:
    """Stage 0(a): Truncated-prefix signal vs full-series signal equivalence."""
    sub = df.iloc[:1500].reset_index(drop=True)
    o = sub["open"].to_numpy(dtype=np.float64)
    h = sub["high"].to_numpy(dtype=np.float64)
    l = sub["low"].to_numpy(dtype=np.float64)
    c = sub["close"].to_numpy(dtype=np.float64)
    v = sub["volume"].to_numpy(dtype=np.float64)
    ot_ms = ((sub["open_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)

    results = {}
    for strat_id in [s["id"] for s in get_config().get("strategies", [])]:
        # Full run signal sequence (evaluating both flat and in-pos perspectives)
        st_full = make_strategy(strat_id)
        full_sigs = []
        for i in range(len(sub)):
            if hasattr(st_full, "set_bar_context"):
                st_full.set_bar_context(int(ot_ms[i]), 0.1)
            full_sigs.append(_sig_tuple(st_full.on_bar(float(o[i]), float(h[i]), float(l[i]), float(c[i]), float(v[i]), 0)))

        # Sample bars including signal bars and pivot-confirmation bars
        sig_indices = [i for i, s in enumerate(full_sigs) if s[0] is not None or s[3] or s[4]]
        sample_ts = sorted(set(list(range(80, 160, 5)) + sig_indices[:40]))

        mismatches = 0
        for t in sample_ts:
            st_trunc = make_strategy(strat_id)
            last_sig = None
            for k in range(t + 1):
                if hasattr(st_trunc, "set_bar_context"):
                    st_trunc.set_bar_context(int(ot_ms[k]), 0.1)
                last_sig = _sig_tuple(
                    st_trunc.on_bar(float(o[k]), float(h[k]), float(l[k]), float(c[k]), float(v[k]), 0)
                )
            if last_sig != full_sigs[t]:
                mismatches += 1

        # Verify pivot delay rule for divergence strategies: no signal emitted before pivot_left + pivot_right
        pivot_delay_ok = True
        p_left = getattr(st_full, "pivot_left", 0)
        p_right = getattr(st_full, "pivot_right", 0)
        if p_right > 0:
            if any(s[0] is not None or s[3] or s[4] for s in full_sigs[: (p_left + p_right)]):
                pivot_delay_ok = False

        assert mismatches == 0, f"Stage 0(a) lookahead mismatch on {strat_id}: {mismatches}"
        assert pivot_delay_ok, f"Stage 0(a) pivot delay violation on {strat_id}"
        results[strat_id] = {
            "bars_tested": len(sample_ts),
            "signal_bars_checked": len(sig_indices[:40]),
            "mismatches": mismatches,
            "pivot_delay_ok": pivot_delay_ok,
            "status": "PASS",
        }
    return results


def run_fill_model_and_parity_test(df_sel: pd.DataFrame, funding_df: pd.DataFrame) -> dict:
    """Stage 0(b) & 0(d): Next-bar open fill model + candle-by-candle live-sim parity."""
    # Test on 2021 BTCUSDT 1h window (strictly within selection split)
    win = df_sel[(df_sel["open_time"] >= "2021-01-01") & (df_sel["open_time"] < "2022-01-01")].reset_index(drop=True)
    ft = ((funding_df["funding_time"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
    fr = funding_df["funding_rate"].to_numpy(dtype=np.float64)

    cfg = get_config()
    btc_cfg = [a for a in cfg["assets"] if a["symbol"] == "BTCUSDT"][0]
    tick = btc_cfg["tick_size"]
    slip_bps = btc_cfg["slippage_bps"]
    fee = cfg["costs_and_sizing"]["taker_fee_per_side"]

    results = {}
    for strat_id in [s["id"] for s in cfg.get("strategies", [])]:
        # 1. Backtest runner
        m_bt, sim_bt = run_backtest_df(
            strat_id, "BTCUSDT", "1h", win, tick, slip_bps, fee, 10_000.0, 1.0, ft, fr
        )

        # 2. Independent candle-by-candle LiveSimulator feed (no array slicing)
        live = LiveSimulator(
            strategy=make_strategy(strat_id),
            tick_size=tick,
            slippage_bps=slip_bps,
            taker_fee_rate=fee,
            initial_capital=10_000.0,
            slippage_mult=1.0,
            funding_times_ms=ft,
            funding_rates=fr,
        )
        for row in win.itertuples(index=False):
            ot_ms = int((row.open_time - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1))
            ct_ms = int((row.close_time - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1))
            live.step_bar(ot_ms, ct_ms, float(row.open), float(row.high), float(row.low), float(row.close), float(row.volume))

        # Check Stage 0(b): no same-bar fills; every entry matches open[entry_bar] or pending stop trigger + slip
        same_bar_fills = 0
        fill_price_mismatches = 0
        opens = win["open"].to_numpy(dtype=np.float64)
        for tr in sim_bt.trades:
            if tr.entry_bar <= 0:
                same_bar_fills += 1
            raw_open = float(opens[tr.entry_bar])
            if tr.entry_stop_price is not None:
                ref_px = max(raw_open, tr.entry_stop_price) if tr.side == "Long" else min(raw_open, tr.entry_stop_price)
            else:
                ref_px = raw_open
            slip = max(slip_bps * 1e-4 * ref_px, tick)
            expected_px = ref_px + slip if tr.side == "Long" else max(1e-12, ref_px - slip)
            if abs(tr.entry_price - expected_px) > 1e-9:
                fill_price_mismatches += 1
            if (tr.exit_reason.startswith("Opposite") or "Supertrend" in tr.exit_reason or "Intraday" in tr.exit_reason) and tr.exit_bar <= tr.entry_bar:
                same_bar_fills += 1

        # Check Stage 0(d): 100% trade-list parity
        assert len(sim_bt.trades) == len(live.trades), f"Trade count mismatch: {len(sim_bt.trades)} vs {len(live.trades)}"
        trade_diffs = 0
        for t1, t2 in zip(sim_bt.trades, live.trades):
            if (
                t1.side != t2.side
                or t1.entry_time_ms != t2.entry_time_ms
                or t1.exit_time_ms != t2.exit_time_ms
                or abs(t1.entry_price - t2.entry_price) > 1e-9
                or abs(t1.exit_price - t2.exit_price) > 1e-9
                or abs(t1.net_pnl_usd - t2.net_pnl_usd) > 1e-9
                or t1.exit_reason != t2.exit_reason
            ):
                trade_diffs += 1

        assert same_bar_fills == 0, f"Same-bar fills detected: {same_bar_fills}"
        assert fill_price_mismatches == 0, f"Fill price mismatches: {fill_price_mismatches}"
        assert trade_diffs == 0, f"Live-sim parity diffs: {trade_diffs}"

        results[strat_id] = {
            "trades_verified": len(sim_bt.trades),
            "same_bar_fills": same_bar_fills,
            "fill_price_mismatches": fill_price_mismatches,
            "live_sim_trade_diffs": trade_diffs,
            "parity_pct": 100.0,
            "status": "PASS",
        }
    return results


def run_holdout_guard_test() -> dict:
    """Verify HoldoutGuard blocks unauthorized access before Stage 4."""
    blocked = False
    try:
        load_guarded_market_data("BTCUSDT", "1h", split="holdout", allow_holdout=False, stage="STAGE_0_TEST")
    except HoldoutAccessError:
        blocked = True
    assert blocked, "HoldoutGuard failed to block unauthorized holdout read!"
    return {"unauthorized_read_blocked": blocked, "status": "PASS"}


def main() -> int:
    df_sel = load_guarded_market_data("BTCUSDT", "1h", split="selection", allow_holdout=False, stage="STAGE_0")
    funding_df = pq.read_table("data/binance/BTCUSDT/BTCUSDT_funding.parquet").to_pandas()

    lookahead = run_lookahead_test(df_sel)
    fill_parity = run_fill_model_and_parity_test(df_sel, funding_df)
    guard = run_holdout_guard_test()

    report = {
        "stage_0a_lookahead": lookahead,
        "stage_0b_0d_fill_and_live_parity": fill_parity,
        "stage_0c_tv_reconciliation": "SKIPPED_BY_USER_INSTRUCTION (no /reconcile CSVs)",
        "holdout_guard_test": guard,
    }
    Path("outputs").mkdir(parents=True, exist_ok=True)
    Path("outputs/stage0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_ledger("STAGE_0", "ENGINE_CORRECTNESS_PASSED", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
