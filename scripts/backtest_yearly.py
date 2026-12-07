"""Run independent calendar-year backtests ($10,000 starting capital per year).

Tests each coin across every available year (2019..2026 YTD) in both:
- Mode A: TradingView 1h Bar-Close Backtest
- Mode B: Live 1m Tick-by-Tick Simulation
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_force_index import (  # noqa: E402
    SYMBOLS,
    compute_indicators_and_signals,
    flatten_report,
    run_mode_a_tv_1h,
    run_mode_b_live_1m,
)


def main() -> int:
    data_dir = Path("data/binance")
    out_dir = Path("backtests/force_index_1h/yearly")
    out_dir.mkdir(parents=True, exist_ok=True)

    tv_rows: list[dict] = []
    live_rows: list[dict] = []

    t0 = time.time()
    for sym in SYMBOLS:
        df_1h = pq.read_table(data_dir / sym / f"{sym}_1h.parquet").to_pandas()
        df_1m = pq.read_table(
            data_dir / sym / f"{sym}_1m.parquet",
            columns=["open_time", "open", "high", "low"],
        ).to_pandas()

        ind = compute_indicators_and_signals(
            df_1h["open"].to_numpy(dtype=np.float64),
            df_1h["high"].to_numpy(dtype=np.float64),
            df_1h["low"].to_numpy(dtype=np.float64),
            df_1h["close"].to_numpy(dtype=np.float64),
            df_1h["volume"].to_numpy(dtype=np.float64),
        )

        years = df_1h["open_time"].dt.year.to_numpy()
        unique_years = sorted(int(y) for y in np.unique(years))

        for yr in unique_years:
            idx = np.flatnonzero(years == yr)
            start_idx = int(idx[0])
            end_idx = int(idx[-1]) + 1

            res_a = run_mode_a_tv_1h(
                sym, df_1h, ind, active_start_idx=start_idx, active_end_idx=end_idx
            )
            res_b = run_mode_b_live_1m(
                sym, df_1h, ind, df_1m, active_start_idx=start_idx, active_end_idx=end_idx
            )

            row_a = flatten_report(res_a)
            row_a["year"] = yr
            tv_rows.append(row_a)

            row_b = flatten_report(res_b)
            row_b["year"] = yr
            live_rows.append(row_b)

        print(f"[{sym:8s}] Completed {len(unique_years)} years ({unique_years[0]}..{unique_years[-1]})", flush=True)

    df_tv = pd.DataFrame(tv_rows)
    df_live = pd.DataFrame(live_rows)

    df_tv.to_csv(out_dir / "yearly_tv_1h.csv", index=False)
    df_live.to_csv(out_dir / "yearly_live_1m.csv", index=False)

    # Build year-by-year aggregate summary across active coins each year
    agg_records = []
    for mode_label, df_m in [("TV 1h", df_tv), ("Live 1m", df_live)]:
        for yr, grp in df_m.groupby("year"):
            gp = float(grp["gross_profit"].sum())
            gl = float(grp["gross_loss"].sum())
            net = float(grp["net_profit"].sum())
            trades = int(grp["total_trades"].sum())
            wins = int(grp["wins"].sum())
            pf = round(gp / abs(gl), 3) if gl < 0 else (999.0 if gp > 0 else 0.0)
            wr = round(100.0 * wins / trades, 2) if trades else 0.0
            agg_records.append(
                {
                    "mode": mode_label,
                    "year": int(yr),
                    "coins_active": len(grp),
                    "capital_allocated": len(grp) * 10_000,
                    "net_profit": round(net, 2),
                    "net_profit_pct": round(100.0 * net / (len(grp) * 10_000), 2),
                    "gross_profit": round(gp, 2),
                    "gross_loss": round(gl, 2),
                    "profit_factor": pf,
                    "trades": trades,
                    "wins": wins,
                    "win_rate_pct": wr,
                    "avg_max_dd_intra_pct": round(float(grp["max_dd_intra_pct"].mean()), 2),
                    "worst_coin_dd_intra_pct": round(float(grp["max_dd_intra_pct"].min()), 2),
                    "profitable_coins": int((grp["net_profit"] > 0).sum()),
                    "best_coin": grp.loc[grp["net_profit_pct"].idxmax(), "symbol"],
                    "best_coin_pct": round(float(grp["net_profit_pct"].max()), 2),
                    "worst_coin": grp.loc[grp["net_profit_pct"].idxmin(), "symbol"],
                    "worst_coin_pct": round(float(grp["net_profit_pct"].min()), 2),
                    "commission_paid": round(float(grp["commission_paid"].sum()), 2),
                }
            )

    df_agg = pd.DataFrame(agg_records).sort_values(["mode", "year"])
    df_agg.to_csv(out_dir / "yearly_aggregate_summary.csv", index=False)
    (out_dir / "yearly_results.json").write_text(
        json.dumps({"tv_1h": tv_rows, "live_1m": live_rows, "aggregate": agg_records}, indent=2),
        encoding="utf-8",
    )

    print("\n=== AGGREGATE YEAR-BY-YEAR SUMMARY ===")
    print(df_agg.to_string(index=False))
    print(f"\nDone in {time.time()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
