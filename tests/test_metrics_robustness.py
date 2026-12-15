import unittest
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from dashboard.app import app
from quant_studio.metrics import compute_options_metrics, compute_perp_metrics
from quant_studio.perp_engine import run_perp_backtest
from quant_studio.robustness import (
    compute_deflated_sharpe,
    compute_is_oos_walk_forward,
    compute_monte_carlo,
    compute_random_entry_baseline,
    evaluate_verdict,
)


class TestMetricsAndRobustness(unittest.TestCase):
    def test_1_unified_result_schema_and_no_trades_flat_equity(self):
        client = TestClient(app)
        no_trade_code = (
            "import pandas as pd\n"
            "def signals(df, params):\n"
            "    f = pd.Series(False, index=df.index)\n"
            "    return {'long': f, 'short': f, 'exit': f}\n"
        )
        res = client.post(
            "/api/studio/run",
            json={
                "strategy_id": "test_no_trades",
                "asset_class": "perp",
                "symbol": "BTCUSDT",
                "timeframe": "4h",
                "split": "selection",
                "start_date": "2023-01-01",
                "end_date": "2023-02-01",
                "code": no_trade_code,
                "params": {},
                "hmm_enabled": False,
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        for k in ("status", "equity", "drawdown", "trades", "metrics", "robustness", "verdict", "warnings"):
            self.assertIn(k, body)
        self.assertEqual(body["status"], "no_trades")
        self.assertEqual(len(body["trades"]), 0)
        self.assertTrue(all(abs(float(e["equity"]) - 10000.0) < 1e-6 for e in body["equity"]))

    def test_2_perp_metrics_and_noise_flag(self):
        n = 200
        ts = pd.date_range("2023-01-01", periods=n, freq="5min", tz="UTC")
        closes = 100.0 + np.sin(np.linspace(0, 12, n)) * 5.0
        opens = np.concatenate([[closes[0]], closes[:-1]])
        df = pd.DataFrame({
            "open_time": ts, "open": opens, "high": np.maximum(opens, closes) + 0.5,
            "low": np.minimum(opens, closes) - 0.5, "close": closes, "volume": np.full(n, 100.0),
        })
        code = "def signals(df, params):\n    ma = df['close'].rolling(4).mean()\n    return {'long': df['close']>ma, 'short': df['close']<ma, 'exit': df['close']==ma}\n"
        bt = run_perp_backtest(code, df)
        m = compute_perp_metrics(bt["trades"], bt["equity"], df, timeframe="5m")
        self.assertTrue(m["noise_flag"])  # < 100 trades
        for key in ("cagr_pct", "sharpe", "sortino", "calmar", "ulcer_index", "expectancy_r", "pnl_ex_top5_usd", "var_95_pct", "cvar_95_pct", "skew", "kurtosis", "per_year_pnl"):
            self.assertIn(key, m)
        for card in m["cards"].values():
            self.assertIn("sample_size", card)
            self.assertIn("flag", card)

    def test_3_options_metrics_fields(self):
        trades = [
            {"trade_id": 1, "instrument_name": "BTC-27DEC24-100000-C", "side": "Short", "qty": 0.1, "net_pnl_usd": 45.0, "fees_usd": 1.5, "delivery_fee_usd": 0.0, "cap_hit": True, "margin_used_usd": 800.0, "exit_reason": "expiry_settlement", "entry_chain_snapshot": [{"instrument_name": "BTC-27DEC24-100000-C", "mark_iv": 0.65, "dte": 7.0, "delta": -0.25, "vega": 12.0, "theta": -4.0}]},
        ]
        eq = [{"time": 1, "equity": 10000.0}, {"time": 2, "equity": 10045.0}]
        om = compute_options_metrics(trades, eq)
        for key in ("bybit_trading_fees_usd", "delivery_fees_usd", "fee_cap_hit_rate_pct", "return_on_margin_pct", "pnl_attribution", "stress_grid", "by_structure", "by_tenor"):
            self.assertIn(key, om)
        self.assertTrue(om["noise_flag"])

    def test_4_robustness_suite_and_verdict(self):
        trades = [{"net_pnl_usd": 20.0 if i % 2 == 0 else -10.0, "bars_held": 4, "side": "Long", "entry_time": 1700000000 + i * 3600} for i in range(120)]
        df = pd.DataFrame({"close": np.linspace(100, 120, 600)})
        mc = compute_monte_carlo(trades, seed=42, n_iter=1000)
        self.assertEqual(len(mc["dd_histogram"]), 10)
        rand_b = compute_random_entry_baseline(trades, df, real_pf=2.0, n_sims=200, seed=42)
        self.assertEqual(rand_b["sims"], 200)
        dsr = compute_deflated_sharpe(sharpe=1.8, n_obs=600, variants_tried=5)
        self.assertIn("deflated_sharpe_prob", dsr)
        is_oos = compute_is_oos_walk_forward(trades)
        self.assertTrue(is_oos["passed"])
        verdict = evaluate_verdict(
            {"total_trades": 120, "profit_factor": 2.0, "max_drawdown_pct": 10.0},
            {"cost_stress_1x_vs_2x": {"pf_2x": 1.5, "passed": True}, "monte_carlo": mc, "random_entry_baseline": {"percentile": 99.0, "passed": True}, "is_oos_walk_forward": is_oos, "deflated_sharpe": dsr, "lookahead_test": {"passed": True}},
        )
        self.assertEqual(verdict["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
