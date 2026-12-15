import unittest
import numpy as np
import pandas as pd

from quant_studio.hmm_regime import (
    HMMConfig,
    attach_hmm_columns,
    run_full_history_hmm_for_hindsight_check,
    run_walk_forward_hmm,
)


def _make_synthetic_regime_df(n: int = 750, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    # Alternate low-vol, mid-vol, high-vol blocks
    b = n // 3
    vols = np.concatenate([
        np.full(b, 0.002),
        np.full(b, 0.008),
        np.full(n - 2 * b, 0.025),
    ])
    rets = rng.normal(0.0, vols)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    spread = np.abs(close) * vols * 1.5
    high = np.maximum(open_, close) + spread
    low = np.maximum(1e-3, np.minimum(open_, close) - spread)
    vol = rng.uniform(100, 1000, size=n) * (1 + vols * 50)
    return pd.DataFrame({
        "open_time": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    })


class TestHMMRegimeFilter(unittest.TestCase):
    def test_i_truncation_no_lookahead(self):
        df = _make_synthetic_regime_df(750)
        cfg = HMMConfig(train_window=200, test_window=100, refit_step=100, embargo_bars=5, min_train_size=120, n_inits=3, seed=42)
        full_res = run_walk_forward_hmm(df, cfg)
        for t in [200, 350, 500, 650]:
            trunc_res = run_walk_forward_hmm(df.iloc[: t + 1].copy(), cfg)
            self.assertEqual(
                int(trunc_res["regimes"][t]),
                int(full_res["regimes"][t]),
                f"HMM lookahead leakage at bar {t}",
            )

    def test_ii_no_fit_window_overlaps_test_window(self):
        df = _make_synthetic_regime_df(750)
        cfg = HMMConfig(train_window=200, test_window=100, refit_step=100, embargo_bars=5, min_train_size=120)
        res = run_walk_forward_hmm(df, cfg)
        self.assertGreater(len(res["fit_windows"]), 0)
        for fw in res["fit_windows"]:
            self.assertLessEqual(fw["train_end"] + cfg.embargo_bars, fw["test_start"])
            self.assertLess(fw["train_start"], fw["train_end"])

    def test_iii_relabeling_keeps_high_vol_state_consistent(self):
        df = _make_synthetic_regime_df(750)
        cfg = HMMConfig(train_window=250, test_window=150, refit_step=150, embargo_bars=5, min_train_size=120, n_inits=3, seed=42)
        res = run_walk_forward_hmm(df, cfg)
        for rep in res["stability_reports"]:
            if "emission_means" in rep:
                vols = [m[1] for m in rep["emission_means"]]
                self.assertEqual(vols, sorted(vols), f"States not ordered by vol: {vols}")
                self.assertEqual(int(np.argmax(vols)), cfg.n_states - 1)

    def test_iv_full_history_hindsight_comparison_runs(self):
        df = _make_synthetic_regime_df(400)
        cfg = HMMConfig(train_window=150, test_window=100, refit_step=100, embargo_bars=5, min_train_size=100)
        df_wf, _ = attach_hmm_columns(df, cfg)
        full_hist = run_full_history_hmm_for_hindsight_check(df, cfg)
        self.assertTrue(full_hist["available"])
        self.assertEqual(len(df_wf["regime"]), len(df))
        self.assertEqual(len(full_hist["regimes"]), len(df))


if __name__ == "__main__":
    unittest.main()
