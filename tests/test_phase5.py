"""Phase 5 backend tests: options simulator run + 7-tab inspector endpoints via temporary fixture."""

from __future__ import annotations

from datetime import timezone

import pandas as pd
from fastapi.testclient import TestClient

from quant_sdk import Strategy
from quanttv_app.data.store import get_conn
from quanttv_app.engines.costs import CostConfig
from quanttv_app.engines.metrics import EngineRunResult
from quanttv_app.engines.options import OptionExit, OptionOrder, OptionsSimulator
from quanttv_app.engines.options_data import (
    format_deribit_instrument,
    load_options_spot_series,
    next_expiry_at_0800,
    price_option_causal,
    round_strike,
    utc_str,
)
from quanttv_app.main import app
from quanttv_app.runner.worker import _REGISTRY, register_strategy


class _TempOptStraddle(Strategy):
    strategy_id = "_temp_opt_straddle"
    name = "Temp Options Straddle"
    group_id = "options_strategies"
    asset_class = "options"

    def run_custom_simulation(
        self,
        asset: str,
        timeframe: str = "1h",  # noqa: ARG002
        cost_config: CostConfig | None = None,
        seed: int = 42,  # noqa: ARG002
        initial_capital: float = 10_000.0,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> EngineRunResult:
        u = asset.upper().replace("-OPTIONS", "").replace("USDT", "")
        df = load_options_spot_series(
            u, timeframe="1h", start_date=start_date or "2025-01-01", end_date=end_date or "2025-02-01"
        )
        df = df.copy()
        df["d"] = df["open_time"].dt.strftime("%Y-%m-%d")
        structs = []
        for d, grp in df.groupby("d", sort=True):
            if len(grp) < 12:
                continue
            r0, r1 = grp.iloc[0], grp.iloc[-1]
            t0 = pd.Timestamp(r0["open_time"]).to_pydatetime().replace(tzinfo=timezone.utc)
            t1 = pd.Timestamp(r1["open_time"]).to_pydatetime().replace(tzinfo=timezone.utc)
            s0, s1 = float(r0["close"]), float(r1["close"])
            k = round_strike(u, s0)
            exp = next_expiry_at_0800(t0, 12.0)
            epx, src, eiv = price_option_causal(u, s0, k, t0, exp, float(r0["iv"]), "C")
            xpx, _, xiv = price_option_causal(u, s1, k, t1, exp, float(r1["iv"]), "C")
            lid = f"{d}_C"
            structs.append(
                {
                    "structure_type": "call",
                    "legs": [
                        (
                            OptionOrder(
                                leg_id=lid,
                                underlying=u,
                                instrument_name=format_deribit_instrument(u, exp, k, "C"),
                                option_type="C",
                                side="short",
                                strike=k,
                                expiry_utc=utc_str(exp),
                                qty=1.0,
                                entry_time=utc_str(t0),
                                entry_spot=s0,
                                entry_mark_usd=epx,
                                entry_iv=eiv,
                                source_flag=src,
                            ),
                            OptionExit(leg_id=lid, exit_time=utc_str(t1), exit_spot=s1, exit_mark_usd=xpx, exit_iv=xiv),
                        )
                    ],
                    "mtm_path": [{"time": utc_str(t0), "spot": s0, "ivs": {lid: eiv}}],
                }
            )
        sim = OptionsSimulator(
            initial_capital=initial_capital,
            cost_config=cost_config or CostConfig.preset("deribit"),
        )
        return sim.simulate_trades(
            structs, underlying=u, timeframe="1h", strategy_id=self.strategy_id
        )


def test_options_run_and_7tab_inspector_endpoints() -> None:
    client = TestClient(app)
    register_strategy(_TempOptStraddle, sync_db=False)
    try:
        res_st = client.get("/api/v1/options/run?strategy_id=_temp_opt_straddle&underlying=ETH-OPTIONS&timeframe=1h")
        assert res_st.status_code == 200
        st_json = res_st.json()
        assert st_json["status"] == "ok"
        assert st_json["metrics"]["trades_count"] >= 20
        run_id = st_json["run_id"]
        assert run_id is not None

        gr = client.get(f"/api/v1/runs/{run_id}/greeks")
        assert gr.status_code == 200
        assert len(gr.json()) > 0

        insp = client.get(f"/api/v1/runs/{run_id}/trade/1/inspector")
        assert insp.status_code == 200
        insp_data = insp.json()
        assert len(insp_data["legs"]) >= 1
        assert len(insp_data["waterfall"]) == 10
        assert "entry_chain" in insp_data["chains"]
    finally:
        _REGISTRY.pop("_temp_opt_straddle", None)
        conn = get_conn()
        try:
            conn.execute("DELETE FROM strategies WHERE id = '_temp_opt_straddle'")
            conn.commit()
        finally:
            conn.close()
