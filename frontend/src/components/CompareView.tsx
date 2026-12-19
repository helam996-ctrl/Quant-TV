import { useEffect, useState } from "react";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";
import RegimeMatrixPanel from "./RegimeMatrixPanel";

interface ScenarioItem {
  scenario: string;
  run_id: string;
  metrics: {
    net_profit_usd: number;
    net_profit_pct: number;
    profit_factor: number;
    max_drawdown_pct: number;
    sharpe: number;
    total_fees_usd: number;
    total_slippage_usd: number;
    trades_count: number;
  };
}

interface EdgeLabData {
  ablation: {
    component: string;
    state: string;
    trades_count: number;
    profit_factor: number;
    sharpe: number;
    net_profit_usd: number;
    delta_pf: number;
    delta_sharpe: number;
    flag: string;
  }[];
  sensitivity: {
    rows: { param: string; value: number; is_default: boolean; trades_count: number; profit_factor: number; sharpe: number; net_profit_usd: number }[];
    plateau_ratio: number;
  };
  regimes: { regime: string; trades: number; win_rate_pct: number; profit_factor: number; net_pnl_usd: number; noise_flag: boolean }[];
  loss_causes: { cause: string; count: number; net_pnl_usd: number }[];
  deflated_sharpe: {
    observed_sharpe: number;
    n_trials_persistent: number;
    expected_max_null_sharpe: number;
    dsr_probability: number;
    passed: boolean;
  };
  trial_registry: { total_trials: number; active_strategies: number; deleted_strategies: number };
}

const COMPARE_ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "NEARUSDT"];
const COMPARE_TFS = ["5m", "15m", "30m", "45m", "1h", "2h", "4h"];

export default function CompareView({ strategyId = "" }: { strategyId?: string }) {
  const [asset, setAsset] = useState("BTCUSDT");
  const [timeframe, setTimeframe] = useState("15m");
  const [items, setItems] = useState<ScenarioItem[]>([]);
  const [edge, setEdge] = useState<EdgeLabData | null>(null);

  useEffect(() => {
    if (!strategyId) return;
    fetch("/api/v1/research/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy_id: strategyId, asset, timeframe, presets: ["zero", "base", "stress_2x", "bybit"] }),
    })
      .then((r) => r.json())
      .then((d) => setItems(Array.isArray(d.scenarios) ? d.scenarios : []));

    fetch(`/api/v1/research/edge-lab?strategy_id=${encodeURIComponent(strategyId)}&asset=${asset}&timeframe=${timeframe}`)
      .then((r) => r.json())
      .then((d) => setEdge(d));
  }, [strategyId, asset, timeframe]);

  if (!strategyId) {
    return (
      <div className="tv-card" data-testid="compare-scenarios-view">
        <strong style={{ fontSize: 13, display: "block", marginBottom: 6 }}>Edge Lab &amp; Cost Scenario Comparison</strong>
        <div className="muted">No active strategies registered yet.</div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="compare-scenarios-view">
      {/* Deflated Sharpe & Persistent Trial Registry Summary */}
      {edge && (
        <div className="tv-card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }} data-testid="deflated-sharpe-card">
          <div>
            <strong style={{ fontSize: 13 }}>Edge Discovery Lab &amp; Multiple-Testing Penalty ({strategyId})</strong>
            <div className="muted mono" style={{ fontSize: 11, marginTop: 2 }}>
              Persistent Trial Registry N = {edge.deflated_sharpe.n_trials_persistent} (Active: {edge.trial_registry.active_strategies}, Deleted: {edge.trial_registry.deleted_strategies}) | Null Max SR: {edge.deflated_sharpe.expected_max_null_sharpe.toFixed(3)}
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <select className="tv-input mono" value={asset} onChange={(e) => setAsset(e.target.value)} data-testid="compare-asset-select">
              {COMPARE_ASSETS.map((a) => <option key={a} value={a}>{a}</option>)}
            </select>
            <select className="tv-input mono" value={timeframe} onChange={(e) => setTimeframe(e.target.value)} data-testid="compare-tf-select">
              {COMPARE_TFS.map((tf) => <option key={tf} value={tf}>{tf}</option>)}
            </select>
            <span className="tv-pill blue mono">Obs SR: {edge.deflated_sharpe.observed_sharpe.toFixed(3)}</span>
            <span className={`tv-pill mono ${edge.deflated_sharpe.passed ? "green" : "red"}`} data-testid="dsr-probability-badge">
              DSR Prob: {(edge.deflated_sharpe.dsr_probability * 100).toFixed(1)}%
            </span>
          </div>
        </div>
      )}

      {/* Component Ablation */}
      {edge && (
        <div className="tv-card" data-testid="edge-lab-ablation-table">
          <strong style={{ fontSize: 12, display: "block", marginBottom: 8 }}>
            Component &amp; Filter Ablation (Flags trade-count cutters with &lt; +0.05 PF improvement)
          </strong>
          <table className="tv-table">
            <thead>
              <tr>
                <th>COMPONENT</th>
                <th>STATE</th>
                <th className="num">TRADES</th>
                <th className="num">PF</th>
                <th className="num">Δ PF</th>
                <th className="num">SHARPE</th>
                <th className="num">Δ SHARPE</th>
                <th className="num">NET P&amp;L</th>
                <th>DIAGNOSIS</th>
              </tr>
            </thead>
            <tbody>
              {edge.ablation.map((a) => (
                <tr key={`${a.component}_${a.state}`} data-testid={`ablation-row-${a.component}`}>
                  <td className="mono">{a.component}</td>
                  <td><span className="tv-pill grey mono">{a.state}</span></td>
                  <td className="num">{a.trades_count}</td>
                  <td className="num">{a.profit_factor.toFixed(3)}</td>
                  <td className={`num ${a.delta_pf >= 0 ? "pos" : "neg"}`}>{a.delta_pf >= 0 ? `+${a.delta_pf.toFixed(3)}` : a.delta_pf.toFixed(3)}</td>
                  <td className="num">{a.sharpe.toFixed(3)}</td>
                  <td className={`num ${a.delta_sharpe >= 0 ? "pos" : "neg"}`}>{a.delta_sharpe >= 0 ? `+${a.delta_sharpe.toFixed(3)}` : a.delta_sharpe.toFixed(3)}</td>
                  <td className={`num ${a.net_profit_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(a.net_profit_usd)}</td>
                  <td>
                    <span className={`tv-pill mono ${a.flag === "CONTRIBUTES_EDGE" ? "green" : a.flag === "FILTER_COUNT_CUTTER" ? "amber" : "grey"}`}>
                      {a.flag}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Parameter Sensitivity + Regime & Loss-Cause Breakdown */}
      {edge && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <div className="tv-card" data-testid="edge-lab-sensitivity-table">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <strong style={{ fontSize: 12 }}>Parameter Sensitivity (±30%)</strong>
              <span className={`tv-pill mono ${edge.sensitivity.plateau_ratio >= 0.6 ? "green" : "amber"}`}>
                Plateau Score: {(edge.sensitivity.plateau_ratio * 100).toFixed(0)}%
              </span>
            </div>
            <table className="tv-table">
              <thead>
                <tr><th>PARAM</th><th className="num">VALUE</th><th className="num">TRADES</th><th className="num">PF</th><th className="num">NET P&amp;L</th></tr>
              </thead>
              <tbody>
                {edge.sensitivity.rows.map((r) => (
                  <tr key={String(r.value)}>
                    <td className="mono">{r.param}{r.is_default ? " *" : ""}</td>
                    <td className="num">{r.value}</td>
                    <td className="num">{r.trades_count}</td>
                    <td className={`num ${r.profit_factor >= 1 ? "pos" : "neg"}`}>{r.profit_factor.toFixed(3)}</td>
                    <td className={`num ${r.net_profit_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(r.net_profit_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="tv-card" data-testid="edge-lab-loss-causes-table">
            <strong style={{ fontSize: 12, display: "block", marginBottom: 8 }}>Regime &amp; Rule-Based Loss-Cause Analytics</strong>
            <table className="tv-table">
              <thead>
                <tr><th>REGIME / CAUSE</th><th className="num">COUNT</th><th className="num">NET / IMPACT</th></tr>
              </thead>
              <tbody>
                {edge.loss_causes.map((lc) => (
                  <tr key={lc.cause}>
                    <td><span className="tv-pill amber mono">{lc.cause}</span></td>
                    <td className="num">{lc.count}</td>
                    <td className={`num ${lc.net_pnl_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(lc.net_pnl_usd)}</td>
                  </tr>
                ))}
                {edge.regimes.map((rg) => (
                  <tr key={rg.regime}>
                    <td className="mono">{rg.regime} {rg.noise_flag ? "(<100t)" : ""}</td>
                    <td className="num">{rg.trades} (PF {rg.profit_factor.toFixed(2)})</td>
                    <td className={`num ${rg.net_pnl_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(rg.net_pnl_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Side-by-Side 4-Scenario Cost Sensitivity */}
      <div className="tv-card">
        <strong style={{ fontSize: 12, display: "block", marginBottom: 8 }}>Side-by-Side 4-Scenario Cost Sensitivity ({strategyId} {asset} {timeframe})</strong>
        <table className="tv-table">
          <thead>
            <tr>
              <th>SCENARIO</th>
              <th className="num">TRADES</th>
              <th className="num">PROFIT FACTOR</th>
              <th className="num">NET P&amp;L</th>
              <th className="num">RET %</th>
              <th className="num">MAX DD</th>
              <th className="num">SHARPE</th>
              <th className="num">FEES + SLIP</th>
            </tr>
          </thead>
          <tbody>
            {items.map((it) => (
              <tr key={it.scenario} data-testid={`compare-row-${it.scenario}`}>
                <td><span className="tv-pill blue mono">{it.scenario.toUpperCase()}</span></td>
                <td className="num">{it.metrics.trades_count}</td>
                <td className={`num ${it.metrics.profit_factor >= 1 ? "pos" : "neg"}`}>{it.metrics.profit_factor.toFixed(3)}</td>
                <td className={`num ${it.metrics.net_profit_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(it.metrics.net_profit_usd)}</td>
                <td className={`num ${it.metrics.net_profit_pct >= 0 ? "pos" : "neg"}`}>{fmtSignedPct(it.metrics.net_profit_pct)}</td>
                <td className="num neg">{fmtSignedPct(it.metrics.max_drawdown_pct)}</td>
                <td className="num">{it.metrics.sharpe.toFixed(2)}</td>
                <td className="num neg">{fmtSignedUsd(-(it.metrics.total_fees_usd + it.metrics.total_slippage_usd))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {/* Directional Market Regime Matrix (config/regimes.yaml, 1m->4h x 15 regimes) */}
      <RegimeMatrixPanel strategyId={strategyId} />
    </div>
  );
}
