import { useEffect, useState } from "react";
import { Lock, Unlock } from "lucide-react";
import { fmtSignedUsd } from "../utils/format";
import RegimeMatrixPanel from "./RegimeMatrixPanel";

interface GateRow {
  gate: string;
  title: string;
  value: string;
  passed: boolean;
  status: string;
}

interface FunnelCell {
  asset: string;
  timeframe: string;
  trades_count: number;
  profit_factor: number;
  stress_pf: number;
  net_profit_usd: number;
  max_drawdown_pct: number;
  ex_top5_pnl_usd: number;
  status: "PASS" | "FAIL" | "INCONCLUSIVE" | "FRAGILE";
  run_id: string | null;
}

interface FunnelData {
  strategy_id: string;
  scaling_mode: string;
  verdict: string;
  works_on: string[];
  reason_codes: string[];
  gates: GateRow[];
  cells: FunnelCell[];
  monte_carlo: {
    n_sims: number;
    p5_return_pct: number;
    p95_max_dd_pct: number;
    ruin_prob_pct: number;
    dd_histogram: { bin: string; count: number }[];
  };
  random_baseline: { n_sims: number; percentile: number; median_pf: number; p95_pf: number; passed: boolean };
  selection_window: string;
}

export default function ResearchFunnelView({ strategyId: initStrat = "" }: { strategyId?: string }) {
  const [strategyId, setStrategyId] = useState(initStrat);
  const [strategies, setStrategies] = useState<{ id: string; name: string }[]>([]);
  const [scalingMode, setScalingMode] = useState<"bar_count" | "clock_scaled">("bar_count");
  const [data, setData] = useState<FunnelData | null>(null);
  const [holdout, setHoldout] = useState<{ unlocked: boolean; unlocked_at_utc: string | null; frozen_code_hash: string | null } | null>(null);
  const [holdoutRes, setHoldoutRes] = useState<{ window: string; result: { metrics: { profit_factor: number; net_profit_usd: number; trades_count: number } } } | null>(null);
  const [tvCsv, setTvCsv] = useState("");
  const [tvParity, setTvParity] = useState<{ match_pct: number; status: string; matched: number; engine_count: number } | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch("/api/v1/strategies")
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d)) {
          setStrategies(d);
          if (d.length > 0 && (!strategyId || !d.some((s: { id: string }) => s.id === strategyId))) {
            setStrategyId(d[0].id);
          } else if (d.length === 0) {
            setStrategyId("");
          }
        }
      })
      .catch(() => {});
  }, [strategyId]);

  useEffect(() => {
    if (!strategyId) return;
    setLoading(true);
    Promise.all([
      fetch(`/api/v1/research/funnel?strategy_id=${encodeURIComponent(strategyId)}&scaling_mode=${scalingMode}`).then((r) => r.json()),
      fetch(`/api/v1/research/holdout-status?strategy_id=${encodeURIComponent(strategyId)}`).then((r) => r.json()),
    ])
      .then(([f, h]) => {
        setData(f);
        setHoldout(h);
      })
      .finally(() => setLoading(false));
  }, [strategyId, scalingMode]);

  const handleUnlockHoldout = () => {
    fetch("/api/v1/research/holdout-unlock", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy_id: strategyId, asset: "BTCUSDT", timeframe: "4h", note: "Stage 4 holdout" }),
    })
      .then((r) => r.json())
      .then((d) => {
        setHoldout(d.holdout_status);
        setHoldoutRes(d);
      });
  };

  const handleTvParity = () => {
    const firstRunId = data?.cells.find((c) => c.run_id)?.run_id;
    if (!firstRunId || !tvCsv.trim()) return;
    fetch("/api/v1/research/tv-parity", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: firstRunId, csv_text: tvCsv }),
    })
      .then((r) => r.json())
      .then((d) => setTvParity(d));
  };

  if (!strategyId || strategies.length === 0) {
    return (
      <div className="tv-card" data-testid="research-funnel-view">
        <strong style={{ fontSize: 13, display: "block", marginBottom: 6 }}>Research Funnel v2</strong>
        <div className="muted">No active strategies registered yet. Add a strategy in Options or Perp Strategies to run Funnel v2 gates (G1–G7).</div>
      </div>
    );
  }

  const assets = Array.from(new Set((data?.cells ?? []).map((c) => c.asset)));
  const tfs = Array.from(new Set((data?.cells ?? []).map((c) => c.timeframe)));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="research-funnel-view">
      <div className="tv-card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <strong style={{ fontSize: 13 }}>Research Funnel v2</strong>
          <select
            className="tv-input"
            data-testid="funnel-strategy-select"
            value={strategyId}
            onChange={(e) => setStrategyId(e.target.value)}
          >
            {strategies.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
          <span className={`tv-pill mono ${data?.verdict === "PASS" ? "green" : data?.verdict === "CONDITIONAL" ? "amber" : "red"}`} data-testid="funnel-verdict-badge">
            {loading ? "EVALUATING..." : data?.verdict ?? "—"}
          </span>
          {(data?.works_on ?? []).slice(0, 3).map((w) => (
            <span key={w} className="tv-pill blue mono" data-testid="funnel-works-on-chip">WORKS ON: {w}</span>
          ))}
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            type="button"
            data-testid="btn-scaling-bar-count"
            className={`tv-subtab ${scalingMode === "bar_count" ? "active" : ""}`}
            onClick={() => setScalingMode("bar_count")}
          >
            bar_count
          </button>
          <button
            type="button"
            data-testid="btn-scaling-clock"
            className={`tv-subtab ${scalingMode === "clock_scaled" ? "active" : ""}`}
            onClick={() => setScalingMode("clock_scaled")}
          >
            clock_scaled
          </button>
        </div>
      </div>

      {/* G1..G7 Gate Cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 8 }}>
        {(data?.gates ?? []).map((g) => (
          <div key={g.gate} className="tv-card" data-testid={`funnel-gate-${g.gate}`}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
              <strong className="mono">{g.gate}</strong>
              <span className={`tv-pill mono ${g.status === "PASS" ? "green" : g.status === "INCONCLUSIVE" || g.status === "FRAGILE" ? "amber" : "red"}`}>
                {g.status}
              </span>
            </div>
            <div style={{ fontSize: 11 }}>{g.title}</div>
            <div className="mono muted" style={{ fontSize: 11, marginTop: 4 }}>{g.value}</div>
          </div>
        ))}
      </div>

      {/* Cell Matrix (Asset x Timeframe) - zero averaging across timeframes */}
      <div className="tv-card" data-testid="funnel-cell-heatmap">
        <strong style={{ fontSize: 12, display: "block", marginBottom: 8 }}>
          (Asset × Timeframe) Cell Matrix — {data?.selection_window} ({scalingMode})
        </strong>
        <table className="tv-table">
          <thead>
            <tr>
              <th>ASSET</th>
              {tfs.map((tf) => <th key={tf} className="num">{tf}</th>)}
            </tr>
          </thead>
          <tbody>
            {assets.map((sym) => (
              <tr key={sym}>
                <td className="mono">{sym}</td>
                {tfs.map((tf) => {
                  const cell = data?.cells.find((c) => c.asset === sym && c.timeframe === tf);
                  if (!cell) return <td key={tf} className="num">—</td>;
                  const cls =
                    cell.status === "PASS"
                      ? "green"
                      : cell.status === "INCONCLUSIVE" || cell.status === "FRAGILE"
                      ? "amber"
                      : "red";
                  return (
                    <td key={tf} className="num" data-testid={`heatmap-cell-${sym}-${tf}`}>
                      <span className={`tv-pill mono ${cls}`}>
                        PF {cell.profit_factor.toFixed(2)} ({cell.trades_count}t) {cell.status}
                      </span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Holdout One-Way Lock + Monte Carlo & TV CSV Parity */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
        <div className="tv-card" data-testid="holdout-lock-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <strong style={{ fontSize: 12 }}>One-Way Holdout Vault (2024–2025)</strong>
            {holdout?.unlocked ? (
              <span className="tv-pill amber mono"><Unlock size={11} /> UNLOCKED ({holdout.frozen_code_hash})</span>
            ) : (
              <span className="tv-pill grey mono"><Lock size={11} /> LOCKED</span>
            )}
          </div>
          <button type="button" className="tv-btn primary" data-testid="btn-unlock-holdout" onClick={handleUnlockHoldout}>
            {holdout?.unlocked ? "View Frozen Holdout Result" : "Unlock & Run Holdout Once"}
          </button>
          {holdoutRes && (
            <div className="mono" style={{ marginTop: 8, fontSize: 11.5 }}>
              Window {holdoutRes.window}: PF {holdoutRes.result.metrics.profit_factor.toFixed(2)} | Net{" "}
              {fmtSignedUsd(holdoutRes.result.metrics.net_profit_usd)} | {holdoutRes.result.metrics.trades_count} trades
            </div>
          )}
        </div>

        <div className="tv-card" data-testid="tv-parity-card">
          <strong style={{ fontSize: 12, display: "block", marginBottom: 6 }}>TradingView List-of-Trades CSV Parity</strong>
          <textarea
            className="tv-input mono"
            rows={2}
            style={{ width: "100%", marginBottom: 6 }}
            placeholder="Paste TradingView trades CSV here..."
            value={tvCsv}
            onChange={(e) => setTvCsv(e.target.value)}
            data-testid="input-tv-csv"
          />
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <button type="button" className="tv-btn" data-testid="btn-check-tv-parity" onClick={handleTvParity}>
              Compare TV CSV
            </button>
            {tvParity && (
              <span className={`tv-pill mono ${tvParity.status === "PASS" ? "green" : "red"}`} data-testid="tv-parity-badge">
                {tvParity.status}: {tvParity.match_pct}% ({tvParity.matched}/{tvParity.engine_count})
              </span>
            )}
          </div>
        </div>
      </div>
      {/* Directional Market Regime Matrix (config/regimes.yaml, 1m->4h x 15 regimes) */}
      <RegimeMatrixPanel strategyId={strategyId} />
    </div>
  );
}
