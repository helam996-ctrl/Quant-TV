import { useEffect, useState } from "react";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";

interface RegimeWindow {
  id: number;
  start: string;
  end: string;
  direction: string;
  label: string;
}

interface RegimeGap {
  start: string;
  end: string;
  days: number;
  direction: string;
  label: string;
}

interface RegimeCell {
  net_profit_usd: number;
  return_pct: number;
  trades_count: number;
  win_rate_pct: number;
  profit_factor: number;
  max_drawdown_pct: number;
  fees_usd: number;
  slippage_usd: number;
  funding_usd: number;
  costs_total_usd: number;
  status: "PASS" | "FAIL" | "INCONCLUSIVE";
}

interface RegimeRow {
  timeframe: string;
  data_start: string | null;
  data_end: string | null;
  bars_count: number;
  full: RegimeCell;
  grouped: Record<string, RegimeCell>;
  windows: Record<string, RegimeCell>;
  summary: string;
}

interface RegimeMatrixResponse {
  version: string;
  name: string;
  strategy_id: string;
  asset: string;
  cost_mode: string;
  default_start: string;
  latest_date: string;
  regimes: RegimeWindow[];
  gaps: RegimeGap[];
  directions: string[];
  rows: RegimeRow[];
  total_cells_logged: number;
}

const REGIME_ASSETS = [
  "BTCUSDT",
  "ETHUSDT",
  "SOLUSDT",
  "BNBUSDT",
  "XRPUSDT",
  "DOGEUSDT",
  "ADAUSDT",
  "AVAXUSDT",
  "LINKUSDT",
  "NEARUSDT",
];

function cellStyle(cell: RegimeCell): { bg: string; border: string; text: string } {
  if (cell.trades_count < 30 || cell.status === "INCONCLUSIVE") {
    return { bg: "rgba(120,123,134,0.12)", border: "rgba(120,123,134,0.35)", text: "#9ca3af" };
  }
  if (cell.profit_factor > 1.0) {
    return { bg: "rgba(38,166,154,0.12)", border: "rgba(38,166,154,0.45)", text: "#26a69a" };
  }
  return { bg: "rgba(239,83,80,0.12)", border: "rgba(239,83,80,0.45)", text: "#ef5350" };
}

function MatrixCellView({ cell }: { cell: RegimeCell }) {
  const st = cellStyle(cell);
  return (
    <div
      style={{
        background: st.bg,
        border: `1px solid ${st.border}`,
        borderRadius: 4,
        padding: "5px 6px",
        fontSize: 10,
        lineHeight: 1.35,
        minWidth: 122,
      }}
    >
      <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, color: st.text }}>
        <span>{fmtSignedUsd(cell.net_profit_usd, 0)}</span>
        <span>{fmtSignedPct(cell.return_pct, 1)}</span>
      </div>
      <div className="mono muted" style={{ display: "flex", justifyContent: "space-between" }}>
        <span>{cell.trades_count}t | {cell.win_rate_pct.toFixed(1)}%</span>
        <span style={{ color: st.text, fontWeight: 600 }}>PF {cell.profit_factor.toFixed(2)}</span>
      </div>
      <div className="mono muted" style={{ display: "flex", justifyContent: "space-between", fontSize: 9.5 }}>
        <span>DD {cell.max_drawdown_pct.toFixed(1)}%</span>
        <span title={`Fees: $${cell.fees_usd.toFixed(2)} | Slip: $${cell.slippage_usd.toFixed(2)} | Fund: ${fmtSignedUsd(cell.funding_usd)}`}>
          Cost ${cell.costs_total_usd.toFixed(0)}
        </span>
      </div>
      {cell.trades_count < 30 && (
        <div className="mono" style={{ fontSize: 9, color: "#9ca3af", marginTop: 1 }}>INCONCLUSIVE</div>
      )}
    </div>
  );
}

export default function RegimeMatrixPanel({ strategyId }: { strategyId: string }) {
  const [asset, setAsset] = useState("BTCUSDT");
  const [costMode, setCostMode] = useState<"base" | "stress_2x">("base");
  const [viewMode, setViewMode] = useState<"grouped" | "windows">("grouped");
  const [data, setData] = useState<RegimeMatrixResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadMatrix = (forceRerun = false) => {
    if (!strategyId) return;
    setLoading(true);
    setErrMsg(null);
    const qs = new URLSearchParams({
      strategy_id: strategyId,
      asset,
      cost_mode: costMode,
      force_rerun: String(forceRerun),
    });
    fetch(`/api/v1/research/regime-matrix?${qs.toString()}`)
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return (await r.json()) as RegimeMatrixResponse;
      })
      .then((d) => setData(d))
      .catch((e: unknown) => setErrMsg(e instanceof Error ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadMatrix(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [strategyId, asset, costMode]);

  return (
    <div className="tv-card" data-testid="regime-matrix-panel" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div>
          <strong style={{ fontSize: 12.5 }}>
            Directional Market Regime Matrix ({data ? `v${data.version} · ${data.default_start} → ${data.latest_date}` : "2019-12-30 → Latest"})
          </strong>
          <div className="muted mono" style={{ fontSize: 10.5, marginTop: 2 }}>
            Sequential TF execution (1m → 4h) × 15 regimes logged in trial registry · G1–G7 gates unchanged
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <select
            className="tv-input mono"
            value={asset}
            onChange={(e) => setAsset(e.target.value)}
            data-testid="regime-asset-select"
          >
            {REGIME_ASSETS.map((a) => (
              <option key={a} value={a}>{a}</option>
            ))}
          </select>
          <select
            className="tv-input mono"
            value={costMode}
            onChange={(e) => setCostMode(e.target.value as "base" | "stress_2x")}
            data-testid="regime-cost-select"
          >
            <option value="base">Base (0.045%)</option>
            <option value="stress_2x">2x Stress (0.090%)</option>
          </select>
          <button
            type="button"
            className={`tv-subtab ${viewMode === "grouped" ? "active" : ""}`}
            data-testid="btn-regime-grouped"
            onClick={() => setViewMode("grouped")}
          >
            Grouped Directions
          </button>
          <button
            type="button"
            className={`tv-subtab ${viewMode === "windows" ? "active" : ""}`}
            data-testid="btn-regime-windows"
            onClick={() => setViewMode("windows")}
          >
            Individual Windows (#1–#15)
          </button>
          <button
            type="button"
            className="tv-btn"
            data-testid="btn-regime-refresh"
            onClick={() => loadMatrix(true)}
            disabled={loading}
          >
            {loading ? "Running..." : "Refresh"}
          </button>
        </div>
      </div>

      {data && data.gaps.length > 0 && (
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }} data-testid="regime-gaps-bar">
          {data.gaps.map((g) => (
            <span key={`${g.start}-${g.end}`} className="tv-pill amber mono" style={{ fontSize: 10 }}>
              UNLABELED GAP: {g.start} to {g.end} ({g.days}d — included in FULL 2019–NOW)
            </span>
          ))}
        </div>
      )}

      {errMsg && <div className="tv-error-panel">{errMsg}</div>}

      {loading && !data && (
        <div className="muted mono" style={{ padding: 12, fontSize: 11.5 }}>
          Computing 8 timeframes × 15 directional market regimes...
        </div>
      )}

      {data && (
        <>
          <div style={{ overflowX: "auto" }}>
            <table className="tv-table" data-testid="regime-matrix-table">
              <thead>
                {viewMode === "grouped" ? (
                  <tr>
                    <th>TF</th>
                    <th>FULL 2019–NOW</th>
                    <th>BULL</th>
                    <th>BEAR</th>
                    <th>SIDEWAYS</th>
                    <th>CHOPPY</th>
                  </tr>
                ) : (
                  <tr>
                    <th>TF</th>
                    {data.regimes.map((r) => (
                      <th key={r.id} title={`${r.label}: ${r.start} to ${r.end}`}>
                        <div className="mono" style={{ fontSize: 10 }}>#{r.id} {r.direction}</div>
                        <div className="muted mono" style={{ fontSize: 9, fontWeight: 400 }}>{r.start.slice(2)}..{r.end.slice(2)}</div>
                      </th>
                    ))}
                  </tr>
                )}
              </thead>
              <tbody>
                {data.rows.map((row) => (
                  <tr key={row.timeframe} data-testid={`regime-row-${row.timeframe}`}>
                    <td className="mono" style={{ fontWeight: 700, verticalAlign: "top", whiteSpace: "nowrap" }}>
                      {row.timeframe}
                      <div className="muted" style={{ fontSize: 9, fontWeight: 400 }}>
                        {row.bars_count.toLocaleString("en-US")} bars
                      </div>
                    </td>
                    {viewMode === "grouped" ? (
                      <>
                        <td data-testid={`regime-cell-${row.timeframe}-FULL`}><MatrixCellView cell={row.full} /></td>
                        {["BULL", "BEAR", "SIDEWAYS", "CHOPPY"].map((dir) => (
                          <td key={dir} data-testid={`regime-cell-${row.timeframe}-${dir}`}>
                            <MatrixCellView cell={row.grouped[dir]} />
                          </td>
                        ))}
                      </>
                    ) : (
                      data.regimes.map((r) => (
                        <td key={r.id} data-testid={`regime-win-${row.timeframe}-${r.id}`}>
                          <MatrixCellView cell={row.windows[String(r.id)]} />
                        </td>
                      ))
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fill, minmax(290px, 1fr))",
              gap: 6,
            }}
            data-testid="regime-summaries"
          >
            {data.rows.map((row) => (
              <div
                key={`sum-${row.timeframe}`}
                className="mono"
                style={{
                  background: "var(--bg-panel)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 4,
                  padding: "6px 8px",
                  fontSize: 10.5,
                }}
              >
                {row.summary}
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
