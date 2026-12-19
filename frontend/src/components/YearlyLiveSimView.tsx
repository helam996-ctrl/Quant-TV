import { useEffect, useState } from "react";
import { fmtSignedUsd } from "../utils/format";

interface YearlyRow {
  year: string;
  is_holdout: boolean;
  locked?: boolean;
  trades: number;
  win_rate_pct: number;
  profit_factor: number;
  net_pnl_usd: number;
}

interface YearlyRes {
  strategy_id: string;
  asset: string;
  timeframe: string;
  yearly: YearlyRow[];
  live_sim_parity: {
    status: string;
    window?: string;
    trades_checked?: number;
    backtest_net: number;
    livesim_net: number;
    diff_usd?: number;
    match_pct: number;
  };
}

const YEARLY_ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "NEARUSDT"];
const YEARLY_TFS = ["5m", "15m", "30m", "45m", "1h", "2h", "4h"];

export default function YearlyLiveSimView({ strategyId = "" }: { strategyId?: string }) {
  const [asset, setAsset] = useState("BTCUSDT");
  const [timeframe, setTimeframe] = useState("15m");
  const [data, setData] = useState<YearlyRes | null>(null);

  useEffect(() => {
    if (!strategyId) return;
    fetch(`/api/v1/research/yearly-livesim?strategy_id=${encodeURIComponent(strategyId)}&asset=${asset}&timeframe=${timeframe}`)
      .then((r) => r.json())
      .then((d) => setData(d));
  }, [strategyId, asset, timeframe]);

  if (!strategyId) {
    return (
      <div className="tv-card" data-testid="yearly-livesim-view">
        <strong style={{ fontSize: 13, display: "block", marginBottom: 6 }}>Yearly Breakdown &amp; 1h Live Sim Parity</strong>
        <div className="muted">No active strategies registered yet.</div>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="yearly-livesim-view">
      <div className="tv-card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div>
          <strong style={{ fontSize: 13 }}>Yearly Breakdown &amp; 1h Live Sim Parity ({data?.asset ?? asset} {data?.timeframe ?? timeframe})</strong>
          <div className="muted mono" style={{ fontSize: 11, marginTop: 2 }}>
            Holdout years (2024–2025) tagged separately from selection (2019–2023)
          </div>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <select className="tv-input mono" value={asset} onChange={(e) => setAsset(e.target.value)} data-testid="yearly-asset-select">
            {YEARLY_ASSETS.map((a) => <option key={a} value={a}>{a}</option>)}
          </select>
          <select className="tv-input mono" value={timeframe} onChange={(e) => setTimeframe(e.target.value)} data-testid="yearly-tf-select">
            {YEARLY_TFS.map((tf) => <option key={tf} value={tf}>{tf}</option>)}
          </select>
          {data && (
            <span className={`tv-pill mono ${data.live_sim_parity.status === "PASS" ? "green" : "red"}`} data-testid="livesim-parity-badge">
              LIVE-SIM PARITY: {data.live_sim_parity.status} ({data.live_sim_parity.match_pct}% | diff ${data.live_sim_parity.diff_usd ?? 0})
            </span>
          )}
        </div>
      </div>

      <div className="tv-card" style={{ padding: 0, overflow: "auto" }}>
        <table className="tv-table">
          <thead>
            <tr>
              <th>YEAR</th>
              <th>SPLIT</th>
              <th className="num">TRADES</th>
              <th className="num">WIN RATE</th>
              <th className="num">PROFIT FACTOR</th>
              <th className="num">NET P&amp;L</th>
            </tr>
          </thead>
          <tbody>
            {(data?.yearly ?? []).map((y) => (
              <tr key={y.year} data-testid={`yearly-row-${y.year}`}>
                <td className="mono">{y.year}</td>
                <td>
                  <span className={`tv-pill mono ${y.is_holdout ? "amber" : "blue"}`}>
                    {y.locked ? "HOLDOUT LOCKED" : y.is_holdout ? "HOLDOUT" : y.year >= "2026" ? "2026 REF" : "SELECTION"}
                  </span>
                </td>
                <td className="num">{y.locked ? "—" : y.trades}</td>
                <td className="num">{y.locked ? "—" : `${y.win_rate_pct.toFixed(1)}%`}</td>
                <td className={`num ${y.locked ? "muted" : y.profit_factor >= 1 ? "pos" : "neg"}`}>
                  {y.locked ? "—" : y.profit_factor.toFixed(3)}
                </td>
                <td className={`num ${y.locked ? "muted" : y.net_pnl_usd >= 0 ? "pos" : "neg"}`}>
                  {y.locked ? "LOCKED" : fmtSignedUsd(y.net_pnl_usd)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
