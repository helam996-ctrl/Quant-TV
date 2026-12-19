import { useEffect, useState } from "react";
import { Download, Search, ShieldCheck } from "lucide-react";

interface DataHealthRow {
  source: string;
  status: string;
  rows: number;
  instruments_count: number;
  date_start: string | null;
  date_end: string | null;
  gaps_count: number;
  duplicates_count: number;
  quality_score: number;
  dataset_version_id: string;
  fields: string[];
  warnings: string[];
}

interface ExplorerRes {
  columns: string[];
  rows: Record<string, unknown>[];
  total_matched: number;
}

interface AuditRes {
  seed: number;
  sample_size: number;
  median_price_err_bps: number;
  max_price_err_bps: number;
  median_delta_err: number;
  rows: Record<string, unknown>[];
}

export default function DataLedgerView() {
  const [subTab, setSubTab] = useState<"health" | "explorer" | "audit">("health");
  const [health, setHealth] = useState<DataHealthRow[]>([]);
  const [underlying, setUnderlying] = useState("BTC");
  const [instFilter, setInstFilter] = useState("");
  const [explorer, setExplorer] = useState<ExplorerRes | null>(null);
  const [audit, setAudit] = useState<AuditRes | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/v1/data/health")
      .then((r) => r.json())
      .then((d) => setHealth(Array.isArray(d) ? d : []))
      .catch((e: unknown) => setErrMsg(e instanceof Error ? e.message : String(e)));
  }, []);

  const loadExplorer = () => {
    const qs = new URLSearchParams({ underlying, limit: "100" });
    if (instFilter.trim()) qs.set("instrument_like", instFilter.trim());
    fetch(`/api/v1/data/explorer?${qs.toString()}`)
      .then((r) => r.json())
      .then((d) => setExplorer(d))
      .catch((e: unknown) => setErrMsg(e instanceof Error ? e.message : String(e)));
  };

  useEffect(() => {
    if (subTab === "explorer" && !explorer) loadExplorer();
    if (subTab === "audit" && !audit) {
      fetch("/api/v1/data/audit?seed=42&sample_size=100")
        .then((r) => r.json())
        .then((d) => setAudit(d))
        .catch((e: unknown) => setErrMsg(e instanceof Error ? e.message : String(e)));
    }
  }, [subTab]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="data-ledger-view">
      <div style={{ display: "flex", gap: 8, borderBottom: "1px solid var(--border)", paddingBottom: 6 }}>
        <button type="button" data-testid="data-subtab-health" className={`tv-subtab ${subTab === "health" ? "active" : ""}`} onClick={() => setSubTab("health")}>
          Dataset Health &amp; Versions
        </button>
        <button type="button" data-testid="data-subtab-explorer" className={`tv-subtab ${subTab === "explorer" ? "active" : ""}`} onClick={() => setSubTab("explorer")}>
          Deribit Explorer
        </button>
        <button type="button" data-testid="data-subtab-audit" className={`tv-subtab ${subTab === "audit" ? "active" : ""}`} onClick={() => setSubTab("audit")}>
          100-Trade Black-76 Audit
        </button>
      </div>

      {errMsg && <div className="tv-error-panel" data-testid="data-error-panel">{errMsg}</div>}

      {subTab === "health" && (
        <div className="tv-card" data-testid="data-health-table">
          <strong style={{ fontSize: 13, display: "block", marginBottom: 8 }}>Local Dataset Health &amp; Versioning</strong>
          <table className="tv-table">
            <thead>
              <tr>
                <th>SOURCE</th>
                <th>STATUS</th>
                <th className="num">ROWS</th>
                <th className="num">FILES / INST</th>
                <th>RANGE (UTC)</th>
                <th className="num">GAPS / DUPS</th>
                <th className="num">QUALITY</th>
                <th>VERSION ID</th>
              </tr>
            </thead>
            <tbody>
              {health.map((h) => (
                <tr key={h.source} data-testid="data-health-row">
                  <td className="mono">{h.source}</td>
                  <td><span className={`tv-pill mono ${h.status === "ok" ? "green" : "red"}`}>{h.status.toUpperCase()}</span></td>
                  <td className="num">{h.rows.toLocaleString("en-US")}</td>
                  <td className="num">{h.instruments_count.toLocaleString("en-US")}</td>
                  <td className="mono muted">{h.date_start ?? "—"} .. {h.date_end ?? "—"}</td>
                  <td className="num">{h.gaps_count} / {h.duplicates_count}</td>
                  <td className="num pos">{h.quality_score.toFixed(1)}%</td>
                  <td className="mono muted">{h.dataset_version_id}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {subTab === "explorer" && (
        <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 8 }} data-testid="deribit-explorer-table">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <select className="tv-input mono" value={underlying} onChange={(e) => setUnderlying(e.target.value)}>
                {["BTC", "ETH", "SOL"].map((u) => <option key={u} value={u}>{u}</option>)}
              </select>
              <input className="tv-input mono" placeholder="Instrument filter (e.g. BTC-27DEC24)" value={instFilter} onChange={(e) => setInstFilter(e.target.value)} />
              <button type="button" className="tv-btn primary" onClick={loadExplorer}><Search size={12} /> Query</button>
            </div>
            <a className="tv-btn" href={`/api/v1/data/explorer.csv?underlying=${underlying}&limit=500`}>
              <Download size={12} /> Export CSV
            </a>
          </div>
          <div style={{ maxHeight: 380, overflow: "auto" }}>
            <table className="tv-table">
              <thead>
                <tr>{(explorer?.columns ?? []).slice(0, 10).map((c) => <th key={c} className="mono">{c}</th>)}</tr>
              </thead>
              <tbody>
                {(explorer?.rows ?? []).slice(0, 60).map((r, i) => (
                  <tr key={i} data-testid="deribit-explorer-row">
                    {(explorer?.columns ?? []).slice(0, 10).map((c) => (
                      <td key={c} className="mono">{String(r[c] ?? "—")}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subTab === "audit" && (
        <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 8 }} data-testid="black76-audit-table">
          {!audit ? (
            <div className="muted mono">Running seeded 100-Trade Black-76 Audit...</div>
          ) : (
            <>
              <div style={{ display: "flex", gap: 12, alignItems: "center" }} className="mono">
                <ShieldCheck size={15} color="#26a69a" />
                <span>Sample: <strong>{audit.sample_size}</strong> | Seed: {audit.seed}</span>
                <span>Median Price Err: <strong className="pos">{audit.median_price_err_bps.toFixed(2)} bps</strong></span>
                <span>Median Delta Err: <strong className="pos">{audit.median_delta_err.toFixed(5)}</strong></span>
              </div>
              <div style={{ maxHeight: 380, overflow: "auto" }}>
                <table className="tv-table">
                  <thead>
                    <tr>
                      <th>INSTRUMENT</th>
                      <th>UTC TIME</th>
                      <th className="num">STRIKE</th>
                      <th className="num">SPOT</th>
                      <th className="num">IV</th>
                      <th className="num">REC MARK</th>
                      <th className="num">B76 MARK</th>
                      <th className="num">ERR BPS</th>
                      <th className="num">REC DELTA</th>
                      <th className="num">B76 DELTA</th>
                    </tr>
                  </thead>
                  <tbody>
                    {audit.rows.map((r, i) => (
                      <tr key={i} data-testid="black76-audit-row">
                        <td className="mono">{String(r.instrument_name)}</td>
                        <td className="mono muted">{String(r.timestamp_utc)}</td>
                        <td className="num">${Number(r.strike).toLocaleString("en-US")}</td>
                        <td className="num">${Number(r.index_price).toLocaleString("en-US")}</td>
                        <td className="num">{(Number(r.iv) * 100).toFixed(1)}%</td>
                        <td className="num">{Number(r.recorded_mark_coin).toFixed(5)}</td>
                        <td className="num">{Number(r.b76_mark_coin).toFixed(5)}</td>
                        <td className="num">{Number(r.price_err_bps).toFixed(2)}</td>
                        <td className="num">{Number(r.recorded_delta).toFixed(4)}</td>
                        <td className="num">{Number(r.b76_delta).toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
