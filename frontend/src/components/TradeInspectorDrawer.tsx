import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { ColorType, LineStyle, Time, createChart } from "lightweight-charts";
import type { CandleBar, EngineTrade } from "../types/engine";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";

interface InspectorPayload {
  run_id: string;
  trade: EngineTrade;
  timeline: {
    entry_time: string;
    exit_time: string;
    entry_reason: string;
    exit_reason: string;
    holding_hours: number;
    settlement_currency: string;
  };
  chart: {
    bars: CandleBar[];
    strikes: number[];
    breakevens: number[];
  };
  legs: Record<string, unknown>[];
  chains: {
    trade_id: number;
    entry_chain: { timestamp_utc: string; expiries: string[]; rows: Record<string, unknown>[] };
    exit_chain: { timestamp_utc: string; expiries: string[]; rows: Record<string, unknown>[] };
  };
  greeks_path: Record<string, unknown>[];
  raw_deribit: { columns: string[]; rows: Record<string, unknown>[]; total_matched: number };
  waterfall: { label: string; value: number }[];
}

interface Props {
  runId: string;
  tradeId: number;
  onClose: () => void;
}

type InspectorTab = "timeline" | "chart" | "legs" | "chain" | "greeks" | "raw" | "pnl";

const TABS: { key: InspectorTab; label: string }[] = [
  { key: "timeline", label: "1. Timeline & Reason" },
  { key: "chart", label: "2. Chart" },
  { key: "legs", label: "3. Options Legs" },
  { key: "chain", label: "4. Chain Snapshot" },
  { key: "greeks", label: "5. Greeks & IV Path" },
  { key: "raw", label: "6. Raw Deribit Data" },
  { key: "pnl", label: "7. P&L & Loss Causes" },
];

export default function TradeInspectorDrawer({ runId, tradeId, onClose }: Props) {
  const [tab, setTab] = useState<InspectorTab>("timeline");
  const [data, setData] = useState<InspectorPayload | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [chainSide, setChainSide] = useState<"entry" | "exit">("entry");
  const chartHostRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setData(null);
    setErrMsg(null);
    fetch(`/api/v1/runs/${encodeURIComponent(runId)}/trade/${tradeId}/inspector`)
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return (await r.json()) as InspectorPayload;
      })
      .then((d) => setData(d))
      .catch((e: unknown) => setErrMsg(e instanceof Error ? e.message : String(e)));
  }, [runId, tradeId]);

  useEffect(() => {
    if (tab !== "chart" || !data || !chartHostRef.current) return;
    const el = chartHostRef.current;
    const chart = createChart(el, {
      width: el.clientWidth,
      height: 300,
      layout: { background: { type: ColorType.Solid, color: "#0b0e14" }, textColor: "#787b86", fontSize: 11 },
      grid: { vertLines: { color: "#151a24" }, horzLines: { color: "#151a24" } },
      timeScale: { borderColor: "#2a2e39", timeVisible: true },
      rightPriceScale: { borderColor: "#2a2e39" },
    });
    const series = chart.addCandlestickSeries({
      upColor: "#26a69a",
      downColor: "#ef5350",
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
      borderVisible: false,
    });
    series.setData(
      data.chart.bars.map((b) => ({
        time: b.time as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );
    for (const st of data.chart.strikes) {
      series.createPriceLine({
        price: st,
        color: "#2962ff",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `Strike ${st}`,
      });
    }
    for (const be of data.chart.breakevens) {
      series.createPriceLine({
        price: be,
        color: "#f59e0b",
        lineWidth: 1,
        lineStyle: LineStyle.Dotted,
        axisLabelVisible: true,
        title: `BE ${be}`,
      });
    }
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [tab, data]);

  const chainRows =
    chainSide === "entry" ? data?.chains.entry_chain.rows ?? [] : data?.chains.exit_chain.rows ?? [];

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.62)",
        zIndex: 60,
        display: "flex",
        justifyContent: "flex-end",
      }}
      data-testid="trade-inspector-drawer"
    >
      <div
        style={{
          width: "min(920px, 92vw)",
          height: "100%",
          background: "var(--bg-panel)",
          borderLeft: "1px solid var(--border)",
          display: "flex",
          flexDirection: "column",
          padding: 14,
          gap: 10,
          overflow: "hidden",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid var(--border)", paddingBottom: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <strong style={{ fontSize: 14 }} className="mono">
              Trade #{tradeId} Inspector
            </strong>
            {data && (
              <>
                <span className={`tv-pill mono ${data.trade.net_pnl_usd >= 0 ? "green" : "red"}`}>
                  {fmtSignedUsd(data.trade.net_pnl_usd)} ({fmtSignedPct(data.trade.return_pct)})
                </span>
                <span className="tv-pill amber mono">{data.trade.loss_cause}</span>
              </>
            )}
          </div>
          <button type="button" className="tv-btn" data-testid="btn-close-inspector" onClick={onClose}>
            <X size={14} /> Close
          </button>
        </div>

        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }} data-testid="inspector-tabs">
          {TABS.map((t) => (
            <button
              key={t.key}
              type="button"
              data-testid={`inspector-tab-${t.key}`}
              className={`tv-subtab ${tab === t.key ? "active" : ""}`}
              onClick={() => setTab(t.key)}
            >
              {t.label}
            </button>
          ))}
        </div>

        {errMsg && <div className="tv-error-panel">{errMsg}</div>}
        {!data && !errMsg && <div className="muted mono">Loading 7-tab causal audit for Trade #{tradeId}...</div>}

        {data && (
          <div style={{ flex: 1, minHeight: 0, overflow: "auto", display: "flex", flexDirection: "column", gap: 10 }}>
            {tab === "timeline" && (
              <div className="tv-card" data-testid="inspector-body-timeline">
                <table className="tv-table">
                  <tbody>
                    <tr><td className="muted">Entry Time (UTC)</td><td className="mono">{data.timeline.entry_time}</td></tr>
                    <tr><td className="muted">Exit Time (UTC)</td><td className="mono">{data.timeline.exit_time}</td></tr>
                    <tr><td className="muted">Entry Trigger</td><td>{data.timeline.entry_reason}</td></tr>
                    <tr><td className="muted">Exit Reason</td><td className="mono">{data.timeline.exit_reason}</td></tr>
                    <tr><td className="muted">Holding Time</td><td className="mono">{data.timeline.holding_hours.toFixed(2)} hours</td></tr>
                    <tr><td className="muted">Settlement Currency</td><td className="mono">{data.timeline.settlement_currency}</td></tr>
                    <tr><td className="muted">Margin Used</td><td className="mono">${data.trade.margin_used_usd.toLocaleString("en-US")}</td></tr>
                  </tbody>
                </table>
              </div>
            )}

            {tab === "chart" && (
              <div className="tv-card" data-testid="inspector-body-chart">
                <div className="muted mono" style={{ marginBottom: 6, fontSize: 11 }}>
                  Strikes (blue dashed): {data.chart.strikes.join(", ") || "—"} | Breakevens (amber dotted):{" "}
                  {data.chart.breakevens.join(", ") || "—"}
                </div>
                <div ref={chartHostRef} style={{ width: "100%", height: 300 }} />
              </div>
            )}

            {tab === "legs" && (
              <div className="tv-card" style={{ overflow: "auto" }} data-testid="inspector-body-legs">
                <table className="tv-table">
                  <thead>
                    <tr>
                      <th>INSTRUMENT</th>
                      <th>SIDE</th>
                      <th className="num">STRIKE</th>
                      <th>EXPIRY UTC</th>
                      <th className="num">ENTRY $</th>
                      <th className="num">EXIT $</th>
                      <th className="num">IV</th>
                      <th className="num">DELTA</th>
                      <th>SOURCE</th>
                      <th className="num">AGE s</th>
                      <th className="num">FEE / DELIV</th>
                      <th className="num">NET P&amp;L</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.legs.map((lg, i) => (
                      <tr key={i}>
                        <td className="mono">{String(lg.instrument_name)}</td>
                        <td className={lg.side === "long" ? "pos" : "neg"}>{String(lg.side)} {String(lg.option_type)}</td>
                        <td className="num">{String(lg.strike ?? "—")}</td>
                        <td className="mono muted">{String(lg.expiry_utc ?? "—")}</td>
                        <td className="num">${Number(lg.entry_price_usd).toFixed(2)}</td>
                        <td className="num">${Number(lg.exit_price_usd).toFixed(2)}</td>
                        <td className="num">{lg.entry_iv ? `${(Number(lg.entry_iv) * 100).toFixed(1)}%` : "—"}</td>
                        <td className="num">{lg.entry_delta !== null ? Number(lg.entry_delta).toFixed(3) : "—"}</td>
                        <td><span className="tv-pill blue mono">{String(lg.source_flag)}</span></td>
                        <td className="num">{Number(lg.data_age_sec ?? 0).toFixed(0)}s</td>
                        <td className="num">${(Number(lg.fee_usd) + Number(lg.delivery_fee_usd)).toFixed(2)}{lg.cap_hit ? " CAP" : ""}</td>
                        <td className={`num ${Number(lg.net_pnl_usd) >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(Number(lg.net_pnl_usd))}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {tab === "chain" && (
              <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 8 }} data-testid="inspector-body-chain">
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <button type="button" className={`tv-subtab ${chainSide === "entry" ? "active" : ""}`} onClick={() => setChainSide("entry")}>
                    Entry Chain ({data.chains.entry_chain.timestamp_utc || data.timeline.entry_time})
                  </button>
                  <button type="button" className={`tv-subtab ${chainSide === "exit" ? "active" : ""}`} onClick={() => setChainSide("exit")}>
                    Exit Chain ({data.chains.exit_chain.timestamp_utc || data.timeline.exit_time})
                  </button>
                </div>
                <table className="tv-table">
                  <thead>
                    <tr>
                      <th>INSTRUMENT</th>
                      <th className="num">STRIKE</th>
                      <th>TYPE</th>
                      <th className="num">MARK $</th>
                      <th className="num">IV</th>
                      <th className="num">DELTA</th>
                      <th>SOURCE</th>
                    </tr>
                  </thead>
                  <tbody>
                    {chainRows.length === 0 ? (
                      <tr><td colSpan={7} className="muted">No raw Deribit chain prints in +/- 4h causal window for this timestamp.</td></tr>
                    ) : (
                      chainRows.slice(0, 40).map((r, i) => (
                        <tr key={i}>
                          <td className="mono">{String(r.instrument_name)}</td>
                          <td className="num">${Number(r.strike).toLocaleString("en-US")}</td>
                          <td className="mono">{String(r.option_type)}</td>
                          <td className="num">${Number(r.price_usd).toFixed(2)}</td>
                          <td className="num">{(Number(r.iv) * 100).toFixed(1)}%</td>
                          <td className="num">{Number(r.delta).toFixed(3)}</td>
                          <td><span className="tv-pill blue mono">{String(r.source_flag)}</span></td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {tab === "greeks" && (
              <div className="tv-card" data-testid="inspector-body-greeks">
                <table className="tv-table">
                  <thead>
                    <tr>
                      <th>UTC TIME</th>
                      <th className="num">SPOT</th>
                      <th className="num">NET DELTA</th>
                      <th className="num">NET GAMMA</th>
                      <th className="num">NET VEGA</th>
                      <th className="num">NET THETA/DAY</th>
                      <th className="num">EQUITY</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.greeks_path.map((g, i) => (
                      <tr key={i}>
                        <td className="mono">{String(g.time)}</td>
                        <td className="num">${Number(g.spot).toLocaleString("en-US")}</td>
                        <td className="num">{Number(g.net_delta).toFixed(4)}</td>
                        <td className="num">{Number(g.net_gamma).toFixed(6)}</td>
                        <td className="num">{Number(g.net_vega).toFixed(2)}</td>
                        <td className="num">{Number(g.net_theta).toFixed(2)}</td>
                        <td className="num">${Number(g.equity).toLocaleString("en-US", { minimumFractionDigits: 2 })}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {tab === "raw" && (
              <div className="tv-card" style={{ overflow: "auto" }} data-testid="inspector-body-raw">
                <div className="muted mono" style={{ marginBottom: 6, fontSize: 11 }}>
                  Matched raw Deribit parquet rows: {data.raw_deribit.total_matched}
                </div>
                <table className="tv-table">
                  <thead>
                    <tr>{data.raw_deribit.columns.slice(0, 8).map((c) => <th key={c} className="mono">{c}</th>)}</tr>
                  </thead>
                  <tbody>
                    {data.raw_deribit.rows.length === 0 ? (
                      <tr><td colSpan={8} className="muted">No raw Deribit rows matched for this window.</td></tr>
                    ) : (
                      data.raw_deribit.rows.slice(0, 40).map((r, i) => (
                        <tr key={i}>
                          {data.raw_deribit.columns.slice(0, 8).map((c) => (
                            <td key={c} className="mono">{String(r[c] ?? "—")}</td>
                          ))}
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            )}

            {tab === "pnl" && (
              <div className="tv-card" data-testid="inspector-body-pnl">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                  <strong>Black-76 &amp; Cost P&amp;L Waterfall</strong>
                  <span className="tv-pill amber mono">LOSS CAUSE: {data.trade.loss_cause}</span>
                </div>
                <table className="tv-table">
                  <thead>
                    <tr><th>COMPONENT</th><th className="num">USD</th></tr>
                  </thead>
                  <tbody>
                    {data.waterfall.map((w) => (
                      <tr key={w.label}>
                        <td style={{ fontWeight: w.label === "Net P&L" ? 700 : 400 }}>{w.label}</td>
                        <td className={`num ${w.value >= 0 ? "pos" : "neg"}`} style={{ fontWeight: w.label === "Net P&L" ? 700 : 400 }}>
                          {fmtSignedUsd(w.value)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
