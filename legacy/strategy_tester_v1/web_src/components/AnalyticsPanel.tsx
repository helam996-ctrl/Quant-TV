"use client";

import React, { useEffect, useMemo, useState } from "react";
import { Activity, Download, ListOrdered, ShieldCheck, Trash2, TrendingUp, X } from "lucide-react";
import TradingChart, { Candle, TradeItem } from "@/components/TradingChart";
import EquityChart from "@/components/EquityChart";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "";

const FILTER_LABELS: Record<string, string> = {
  all: "All",
  asia: "Asia",
  london: "London",
  ny: "NY",
  vol_low: "Low Vol",
  vol_high: "High Vol",
  weekday: "Weekday",
  weekend: "Weekend",
};

interface Props {
  defaultAssetClass: "perp" | "options";
  defaultSymbol?: string;
  defaultTimeframe?: string;
  lockedStrategyId?: string | null;
  onRemoveStrategy?: (id: string) => void;
}

function fmtVal(v: unknown, fallback = "not available"): string {
  if (v === null || v === undefined || v === "") return fallback;
  return String(v);
}

function fmtUsd(v: unknown, digits = 2): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  const sign = n > 0 ? "+" : n < 0 ? "-" : "";
  return `${sign}$${Math.abs(n).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtNum(v: unknown, digits = 2): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtUtc(sec: unknown): string {
  const n = Number(sec);
  if (!Number.isFinite(n) || n <= 0) return "not available";
  return new Date(n * 1000).toISOString().replace("T", " ").slice(0, 16);
}

export default function AnalyticsPanel({
  defaultAssetClass,
  defaultSymbol,
  lockedStrategyId,
  onRemoveStrategy,
}: Props) {
  const [strategyId, setStrategyId] = useState<string>(lockedStrategyId || "");
  const [data, setData] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [asset, setAsset] = useState<string>(defaultSymbol && defaultSymbol !== "BTCUSDT" ? defaultSymbol : "BTC");
  const [filterKey, setFilterKey] = useState<string>("all");
  const [stress, setStress] = useState<boolean>(false);
  const [subTab, setSubTab] = useState<"overview" | "trades" | "robustness">("overview");
  const [tradeFilter, setTradeFilter] = useState<"all" | "win" | "loss">("all");
  const [selectedTradeId, setSelectedTradeId] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [deleting, setDeleting] = useState<boolean>(false);

  useEffect(() => {
    if (lockedStrategyId) setStrategyId(lockedStrategyId);
  }, [lockedStrategyId]);

  useEffect(() => {
    if (!strategyId) return;
    let cancelled = false;
    setLoading(true);
    setErrorMsg(null);
    fetch(`${API_BASE}/api/analytics/cached/${encodeURIComponent(strategyId)}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((d) => {
        if (cancelled) return;
        setData(d);
        const keys = Object.keys(d.assets || {});
        if (keys.length && !keys.includes(asset)) setAsset(keys[0]);
      })
      .catch((e) => {
        if (!cancelled) setErrorMsg(String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [strategyId]);

  const assetKeys = useMemo(() => Object.keys(data?.assets ?? {}), [data]);
  const filterKeys = useMemo(
    () => (data?.filters as string[] | undefined) || Object.keys(data?.assets?.[asset] ?? { all: 1 }),
    [data, asset]
  );

  const assetFilterObj = data?.assets?.[asset]?.[filterKey];
  const activeBundle = stress ? assetFilterObj?.stress : assetFilterObj?.base;
  const baseSummary = assetFilterObj?.base?.summary;
  const stressSummary = assetFilterObj?.stress?.summary;
  const s = activeBundle?.summary;
  const rawTrades: any[] = activeBundle?.trades ?? [];
  const candles: Candle[] =
    activeBundle?.candles ?? data?.assets?.[asset]?.candles ?? data?.assets?.[asset]?.all?.base?.candles ?? [];
  const equityCurve: { time: number; value: number }[] = activeBundle?.equity_curve ?? [];
  const heatmap: any[] = activeBundle?.regime_heatmap ?? [];

  // Snap trades to exact daily candle timestamps cleanly so TradingChart displays crisp markers like SupertrendOptionsPanel
  const { mappedTrades, chartMarkersTrades, tradeIdToChartId } = useMemo(() => {
    const findBarIdx = (tSec: number) => {
      if (!candles.length) return 0;
      let lo = 0;
      let hi = candles.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (candles[mid].time <= tSec) lo = mid;
        else hi = mid - 1;
      }
      return lo;
    };

    let cum = 0;
    const allMapped: TradeItem[] = rawTrades.map((t, idx) => {
      const tid = Number(t.trade_id ?? idx + 1);
      const net = Number(t.net_pnl_usd ?? 0);
      cum += net;
      const eBar = findBarIdx(Number(t.entry_time ?? 0));
      const xBar = findBarIdx(Number(t.exit_time ?? 0));
      const cEntry = candles[eBar];
      const cExit = candles[xBar];
      return {
        id: tid,
        side: cExit && cEntry && cExit.close >= cEntry.open ? "Long" : "Short",
        entry_bar: eBar,
        exit_bar: Math.max(eBar, xBar),
        entry_time: cEntry ? cEntry.time : Number(t.entry_time ?? 0),
        exit_time: cExit ? cExit.time : Number(t.exit_time ?? 0),
        entry_price: cEntry ? cEntry.open : Number(t.entry_price ?? 0),
        exit_price: cExit ? cExit.close : Number(t.exit_price ?? 0),
        sl_price: null,
        tp_price: null,
        qty: Number(t.qty ?? 1),
        fees_usd: Number(t.fees_usd ?? 0),
        funding_paid_usd: 0,
        gross_pnl_usd: Number(t.gross_pnl_usd ?? 0),
        net_pnl_usd: net,
        return_pct: Number(((net / 10000) * 100).toFixed(2)),
        cum_pnl_usd: Number(cum.toFixed(2)),
        bars_held: Math.max(1, xBar - eBar),
        exit_reason: String(t.exit_reason ?? ""),
      };
    });

    // Group markers per daily bar so multi-leg intraday strategies render clean non-overlapping markers on 1D candles
    const byDayBar = new Map<number, TradeItem>();
    const mapToDaily = new Map<number, number>();
    for (const tr of allMapped) {
      const existing = byDayBar.get(tr.entry_bar);
      if (!existing) {
        const clone = { ...tr };
        byDayBar.set(tr.entry_bar, clone);
        mapToDaily.set(tr.id, clone.id);
      } else {
        existing.net_pnl_usd = Number((existing.net_pnl_usd + tr.net_pnl_usd).toFixed(2));
        existing.gross_pnl_usd = Number((existing.gross_pnl_usd + tr.gross_pnl_usd).toFixed(2));
        existing.fees_usd = Number((existing.fees_usd + tr.fees_usd).toFixed(2));
        existing.qty = Number((existing.qty + tr.qty).toFixed(2));
        existing.cum_pnl_usd = tr.cum_pnl_usd;
        mapToDaily.set(tr.id, existing.id);
      }
    }

    return {
      mappedTrades: allMapped,
      chartMarkersTrades: Array.from(byDayBar.values()),
      tradeIdToChartId: mapToDaily,
    };
  }, [rawTrades, candles]);

  const selectedChartTrade = useMemo(() => {
    if (selectedTradeId == null) return null;
    const direct = mappedTrades.find((t) => t.id === selectedTradeId);
    if (direct) return direct;
    const mappedId = tradeIdToChartId.get(selectedTradeId);
    return chartMarkersTrades.find((t) => t.id === mappedId) ?? null;
  }, [mappedTrades, chartMarkersTrades, tradeIdToChartId, selectedTradeId]);

  const selectedRawTrade = useMemo(
    () => rawTrades.find((t, idx) => Number(t.trade_id ?? idx + 1) === selectedTradeId) ?? null,
    [rawTrades, selectedTradeId]
  );

  const filteredTrades = useMemo(() => {
    if (tradeFilter === "win") return rawTrades.filter((t) => Number(t.net_pnl_usd || 0) > 0);
    if (tradeFilter === "loss") return rawTrades.filter((t) => Number(t.net_pnl_usd || 0) <= 0);
    return rawTrades;
  }, [rawTrades, tradeFilter]);

  const handleDelete = async () => {
    if (!strategyId) return;
    setDeleting(true);
    try {
      await fetch(`${API_BASE}/api/analytics/strategies/${encodeURIComponent(strategyId)}`, {
        method: "DELETE",
      });
      if (onRemoveStrategy) onRemoveStrategy(strategyId);
    } finally {
      setDeleting(false);
      setConfirmDelete(false);
    }
  };

  const handleExportCsv = () => {
    const header = "trade_id,instrument,side,entry_utc,exit_utc,entry_px,exit_px,fees_usd,slippage_usd,gross_pnl_usd,net_pnl_usd,exit_reason,loss_cause\n";
    const rows = filteredTrades
      .map((t, idx) =>
        [
          t.trade_id ?? idx + 1,
          t.instrument_name ?? "",
          t.side ?? "",
          fmtUtc(t.entry_time),
          fmtUtc(t.exit_time),
          t.entry_price ?? "",
          t.exit_price ?? "",
          t.fees_usd ?? 0,
          t.slippage_usd ?? 0,
          t.gross_pnl_usd ?? 0,
          t.net_pnl_usd ?? 0,
          t.exit_reason ?? "",
          t.loss_cause ?? "",
        ].join(",")
      )
      .join("\n");
    const blob = new Blob([header + rows], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${strategyId}_${asset}_${filterKey}_trades.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading && !data) {
    return (
      <div style={{ flex: 1, display: "grid", placeItems: "center", color: "#787b86", padding: 24 }}>
        Loading pre-computed {strategyId} analytics bundle...
      </div>
    );
  }

  if (errorMsg || !data || !data.available || !s || !activeBundle) {
    return (
      <div style={{ flex: 1, display: "grid", placeItems: "center", color: "#787b86", padding: 24 }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 15, fontWeight: 700, color: "#d1d4dc", marginBottom: 6 }}>
            No Pre-Computed Strategy Bundle Loaded ({strategyId || defaultAssetClass})
          </div>
          <div style={{ fontSize: 12 }}>
            {errorMsg ? errorMsg : <>Run <code className="mono">python3.11 -m research.precompute_crypto_strategies</code> to generate results.</>}
          </div>
        </div>
      </div>
    );
  }

  const verdict = data.verdict;
  const isNoise = Boolean(s.noise_flag || Number(s.total_trades || 0) < 100);
  const totCosts = Number(s.total_fees_usd || 0) + Number(s.total_slippage_usd || 0);
  const grossPnl = Number(s.net_profit_usd || 0) + totCosts;

  return (
    <div style={{ flex: 1, overflowY: "auto", padding: "10px 14px", display: "flex", flexDirection: "column", gap: 12 }}>
      {/* Top Toolbar — exact match to SupertrendOptionsPanel */}
      <div
        style={{
          background: "#161b26",
          border: "1px solid #2a2e39",
          borderRadius: 6,
          padding: "8px 12px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 10,
        }}
      >
        <div className="tv-group" style={{ gap: 10, flexWrap: "wrap" }}>
          <TrendingUp size={15} color="#2962ff" />
          <strong style={{ fontSize: 13 }}>{data.strategy?.name ?? strategyId}</strong>
          {verdict && (
            <span className={`tv-pill ${verdict.status === "PASS" ? "green" : "red"}`}>
              {verdict.status === "PASS" ? "PASSED" : "FAILED"}
            </span>
          )}
          <div className="tv-sep" />
          <span className="muted" style={{ fontSize: 11 }}>Asset:</span>
          {assetKeys.map((a) => (
            <button
              key={a}
              className={`tv-tf-btn ${asset === a ? "active" : ""}`}
              onClick={() => {
                setAsset(a);
                setSelectedTradeId(null);
              }}
            >
              {a}-OPTIONS
            </button>
          ))}
          <div className="tv-sep" />
          <span className="muted" style={{ fontSize: 11 }}>Filter:</span>
          {filterKeys.map((fk) => (
            <button
              key={fk}
              className={`tv-tf-btn ${filterKey === fk ? "active" : ""}`}
              onClick={() => {
                setFilterKey(fk);
                setSelectedTradeId(null);
              }}
            >
              {FILTER_LABELS[fk] ?? fk}
            </button>
          ))}
          <div className="tv-sep" />
          <button
            className={`tv-btn ${stress ? "stress-on" : ""}`}
            onClick={() => setStress((v) => !v)}
          >
            {stress ? "Cost: Stress 2x" : "Cost: Base (Bybit Non-VIP)"}
          </button>
        </div>

        <div className="tv-group" style={{ gap: 8 }}>
          {confirmDelete ? (
            <>
              <button className="tv-btn stress-on" disabled={deleting} onClick={handleDelete}>
                <Trash2 size={12} /> {deleting ? "Deleting..." : "Confirm Delete"}
              </button>
              <button className="tv-btn" onClick={() => setConfirmDelete(false)}>
                Cancel
              </button>
            </>
          ) : (
            <button
              className="tv-btn"
              style={{ borderColor: "rgba(242,54,69,0.45)", color: "#ff7a85" }}
              onClick={() => setConfirmDelete(true)}
            >
              <Trash2 size={12} /> Delete Strategy
            </button>
          )}
        </div>
      </div>

      {/* Verdict & Rules Summary */}
      {verdict && (
        <div
          style={{
            background: "#121722",
            border: `1px solid ${verdict.status === "PASS" ? "rgba(8,153,129,0.45)" : "rgba(242,54,69,0.45)"}`,
            borderRadius: 6,
            padding: "10px 12px",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
            <div className="tv-group" style={{ gap: 8 }}>
              <ShieldCheck size={15} color={verdict.status === "PASS" ? "#089981" : "#f23645"} />
              <strong style={{ fontSize: 12.5 }}>{verdict.headline}</strong>
            </div>
            <span className="muted mono" style={{ fontSize: 11 }}>
              Deribit 5m Options | {s.days_tested ?? 749} Days | Initial $10,000
            </span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 8, marginBottom: 8 }}>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Entry &amp; Strike Selection</div>
              <div>{data.strategy?.entry_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Stop-Loss &amp; Adjustments</div>
              <div>{data.strategy?.sl_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>EOD Cutoff &amp; Execution Model</div>
              <div>{data.strategy?.exit_rule}</div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11.5 }}>
            {(verdict.reasons || []).map((r: string, idx: number) => (
              <div key={idx} style={{ color: verdict.status === "PASS" ? "#7ce0cf" : "#ffb3ba" }}>
                • {r}
              </div>
            ))}
            {(verdict.notes || []).map((n: string, idx: number) => (
              <div key={`n-${idx}`} className="muted" style={{ fontSize: 11 }}>
                Note: {n}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 6 KPI Cards */}
      <div className="tv-kpi-row">
        <div className="tv-kpi">
          <div className="tv-kpi-l">Net Profit ({asset} {FILTER_LABELS[filterKey] ?? filterKey} {stress ? "Stress 2x" : "Base"})</div>
          <div className={`tv-kpi-v ${Number(s.net_profit_usd) >= 0 ? "pos" : "neg"}`}>{fmtUsd(s.net_profit_usd)}</div>
          <div className="tv-kpi-s mono">
            {fmtNum(s.net_return_pct)}% | Equity: ${fmtNum(s.final_equity_usd)}
          </div>
        </div>

        <div className="tv-kpi" style={isNoise ? { opacity: 0.72 } : undefined}>
          <div className="tv-kpi-l">Days / Executed Legs {isNoise ? "(Noise <100)" : ""}</div>
          <div className="tv-kpi-v">{s.days_tested}d / {Number(s.total_trades).toLocaleString()}L</div>
          <div className="tv-kpi-s mono">
            {s.wins}W / {s.losses}L ({fmtNum(s.win_rate_pct, 2)}% WR)
          </div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Profit Factor / Sharpe</div>
          <div className={`tv-kpi-v ${Number(s.profit_factor) >= 1 ? "pos" : "neg"}`}>{fmtNum(s.profit_factor, 3)}</div>
          <div className="tv-kpi-s mono">Ann. Sharpe: {fmtNum(s.sharpe, 3)}</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Max Drawdown</div>
          <div className="tv-kpi-v neg">-{fmtNum(s.max_drawdown_pct, 2)}%</div>
          <div className="tv-kpi-s mono">MC 95th DD: -{fmtNum(s.mc_1000_p95_max_dd_pct, 2)}%</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Gross Alpha vs Costs</div>
          <div className={`tv-kpi-v ${grossPnl >= 0 ? "pos" : "neg"}`}>{fmtUsd(grossPnl)}</div>
          <div className="tv-kpi-s mono">Fees + Slip: ${fmtNum(totCosts)}</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Ex-Top-5 &amp; IS / OOS Split</div>
          <div className={`tv-kpi-v ${Number(s.ex_top5_usd) >= 0 ? "pos" : "neg"}`}>{fmtUsd(s.ex_top5_usd)}</div>
          <div className="tv-kpi-s mono">IS PF: {fmtNum(s.is_pf, 2)} | OOS PF: {fmtNum(s.oos_pf, 2)}</div>
        </div>
      </div>

      {/* Subtabs */}
      <div style={{ display: "flex", gap: 6, borderBottom: "1px solid #2a2e39", paddingBottom: 6 }}>
        <button className={`tv-tab ${subTab === "overview" ? "active" : ""}`} onClick={() => setSubTab("overview")}>
          Charts, Cross-Asset Matrix &amp; Trade History
        </button>
        <button className={`tv-tab ${subTab === "trades" ? "active" : ""}`} onClick={() => setSubTab("trades")}>
          All Executed Trades ({rawTrades.length})
        </button>
        <button className={`tv-tab ${subTab === "robustness" ? "active" : ""}`} onClick={() => setSubTab("robustness")}>
          Monte Carlo &amp; Regime Heatmap
        </button>
      </div>

      {subTab === "overview" && (
        <>
          {/* Exact 1.4fr / 1fr Chart Row from SupertrendOptionsPanel */}
          <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: 12 }}>
            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 8, height: 340, display: "flex", flexDirection: "column" }}>
              <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span>{asset}USDT Index Spot &amp; Daily Session Markers ({FILTER_LABELS[filterKey] ?? filterKey})</span>
                {selectedTradeId && (
                  <button className="tv-btn" onClick={() => setSelectedTradeId(null)}>
                    Clear Trade #{selectedTradeId}
                  </button>
                )}
              </div>
              <div style={{ flex: 1, minHeight: 0 }}>
                <TradingChart
                  symbol={`${asset}-DERIBIT`}
                  timeframe={FILTER_LABELS[filterKey] ?? filterKey}
                  strategy={data.strategy?.name ?? strategyId}
                  candles={candles}
                  sma50={[]}
                  trades={chartMarkersTrades}
                  selectedTrade={selectedChartTrade}
                  showMarkers={true}
                  showSma={false}
                  tickSize={asset === "BTC" ? 0.5 : asset === "ETH" ? 0.05 : 0.01}
                  onSelectTrade={(tr) => setSelectedTradeId(tr ? tr.id : null)}
                />
              </div>
            </div>

            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", alignItems: "center", gap: 6 }}>
                  <Activity size={14} color="#2962ff" />
                  Daily Portfolio Equity Curve ({asset} — Start $10,000)
                </div>
                <EquityChart data={equityCurve} />
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 8, fontSize: 11 }} className="mono">
                <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "6px 8px" }}>
                  <div className="muted" style={{ fontSize: 10 }}>Base vs 2x Stress</div>
                  <div>Base PF {fmtNum(baseSummary?.profit_factor ?? 0, 3)} | {fmtUsd(baseSummary?.net_profit_usd ?? 0)}</div>
                  <div>Stress PF {fmtNum(stressSummary?.profit_factor ?? 0, 3)} | {fmtUsd(stressSummary?.net_profit_usd ?? 0)}</div>
                </div>
                <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "6px 8px" }}>
                  <div className="muted" style={{ fontSize: 10 }}>1,000-Shuffle MC &amp; IS/OOS</div>
                  <div>MC 5th Ret: {fmtNum(s.mc_1000_p5_return_pct)}% | 95th DD: -{fmtNum(s.mc_1000_p95_max_dd_pct)}%</div>
                  <div>IS PF: {fmtNum(s.is_pf, 2)} | OOS PF: {fmtNum(s.oos_pf, 2)} (DSR {fmtNum(s.deflated_sharpe_prob, 2)})</div>
                </div>
              </div>
            </div>
          </div>

          {/* 3-Asset Cross-Comparison Matrix — clean tv-table-wrap */}
          <div className="tv-table-wrap">
            <table className="tv-table">
              <thead>
                <tr>
                  <th className="left">Asset ({FILTER_LABELS[filterKey] ?? filterKey})</th>
                  <th>Days / Legs</th>
                  <th>Win Rate</th>
                  <th>Gross Alpha ($)</th>
                  <th>Costs ($)</th>
                  <th>Base Net ($)</th>
                  <th>Base PF</th>
                  <th>Stress Net ($)</th>
                  <th>Stress PF</th>
                  <th>Max DD</th>
                  <th>MC 95th DD</th>
                  <th>IS -&gt; OOS PF</th>
                  <th>Ex-Top-5 ($)</th>
                </tr>
              </thead>
              <tbody>
                {assetKeys.map((a) => {
                  const bs = data.assets?.[a]?.[filterKey]?.base?.summary;
                  const ss = data.assets?.[a]?.[filterKey]?.stress?.summary;
                  if (!bs || !ss) return null;
                  const aCosts = Number(bs.total_fees_usd || 0) + Number(bs.total_slippage_usd || 0);
                  const aGross = Number(bs.net_profit_usd || 0) + aCosts;
                  const aNoise = Number(bs.total_trades || 0) < 100;
                  return (
                    <tr
                      key={a}
                      className={`clickable ${a === asset ? "selected" : ""}`}
                      onClick={() => {
                        setAsset(a);
                        setSelectedTradeId(null);
                      }}
                    >
                      <td className="left" style={{ fontWeight: 700 }}>{a}-OPTIONS</td>
                      <td style={aNoise ? { color: "#f59e0b" } : undefined}>
                        {bs.days_tested} / {Number(bs.total_trades).toLocaleString()} {aNoise ? "(<100)" : ""}
                      </td>
                      <td>{fmtNum(bs.win_rate_pct, 2)}%</td>
                      <td className={aGross >= 0 ? "pos" : "neg"}>{fmtUsd(aGross)}</td>
                      <td className="muted">${fmtNum(aCosts)}</td>
                      <td className={bs.net_profit_usd >= 0 ? "pos" : "neg"} style={{ fontWeight: 700 }}>{fmtUsd(bs.net_profit_usd)}</td>
                      <td>{fmtNum(bs.profit_factor, 3)}</td>
                      <td className={ss.net_profit_usd >= 0 ? "pos" : "neg"}>{fmtUsd(ss.net_profit_usd)}</td>
                      <td>{fmtNum(ss.profit_factor, 3)}</td>
                      <td className="neg">-{fmtNum(bs.max_drawdown_pct, 2)}%</td>
                      <td className="neg">-{fmtNum(bs.mc_1000_p95_max_dd_pct, 2)}%</td>
                      <td className="mono">{fmtNum(bs.is_pf, 2)} -&gt; {fmtNum(bs.oos_pf, 2)}</td>
                      <td className={bs.ex_top5_usd >= 0 ? "pos" : "neg"}>{fmtUsd(bs.ex_top5_usd)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}

      {subTab === "robustness" && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
          <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 12 }}>
            <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 10 }}>
              Monte Carlo Drawdown Distribution (1,000 Shuffles — {asset} {stress ? "Stress 2x" : "Base"})
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {(s.mc_dd_histogram || []).map((b: any) => (
                <div key={b.bin_label} style={{ display: "grid", gridTemplateColumns: "120px 1fr 48px", gap: 8, alignItems: "center", fontSize: 11 }}>
                  <span className="mono muted">{b.bin_label}</span>
                  <div style={{ background: "#161b26", height: 10, borderRadius: 3, overflow: "hidden" }}>
                    <div style={{ width: `${Math.min(100, Number(b.pct || 0) * 2.5)}%`, height: "100%", background: "#f23645" }} />
                  </div>
                  <span className="mono">{fmtNum(b.pct, 1)}%</span>
                </div>
              ))}
            </div>
          </div>

          <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 12 }}>
            <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 10 }}>
              Regime Heatmap (Year × Session — Greyed if &lt;100 Trades)
            </div>
            <div className="tv-table-wrap" style={{ maxHeight: 280, overflowY: "auto" }}>
              <table className="tv-table mono">
                <thead>
                  <tr>
                    <th className="left">Year</th>
                    <th className="left">Session</th>
                    <th>Trades</th>
                    <th>PF</th>
                    <th>Net ($)</th>
                  </tr>
                </thead>
                <tbody>
                  {heatmap.map((cell: any, idx: number) => (
                    <tr key={idx} style={Number(cell.trades || 0) < 100 ? { opacity: 0.55 } : undefined}>
                      <td className="left">{cell.year}</td>
                      <td className="left">{cell.session}</td>
                      <td>{cell.trades}</td>
                      <td className={Number(cell.pf) >= 1 ? "pos" : "neg"}>{fmtNum(cell.pf, 2)}</td>
                      <td className={Number(cell.net_pnl_usd) >= 0 ? "pos" : "neg"}>{fmtUsd(cell.net_pnl_usd)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Executed Trades Table — exact SupertrendOptionsPanel clean layout on both Overview & All Trades tabs */}
      {(subTab === "trades" || subTab === "overview") && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div className="tv-group" style={{ gap: 6 }}>
              <ListOrdered size={14} color="#2962ff" />
              <strong>
                {asset} Executed Option Trades ({filteredTrades.length} / {rawTrades.length})
              </strong>
            </div>
            <div className="tv-group" style={{ gap: 4 }}>
              <button className={`tv-tf-btn ${tradeFilter === "all" ? "active" : ""}`} onClick={() => setTradeFilter("all")}>All Trades</button>
              <button className={`tv-tf-btn ${tradeFilter === "win" ? "active" : ""}`} onClick={() => setTradeFilter("win")}>Winners</button>
              <button className={`tv-tf-btn ${tradeFilter === "loss" ? "active" : ""}`} onClick={() => setTradeFilter("loss")}>Losers</button>
              <button className="tv-btn" onClick={handleExportCsv}>
                <Download size={12} /> Export CSV
              </button>
            </div>
          </div>

          <div className="tv-table-wrap" style={{ maxHeight: subTab === "trades" ? 640 : 340, overflowY: "auto" }}>
            <table className="tv-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th className="left">Deribit Instrument</th>
                  <th>Side</th>
                  <th className="left">Entry UTC</th>
                  <th className="left">Exit UTC</th>
                  <th>Entry $</th>
                  <th>Exit $</th>
                  <th>Costs</th>
                  <th>Gross PnL</th>
                  <th>Net PnL</th>
                  <th className="left">Exit Reason</th>
                </tr>
              </thead>
              <tbody>
                {(subTab === "trades" ? filteredTrades : filteredTrades.slice(0, 300)).map((t, idx) => {
                  const tid = Number(t.trade_id ?? idx + 1);
                  const costs = Number(t.fees_usd || 0) + Number(t.slippage_usd || 0) + Number(t.delivery_fee_usd || 0);
                  return (
                    <tr
                      key={tid}
                      className={`clickable ${selectedTradeId === tid ? "selected" : ""}`}
                      onClick={() => setSelectedTradeId(tid)}
                    >
                      <td>#{tid}</td>
                      <td className="left mono" style={{ fontWeight: 700 }}>{fmtVal(t.instrument_name)}</td>
                      <td>{fmtVal(t.side)}</td>
                      <td className="left mono muted">{fmtUtc(t.entry_time)}</td>
                      <td className="left mono muted">{fmtUtc(t.exit_time)}</td>
                      <td className="mono">${fmtNum(t.entry_price, 2)}</td>
                      <td className="mono">${fmtNum(t.exit_price, 2)}</td>
                      <td className="muted">-${fmtNum(costs, 2)}</td>
                      <td className={Number(t.gross_pnl_usd) >= 0 ? "pos" : "neg"}>{fmtUsd(t.gross_pnl_usd)}</td>
                      <td className={Number(t.net_pnl_usd) >= 0 ? "pos" : "neg"} style={{ fontWeight: 700 }}>{fmtUsd(t.net_pnl_usd)}</td>
                      <td className="left">{fmtVal(t.exit_reason)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Per-Trade Deribit Details Drawer (only appears when user clicks a trade row) */}
      {selectedRawTrade && (
        <div
          style={{
            position: "fixed",
            right: 0,
            top: 44,
            bottom: 0,
            width: 390,
            background: "#131722",
            borderLeft: "1px solid #2a2e39",
            padding: 14,
            overflowY: "auto",
            zIndex: 50,
            fontSize: 11.5,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
            <strong>Per-Trade Deribit Details #{selectedTradeId}</strong>
            <button className="tv-tf-btn" onClick={() => setSelectedTradeId(null)}>
              <X size={13} />
            </button>
          </div>
          <div className="mono" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div>Instrument: {fmtVal(selectedRawTrade.instrument_name)}</div>
            <div>Side / Qty: {fmtVal(selectedRawTrade.side)} / {fmtVal(selectedRawTrade.qty)}</div>
            <div>Entry UTC: {fmtUtc(selectedRawTrade.entry_time)}</div>
            <div>Exit UTC: {fmtUtc(selectedRawTrade.exit_time)}</div>
            <div>Entry Price: ${fmtNum(selectedRawTrade.entry_price, 4)}</div>
            <div>Exit Price: ${fmtNum(selectedRawTrade.exit_price, 4)}</div>
            <div>Fees (Bybit): {fmtUsd(-Number(selectedRawTrade.fees_usd || 0))} (Cap Hit: {String(Boolean(selectedRawTrade.cap_hit))})</div>
            <div>Slippage: {fmtUsd(-Number(selectedRawTrade.slippage_usd || 0))}</div>
            <div>Margin Used: ${fmtNum(selectedRawTrade.margin_used_usd)}</div>
            <div>Net PnL: <span className={Number(selectedRawTrade.net_pnl_usd) >= 0 ? "pos" : "neg"}>{fmtUsd(selectedRawTrade.net_pnl_usd)}</span></div>
            <div>Exit Reason: {fmtVal(selectedRawTrade.exit_reason)}</div>
            <div>Loss Cause: {fmtVal(selectedRawTrade.loss_cause)}</div>
            <hr style={{ borderColor: "#2a2e39", margin: "4px 0" }} />
            <div>Mark IV (Entry): {fmtVal(selectedRawTrade.entry_chain_snapshot?.[0]?.mark_iv)}</div>
            <div>Delta (Entry): {fmtVal(selectedRawTrade.entry_chain_snapshot?.[0]?.delta)}</div>
            <div>DTE (Entry): {fmtVal(selectedRawTrade.entry_chain_snapshot?.[0]?.dte)}</div>
            <div>Gamma: {fmtVal(selectedRawTrade.entry_chain_snapshot?.[0]?.gamma)}</div>
            <div>Vega: {fmtVal(selectedRawTrade.entry_chain_snapshot?.[0]?.vega)}</div>
            <div>Theta: {fmtVal(selectedRawTrade.entry_chain_snapshot?.[0]?.theta)}</div>
          </div>
        </div>
      )}
    </div>
  );
}
