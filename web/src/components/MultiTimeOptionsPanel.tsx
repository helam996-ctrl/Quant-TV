"use client";

import React, { useMemo, useState } from "react";
import { ShieldCheck, Trash2, Layers, Activity, ListOrdered, Clock } from "lucide-react";
import TradingChart, { Candle, TradeItem } from "@/components/TradingChart";
import EquityChart from "@/components/EquityChart";

export interface MultiTimeDaily {
  day_idx: number;
  date: string;
  entry_time: number;
  exit_time: number;
  tranches: number;
  legs: number;
  spot_start: number;
  spot_eod: number;
  premium_collected_usd: number;
  trailed_legs: number;
  sl_2x_hits: number;
  trailed_be_hits: number;
  eod_exits: number;
  gross_pnl_usd: number;
  costs_usd: number;
  net_pnl_usd: number;
  return_pct: number;
  equity_after: number;
}

export interface TrancheStats {
  legs: number;
  wins: number;
  win_rate_pct: number;
  sl_2x: number;
  trailed_be_sl: number;
  trailed_total: number;
  eod_exit: number;
  gross_pnl_usd: number;
  costs_usd: number;
  net_pnl_usd: number;
}

export interface MultiTimeAssetSummary {
  underlying: string;
  stress: boolean;
  days_tested: number;
  total_legs: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  net_profit_usd: number;
  net_return_pct: number;
  final_equity_usd: number;
  profit_factor: number;
  sharpe_annualized: number;
  max_drawdown_pct: number;
  max_drawdown_usd: number;
  total_costs_usd: number;
  ex_top5_winners_usd: number;
  total_trailed_legs: number;
  exits_sl_2x: number;
  exits_trailed_be_sl: number;
  exits_eod_2345: number;
  half1_net_usd: number;
  half1_pf: number;
  half2_net_usd: number;
  half2_pf: number;
  mc_1000_p5_return_pct: number;
  mc_1000_p95_max_dd_pct: number;
}

export interface MultiTimeRegimeBundle {
  summary: MultiTimeAssetSummary;
  tranches: Record<string, TrancheStats>;
  daily: MultiTimeDaily[];
  equity_curve: { time: number; value: number }[];
  candles: Candle[];
}

export interface MultiTimeResultsPayload {
  available: boolean;
  generated_at_utc?: string;
  strategy?: {
    id: string;
    name: string;
    entry_rule: string;
    sl_rule: string;
    exit_rule: string;
  };
  verdict?: {
    id: string;
    name: string;
    status: "PASS" | "FAIL";
    headline: string;
    passing_assets: string[];
    reasons: string[];
    notes: string[];
  };
  assets?: Record<string, { base: MultiTimeRegimeBundle; stress: MultiTimeRegimeBundle }>;
}

type DayFilter = "all" | "win" | "loss" | "sl2x" | "clean";
type SubTab = "overview" | "daily";

function fmtUsd(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return "—";
  const sign = v > 0 ? "+" : v < 0 ? "-" : "";
  return `${sign}$${Math.abs(v).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

function fmtNum(v: number, digits = 2): string {
  if (!Number.isFinite(v)) return "—";
  return v.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

const TRANCHE_LABELS: Record<string, string> = {
  T1_0805: "Tranche 1 (08:05 UTC)",
  T2_1005: "Tranche 2 (10:05 UTC)",
  T3_1305: "Tranche 3 (13:05 UTC)",
  T4_1505: "Tranche 4 (15:05 UTC)",
};

export default function MultiTimeOptionsPanel({
  data,
  onDelete,
}: {
  data: MultiTimeResultsPayload;
  onDelete: () => Promise<void>;
}) {
  const assetKeys = useMemo(() => Object.keys(data.assets ?? {}), [data.assets]);
  const [asset, setAsset] = useState<string>(assetKeys[0] ?? "BTC");
  const [stress, setStress] = useState<boolean>(false);
  const [subTab, setSubTab] = useState<SubTab>("overview");
  const [dayFilter, setDayFilter] = useState<DayFilter>("all");
  const [selectedDay, setSelectedDay] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [deleting, setDeleting] = useState<boolean>(false);

  const assetObj = data.assets?.[asset];
  const activeBundle = stress ? assetObj?.stress : assetObj?.base;
  const baseSummary = assetObj?.base?.summary;
  const stressSummary = assetObj?.stress?.summary;
  const s = activeBundle?.summary;
  const daily = activeBundle?.daily ?? [];

  const mappedTrades: TradeItem[] = useMemo(() => {
    let cum = 0;
    return daily.map((d) => {
      cum += d.net_pnl_usd;
      return {
        id: d.day_idx,
        side: d.spot_eod >= d.spot_start ? "Long" : "Short",
        entry_bar: d.day_idx,
        exit_bar: d.day_idx + 1,
        entry_time: d.entry_time,
        exit_time: d.exit_time,
        entry_price: d.spot_start,
        exit_price: d.spot_eod,
        sl_price: null,
        tp_price: null,
        qty: d.legs,
        fees_usd: d.costs_usd,
        funding_paid_usd: 0,
        gross_pnl_usd: d.gross_pnl_usd,
        net_pnl_usd: d.net_pnl_usd,
        return_pct: d.return_pct,
        cum_pnl_usd: Number(cum.toFixed(2)),
        bars_held: 1,
        exit_reason: `${d.sl_2x_hits} SL2x / ${d.trailed_be_hits} BE / ${d.eod_exits} EOD`,
      };
    });
  }, [daily]);

  const selectedChartTrade = useMemo(
    () => mappedTrades.find((t) => t.id === selectedDay) ?? null,
    [mappedTrades, selectedDay]
  );

  const filteredDays = useMemo(() => {
    if (dayFilter === "win") return daily.filter((d) => d.net_pnl_usd > 0);
    if (dayFilter === "loss") return daily.filter((d) => d.net_pnl_usd <= 0);
    if (dayFilter === "sl2x") return daily.filter((d) => d.sl_2x_hits > 0);
    if (dayFilter === "clean") return daily.filter((d) => d.sl_2x_hits === 0);
    return daily;
  }, [daily, dayFilter]);

  if (!data.available || !s || !activeBundle) {
    return (
      <div style={{ flex: 1, display: "grid", placeItems: "center", color: "#787b86", padding: 24 }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 15, fontWeight: 700, color: "#d1d4dc", marginBottom: 6 }}>
            No Multi-Time Option Strategy Loaded
          </div>
          <div style={{ fontSize: 12 }}>
            Run <code className="mono">python3.11 research/multi_time_options.py</code> to generate results.
          </div>
        </div>
      </div>
    );
  }

  const verdict = data.verdict;
  const totalPrem = daily.reduce((acc, d) => acc + d.premium_collected_usd, 0);
  const totalGross = daily.reduce((acc, d) => acc + d.gross_pnl_usd, 0);

  return (
    <div style={{ flex: 1, overflowY: "auto", padding: "10px 14px", display: "flex", flexDirection: "column", gap: 12 }}>
      {/* Top Toolbar */}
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
          <Clock size={15} color="#2962ff" />
          <strong style={{ fontSize: 13 }}>{data.strategy?.name ?? "Crypto Multi-Time Short Strangle"}</strong>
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
                setSelectedDay(null);
              }}
            >
              {a}-OPTIONS ({data.assets?.[a]?.base.summary.days_tested ?? 0}d)
            </button>
          ))}
          <div className="tv-sep" />
          <button
            className={`tv-btn ${stress ? "stress-on" : ""}`}
            onClick={() => setStress((v) => !v)}
          >
            {stress ? "Cost: Stress 2x" : "Cost: Base (Maker Entry/EOD)"}
          </button>
        </div>

        <div className="tv-group" style={{ gap: 8 }}>
          {confirmDelete ? (
            <>
              <button
                className="tv-btn stress-on"
                disabled={deleting}
                onClick={async () => {
                  setDeleting(true);
                  await onDelete();
                  setDeleting(false);
                  setConfirmDelete(false);
                }}
              >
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
              5m Strictly Causal Mark-Price Monitoring | Initial $10,000 | 4 x 0.25x Daily Notional
            </span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 8, marginBottom: 8 }}>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>4-Tranche Entry & Strike Selection</div>
              <div>{data.strategy?.entry_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Per-Leg Mark SL & 50% Trailing Rule</div>
              <div>{data.strategy?.sl_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Intraday Exit & Maker Execution</div>
              <div>{data.strategy?.exit_rule}</div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11.5 }}>
            {verdict.reasons.map((r, idx) => (
              <div key={idx} style={{ color: verdict.status === "PASS" ? "#7ce0cf" : "#ffb3ba" }}>
                • {r}
              </div>
            ))}
            {verdict.notes.map((n, idx) => (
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
          <div className="tv-kpi-l">Net Profit ({asset} {stress ? "Stress 2x" : "Base"})</div>
          <div className={`tv-kpi-v ${s.net_profit_usd >= 0 ? "pos" : "neg"}`}>{fmtUsd(s.net_profit_usd)}</div>
          <div className="tv-kpi-s mono">
            {fmtNum(s.net_return_pct)}% | Equity: ${fmtNum(s.final_equity_usd)}
          </div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Days / Total Sold Legs</div>
          <div className="tv-kpi-v">{s.days_tested}d / {s.total_legs.toLocaleString()}</div>
          <div className="tv-kpi-s mono">
            {s.wins}W / {s.losses}L ({fmtNum(s.win_rate_pct, 2)}% Day WR)
          </div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Profit Factor / Sharpe</div>
          <div className={`tv-kpi-v ${s.profit_factor >= 1 ? "pos" : "neg"}`}>{fmtNum(s.profit_factor, 3)}</div>
          <div className="tv-kpi-s mono">Ann. Sharpe: {fmtNum(s.sharpe_annualized, 3)}</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Max Drawdown</div>
          <div className="tv-kpi-v neg">-{fmtNum(s.max_drawdown_pct, 2)}%</div>
          <div className="tv-kpi-s mono">-${fmtNum(s.max_drawdown_usd)}</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Leg Exit Breakdown</div>
          <div className="tv-kpi-v" style={{ fontSize: 13.5 }}>
            {s.exits_sl_2x} SL2x / {s.exits_trailed_be_sl} BE / {s.exits_eod_2345} EOD
          </div>
          <div className="tv-kpi-s mono">Trailed 50% Triggered: {s.total_trailed_legs.toLocaleString()} legs</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Gross vs Costs (Collected)</div>
          <div className={`tv-kpi-v ${totalGross >= 0 ? "pos" : "neg"}`}>{fmtUsd(totalGross)}</div>
          <div className="tv-kpi-s mono">
            Prem: ${fmtNum(totalPrem)} | Costs: ${fmtNum(s.total_costs_usd)}
          </div>
        </div>
      </div>

      {/* Subtabs */}
      <div style={{ display: "flex", gap: 6, borderBottom: "1px solid #2a2e39", paddingBottom: 6 }}>
        {(
          [
            ["overview", "Charts, Tranches & Cross-Asset Comparison"],
            ["daily", `All Daily Cycles (${daily.length})`],
          ] as [SubTab, string][]
        ).map(([k, label]) => (
          <button
            key={k}
            className={`tv-tab ${subTab === k ? "active" : ""}`}
            onClick={() => setSubTab(k)}
          >
            {label}
          </button>
        ))}
      </div>

      {subTab === "overview" && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: 12 }}>
            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 8, height: 340, display: "flex", flexDirection: "column" }}>
              <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", justifyContent: "space-between" }}>
                <span>{asset}-PERP Daily Spot & Daily Cycle Markers</span>
                {selectedDay && (
                  <button className="tv-btn" onClick={() => setSelectedDay(null)}>
                    Clear Day #{selectedDay}
                  </button>
                )}
              </div>
              <div style={{ flex: 1, minHeight: 0 }}>
                <TradingChart
                  symbol={`${asset}-MULTI-TIME`}
                  timeframe="4-Tranches/Day"
                  strategy="Multi-Time Short Strangle"
                  candles={activeBundle.candles}
                  sma50={[]}
                  trades={mappedTrades}
                  selectedTrade={selectedChartTrade}
                  showMarkers={true}
                  showSma={false}
                  tickSize={asset === "BTC" ? 0.5 : asset === "ETH" ? 0.05 : 0.01}
                  onSelectTrade={(tr) => setSelectedDay(tr ? tr.id : null)}
                />
              </div>
            </div>

            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", alignItems: "center", gap: 6 }}>
                  <Activity size={14} color="#2962ff" />
                  Daily Equity Curve ({asset} — Start $10,000)
                </div>
                <EquityChart data={activeBundle.equity_curve} />
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 8, fontSize: 11 }} className="mono">
                <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "6px 8px" }}>
                  <div className="muted" style={{ fontSize: 10 }}>Base vs 2x Stress</div>
                  <div>Base PF {fmtNum(baseSummary?.profit_factor ?? 0, 3)} | {fmtUsd(baseSummary?.net_profit_usd ?? 0)}</div>
                  <div>Stress PF {fmtNum(stressSummary?.profit_factor ?? 0, 3)} | {fmtUsd(stressSummary?.net_profit_usd ?? 0)}</div>
                </div>
                <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "6px 8px" }}>
                  <div className="muted" style={{ fontSize: 10 }}>Split-Half & 1,000-Shuffle MC</div>
                  <div>H1: {fmtUsd(s.half1_net_usd)} (PF {fmtNum(s.half1_pf, 2)}) | H2: {fmtUsd(s.half2_net_usd)} (PF {fmtNum(s.half2_pf, 2)})</div>
                  <div>MC 5th Ret: {fmtNum(s.mc_1000_p5_return_pct)}% | 95th DD: -{fmtNum(s.mc_1000_p95_max_dd_pct)}%</div>
                </div>
              </div>
            </div>
          </div>

          {/* 4-Tranche Time-Slot Attribution Table */}
          <div className="tv-table-wrap">
            <table className="tv-table">
              <thead>
                <tr>
                  <th className="left">UTC Entry Tranche ({asset})</th>
                  <th>Sold Legs</th>
                  <th>Leg Win Rate</th>
                  <th>Initial 2x SL</th>
                  <th>Trailed 50% (Total / BE SL Hit)</th>
                  <th>EOD 23:45 Exits</th>
                  <th>Gross PnL ($)</th>
                  <th>Fees + Slip ($)</th>
                  <th>Net PnL ($)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(activeBundle.tranches).map(([tkey, td]) => (
                  <tr key={tkey}>
                    <td className="left" style={{ fontWeight: 700 }}>{TRANCHE_LABELS[tkey] ?? tkey}</td>
                    <td>{td.legs.toLocaleString()}</td>
                    <td>{fmtNum(td.win_rate_pct, 2)}%</td>
                    <td className="neg">{td.sl_2x.toLocaleString()}</td>
                    <td className="mono">{td.trailed_total.toLocaleString()} / {td.trailed_be_sl.toLocaleString()}</td>
                    <td className="pos">{td.eod_exit.toLocaleString()}</td>
                    <td className={td.gross_pnl_usd >= 0 ? "pos" : "neg"}>{fmtUsd(td.gross_pnl_usd)}</td>
                    <td className="muted">${fmtNum(td.costs_usd)}</td>
                    <td className={td.net_pnl_usd >= 0 ? "pos" : "neg"} style={{ fontWeight: 700 }}>{fmtUsd(td.net_pnl_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* All 3 Assets Comparison */}
          <div className="tv-table-wrap">
            <table className="tv-table">
              <thead>
                <tr>
                  <th className="left">Asset</th>
                  <th>Days</th>
                  <th>Total Legs</th>
                  <th>Day WR</th>
                  <th>Base Net ($)</th>
                  <th>Base PF</th>
                  <th>Stress Net ($)</th>
                  <th>Stress PF</th>
                  <th>Max DD</th>
                  <th>MC 95th DD</th>
                  <th>SL2x / BE / EOD</th>
                  <th>Ex-Top-5 ($)</th>
                </tr>
              </thead>
              <tbody>
                {assetKeys.map((a) => {
                  const b = data.assets?.[a]?.base.summary;
                  const st = data.assets?.[a]?.stress.summary;
                  if (!b || !st) return null;
                  return (
                    <tr
                      key={a}
                      className={`clickable ${asset === a ? "selected" : ""}`}
                      onClick={() => setAsset(a)}
                    >
                      <td className="left" style={{ fontWeight: 700 }}>{a} Options</td>
                      <td>{b.days_tested}</td>
                      <td>{b.total_legs.toLocaleString()}</td>
                      <td>{fmtNum(b.win_rate_pct, 2)}%</td>
                      <td className={b.net_profit_usd >= 0 ? "pos" : "neg"}>{fmtUsd(b.net_profit_usd)}</td>
                      <td>{fmtNum(b.profit_factor, 3)}</td>
                      <td className={st.net_profit_usd >= 0 ? "pos" : "neg"}>{fmtUsd(st.net_profit_usd)}</td>
                      <td>{fmtNum(st.profit_factor, 3)}</td>
                      <td className="neg">-{fmtNum(b.max_drawdown_pct, 2)}%</td>
                      <td className="neg">-{fmtNum(b.mc_1000_p95_max_dd_pct, 2)}%</td>
                      <td className="mono">{b.exits_sl_2x} / {b.exits_trailed_be_sl} / {b.exits_eod_2345}</td>
                      <td className={b.ex_top5_winners_usd >= 0 ? "pos" : "neg"}>{fmtUsd(b.ex_top5_winners_usd)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}

      {(subTab === "daily" || subTab === "overview") && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div className="tv-group" style={{ gap: 6 }}>
              <ListOrdered size={14} color="#2962ff" />
              <strong>{asset} Daily Cycles Ledger ({filteredDays.length} / {daily.length})</strong>
            </div>
            <div className="tv-group" style={{ gap: 4 }}>
              {(
                [
                  ["all", "All Days"],
                  ["win", "Winners"],
                  ["loss", "Losers"],
                  ["sl2x", "Had 2x SL"],
                  ["clean", "Zero 2x SL"],
                ] as [DayFilter, string][]
              ).map(([fk, fl]) => (
                <button
                  key={fk}
                  className={`tv-tf-btn ${dayFilter === fk ? "active" : ""}`}
                  onClick={() => setDayFilter(fk)}
                >
                  {fl}
                </button>
              ))}
            </div>
          </div>

          <div className="tv-table-wrap" style={{ maxHeight: subTab === "daily" ? 640 : 340, overflowY: "auto" }}>
            <table className="tv-table">
              <thead>
                <tr>
                  <th>Day</th>
                  <th className="left">UTC Date</th>
                  <th>Tranches / Legs</th>
                  <th>Spot 08:05 → 23:45</th>
                  <th>Prem Collected</th>
                  <th>SL 2x / BE / EOD</th>
                  <th>Gross PnL</th>
                  <th>Costs</th>
                  <th>Net PnL</th>
                  <th>Ret %</th>
                  <th>Equity</th>
                </tr>
              </thead>
              <tbody>
                {filteredDays.map((d) => (
                  <tr
                    key={d.day_idx}
                    className={`clickable ${selectedDay === d.day_idx ? "selected" : ""}`}
                    onClick={() => setSelectedDay(d.day_idx)}
                  >
                    <td>#{d.day_idx}</td>
                    <td className="left mono">{d.date}</td>
                    <td>{d.tranches}T / {d.legs}L</td>
                    <td className="mono">{fmtNum(d.spot_start, 2)} → {fmtNum(d.spot_eod, 2)}</td>
                    <td className="mono">${fmtNum(d.premium_collected_usd)}</td>
                    <td className="mono">{d.sl_2x_hits} / {d.trailed_be_hits} / {d.eod_exits}</td>
                    <td className={d.gross_pnl_usd >= 0 ? "pos" : "neg"}>{fmtUsd(d.gross_pnl_usd)}</td>
                    <td className="muted">${fmtNum(d.costs_usd)}</td>
                    <td className={d.net_pnl_usd >= 0 ? "pos" : "neg"} style={{ fontWeight: 700 }}>{fmtUsd(d.net_pnl_usd)}</td>
                    <td className={d.return_pct >= 0 ? "pos" : "neg"}>{fmtNum(d.return_pct, 2)}%</td>
                    <td className="mono">${fmtNum(d.equity_after)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
