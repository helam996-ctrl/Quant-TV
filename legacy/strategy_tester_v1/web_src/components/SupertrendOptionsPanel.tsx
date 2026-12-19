"use client";

import React, { useMemo, useState } from "react";
import { ShieldCheck, Trash2, Activity, ListOrdered, TrendingUp } from "lucide-react";
import TradingChart, { Candle, TradeItem } from "@/components/TradingChart";
import EquityChart from "@/components/EquityChart";

export interface StDailyLog {
  day_idx: number;
  date: string;
  entry_time: number;
  exit_time: number;
  legs: number;
  flips: number;
  spot_open: number;
  spot_eod: number;
  premium_collected_usd: number;
  gross_pnl_usd: number;
  costs_usd: number;
  net_pnl_usd: number;
  return_pct: number;
  equity_after: number;
}

export interface StSideBreakdown {
  legs: number;
  wins: number;
  gross_pnl: number;
  costs: number;
  net_pnl: number;
}

export interface StComboSummary {
  underlying: string;
  timeframe: string;
  stress: boolean;
  days_tested: number;
  total_legs: number;
  total_flips: number;
  avg_flips_per_day: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  gross_pnl_usd: number;
  total_costs_usd: number;
  net_profit_usd: number;
  net_return_pct: number;
  final_equity_usd: number;
  profit_factor: number;
  sharpe_annualized: number;
  max_drawdown_pct: number;
  max_drawdown_usd: number;
  ex_top5_winners_usd: number;
  half1_net_usd: number;
  half1_pf: number;
  half2_net_usd: number;
  half2_pf: number;
  mc_1000_p5_return_pct: number;
  mc_1000_p95_max_dd_pct: number;
  puts: StSideBreakdown;
  calls: StSideBreakdown;
}

export interface StRegimeBundle {
  summary: StComboSummary;
  daily: StDailyLog[];
  equity_curve: { time: number; value: number }[];
  candles: Candle[];
}

export interface SupertrendOptionsPayload {
  available: boolean;
  generated_at_utc?: string;
  strategy?: {
    id: string;
    name: string;
    entry_rule: string;
    flip_rule: string;
    exit_rule: string;
  };
  verdict?: {
    id: string;
    name: string;
    status: "PASS" | "FAIL";
    headline: string;
    passing_combos: string[];
    reasons: string[];
    notes: string[];
  };
  assets?: Record<string, Record<string, { base: StRegimeBundle; stress: StRegimeBundle }>>;
}

type DayFilter = "all" | "win" | "loss" | "highflip" | "zeroflip";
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

export default function SupertrendOptionsPanel({
  data,
  onDelete,
}: {
  data: SupertrendOptionsPayload;
  onDelete: () => Promise<void>;
}) {
  const assetKeys = useMemo(() => {
    const keys = Object.keys(data.assets ?? {});
    return keys.includes("ETH") ? ["ETH", ...keys.filter((k) => k !== "ETH")] : keys;
  }, [data.assets]);
  const [asset, setAsset] = useState<string>(assetKeys[0] ?? "ETH");
  const [tf, setTf] = useState<string>("5m");
  const [stress, setStress] = useState<boolean>(false);
  const [subTab, setSubTab] = useState<SubTab>("overview");
  const [dayFilter, setDayFilter] = useState<DayFilter>("all");
  const [selectedDay, setSelectedDay] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [deleting, setDeleting] = useState<boolean>(false);

  const tfObj = data.assets?.[asset]?.[tf];
  const activeBundle = stress ? tfObj?.stress : tfObj?.base;
  const baseSummary = tfObj?.base?.summary;
  const stressSummary = tfObj?.stress?.summary;
  const s = activeBundle?.summary;
  const daily = activeBundle?.daily ?? [];

  const mappedTrades: TradeItem[] = useMemo(() => {
    let cum = 0;
    return daily.map((d) => {
      cum += d.net_pnl_usd;
      return {
        id: d.day_idx,
        side: d.spot_eod >= d.spot_open ? "Long" : "Short",
        entry_bar: d.day_idx,
        exit_bar: d.day_idx + 1,
        entry_time: d.entry_time,
        exit_time: d.exit_time,
        entry_price: d.spot_open,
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
        exit_reason: `${d.flips} ST Flips | EOD 23:45`,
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
    if (dayFilter === "highflip") return daily.filter((d) => d.flips >= 4);
    if (dayFilter === "zeroflip") return daily.filter((d) => d.flips === 0);
    return daily;
  }, [daily, dayFilter]);

  if (!data.available || !s || !activeBundle) {
    return (
      <div style={{ flex: 1, display: "grid", placeItems: "center", color: "#787b86", padding: 24 }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 15, fontWeight: 700, color: "#d1d4dc", marginBottom: 6 }}>
            No Supertrend Option Selling Results Loaded
          </div>
          <div style={{ fontSize: 12 }}>
            Run <code className="mono">python3.11 research/supertrend_options.py</code> to generate results.
          </div>
        </div>
      </div>
    );
  }

  const verdict = data.verdict;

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
          <TrendingUp size={15} color="#2962ff" />
          <strong style={{ fontSize: 13 }}>{data.strategy?.name ?? "Supertrend (10,3) Option Selling"}</strong>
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
              {a}-OPTIONS
            </button>
          ))}
          <div className="tv-sep" />
          <span className="muted" style={{ fontSize: 11 }}>Timeframe:</span>
          {["5m", "15m"].map((t) => (
            <button
              key={t}
              className={`tv-tf-btn ${tf === t ? "active" : ""}`}
              onClick={() => {
                setTf(t);
                setSelectedDay(null);
              }}
            >
              {t}
            </button>
          ))}
          <div className="tv-sep" />
          <button
            className={`tv-btn ${stress ? "stress-on" : ""}`}
            onClick={() => setStress((v) => !v)}
          >
            {stress ? "Cost: Stress 2x" : "Cost: Base (0.5% ATM Spread)"}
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
              08:05–23:45 UTC | 746 Days | 1x Underlying Notional
            </span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 8, marginBottom: 8 }}>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Session Open ATM Entry</div>
              <div>{data.strategy?.entry_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Stop-and-Reverse Flip Rules</div>
              <div>{data.strategy?.flip_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>EOD Cutoff & Execution Model</div>
              <div>{data.strategy?.exit_rule}</div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 3, fontSize: 11.5 }}>
            {verdict.reasons.map((r, idx) => (
              <div key={idx} style={{ color: r.includes("ETH 5m") ? "#f59e0b" : "#ffb3ba" }}>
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
          <div className="tv-kpi-l">Net Profit ({asset} {tf} {stress ? "Stress 2x" : "Base"})</div>
          <div className={`tv-kpi-v ${s.net_profit_usd >= 0 ? "pos" : "neg"}`}>{fmtUsd(s.net_profit_usd)}</div>
          <div className="tv-kpi-s mono">
            {fmtNum(s.net_return_pct)}% | Equity: ${fmtNum(s.final_equity_usd)}
          </div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Sessions / Flips</div>
          <div className="tv-kpi-v">{s.days_tested}d / {s.total_legs.toLocaleString()}L</div>
          <div className="tv-kpi-s mono">
            {s.wins}W / {s.losses}L ({fmtNum(s.win_rate_pct, 2)}% WR) | {s.avg_flips_per_day}/day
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
          <div className="tv-kpi-l">Gross Alpha vs Costs</div>
          <div className={`tv-kpi-v ${s.gross_pnl_usd >= 0 ? "pos" : "neg"}`}>{fmtUsd(s.gross_pnl_usd)}</div>
          <div className="tv-kpi-s mono">Fees + Spread: ${fmtNum(s.total_costs_usd)}</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Ex-Top-5 & Half Split</div>
          <div className={`tv-kpi-v ${s.ex_top5_winners_usd >= 0 ? "pos" : "neg"}`}>
            {fmtUsd(s.ex_top5_winners_usd)}
          </div>
          <div className="tv-kpi-s mono">
            H1: {fmtUsd(s.half1_net_usd, 0)} | H2: {fmtUsd(s.half2_net_usd, 0)}
          </div>
        </div>
      </div>

      {/* Subtabs */}
      <div style={{ display: "flex", gap: 6, borderBottom: "1px solid #2a2e39", paddingBottom: 6 }}>
        {(
          [
            ["overview", "Charts, Side Attribution & 5m vs 15m Matrix"],
            ["daily", `All Daily Sessions (${daily.length})`],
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
                <span>{asset}USDT Perpetual Spot & Daily Session Markers ({tf} Supertrend)</span>
                {selectedDay && (
                  <button className="tv-btn" onClick={() => setSelectedDay(null)}>
                    Clear Day #{selectedDay}
                  </button>
                )}
              </div>
              <div style={{ flex: 1, minHeight: 0 }}>
                <TradingChart
                  symbol={`${asset}-ST-${tf}`}
                  timeframe={tf}
                  strategy="Supertrend (10,3) ATM Sell"
                  candles={activeBundle.candles}
                  sma50={[]}
                  trades={mappedTrades}
                  selectedTrade={selectedChartTrade}
                  showMarkers={true}
                  showSma={false}
                  tickSize={asset === "BTC" ? 0.5 : 0.05}
                  onSelectTrade={(tr) => setSelectedDay(tr ? tr.id : null)}
                />
              </div>
            </div>

            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", alignItems: "center", gap: 6 }}>
                  <Activity size={14} color="#2962ff" />
                  Daily Portfolio Equity Curve ({asset} {tf} — Start $10,000)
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
                  <div className="muted" style={{ fontSize: 10 }}>1,000-Shuffle MC & Side Split</div>
                  <div>MC 5th Ret: {fmtNum(s.mc_1000_p5_return_pct)}% | 95th DD: -{fmtNum(s.mc_1000_p95_max_dd_pct)}%</div>
                  <div>Puts: {fmtUsd(s.puts.net_pnl)} | Calls: {fmtUsd(s.calls.net_pnl)}</div>
                </div>
              </div>
            </div>
          </div>

          {/* 4-Combo Cross-Comparison Matrix (ETH 5m/15m, BTC 5m/15m) */}
          <div className="tv-table-wrap">
            <table className="tv-table">
              <thead>
                <tr>
                  <th className="left">Asset / TF</th>
                  <th>Days / Legs</th>
                  <th>Flips / Day</th>
                  <th>Day WR</th>
                  <th>Gross Alpha ($)</th>
                  <th>Costs ($)</th>
                  <th>Base Net ($)</th>
                  <th>Base PF</th>
                  <th>Stress Net ($)</th>
                  <th>Stress PF</th>
                  <th>Max DD</th>
                  <th>MC 95th DD</th>
                  <th>Ex-Top-5 ($)</th>
                </tr>
              </thead>
              <tbody>
                {["ETH", "BTC"].flatMap((a) =>
                  ["5m", "15m"].map((t) => {
                    const b = data.assets?.[a]?.[t]?.base?.summary;
                    const st = data.assets?.[a]?.[t]?.stress?.summary;
                    if (!b || !st) return null;
                    const isActive = asset === a && tf === t;
                    return (
                      <tr
                        key={`${a}-${t}`}
                        className={`clickable ${isActive ? "selected" : ""}`}
                        onClick={() => {
                          setAsset(a);
                          setTf(t);
                          setSelectedDay(null);
                        }}
                      >
                        <td className="left" style={{ fontWeight: 700 }}>{a} {t}</td>
                        <td>{b.days_tested} / {b.total_legs.toLocaleString()}</td>
                        <td>{b.avg_flips_per_day}</td>
                        <td>{fmtNum(b.win_rate_pct, 2)}%</td>
                        <td className={b.gross_pnl_usd >= 0 ? "pos" : "neg"}>{fmtUsd(b.gross_pnl_usd)}</td>
                        <td className="muted">${fmtNum(b.total_costs_usd)}</td>
                        <td className={b.net_profit_usd >= 0 ? "pos" : "neg"} style={{ fontWeight: 700 }}>{fmtUsd(b.net_profit_usd)}</td>
                        <td>{fmtNum(b.profit_factor, 3)}</td>
                        <td className={st.net_profit_usd >= 0 ? "pos" : "neg"}>{fmtUsd(st.net_profit_usd)}</td>
                        <td>{fmtNum(st.profit_factor, 3)}</td>
                        <td className="neg">-{fmtNum(b.max_drawdown_pct, 2)}%</td>
                        <td className="neg">-{fmtNum(b.mc_1000_p95_max_dd_pct, 2)}%</td>
                        <td className={b.ex_top5_winners_usd >= 0 ? "pos" : "neg"}>{fmtUsd(b.ex_top5_winners_usd)}</td>
                      </tr>
                    );
                  })
                )}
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
              <strong>{asset} {tf} Daily Sessions ({filteredDays.length} / {daily.length})</strong>
            </div>
            <div className="tv-group" style={{ gap: 4 }}>
              {(
                [
                  ["all", "All Sessions"],
                  ["win", "Winners"],
                  ["loss", "Losers"],
                  ["highflip", ">= 4 Flips"],
                  ["zeroflip", "0 Flips (Trend)"],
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
                  <th>Legs / Flips</th>
                  <th>Spot Open → EOD</th>
                  <th>Prem Collected</th>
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
                    <td>{d.legs}L / {d.flips}F</td>
                    <td className="mono">{fmtNum(d.spot_open, 2)} → {fmtNum(d.spot_eod, 2)}</td>
                    <td className="mono">${fmtNum(d.premium_collected_usd)}</td>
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
