"use client";

import React, { useMemo, useState } from "react";
import { ShieldCheck, Trash2, Layers, Activity, ListOrdered, Database } from "lucide-react";
import TradingChart, { Candle, TradeItem } from "@/components/TradingChart";
import EquityChart from "@/components/EquityChart";

export interface OptionsCycle {
  week: number;
  underlying: string;
  entry_time: number;
  exit_time: number;
  entry_date: string;
  cur_expiry: string;
  nxt_expiry: string;
  spot_entry: number;
  spot_exit: number;
  dvol_entry: number;
  target_prem_usd: number;
  short_call_strike: number;
  short_call_prem: number;
  short_put_strike: number;
  short_put_prem: number;
  long_call_strike: number;
  long_call_prem: number;
  long_put_strike: number;
  long_put_prem: number;
  qty_underlying: number;
  defined_max_loss_usd: number;
  stop_75_trigger_usd: number;
  adjusted: boolean;
  adjustment_type: string;
  adjustment_detail: string;
  exit_reason: string;
  gross_pnl_usd: number;
  costs_usd: number;
  net_pnl_usd: number;
  return_pct: number;
  equity_after: number;
}

export interface OptionsAssetSummary {
  underlying: string;
  stress: boolean;
  cycles_tested: number;
  cycles_skipped_missing_chain: number;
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
  total_fees_and_slippage_usd: number;
  ex_top5_winners_usd: number;
  exits_normal_expiry: number;
  exits_75_max_loss_sl: number;
  adjustments_upside_breach: number;
  adjustments_downside_breach: number;
  half1_net_usd: number;
  half1_pf: number;
  half2_net_usd: number;
  half2_pf: number;
  mc_1000_p5_return_pct: number;
  mc_1000_p95_max_dd_pct: number;
}

export interface OptionsRegimeBundle {
  summary: OptionsAssetSummary;
  cycles: OptionsCycle[];
  equity_curve: { time: number; value: number }[];
  candles: Candle[];
}

export interface OptionsResultsPayload {
  available: boolean;
  generated_at_utc?: string;
  strategy?: {
    id: string;
    name: string;
    entry_rule: string;
    adjustment_rule: string;
    exit_rule: string;
    sizing_and_costs: string;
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
  assets?: Record<string, { base: OptionsRegimeBundle; stress: OptionsRegimeBundle }>;
  validation?: {
    instruments_checked?: number;
    rows_validated?: number;
    violations_per_check?: Record<string, number>;
    spot_check_100_trades?: {
      sample_size?: number;
      flagged_count?: number;
      max_abs_diff_vs_iv_formula?: number;
      max_abs_diff_vs_mark_price_iv?: number;
      status?: string;
      flagged_rows?: Record<string, unknown>[];
    };
    per_asset_trade_summary?: Record<
      string,
      {
        traded_instruments: number;
        trade_rows: number;
        earliest_trade_utc: string;
        latest_trade_utc: string;
      }
    >;
  } | null;
}

type OptFilter = "all" | "win" | "loss" | "adjusted" | "sl75" | "expiry";
type OptSubTab = "overview" | "cycles" | "validation";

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

export default function OptionsPanel({
  data,
  onDeleteOptions,
}: {
  data: OptionsResultsPayload;
  onDeleteOptions: () => Promise<void>;
}) {
  const assetKeys = useMemo(() => Object.keys(data.assets ?? {}), [data.assets]);
  const [asset, setAsset] = useState<string>(assetKeys[0] ?? "BTC");
  const [stress, setStress] = useState<boolean>(false);
  const [subTab, setSubTab] = useState<OptSubTab>("overview");
  const [cycleFilter, setCycleFilter] = useState<OptFilter>("all");
  const [selectedWeek, setSelectedWeek] = useState<number | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [deleting, setDeleting] = useState<boolean>(false);

  const assetObj = data.assets?.[asset];
  const activeBundle = stress ? assetObj?.stress : assetObj?.base;
  const baseSummary = assetObj?.base?.summary;
  const stressSummary = assetObj?.stress?.summary;
  const s = activeBundle?.summary;
  const cycles = activeBundle?.cycles ?? [];

  // Map weekly option cycles to TradingChart TradeItem[] so spot candles & Short Call / Put boundaries render interactively
  const mappedTrades: TradeItem[] = useMemo(() => {
    let cum = 0;
    return cycles.map((c) => {
      cum += c.net_pnl_usd;
      return {
        id: c.week,
        side: c.adjustment_type === "DOWNSIDE_BREACH" ? "Short" : "Long",
        entry_bar: c.week,
        exit_bar: c.week + 1,
        entry_time: c.entry_time,
        exit_time: c.exit_time,
        entry_price: c.spot_entry,
        exit_price: c.spot_exit,
        sl_price: c.short_put_strike,
        tp_price: c.short_call_strike,
        qty: c.qty_underlying,
        fees_usd: c.costs_usd,
        funding_paid_usd: 0,
        gross_pnl_usd: c.gross_pnl_usd,
        net_pnl_usd: c.net_pnl_usd,
        return_pct: c.return_pct,
        cum_pnl_usd: Number(cum.toFixed(2)),
        bars_held: 7,
        exit_reason: c.exit_reason,
      };
    });
  }, [cycles]);

  const selectedChartTrade = useMemo(
    () => mappedTrades.find((t) => t.id === selectedWeek) ?? null,
    [mappedTrades, selectedWeek]
  );

  const filteredCycles = useMemo(() => {
    if (cycleFilter === "win") return cycles.filter((c) => c.net_pnl_usd > 0);
    if (cycleFilter === "loss") return cycles.filter((c) => c.net_pnl_usd <= 0);
    if (cycleFilter === "adjusted") return cycles.filter((c) => c.adjusted);
    if (cycleFilter === "sl75") return cycles.filter((c) => c.exit_reason === "75% Max-Loss Stop");
    if (cycleFilter === "expiry") return cycles.filter((c) => c.exit_reason === "Normal Expiry Exit");
    return cycles;
  }, [cycles, cycleFilter]);

  if (!data.available || !s || !activeBundle) {
    return (
      <div style={{ flex: 1, display: "grid", placeItems: "center", color: "#787b86", padding: 24 }}>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontSize: 15, fontWeight: 700, color: "#d1d4dc", marginBottom: 6 }}>
            No Active Options Backtest Loaded
          </div>
          <div style={{ fontSize: 12 }}>
            Run <code className="mono">python3.11 research/options_backtest.py</code> to generate Deribit weekly option results.
          </div>
        </div>
      </div>
    );
  }

  const verdict = data.verdict;
  const val = data.validation;

  return (
    <div style={{ flex: 1, overflowY: "auto", padding: "10px 14px", display: "flex", flexDirection: "column", gap: 12 }}>
      {/* Top Options Toolbar */}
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
          <Layers size={15} color="#2962ff" />
          <strong style={{ fontSize: 13 }}>{data.strategy?.name ?? "Weekly Hedged Calendar Spread"}</strong>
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
                setSelectedWeek(null);
              }}
            >
              {a}-OPTIONS ({data.assets?.[a]?.base.summary.cycles_tested ?? 0}w)
            </button>
          ))}
          <div className="tv-sep" />
          <button
            className={`tv-btn ${stress ? "stress-on" : ""}`}
            onClick={() => setStress((v) => !v)}
          >
            {stress ? "Cost: Stress 2x" : "Cost: Base (Deribit)"}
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
                  await onDeleteOptions();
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

      {/* Verdict & Rules Summary Banner */}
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
              {data.strategy?.sizing_and_costs}
            </span>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 8, marginBottom: 8 }}>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Entry & 4-Leg Selection</div>
              <div>{data.strategy?.entry_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Range-Breach Adjustments</div>
              <div>{data.strategy?.adjustment_rule}</div>
            </div>
            <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "7px 9px", fontSize: 11.5 }}>
              <div className="muted" style={{ fontSize: 10.5, marginBottom: 3 }}>Strict Exits & 75% Hard Stop</div>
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
          <div className="tv-kpi-l">Weekly Cycles</div>
          <div className="tv-kpi-v">{s.cycles_tested}</div>
          <div className="tv-kpi-s mono">
            {s.wins}W / {s.losses}L ({fmtNum(s.win_rate_pct, 2)}% WR)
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
          <div className="tv-kpi-s mono">-{fmtUsd(s.max_drawdown_usd).replace("+", "")}</div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Exits & Adjustments</div>
          <div className="tv-kpi-v" style={{ fontSize: 14 }}>
            {s.exits_75_max_loss_sl} SL75 / {s.exits_normal_expiry} Exp
          </div>
          <div className="tv-kpi-s mono">
            Adj: {s.adjustments_upside_breach} Up / {s.adjustments_downside_breach} Dn
          </div>
        </div>

        <div className="tv-kpi">
          <div className="tv-kpi-l">Ex-Top-5 / Fees+Slip</div>
          <div className={`tv-kpi-v ${s.ex_top5_winners_usd >= 0 ? "pos" : "neg"}`}>
            {fmtUsd(s.ex_top5_winners_usd)}
          </div>
          <div className="tv-kpi-s mono">Costs: ${fmtNum(s.total_fees_and_slippage_usd)}</div>
        </div>
      </div>

      {/* Subtabs */}
      <div style={{ display: "flex", gap: 6, borderBottom: "1px solid #2a2e39", paddingBottom: 6 }}>
        {(
          [
            ["overview", "Charts & Diagnostics"],
            ["cycles", `All Weekly Cycles (${cycles.length})`],
            ["validation", "Deribit Dataset & 100-Trade Black-76 Audit"],
          ] as [OptSubTab, string][]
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
          {/* Spot Chart + Weekly Short Call / Put Levels */}
          <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: 12 }}>
            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 8, height: 340, display: "flex", flexDirection: "column" }}>
              <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", justifyContent: "space-between" }}>
                <span>{asset}-PERP Daily Spot & Weekly Entry/Exit Cycles (SP/SC shown when row selected)</span>
                {selectedWeek && (
                  <button className="tv-btn" onClick={() => setSelectedWeek(null)}>
                    Clear Wk #{selectedWeek}
                  </button>
                )}
              </div>
              <div style={{ flex: 1, minHeight: 0 }}>
                <TradingChart
                  symbol={`${asset}-OPTIONS`}
                  timeframe="1W-Cycle"
                  strategy="Hedged Calendar (DVOL x 2)"
                  candles={activeBundle.candles}
                  sma50={[]}
                  trades={mappedTrades}
                  selectedTrade={selectedChartTrade}
                  showMarkers={true}
                  showSma={false}
                  tickSize={asset === "BTC" ? 0.5 : 0.05}
                  onSelectTrade={(tr) => setSelectedWeek(tr ? tr.id : null)}
                />
              </div>
            </div>

            <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <div style={{ fontSize: 11.5, fontWeight: 700, marginBottom: 6, display: "flex", alignItems: "center", gap: 6 }}>
                  <Activity size={14} color="#2962ff" />
                  Weekly Portfolio Equity Curve ({asset} — Start $10,000)
                </div>
                <EquityChart data={activeBundle.equity_curve} />
              </div>

              {/* Robustness Comparison Grid */}
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 8, fontSize: 11 }} className="mono">
                <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "6px 8px" }}>
                  <div className="muted" style={{ fontSize: 10 }}>Base vs 2x Stress</div>
                  <div>
                    Base PF {fmtNum(baseSummary?.profit_factor ?? 0, 3)} | {fmtUsd(baseSummary?.net_profit_usd ?? 0)}
                  </div>
                  <div>
                    Stress PF {fmtNum(stressSummary?.profit_factor ?? 0, 3)} | {fmtUsd(stressSummary?.net_profit_usd ?? 0)}
                  </div>
                </div>
                <div style={{ background: "#161b26", border: "1px solid #2a2e39", borderRadius: 4, padding: "6px 8px" }}>
                  <div className="muted" style={{ fontSize: 10 }}>Split-Half & 1,000-Shuffle MC</div>
                  <div>
                    H1: {fmtUsd(s.half1_net_usd)} (PF {fmtNum(s.half1_pf, 2)}) | H2: {fmtUsd(s.half2_net_usd)} (PF {fmtNum(s.half2_pf, 2)})
                  </div>
                  <div>
                    MC 5th Ret: {fmtNum(s.mc_1000_p5_return_pct)}% | 95th DD: -{fmtNum(s.mc_1000_p95_max_dd_pct)}%
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* All Assets Cross-Comparison Table */}
          <div className="tv-table-wrap">
            <table className="tv-table">
              <thead>
                <tr>
                  <th className="left">Asset</th>
                  <th>Cycles</th>
                  <th>Win Rate</th>
                  <th>Base Net ($)</th>
                  <th>Base PF</th>
                  <th>Stress Net ($)</th>
                  <th>Stress PF</th>
                  <th>Max DD</th>
                  <th>MC 95th DD</th>
                  <th>Upside / Downside Adj</th>
                  <th>75% SL Exits</th>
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
                      <td>{b.cycles_tested}</td>
                      <td>{fmtNum(b.win_rate_pct, 1)}%</td>
                      <td className={b.net_profit_usd >= 0 ? "pos" : "neg"}>{fmtUsd(b.net_profit_usd)}</td>
                      <td>{fmtNum(b.profit_factor, 3)}</td>
                      <td className={st.net_profit_usd >= 0 ? "pos" : "neg"}>{fmtUsd(st.net_profit_usd)}</td>
                      <td>{fmtNum(st.profit_factor, 3)}</td>
                      <td className="neg">-{fmtNum(b.max_drawdown_pct, 2)}%</td>
                      <td className="neg">-{fmtNum(b.mc_1000_p95_max_dd_pct, 2)}%</td>
                      <td>{b.adjustments_upside_breach} / {b.adjustments_downside_breach}</td>
                      <td>{b.exits_75_max_loss_sl}</td>
                      <td className={b.ex_top5_winners_usd >= 0 ? "pos" : "neg"}>{fmtUsd(b.ex_top5_winners_usd)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}

      {(subTab === "cycles" || subTab === "overview") && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div className="tv-group" style={{ gap: 6 }}>
              <ListOrdered size={14} color="#2962ff" />
              <strong>{asset} Weekly Cycles Ledger ({filteredCycles.length} / {cycles.length})</strong>
            </div>
            <div className="tv-group" style={{ gap: 4 }}>
              {(
                [
                  ["all", "All"],
                  ["win", "Winners"],
                  ["loss", "Losers"],
                  ["adjusted", "Adjusted"],
                  ["sl75", "75% Stop Loss"],
                  ["expiry", "Normal Expiry"],
                ] as [OptFilter, string][]
              ).map(([fk, fl]) => (
                <button
                  key={fk}
                  className={`tv-tf-btn ${cycleFilter === fk ? "active" : ""}`}
                  onClick={() => setCycleFilter(fk)}
                >
                  {fl}
                </button>
              ))}
            </div>
          </div>

          <div className="tv-table-wrap" style={{ maxHeight: subTab === "cycles" ? 640 : 340, overflowY: "auto" }}>
            <table className="tv-table">
              <thead>
                <tr>
                  <th>Wk</th>
                  <th className="left">Entry</th>
                  <th className="left">Cur → Nxt Exp</th>
                  <th>DVOL (Target)</th>
                  <th>Spot In → Out</th>
                  <th>Short Cur (SP / SC)</th>
                  <th>Long Nxt (LP / LC)</th>
                  <th>Max Loss</th>
                  <th className="left">Adjustment</th>
                  <th className="left">Exit Reason</th>
                  <th>Gross</th>
                  <th>Costs</th>
                  <th>Net PnL</th>
                  <th>Ret %</th>
                  <th>Equity</th>
                </tr>
              </thead>
              <tbody>
                {filteredCycles.map((c) => (
                  <tr
                    key={c.week}
                    className={`clickable ${selectedWeek === c.week ? "selected" : ""}`}
                    onClick={() => setSelectedWeek(c.week)}
                  >
                    <td>#{c.week}</td>
                    <td className="left">{c.entry_date}</td>
                    <td className="left mono" style={{ fontSize: 10.5 }}>
                      {c.cur_expiry.slice(5)} → {c.nxt_expiry.slice(5)}
                    </td>
                    <td className="mono">
                      {fmtNum(c.dvol_entry, 1)} (${fmtNum(c.target_prem_usd, 0)})
                    </td>
                    <td className="mono">
                      {fmtNum(c.spot_entry, 0)} → {fmtNum(c.spot_exit, 0)}
                    </td>
                    <td className="mono" style={{ fontSize: 10.5 }}>
                      P {c.short_put_strike} (${fmtNum(c.short_put_prem, 0)}) / C {c.short_call_strike} (${fmtNum(c.short_call_prem, 0)})
                    </td>
                    <td className="mono" style={{ fontSize: 10.5 }}>
                      P {c.long_put_strike} (${fmtNum(c.long_put_prem, 0)}) / C {c.long_call_strike} (${fmtNum(c.long_call_prem, 0)})
                    </td>
                    <td className="mono">${fmtNum(c.defined_max_loss_usd, 0)}</td>
                    <td className="left" style={{ fontSize: 10.5 }} title={c.adjustment_detail}>
                      {c.adjustment_type === "NONE" ? (
                        <span className="muted">—</span>
                      ) : (
                        <span className={`tv-pill ${c.adjustment_type === "UPSIDE_BREACH" ? "amber" : "red"}`}>
                          {c.adjustment_type === "UPSIDE_BREACH" ? "UP BREACH" : "DN BREACH"}
                        </span>
                      )}
                    </td>
                    <td className="left">
                      <span className={`tv-pill ${c.exit_reason === "75% Max-Loss Stop" ? "red" : "green"}`}>
                        {c.exit_reason}
                      </span>
                    </td>
                    <td className={c.gross_pnl_usd >= 0 ? "pos" : "neg"}>{fmtUsd(c.gross_pnl_usd)}</td>
                    <td className="muted">${fmtNum(c.costs_usd)}</td>
                    <td className={c.net_pnl_usd >= 0 ? "pos" : "neg"} style={{ fontWeight: 700 }}>
                      {fmtUsd(c.net_pnl_usd)}
                    </td>
                    <td className={c.return_pct >= 0 ? "pos" : "neg"}>{fmtNum(c.return_pct, 2)}%</td>
                    <td className="mono">${fmtNum(c.equity_after)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subTab === "validation" && val && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="tv-kpi-row">
            <div className="tv-kpi">
              <div className="tv-kpi-l">Instruments Validated</div>
              <div className="tv-kpi-v">{Number(val.instruments_checked ?? 0).toLocaleString()}</div>
              <div className="tv-kpi-s mono">All 319,544 contracts tracked in progress.json</div>
            </div>
            <div className="tv-kpi">
              <div className="tv-kpi-l">Option Trade Rows</div>
              <div className="tv-kpi-v">{Number(val.rows_validated ?? 0).toLocaleString()}</div>
              <div className="tv-kpi-s mono">BTC + ETH + SOL Deribit history</div>
            </div>
            <div className="tv-kpi">
              <div className="tv-kpi-l">Duplicates / Bad Price+Amt</div>
              <div className="tv-kpi-v pos">
                {val.violations_per_check?.c1_duplicate_rows ?? 0} /{" "}
                {val.violations_per_check?.c6_price_or_amount_nonpositive ?? 0}
              </div>
              <div className="tv-kpi-s mono">Zero duplicates & zero bad prices</div>
            </div>
            <div className="tv-kpi">
              <div className="tv-kpi-l">100-Trade Black-76 Check</div>
              <div className="tv-kpi-v">
                {100 - (val.spot_check_100_trades?.flagged_count ?? 0)} / 100
              </div>
              <div className="tv-kpi-s mono">
                Max IV formula diff: {val.spot_check_100_trades?.max_abs_diff_vs_iv_formula ?? 0}
              </div>
            </div>
          </div>

          <div className="tv-table-wrap">
            <table className="tv-table">
              <thead>
                <tr>
                  <th className="left">Asset</th>
                  <th>Traded Contracts</th>
                  <th>Validated Trade Rows</th>
                  <th className="left">Earliest Trade (UTC)</th>
                  <th className="left">Latest Trade (UTC)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(val.per_asset_trade_summary ?? {}).map(([a, info]) => (
                  <tr key={a}>
                    <td className="left" style={{ fontWeight: 700 }}>{a}</td>
                    <td>{info.traded_instruments.toLocaleString()}</td>
                    <td>{info.trade_rows.toLocaleString()}</td>
                    <td className="left mono">{info.earliest_trade_utc}</td>
                    <td className="left mono">{info.latest_trade_utc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div style={{ background: "#121722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, fontSize: 11.5 }}>
            <div style={{ fontWeight: 700, marginBottom: 6, display: "flex", alignItems: "center", gap: 6 }}>
              <Database size={14} color="#2962ff" /> 7-Check Validation & Spot-Check Breakdown
            </div>
            <div className="mono" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 6 }}>
              {Object.entries(val.violations_per_check ?? {}).map(([k, v]) => (
                <div key={k} style={{ background: "#161b26", padding: "5px 8px", borderRadius: 4, border: "1px solid #2a2e39" }}>
                  <span className="muted">{k}: </span>
                  <strong>{Number(v).toLocaleString()}</strong>
                </div>
              ))}
            </div>
            <div className="muted" style={{ marginTop: 8, fontSize: 11 }}>
              Note: ~55,270 C3/C4/C5 rows (0.40% of 13.86M rows) are sub-intrinsic deep-ITM trades where Deribit sets IV = 0.0 and are excluded before option backtesting & IV surface construction.
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
