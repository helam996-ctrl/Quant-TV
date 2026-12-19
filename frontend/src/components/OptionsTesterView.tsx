import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Trash2 } from "lucide-react";
import { useVirtualizer } from "@tanstack/react-virtual";
import DataLedgerView from "./DataLedgerView";
import EquityAreaChart from "./EquityAreaChart";
import PerpCandlestickChart from "./PerpCandlestickChart";
import { FullAnalyticsGrid, StrategyDescriptionBanner, StrategyDescriptionMeta } from "./StrategyDiagnosticsPanel";
import TradeInspectorDrawer from "./TradeInspectorDrawer";
import type { CandleBar, EngineRunResult, EngineTrade } from "../types/engine";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";

interface StrategyMeta {
  id: string;
  group_id: string;
  name: string;
  asset_class: string;
  description: StrategyDescriptionMeta;
  parameters?: { PARAMS?: Record<string, unknown>; DEFAULT_FILTERS?: Record<string, boolean> };
}

interface Props {
  groupId: string;
  activeSubTab: "charts" | "ledger" | "audit";
  onChangeSubTab: (tab: "charts" | "ledger" | "audit") => void;
  onStrategyDeleted: (deletedId: string) => void;
}

const UNDERLYINGS = ["ETH-OPTIONS", "BTC-OPTIONS", "SOL-OPTIONS"];

export default function OptionsTesterView({ groupId, activeSubTab, onChangeSubTab, onStrategyDeleted }: Props) {
  const [strategies, setStrategies] = useState<StrategyMeta[]>([]);
  const [strategyId, setStrategyId] = useState<string>("");
  const [underlying, setUnderlying] = useState<string>("ETH-OPTIONS");
  const [timeframe, setTimeframe] = useState<string>("5m");
  const [costMode, setCostMode] = useState<"base" | "bybit" | "stress_2x" | "custom">("base");
  const [costMult, setCostMult] = useState<number>(1.0);
  const [runRes, setRunRes] = useState<EngineRunResult | null>(null);
  const [bars, setBars] = useState<CandleBar[]>([]);
  const [focusedTrade, setFocusedTrade] = useState<EngineTrade | null>(null);
  const [inspectorTradeId, setInspectorTradeId] = useState<number | null>(null);
  const [filterPill, setFilterPill] = useState<string>("All");
  const [loading, setLoading] = useState<boolean>(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const loadStrategies = useCallback(() => {
    fetch("/api/v1/strategies")
      .then((r) => r.json())
      .then((d) => {
        if (!Array.isArray(d)) return;
        const list = d.filter((s: StrategyMeta) => s.asset_class === "options");
        setStrategies(list);
        if (list.length > 0 && !list.some((s: StrategyMeta) => s.id === strategyId)) {
          setStrategyId(list[0].id);
        } else if (list.length === 0) {
          setStrategyId("");
          setRunRes(null);
        }
      })
      .catch(() => {});
  }, [strategyId]);

  useEffect(() => {
    setFilterPill("All");
    loadStrategies();
  }, [groupId, loadStrategies]);

  useEffect(() => {
    let cancelled = false;
    if (!strategyId) {
      fetch(`/api/v1/options/candles?underlying=${underlying}&timeframe=1d&limit=900`)
        .then((r) => r.json())
        .then((candleData) => {
          if (!cancelled) setBars(Array.isArray(candleData.bars) ? candleData.bars : []);
        })
        .catch(() => {});
      return () => {
        cancelled = true;
      };
    }
    setLoading(true);
    setErrMsg(null);
    setFocusedTrade(null);
    setInspectorTradeId(null);

    const effMult = costMode === "stress_2x" ? 2.0 : costMode === "custom" ? costMult : 1.0;
    const qs = new URLSearchParams({
      strategy_id: strategyId,
      underlying,
      timeframe,
      cost_mode: costMode,
      cost_multiplier: String(effMult),
    });

    Promise.all([
      fetch(`/api/v1/options/run?${qs.toString()}`).then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return (await r.json()) as EngineRunResult;
      }),
      fetch(`/api/v1/options/candles?underlying=${underlying}&timeframe=1d&limit=900`).then((r) => r.json()),
    ])
      .then(([runData, candleData]) => {
        if (cancelled) return;
        setRunRes(runData);
        setBars(Array.isArray(candleData.bars) ? candleData.bars : []);
      })
      .catch((e: unknown) => {
        if (!cancelled) setErrMsg(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [strategyId, underlying, timeframe, costMode, costMult]);

  const activeStrat = strategies.find((s) => s.id === strategyId) ?? strategies[0];
  const m = runRes?.metrics;
  const totalLegs = useMemo(
    () => (runRes?.trades ?? []).reduce((acc, t) => acc + (t.legs?.length ?? 1), 0),
    [runRes]
  );

  const filterPills = activeStrat?.description?.filter_pills ?? ["All", "Winners", "Losers"];
  const filteredTrades = useMemo(() => {
    const all = runRes?.trades ?? [];
    if (filterPill === "Winners") return all.filter((t) => t.net_pnl_usd > 0);
    if (filterPill === "Losers") return all.filter((t) => t.net_pnl_usd <= 0);
    if (filterPill === ">= 4 Flips") return all.filter((t) => Number(t.metadata?.flips ?? 0) >= 4);
    if (filterPill === "0 Flips (Trend)") return all.filter((t) => Number(t.metadata?.flips ?? 0) === 0);
    return all;
  }, [runRes, filterPill]);

  const virtualizer = useVirtualizer({
    count: filteredTrades.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 29,
    overscan: 12,
  });

  const isFailedGate = (m?.profit_factor ?? 0) < 1.1 || (m?.ex_top5_pnl_usd ?? 0) <= 0 || (m?.trades_count ?? 0) < 100;

  const handleRowClick = (t: EngineTrade) => {
    setFocusedTrade(t);
    setInspectorTradeId(t.trade_id);
  };

  const handleDelete = () => {
    if (!strategyId) return;
    fetch(`/api/v1/strategies/${encodeURIComponent(strategyId)}`, { method: "DELETE" })
      .then((r) => r.json())
      .then(() => {
        setConfirmDelete(false);
        onStrategyDeleted(strategyId);
        loadStrategies();
      })
      .catch((e: unknown) => setErrMsg(String(e)));
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="options-tester-view">
      {/* Row 2 Toolbar matching Screens 04 & 06 */}
      <div
        className="tv-card"
        style={{ padding: "8px 10px", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}
        data-testid="options-toolbar"
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <select
            className="tv-input"
            style={{ fontWeight: 700 }}
            data-testid="options-strategy-select"
            value={strategyId}
            onChange={(e) => setStrategyId(e.target.value)}
            disabled={strategies.length === 0}
          >
            {strategies.length === 0 ? (
              <option value="">No options strategies registered</option>
            ) : (
              strategies.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))
            )}
          </select>

          <span className={`tv-pill mono ${strategies.length === 0 ? "grey" : isFailedGate ? "red" : "green"}`} data-testid="options-gate-status">
            {strategies.length === 0 ? "EMPTY" : loading ? "RUNNING" : isFailedGate ? "FAILED" : "PASSED"}
          </span>

          <div style={{ display: "flex", gap: 4 }} data-testid="options-asset-pills">
            {UNDERLYINGS.map((u) => (
              <button
                key={u}
                type="button"
                data-testid={`options-asset-${u}`}
                className={`tv-subtab ${underlying === u ? "active" : ""}`}
                onClick={() => setUnderlying(u)}
              >
                {u}
              </button>
            ))}
          </div>

          <div style={{ display: "flex", gap: 2 }} data-testid="options-tf-pills">
            {(groupId === "weekly_calendar" ? ["1h"] : ["5m", "15m"]).map((tf) => (
              <button
                key={tf}
                type="button"
                data-testid={`options-tf-${tf}`}
                className={`tv-subtab ${timeframe === tf ? "active" : ""}`}
                onClick={() => setTimeframe(tf)}
              >
                {tf}
              </button>
            ))}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <select
            className="tv-input mono"
            data-testid="options-cost-select"
            value={costMode}
            onChange={(e) => {
              const v = e.target.value as "base" | "bybit" | "stress_2x" | "custom";
              setCostMode(v);
              setCostMult(v === "stress_2x" ? 2.0 : 1.0);
            }}
          >
            <option value="base">Cost: Base (Deribit 0.03%)</option>
            <option value="bybit">Cost: Bybit Non-VIP (7% cap)</option>
            <option value="stress_2x">Cost: 2x Stress</option>
            <option value="custom">Cost: Custom ({costMult.toFixed(1)}x)</option>
          </select>

          {costMode === "custom" && (
            <input
              type="range"
              min={1}
              max={5}
              step={0.5}
              value={costMult}
              onChange={(e) => setCostMult(Number(e.target.value))}
            />
          )}

          <button
            type="button"
            className="tv-btn"
            style={{ color: "#ef5350", borderColor: "rgba(239,83,80,0.45)" }}
            data-testid="btn-delete-options-strategy"
            onClick={() => setConfirmDelete(true)}
          >
            <Trash2 size={12} /> Delete Strategy
          </button>
        </div>
      </div>

      {confirmDelete && (
        <div className="tv-error-panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span>Soft-delete &ldquo;{activeStrat?.name}&rdquo;? Trial count in Trial Registry remains intact.</span>
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="tv-btn" onClick={() => setConfirmDelete(false)}>Cancel</button>
            <button type="button" className="tv-btn" style={{ background: "#ef5350", color: "#fff" }} onClick={handleDelete}>Confirm</button>
          </div>
        </div>
      )}

      {errMsg && <div className="tv-error-panel">{errMsg}</div>}

      {strategies.length === 0 ? (
        <div className="tv-card" data-testid="options-empty-state">
          <strong style={{ fontSize: 13, display: "block", marginBottom: 6 }}>
            Options Strategies (0 Registered)
          </strong>
          <div className="muted" style={{ lineHeight: 1.5 }}>
            All previous options strategies have been removed cleanly. Provide an options strategy in chat to register,
            backtest on Deribit/Binance data, and populate KPIs, equity curve, sessions ledger, and the 7-tab causal inspector.
          </div>
        </div>
      ) : (
        <StrategyDescriptionBanner
          name={activeStrat?.name ?? strategyId}
          assetLabel={underlying}
          timeframe={timeframe}
          isFailedGate={isFailedGate}
          loading={loading}
          description={activeStrat?.description}
          parameters={activeStrat?.parameters}
          metrics={m}
          rightHeaderNote={`Initial $10,000 | Margin Peak: $${(m?.peak_margin_used_usd ?? 0).toLocaleString("en-US")} | Settlement: ${underlying.startsWith("SOL") ? "USDC Linear" : "Inverse Coin"}`}
          testId="options-gate-banner"
        />
      )}

      {/* 6 KPI Cards */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(6, minmax(0, 1fr))", gap: 8 }}>
        <div className="tv-card" data-testid="opt-kpi-net">
          <div className="muted" style={{ fontSize: 11 }}>Net Profit ({underlying.split("-")[0]} {timeframe})</div>
          <div className={`mono ${(m?.net_profit_usd ?? 0) >= 0 ? "pos" : "neg"}`} style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
            {fmtSignedUsd(m?.net_profit_usd)}
          </div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
            {fmtSignedPct(m?.net_profit_pct)} | Eq: ${(m?.final_equity ?? 10000).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
          </div>
        </div>

        <div className="tv-card" data-testid="opt-kpi-sessions">
          <div className="muted" style={{ fontSize: 11 }}>Sessions / Legs</div>
          <div className="mono" style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
            {m?.trades_count ?? 0} / {totalLegs.toLocaleString("en-US")}L
          </div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
            {m?.win_count ?? 0}W / {m?.loss_count ?? 0}L ({fmtSignedPct(m?.win_rate_pct, 1, false)})
          </div>
        </div>

        <div className="tv-card" data-testid="opt-kpi-pf">
          <div className="muted" style={{ fontSize: 11 }}>Profit Factor / Sharpe</div>
          <div className={`mono ${(m?.profit_factor ?? 0) >= 1 ? "pos" : "neg"}`} style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
            {(m?.profit_factor ?? 0).toFixed(3)}
          </div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
            Ann. Sharpe: {(m?.sharpe ?? 0).toFixed(2)}
          </div>
        </div>

        <div className="tv-card" data-testid="opt-kpi-dd">
          <div className="muted" style={{ fontSize: 11 }}>Max Drawdown</div>
          <div className="mono neg" style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
            {fmtSignedPct(m?.max_drawdown_pct)}
          </div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
            {fmtSignedUsd(m?.max_drawdown_usd)} | CVaR: {fmtSignedPct(m?.cvar_95_pct)}
          </div>
        </div>

        <div className="tv-card" data-testid="opt-kpi-costs">
          <div className="muted" style={{ fontSize: 11 }}>Fees / Delivery / CapHits</div>
          <div className="mono neg" style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
            {fmtSignedUsd(-((m?.total_fees_usd ?? 0) + (m?.total_slippage_usd ?? 0) + (m?.total_delivery_fees_usd ?? 0)))}
          </div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
            Deliv: ${(m?.total_delivery_fees_usd ?? 0).toFixed(2)} | Caps: {m?.fee_cap_hits ?? 0}
          </div>
        </div>

        <div className="tv-card" data-testid="opt-kpi-extop5">
          <div className="muted" style={{ fontSize: 11 }}>Ex-Top-5 &amp; Theta/Vega</div>
          <div className={`mono ${(m?.ex_top5_pnl_usd ?? 0) >= 0 ? "pos" : "neg"}`} style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
            {fmtSignedUsd(m?.ex_top5_pnl_usd)}
          </div>
          <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
            θ: {fmtSignedUsd(m?.theta_pnl_usd, 0)} | Δ: {fmtSignedUsd(m?.delta_pnl_usd, 0)}
          </div>
        </div>
      </div>

      {/* Subtabs matching Screens 04-07 */}
      <div style={{ display: "flex", gap: 6, borderBottom: "1px solid var(--border)", paddingBottom: 6 }}>
        <button
          type="button"
          data-testid="options-subtab-charts"
          className={`tv-subtab ${activeSubTab === "charts" ? "active" : ""}`}
          onClick={() => onChangeSubTab("charts")}
        >
          Charts &amp; Diagnostics
        </button>
        <button
          type="button"
          data-testid="options-subtab-ledger"
          className={`tv-subtab ${activeSubTab === "ledger" ? "active" : ""}`}
          onClick={() => onChangeSubTab("ledger")}
        >
          All Sessions / Cycles ({m?.trades_count ?? 0})
        </button>
        <button
          type="button"
          data-testid="options-subtab-audit"
          className={`tv-subtab ${activeSubTab === "audit" ? "active" : ""}`}
          onClick={() => onChangeSubTab("audit")}
        >
          Deribit Dataset &amp; 100-Trade Black-76 Audit
        </button>
      </div>

      {activeSubTab === "charts" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1.15fr 1fr", gap: 10 }} data-testid="options-charts-panel">
            <PerpCandlestickChart
              symbol={underlying}
              timeframe="1d"
              strategyName={activeStrat?.name ?? strategyId}
              bars={bars}
              trades={runRes?.trades ?? []}
              plotSeries={{}}
              focusedTrade={focusedTrade}
              onRestoreZoom={() => setFocusedTrade(null)}
              height={300}
            />
            <EquityAreaChart
              title={`Portfolio Equity Curve (${underlying} — Start $10,000)`}
              equityCurve={runRes?.equity_curve ?? []}
              initialCapital={10000}
              height={300}
            />
          </div>
          {m && <FullAnalyticsGrid metrics={m} isOptions={true} />}
        </div>
      )}

      {activeSubTab === "ledger" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }} data-testid="options-ledger-panel">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {filterPills.map((fp) => (
                <button
                  key={fp}
                  type="button"
                  data-testid={`opt-filter-${fp}`}
                  className={`tv-subtab ${filterPill === fp ? "active" : ""}`}
                  onClick={() => setFilterPill(fp)}
                >
                  {fp}
                </button>
              ))}
            </div>
            <span className="muted" style={{ fontSize: 11 }}>
              Click any session row to open the 7-Tab Causal Trade Inspector
            </span>
          </div>

          <div
            ref={scrollRef}
            style={{ height: 390, overflow: "auto", border: "1px solid var(--border)", borderRadius: 6, background: "var(--bg-panel)" }}
          >
            <table className="tv-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>ENTRY TIME</th>
                  <th>EXIT TIME</th>
                  <th className="num">LEGS / FLIPS</th>
                  <th>REASON</th>
                  <th>LOSS CAUSE</th>
                  <th className="num">GROSS P&amp;L</th>
                  <th className="num">COSTS</th>
                  <th className="num">NET P&amp;L</th>
                  <th className="num">RET %</th>
                  <th className="num">EQUITY</th>
                </tr>
              </thead>
              <tbody>
                {virtualizer.getVirtualItems().length === 0 ? (
                  <tr><td colSpan={11} className="muted" style={{ textAlign: "center", padding: 20 }}>No sessions match filter.</td></tr>
                ) : (
                  <>
                    {virtualizer.getVirtualItems()[0].start > 0 && (
                      <tr style={{ height: virtualizer.getVirtualItems()[0].start }}><td colSpan={11} /></tr>
                    )}
                    {virtualizer.getVirtualItems().map((vRow) => {
                      const t = filteredTrades[vRow.index];
                      return (
                        <tr
                          key={t.trade_id}
                          data-testid={`opt-session-row-${t.trade_id}`}
                          onClick={() => handleRowClick(t)}
                          style={{ cursor: "pointer", height: 29 }}
                        >
                          <td className="muted mono">#{t.trade_id}</td>
                          <td className="mono">{t.entry_time}</td>
                          <td className="mono">{t.exit_time}</td>
                          <td className="num">{t.legs?.length ?? 1}L / {Number(t.metadata?.flips ?? 0)}F</td>
                          <td><span className="tv-pill grey mono">{t.exit_reason}</span></td>
                          <td><span className="tv-pill amber mono">{t.loss_cause}</span></td>
                          <td className={`num ${t.gross_pnl_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(t.gross_pnl_usd)}</td>
                          <td className="num muted">${(t.fee_usd + t.slippage_usd + t.delivery_fee_usd).toFixed(2)}</td>
                          <td className={`num ${t.net_pnl_usd >= 0 ? "pos" : "neg"}`}>{fmtSignedUsd(t.net_pnl_usd)}</td>
                          <td className={`num ${t.return_pct >= 0 ? "pos" : "neg"}`}>{fmtSignedPct(t.return_pct)}</td>
                          <td className="num">${t.equity_after_usd.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                        </tr>
                      );
                    })}
                    {(() => {
                      const items = virtualizer.getVirtualItems();
                      const tail = items.length > 0 ? virtualizer.getTotalSize() - items[items.length - 1].end : 0;
                      return tail > 0 ? <tr style={{ height: tail }}><td colSpan={11} /></tr> : null;
                    })()}
                  </>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeSubTab === "audit" && <DataLedgerView />}

      {inspectorTradeId !== null && runRes?.run_id && (
        <TradeInspectorDrawer
          runId={runRes.run_id}
          tradeId={inspectorTradeId}
          onClose={() => setInspectorTradeId(null)}
        />
      )}
    </div>
  );
}
