import { useCallback, useEffect, useState } from "react";
import { ChevronRight, PanelRightClose, PanelRightOpen, Trash2 } from "lucide-react";
import EquityAreaChart from "./EquityAreaChart";
import PerpCandlestickChart from "./PerpCandlestickChart";
import { FullAnalyticsGrid, StrategyDescriptionBanner, StrategyDescriptionMeta } from "./StrategyDiagnosticsPanel";
import TradesTable from "./TradesTable";
import type {
  CandleBar,
  EngineRunResult,
  EngineTrade,
  PerfSummaryRow,
  WatchlistItem,
} from "../types/engine";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";

interface StrategyMeta {
  id: string;
  group_id: string;
  name: string;
  asset_class: string;
  description?: StrategyDescriptionMeta;
  parameters?: { PARAMS?: Record<string, unknown>; DEFAULT_FILTERS?: Record<string, boolean> };
}

interface Props {
  activeSubTab: "overview" | "performance" | "trades";
  onChangeSubTab: (tab: "overview" | "performance" | "trades") => void;
  onStrategyDeleted: (deletedId: string) => void;
}

const TIMEFRAMES = ["1m", "5m", "15m", "30m", "45m", "1h", "2h", "4h"];
const WINDOWS: { id: string; label: string; start: string; end: string }[] = [
  { id: "2019-2023", label: "2019–2023 (Selection)", start: "2019-01-01", end: "2023-12-31" },
  { id: "2019-2020", label: "2019–2020", start: "2019-01-01", end: "2020-12-31" },
  { id: "2020-2021", label: "2020–2021", start: "2020-01-01", end: "2021-12-31" },
  { id: "2021-2022", label: "2021–2022", start: "2021-01-01", end: "2022-12-31" },
  { id: "2022-2023", label: "2022–2023", start: "2022-01-01", end: "2023-12-31" },
  { id: "2023", label: "2023 Full Year", start: "2023-01-01", end: "2023-12-31" },
];

export default function PerpTesterView({ activeSubTab, onChangeSubTab, onStrategyDeleted }: Props) {
  const [symbols, setSymbols] = useState<string[]>(["BTCUSDT"]);
  const [symbol, setSymbol] = useState("BTCUSDT");
  const [timeframe, setTimeframe] = useState("15m");
  const [winId, setWinId] = useState("2019-2023");
  const [strategies, setStrategies] = useState<StrategyMeta[]>([]);
  const [strategyId, setStrategyId] = useState("");
  const [activeFilters, setActiveFilters] = useState<Record<string, boolean>>({});
  const [costMode, setCostMode] = useState<"base" | "stress_2x" | "custom">("base");
  const [costMult, setCostMult] = useState<number>(1.0);
  const [runRes, setRunRes] = useState<EngineRunResult | null>(null);
  const [bars, setBars] = useState<CandleBar[]>([]);
  const [watchlist, setWatchlist] = useState<WatchlistItem[]>([]);
  const [perfRows, setPerfRows] = useState<PerfSummaryRow[]>([]);
  const [focusedTrade, setFocusedTrade] = useState<EngineTrade | null>(null);
  const [showWatchlist, setShowWatchlist] = useState(true);
  const [chartExpanded, setChartExpanded] = useState(true);
  const [loading, setLoading] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);

  const loadMetadata = useCallback(() => {
    fetch("/api/v1/perp/assets")
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.assets) && d.assets.length > 0) {
          setSymbols(d.assets.map((a: { symbol: string }) => a.symbol));
        }
      })
      .catch(() => {});

    fetch("/api/v1/strategies")
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d)) {
          const perpStrats = d.filter((s: StrategyMeta) => s.asset_class === "perp");
          setStrategies(perpStrats);
          if (perpStrats.length > 0 && !perpStrats.some((s: StrategyMeta) => s.id === strategyId)) {
            setStrategyId(perpStrats[0].id);
            setActiveFilters({ ...(perpStrats[0].parameters?.DEFAULT_FILTERS ?? {}) });
          } else if (perpStrats.length === 0) {
            setStrategyId("");
            setActiveFilters({});
            setRunRes(null);
            setWatchlist([]);
            setPerfRows([]);
          }
        }
      })
      .catch(() => {});
  }, [strategyId]);

  useEffect(() => {
    loadMetadata();
  }, [loadMetadata]);

  const activeWin = WINDOWS.find((w) => w.id === winId) ?? WINDOWS[0];
  const filtersKey = JSON.stringify(activeFilters);

  const loadOverviewCandles = useCallback(() => {
    const qs = new URLSearchParams({
      symbol,
      timeframe,
      start_date: activeWin.start,
      end_date: activeWin.end,
      limit: "800",
    });
    return fetch(`/api/v1/perp/candles?${qs.toString()}`).then((r) => r.json());
  }, [symbol, timeframe, activeWin.start, activeWin.end]);

  useEffect(() => {
    let cancelled = false;
    setFocusedTrade(null);
    if (!strategyId) {
      loadOverviewCandles()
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

    const effMult = costMode === "base" ? 1.0 : costMode === "stress_2x" ? 2.0 : costMult;
    const qs = new URLSearchParams({
      strategy_id: strategyId,
      symbol,
      timeframe,
      cost_mode: costMode,
      cost_multiplier: String(effMult),
      start_date: activeWin.start,
      end_date: activeWin.end,
      filters_json: filtersKey,
    });

    Promise.all([
      fetch(`/api/v1/perp/run?${qs.toString()}`).then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return (await r.json()) as EngineRunResult;
      }),
      loadOverviewCandles(),
    ])
      .then(([runData, candleData]) => {
        if (cancelled) return;
        setRunRes(runData);
        setBars(Array.isArray(candleData.bars) ? candleData.bars : []);
        if (runData.run_id) {
          fetch(`/api/v1/perp/performance-summary?run_id=${encodeURIComponent(runData.run_id)}`)
            .then((r) => (r.ok ? r.json() : []))
            .then((rows) => {
              if (!cancelled && Array.isArray(rows)) setPerfRows(rows);
            })
            .catch(() => {});
        }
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
  }, [strategyId, symbol, timeframe, costMode, costMult, activeWin.start, activeWin.end, filtersKey, loadOverviewCandles]);

  useEffect(() => {
    if (!strategyId || !showWatchlist) return;
    const effMult = costMode === "base" ? 1.0 : costMode === "stress_2x" ? 2.0 : costMult;
    const qs = new URLSearchParams({
      strategy_id: strategyId,
      timeframe,
      cost_mode: costMode,
      cost_multiplier: String(effMult),
      start_date: activeWin.start,
      end_date: activeWin.end,
      filters_json: filtersKey,
    });
    fetch(`/api/v1/perp/watchlist?${qs.toString()}`)
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d)) setWatchlist(d);
      })
      .catch(() => {});
  }, [strategyId, timeframe, costMode, costMult, showWatchlist, activeWin.start, activeWin.end, filtersKey]);

  const handleSelectTrade = (t: EngineTrade) => {
    setFocusedTrade(t);
    setChartExpanded(true);
    fetch(`/api/v1/perp/candles?symbol=${symbol}&timeframe=${timeframe}&limit=800&focus_time=${encodeURIComponent(t.entry_time)}`)
      .then((r) => r.json())
      .then((d) => {
        if (Array.isArray(d.bars) && d.bars.length > 0) setBars(d.bars);
      })
      .catch(() => {});
  };

  const handleDeleteStrategy = () => {
    fetch(`/api/v1/strategies/${encodeURIComponent(strategyId)}`, { method: "DELETE" })
      .then((r) => r.json())
      .then(() => {
        setConfirmDelete(false);
        onStrategyDeleted(strategyId);
        loadMetadata();
      })
      .catch((e: unknown) => setErrMsg(String(e)));
  };

  const m = runRes?.metrics;
  const activeStrat = strategies.find((s) => s.id === strategyId);
  const activeStratName = activeStrat?.name ?? strategyId;
  const isFailedGate = (m?.profit_factor ?? 0) < 1.1 || (m?.ex_top5_pnl_usd ?? 0) <= 0 || (m?.trades_count ?? 0) < 100;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10, height: "100%" }} data-testid="perp-tester-view">
      {/* Row 2 Toolbar matching Screen 01 */}
      <div
        className="tv-card"
        style={{
          padding: "8px 10px",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 8,
        }}
        data-testid="perp-toolbar"
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <select
            className="tv-input mono"
            data-testid="perp-symbol-select"
            value={symbol}
            onChange={(e) => setSymbol(e.target.value)}
          >
            {symbols.map((s) => (
              <option key={s} value={s}>
                {s}.P
              </option>
            ))}
          </select>

          <div style={{ display: "flex", gap: 2 }} data-testid="perp-timeframe-pills">
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf}
                type="button"
                data-testid={`perp-tf-${tf}`}
                className={`tv-subtab ${timeframe === tf ? "active" : ""}`}
                style={{ padding: "4px 8px" }}
                onClick={() => setTimeframe(tf)}
              >
                {tf}
              </button>
            ))}
          </div>

          <select
            className="tv-input"
            data-testid="perp-strategy-select"
            value={strategyId}
            onChange={(e) => setStrategyId(e.target.value)}
            disabled={strategies.length === 0}
          >
            {strategies.length === 0 ? (
              <option value="">No perp strategies registered</option>
            ) : (
              strategies.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))
            )}
          </select>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <select
            className="tv-input mono"
            data-testid="perp-window-select"
            value={winId}
            onChange={(e) => setWinId(e.target.value)}
          >
            {WINDOWS.map((w) => (
              <option key={w.id} value={w.id}>
                {w.label}
              </option>
            ))}
          </select>

          <select
            className="tv-input mono"
            data-testid="perp-cost-select"
            value={costMode}
            onChange={(e) => {
              const v = e.target.value as "base" | "stress_2x" | "custom";
              setCostMode(v);
              if (v === "base") setCostMult(1.0);
              if (v === "stress_2x") setCostMult(2.0);
            }}
          >
            <option value="base">Cost: Base (0.045%)</option>
            <option value="stress_2x">Cost: 2x Stress (0.090%)</option>
            <option value="custom">Cost: Custom ({costMult.toFixed(1)}x)</option>
          </select>

          {costMode === "custom" && (
            <label className="mono muted" style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 11 }}>
              <input
                type="range"
                min={1}
                max={5}
                step={0.5}
                value={costMult}
                data-testid="perp-cost-slider"
                onChange={(e) => setCostMult(Number(e.target.value))}
              />
              {costMult.toFixed(1)}x
            </label>
          )}

          <button
            type="button"
            className="tv-btn"
            style={{ color: "#ef5350", borderColor: "rgba(239,83,80,0.45)" }}
            data-testid="btn-delete-strategy"
            onClick={() => setConfirmDelete(true)}
          >
            <Trash2 size={12} /> Delete Strategy
          </button>

          <button
            type="button"
            className="tv-btn"
            data-testid="btn-toggle-watchlist"
            onClick={() => setShowWatchlist((p) => !p)}
            title="Toggle Watchlist"
          >
            {showWatchlist ? <PanelRightClose size={13} /> : <PanelRightOpen size={13} />}
          </button>
        </div>
      </div>

      {confirmDelete && (
        <div className="tv-error-panel" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span>Soft-delete strategy &ldquo;{activeStratName}&rdquo;? Historical Trial Registry counts stay preserved.</span>
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="tv-btn" onClick={() => setConfirmDelete(false)}>Cancel</button>
            <button type="button" className="tv-btn" style={{ background: "#ef5350", color: "#fff" }} onClick={handleDeleteStrategy}>
              Confirm Delete
            </button>
          </div>
        </div>
      )}

      {errMsg && <div className="tv-error-panel">{errMsg}</div>}

      {Object.keys(activeFilters).length > 0 && (
        <div
          className="tv-card"
          style={{ padding: "6px 10px", display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}
          data-testid="perp-filter-bar"
        >
          <span className="muted mono" style={{ fontSize: 10.5, fontWeight: 700, marginRight: 4 }}>
            FILTERS (LIVE RERUN):
          </span>
          {Object.entries(activeFilters).map(([k, val]) => (
            <button
              key={k}
              type="button"
              data-testid={`perp-filter-${k}`}
              className={`tv-pill mono ${val ? "blue" : "grey"}`}
              style={{ cursor: "pointer", border: val ? "1px solid #2962ff" : "1px solid var(--border)" }}
              onClick={() => setActiveFilters((prev) => ({ ...prev, [k]: !prev[k] }))}
            >
              {k}: {val ? "ON" : "OFF"}
            </button>
          ))}
        </div>
      )}

      {/* Descriptive Strategy Rule Banner matching Options View */}
      {strategies.length === 0 ? (
        <div className="tv-card" data-testid="perp-empty-state">
          <strong style={{ fontSize: 13, display: "block", marginBottom: 6 }}>
            Perp Strategies (0 Registered)
          </strong>
          <div className="muted" style={{ lineHeight: 1.5 }}>
            All previous perpetual strategies have been removed cleanly. Provide a perp strategy in chat to backtest across
            all 10 Binance perpetual pairs (2019–2023 selection) and populate KPIs, equity curve, trades, and watchlist.
          </div>
        </div>
      ) : (
        <StrategyDescriptionBanner
          name={activeStratName}
          assetLabel={symbol}
          timeframe={timeframe}
          isFailedGate={isFailedGate}
          loading={loading}
          description={activeStrat?.description}
          parameters={{ PARAMS: activeStrat?.parameters?.PARAMS, DEFAULT_FILTERS: activeFilters }}
          metrics={m}
          rightHeaderNote={`Window: ${activeWin.start} .. ${activeWin.end} | 100% Equity ($10,000) | Fees: 0.045%/side + Funding`}
          testId="perp-description-banner"
        />
      )}

      {/* Main Split Grid: Chart+Tester on Left, Collapsible Watchlist on Right */}
      <div style={{ display: "flex", gap: 10, flex: 1, minHeight: 0 }}>
        <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: 10 }}>
          {chartExpanded && (
            <div style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr", gap: 10 }} data-testid="perp-charts-grid">
              <PerpCandlestickChart
                symbol={symbol}
                timeframe={timeframe}
                strategyName={activeStratName}
                bars={bars}
                trades={runRes?.trades ?? []}
                plotSeries={runRes?.plot_series ?? {}}
                focusedTrade={focusedTrade}
                onRestoreZoom={() => {
                  setFocusedTrade(null);
                  loadOverviewCandles()
                    .then((cd) => {
                      if (Array.isArray(cd.bars)) setBars(cd.bars);
                    })
                    .catch(() => {});
                }}
                height={activeSubTab === "overview" ? 300 : 235}
              />
              <EquityAreaChart
                title={`Portfolio Equity Curve (${symbol} ${timeframe} — Start $10,000)`}
                equityCurve={runRes?.equity_curve ?? []}
                initialCapital={10000}
                height={activeSubTab === "overview" ? 300 : 235}
              />
            </div>
          )}

          {/* Strategy Tester Tabs */}
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid var(--border)", paddingBottom: 6 }}>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <span className="muted" style={{ fontSize: 11.5, fontWeight: 700, marginRight: 6 }}>
                Strategy Tester {loading ? "(Computing...)" : ""}
              </span>
              <button
                type="button"
                data-testid="perp-subtab-overview"
                className={`tv-subtab ${activeSubTab === "overview" ? "active" : ""}`}
                onClick={() => onChangeSubTab("overview")}
              >
                Overview
              </button>
              <button
                type="button"
                data-testid="perp-subtab-performance"
                className={`tv-subtab ${activeSubTab === "performance" ? "active" : ""}`}
                onClick={() => onChangeSubTab("performance")}
              >
                Performance Summary
              </button>
              <button
                type="button"
                data-testid="perp-subtab-trades"
                className={`tv-subtab ${activeSubTab === "trades" ? "active" : ""}`}
                onClick={() => onChangeSubTab("trades")}
              >
                List of Trades ({m?.trades_count ?? 0})
              </button>
            </div>

            <button
              type="button"
              className="tv-btn"
              data-testid="btn-toggle-chart"
              onClick={() => setChartExpanded((p) => !p)}
            >
              {chartExpanded ? "Hide Chart" : "Restore Chart"}
            </button>
          </div>

          {/* Subtab Bodies */}
          {activeSubTab === "overview" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }} data-testid="perp-overview-body">
              <div style={{ display: "grid", gridTemplateColumns: "repeat(6, minmax(0, 1fr))", gap: 8 }}>
                <div className="tv-card" data-testid="kpi-net-profit">
                  <div className="muted" style={{ fontSize: 11 }}>Net Profit (Selection)</div>
                  <div className={`mono ${(m?.net_profit_usd ?? 0) >= 0 ? "pos" : "neg"}`} style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
                    {fmtSignedUsd(m?.net_profit_usd)}
                  </div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
                    {fmtSignedPct(m?.net_profit_pct)} on $10,000
                  </div>
                </div>

                <div className="tv-card" data-testid="kpi-closed-trades">
                  <div className="muted" style={{ fontSize: 11 }}>Total Closed Trades</div>
                  <div className="mono" style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
                    {m?.trades_count ?? 0}
                  </div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
                    L: {runRes?.trades.filter((t) => t.side === "long").length ?? 0} / S:{" "}
                    {runRes?.trades.filter((t) => t.side === "short").length ?? 0}
                  </div>
                </div>

                <div className="tv-card" data-testid="kpi-win-rate">
                  <div className="muted" style={{ fontSize: 11 }}>Percent Profitable</div>
                  <div className="mono" style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
                    {fmtSignedPct(m?.win_rate_pct, 2, false)}
                  </div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
                    {m?.win_count ?? 0}W / {m?.loss_count ?? 0}L
                  </div>
                </div>

                <div className="tv-card" data-testid="kpi-profit-factor">
                  <div className="muted" style={{ fontSize: 11 }}>Profit Factor</div>
                  <div className={`mono ${(m?.profit_factor ?? 0) >= 1 ? "pos" : "neg"}`} style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
                    {(m?.profit_factor ?? 0).toFixed(3)}
                  </div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
                    W/L Ratio: {(m?.payoff_ratio ?? 0).toFixed(2)}
                  </div>
                </div>

                <div className="tv-card" data-testid="kpi-max-drawdown">
                  <div className="muted" style={{ fontSize: 11 }}>Max Drawdown</div>
                  <div className="mono neg" style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
                    {fmtSignedPct(m?.max_drawdown_pct)}
                  </div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
                    {fmtSignedUsd(m?.max_drawdown_usd)}
                  </div>
                </div>

                <div className="tv-card" data-testid="kpi-avg-trade">
                  <div className="muted" style={{ fontSize: 11 }}>Avg Trade / Fees+Fund</div>
                  <div className={`mono ${(m?.expectancy_usd ?? 0) >= 0 ? "pos" : "neg"}`} style={{ fontSize: 17, fontWeight: 700, marginTop: 4 }}>
                    {fmtSignedUsd(m?.expectancy_usd)}
                  </div>
                  <div className="mono muted" style={{ fontSize: 11, marginTop: 2 }}>
                    Fees: {fmtSignedUsd(-(m?.total_fees_usd ?? 0))} | Fund: {fmtSignedUsd(m?.total_funding_usd)}
                  </div>
                </div>
              </div>

              {m?.noise_flag && (
                <div className="tv-pill amber mono" data-testid="noise-warning-pill">
                  INCONCLUSIVE / LOW SAMPLE (&lt; 100 trades): {m.trades_count} trades on {symbol} {timeframe}
                </div>
              )}

              {m && <FullAnalyticsGrid metrics={m} isOptions={false} />}
            </div>
          )}

          {activeSubTab === "performance" && (
            <div className="tv-card" style={{ padding: 0, overflow: "auto", maxHeight: 360 }} data-testid="perp-performance-summary">
              <table className="tv-table">
                <thead>
                  <tr>
                    <th>TRADINGVIEW METRIC</th>
                    <th className="num">ALL TRADES</th>
                    <th className="num">LONG</th>
                    <th className="num">SHORT</th>
                  </tr>
                </thead>
                <tbody>
                  {perfRows.map((row) => (
                    <tr key={row.metric} data-testid="perf-summary-row">
                      <td>{row.metric}</td>
                      <td className={`num ${row.all_trades.startsWith("+") ? "pos" : row.all_trades.startsWith("-") ? "neg" : ""}`}>
                        {row.all_trades}
                      </td>
                      <td className={`num ${row.long_trades.startsWith("+") ? "pos" : row.long_trades.startsWith("-") ? "neg" : ""}`}>
                        {row.long_trades}
                      </td>
                      <td className={`num ${row.short_trades.startsWith("+") ? "pos" : row.short_trades.startsWith("-") ? "neg" : ""}`}>
                        {row.short_trades}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {activeSubTab === "trades" && (
            <TradesTable
              trades={runRes?.trades ?? []}
              selectedTradeId={focusedTrade?.trade_id ?? null}
              onSelectTrade={handleSelectTrade}
            />
          )}
        </div>

        {/* Collapsible Right Watchlist */}
        {showWatchlist && (
          <aside
            className="tv-card"
            style={{ width: 230, flexShrink: 0, padding: 8, overflow: "auto", display: "flex", flexDirection: "column", gap: 6 }}
            data-testid="perp-watchlist"
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", paddingBottom: 6, borderBottom: "1px solid var(--border)" }}>
              <strong style={{ fontSize: 11.5 }}>Watchlist ({watchlist.length} Perps)</strong>
              <span className="mono muted" style={{ fontSize: 10 }}>{timeframe} | {costMode}</span>
            </div>
            {watchlist.map((w) => {
              const active = w.symbol === symbol;
              return (
                <button
                  key={w.symbol}
                  type="button"
                  data-testid={`watchlist-item-${w.symbol}`}
                  onClick={() => setSymbol(w.symbol)}
                  style={{
                    textAlign: "left",
                    background: active ? "var(--accent-blue-soft)" : "transparent",
                    border: active ? "1px solid rgba(41,98,255,0.45)" : "1px solid transparent",
                    borderRadius: 5,
                    padding: "6px 8px",
                    cursor: "pointer",
                    color: "var(--text-primary)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <strong className="mono" style={{ fontSize: 11.5 }}>{w.symbol}</strong>
                    <span className={`mono ${w.profit_factor >= 1 ? "pos" : "neg"}`} style={{ fontSize: 11 }}>
                      PF {w.profit_factor.toFixed(2)}
                    </span>
                  </div>
                  <div className="muted mono" style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, marginTop: 2 }}>
                    <span>{w.trades_count} tr | slip {w.slippage_bps}bp</span>
                    <ChevronRight size={11} />
                  </div>
                </button>
              );
            })}
          </aside>
        )}
      </div>
    </div>
  );
}
