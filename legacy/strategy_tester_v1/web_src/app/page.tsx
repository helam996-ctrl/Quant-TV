"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart2,
  CandlestickChart,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Database,
  Filter,
  Layers,
  ListOrdered,
  Lock,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Radio,
  RotateCcw,
  ShieldCheck,
  SkipForward,
  StepForward,
  Trash2,
  TrendingUp,
} from "lucide-react";
import TradingChart, { Candle, LiveOpenPosition, TradeItem } from "@/components/TradingChart";
import EquityChart from "@/components/EquityChart";
import OptionsPanel, { OptionsResultsPayload } from "@/components/OptionsPanel";
import MultiTimeOptionsPanel, { MultiTimeResultsPayload } from "@/components/MultiTimeOptionsPanel";
import SupertrendOptionsPanel, { SupertrendOptionsPayload } from "@/components/SupertrendOptionsPanel";
import AnalyticsPanel from "@/components/AnalyticsPanel";

interface AssetConfig {
  symbol: string;
  onboard_date?: string;
  adv_usd_12m?: number;
  tick_size: number;
  slippage_bps: number;
}

interface OverviewPayload {
  config: {
    assets: AssetConfig[];
    timeframes: string[];
    strategies: { id: string; name: string }[];
    splits?: {
      selection_start?: string;
      selection_end?: string;
      holdout_start?: string;
      holdout_end?: string;
    };
    costs_and_sizing?: {
      initial_capital_usd?: number;
      risk_per_trade_pct?: number;
      taker_fee_per_side?: number;
    };
  };
  stage0: Record<string, unknown>;
  funnel_counts: Record<string, unknown>;
  funnel_rows: Record<string, unknown>[];
  survivors: Record<string, unknown>[];
  stage3_monte_carlo?: {
    n_shuffles: number;
    survivors_evaluated: number;
    status: string;
    guidance: string;
    rows: Record<string, unknown>[];
  } | null;
  verdicts?: Record<
    string,
    {
      id: string;
      name: string;
      status: "PASS" | "FAIL";
      headline: string;
      timeframes_tested: number;
      timeframes_passed: number;
      surviving_timeframes: string[];
      best_timeframe: string;
      best_metrics: Record<string, number>;
      criteria: {
        code: string;
        label: string;
        passed_tfs: number;
        total_tfs: number;
        best_value: string;
        passed_best: boolean;
      }[];
      reasons: string[];
      next_action: string;
    }
  >;
  results: Record<string, unknown>[];
  ledger: Record<string, unknown>[];
}

interface SideStats {
  trades: number;
  wins: number;
  losses: number;
  win_rate_pct: number;
  net_pnl: number;
  gross_profit: number;
  gross_loss: number;
  profit_factor: number;
  avg_trade: number;
  avg_win: number;
  avg_loss: number;
  win_loss_ratio: number;
  largest_win: number;
  largest_loss: number;
  avg_bars: number;
  fees: number;
  funding: number;
}

interface ChartDataPayload {
  meta: {
    strategy: string;
    symbol: string;
    timeframe: string;
    stress: boolean;
    tick_size: number;
    slippage_bps: number;
    taker_fee_pct: number;
    total_bars: number;
    buy_and_hold_pct: number;
    exits_sl: number;
    exits_tp: number;
    exits_opp: number;
    is_sliced: boolean;
    window_start: number;
    window_end: number;
  };
  metrics: Record<string, number | string | boolean>;
  summary: {
    all: SideStats;
    long: SideStats;
    short: SideStats;
  };
  candles: Candle[];
  sma50: { time: number; value: number }[];
  trades: TradeItem[];
  equity: { time: number; value: number }[];
}

interface LegacyPayload {
  strategy: string;
  tv_1h: Record<string, unknown>[];
  live_1m: Record<string, unknown>[];
  yearly_aggregate: Record<string, unknown>[];
  yearly_live_1m: Record<string, unknown>[];
  yearly_tv_1h: Record<string, unknown>[];
}

interface DataAuditPayload {
  data_quality: Record<string, unknown>[];
  funding: Record<string, unknown>[];
  binance_manifest: Record<string, unknown>[];
}

type TabKey = "overview" | "summary" | "trades" | "funnel" | "yearly" | "data";
type TradeFilter = "all" | "Long" | "Short" | "win" | "loss";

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

function fmtPrice(v: unknown, tick = 0.01): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  const d = tick >= 0.01 ? 2 : tick >= 0.0001 ? 4 : 6;
  return n.toFixed(d);
}

function fmtTime(sec: number): string {
  if (!sec) return "—";
  return new Date(sec * 1000).toISOString().replace("T", " ").slice(0, 16);
}

export default function TradingViewQuantPage() {
  const [overview, setOverview] = useState<OverviewPayload | null>(null);
  const [chartData, setChartData] = useState<ChartDataPayload | null>(null);
  const [legacyData, setLegacyData] = useState<LegacyPayload | null>(null);
  const [dataAudit, setDataAudit] = useState<DataAuditPayload | null>(null);

  const [strategy, setStrategy] = useState<string>("");
  const [symbol, setSymbol] = useState<string>("BTCUSDT");
  const [timeframe, setTimeframe] = useState<string>("4h");
  const [stress, setStress] = useState<boolean>(false);

  const [showMarkers, setShowMarkers] = useState<boolean>(true);
  const [showSma, setShowSma] = useState<boolean>(true);
  const [activeTab, setActiveTab] = useState<TabKey>("overview");
  const [tradeFilter, setTradeFilter] = useState<TradeFilter>("all");
  const [selectedTradeId, setSelectedTradeId] = useState<number | null>(null);
  const [centerTime, setCenterTime] = useState<number | null>(null);
  const [showWatchlist, setShowWatchlist] = useState<boolean>(true);

  const [chartHeightPct, setChartHeightPct] = useState<number>(56);
  const [testerExpanded, setTesterExpanded] = useState<boolean>(false);
  const [loadingChart, setLoadingChart] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingStrat, setDeletingStrat] = useState<boolean>(false);
  const [optionsData, setOptionsData] = useState<OptionsResultsPayload | null>(null);
  const [multiTimeData, setMultiTimeData] = useState<MultiTimeResultsPayload | null>(null);
  const [supertrendOptData, setSupertrendOptData] = useState<SupertrendOptionsPayload | null>(null);
  const [terminalMode, setTerminalMode] = useState<"custom_strat" | "supertrend_opt" | "multi_time" | "options" | "futures">("supertrend_opt");
  const [regStrategies, setRegStrategies] = useState<{ id: string; name: string; asset_class: "perp" | "options" }[]>([]);
  const [activeRegStratId, setActiveRegStratId] = useState<string | null>(null);

  const loadRegStrategies = useCallback(async () => {
    try {
      const apiBase = process.env.NEXT_PUBLIC_API_BASE || "";
      const r = await fetch(`${apiBase}/api/analytics/strategies`);
      if (r.ok) {
        const d = await r.json();
        setRegStrategies(d.strategies || []);
      }
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    loadRegStrategies();
  }, [loadRegStrategies]);

  // Interactive Live Trading Simulation (Bar-by-Bar Replay)
  const [liveSimActive, setLiveSimActive] = useState<boolean>(false);
  const [livePlaying, setLivePlaying] = useState<boolean>(false);
  const [liveSpeed, setLiveSpeed] = useState<number>(5);
  const [liveCursor, setLiveCursor] = useState<number>(0);

  const centerColRef = useRef<HTMLDivElement | null>(null);
  const draggingSplit = useRef<boolean>(false);

  // Load overview & options results once
  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetch("/api/overview").then((r) => {
        if (!r.ok) throw new Error(`Overview HTTP ${r.status}`);
        return r.json();
      }),
      fetch("/api/options-results")
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
      fetch("/api/multi-time-options")
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
      fetch("/api/supertrend-options")
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null),
    ])
      .then(([d, opt, mt, st]: [OverviewPayload, OptionsResultsPayload | null, MultiTimeResultsPayload | null, SupertrendOptionsPayload | null]) => {
        if (!cancelled) {
          setOverview(d);
          const list = d?.config?.strategies ?? [];
          setStrategy((cur) => (list.some((s) => s.id === cur) ? cur : list[0]?.id ?? ""));
          setOptionsData(opt);
          setMultiTimeData(mt);
          setSupertrendOptData(st);
          if (st?.available) {
            setTerminalMode("supertrend_opt");
          } else if (mt?.available) {
            setTerminalMode("multi_time");
          } else if (opt?.available) {
            setTerminalMode("options");
          } else {
            setTerminalMode("futures");
          }
        }
      })
      .catch((e) => {
        if (!cancelled) setErrorMsg(String(e));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Load chart data on control changes
  useEffect(() => {
    if (!overview) return;
    let cancelled = false;
    setLoadingChart(true);
    setErrorMsg(null);
    const params = new URLSearchParams({
      strategy,
      symbol,
      timeframe,
      stress: String(stress),
    });
    if (centerTime !== null) {
      params.set("center_time", String(centerTime));
    }
    fetch(`/api/chart-data?${params.toString()}`)
      .then((r) => {
        if (!r.ok) throw new Error(`Chart data HTTP ${r.status}`);
        return r.json();
      })
      .then((d: ChartDataPayload) => {
        if (!cancelled) {
          setChartData(d);
          setLoadingChart(false);
        }
      })
      .catch((e) => {
        if (!cancelled) {
          setErrorMsg(String(e));
          setLoadingChart(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [strategy, symbol, timeframe, stress, centerTime]);

  // Lazy load legacy 1h & yearly when Yearly tab opened or strategy changes while on it
  useEffect(() => {
    if (activeTab !== "yearly") return;
    let cancelled = false;
    fetch(`/api/legacy-1h/${strategy}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d: LegacyPayload | null) => {
        if (!cancelled && d) setLegacyData(d);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeTab, strategy]);

  // Lazy load data audit once when Data & Ledger tab opened
  useEffect(() => {
    if (activeTab !== "data" || dataAudit !== null) return;
    let cancelled = false;
    fetch("/api/data-audit")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: DataAuditPayload | null) => {
        if (!cancelled && d) setDataAudit(d);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeTab, dataAudit]);

  // Reset selected trade & center_time when core market/strategy changes
  const handleSelectMarket = useCallback(
    (next: { strategy?: string; symbol?: string; timeframe?: string; stress?: boolean }) => {
      if (next.strategy !== undefined) setStrategy(next.strategy);
      if (next.symbol !== undefined) setSymbol(next.symbol);
      if (next.timeframe !== undefined) setTimeframe(next.timeframe);
      if (next.stress !== undefined) setStress(next.stress);
      setSelectedTradeId(null);
      setCenterTime(null);
      setLivePlaying(false);
    },
    []
  );

  // Drag split handler between Chart and Strategy Tester
  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!draggingSplit.current || !centerColRef.current) return;
      const rect = centerColRef.current.getBoundingClientRect();
      const relY = e.clientY - rect.top;
      const pct = Math.max(25, Math.min(82, (relY / rect.height) * 100));
      setChartHeightPct(pct);
    };
    const onUp = () => {
      draggingSplit.current = false;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  // Clamp/initialize Live Simulation cursor when chartData updates
  useEffect(() => {
    const total = chartData?.candles?.length ?? 0;
    if (!total) return;
    if (liveSimActive) {
      setLiveCursor((prev) => {
        if (prev > 0 && prev < total) return prev;
        const firstTrTime = chartData?.trades?.[0]?.entry_time;
        if (firstTrTime) {
          const idx = chartData!.candles.findIndex((c) => c.time >= firstTrTime);
          if (idx > 20) return Math.max(20, idx - 15);
        }
        return Math.min(80, total - 1);
      });
    } else {
      setLiveCursor(total - 1);
    }
  }, [chartData, liveSimActive]);

  // Live Simulation playback timer
  useEffect(() => {
    if (!liveSimActive || !livePlaying) return;
    const total = chartData?.candles?.length ?? 0;
    if (total <= 1) return;
    const timer = window.setInterval(() => {
      setLiveCursor((prev) => {
        const next = prev + liveSpeed;
        if (next >= total - 1) {
          setLivePlaying(false);
          return total - 1;
        }
        return next;
      });
    }, 90);
    return () => window.clearInterval(timer);
  }, [liveSimActive, livePlaying, liveSpeed, chartData]);

  const toggleLiveSim = useCallback(() => {
    const total = chartData?.candles?.length ?? 0;
    if (!liveSimActive) {
      setSelectedTradeId(null);
      let startIdx = Math.min(80, Math.max(0, total - 1));
      const firstTrTime = chartData?.trades?.[0]?.entry_time;
      if (firstTrTime && total > 0) {
        const idx = chartData!.candles.findIndex((c) => c.time >= firstTrTime);
        if (idx > 20) startIdx = Math.max(20, idx - 15);
      }
      setLiveCursor(startIdx);
      setLiveSimActive(true);
      setLivePlaying(true);
    } else {
      setLivePlaying(false);
      setLiveSimActive(false);
      setLiveCursor(Math.max(0, total - 1));
    }
  }, [chartData, liveSimActive]);

  const stepNextTradeReplay = useCallback(() => {
    if (!chartData?.candles?.length) return;
    const curTime = chartData.candles[Math.min(liveCursor, chartData.candles.length - 1)]?.time ?? 0;
    const nextTrade = chartData.trades.find((t) => t.entry_time > curTime) ?? chartData.trades.find((t) => t.exit_time > curTime);
    if (!nextTrade) {
      setLiveCursor(chartData.candles.length - 1);
      setLivePlaying(false);
      return;
    }
    const targetTime = nextTrade.entry_time > curTime ? nextTrade.entry_time : nextTrade.exit_time;
    const idx = chartData.candles.findIndex((c) => c.time >= targetTime);
    if (idx >= 0) setLiveCursor(idx);
  }, [chartData, liveCursor]);

  const allCandles = chartData?.candles ?? [];
  const allSma50 = chartData?.sma50 ?? [];
  const allTradesRaw = chartData?.trades ?? [];

  const effectiveCandles = useMemo(() => {
    if (!liveSimActive || allCandles.length === 0) return allCandles;
    const end = Math.max(1, Math.min(allCandles.length, liveCursor + 1));
    return allCandles.slice(0, end);
  }, [liveSimActive, allCandles, liveCursor]);

  const currentReplayBar = effectiveCandles.length > 0 ? effectiveCandles[effectiveCandles.length - 1] : null;
  const currentReplayTime = currentReplayBar?.time ?? 0;

  const effectiveSma50 = useMemo(() => {
    if (!liveSimActive || !currentReplayTime) return allSma50;
    return allSma50.filter((p) => p.time <= currentReplayTime);
  }, [liveSimActive, allSma50, currentReplayTime]);

  const trades = useMemo(() => {
    if (!liveSimActive || !currentReplayTime) return allTradesRaw;
    return allTradesRaw.filter((t) => t.exit_time <= currentReplayTime);
  }, [liveSimActive, allTradesRaw, currentReplayTime]);

  const liveOpenPosition: LiveOpenPosition | null = useMemo(() => {
    if (!liveSimActive || !currentReplayBar) return null;
    const openTr = allTradesRaw.find(
      (t) => t.entry_time <= currentReplayBar.time && currentReplayBar.time < t.exit_time
    );
    if (!openTr) return null;
    const priceDiff =
      openTr.side === "Long"
        ? currentReplayBar.close - openTr.entry_price
        : openTr.entry_price - currentReplayBar.close;
    const unrealized = priceDiff * openTr.qty;
    return {
      id: openTr.id,
      side: openTr.side,
      entry_time: openTr.entry_time,
      entry_price: openTr.entry_price,
      sl_price: openTr.sl_price,
      tp_price: openTr.tp_price,
      qty: openTr.qty,
      unrealized_usd: unrealized,
    };
  }, [liveSimActive, allTradesRaw, currentReplayBar]);

  const effectiveEquity = useMemo(() => {
    const rawEq = chartData?.equity ?? [];
    if (!liveSimActive || !currentReplayTime) return rawEq;
    return rawEq.filter((e) => e.time <= currentReplayTime);
  }, [chartData, liveSimActive, currentReplayTime]);

  const liveStats = useMemo(() => {
    if (!liveSimActive) return null;
    const n = trades.length;
    const wins = trades.filter((t) => t.net_pnl_usd > 0);
    const losses = trades.filter((t) => t.net_pnl_usd <= 0);
    const gp = wins.reduce((s, t) => s + t.net_pnl_usd, 0);
    const gl = losses.reduce((s, t) => s + t.net_pnl_usd, 0);
    const realized = trades.reduce((s, t) => s + t.net_pnl_usd, 0);
    const fees = trades.reduce((s, t) => s + t.fees_usd, 0);
    const funding = trades.reduce((s, t) => s + t.funding_paid_usd, 0);
    const pf = gl < 0 ? gp / Math.abs(gl) : gp > 0 ? 999 : 0;
    const aw = wins.length ? gp / wins.length : 0;
    const al = losses.length ? gl / losses.length : 0;
    const unrealized = liveOpenPosition?.unrealized_usd ?? 0;
    const totalEquity = 10000 + realized + unrealized;
    return {
      trades: n,
      wins: wins.length,
      losses: losses.length,
      win_rate_pct: n ? (100 * wins.length) / n : 0,
      net_pnl: realized,
      unrealized_pnl: unrealized,
      equity: totalEquity,
      profit_factor: pf,
      avg_trade: n ? realized / n : 0,
      win_loss_ratio: al < 0 ? Math.abs(aw / al) : aw > 0 ? 999 : 0,
      fees,
      funding,
      longs: trades.filter((t) => t.side === "Long").length,
      shorts: trades.filter((t) => t.side === "Short").length,
    };
  }, [liveSimActive, trades, liveOpenPosition]);

  const filteredTrades = useMemo(() => {
    return trades.filter((t) => {
      if (tradeFilter === "Long") return t.side === "Long";
      if (tradeFilter === "Short") return t.side === "Short";
      if (tradeFilter === "win") return t.net_pnl_usd > 0;
      if (tradeFilter === "loss") return t.net_pnl_usd <= 0;
      return true;
    });
  }, [trades, tradeFilter]);

  const selectedTrade = useMemo(() => {
    if (selectedTradeId === null) return null;
    return trades.find((t) => t.id === selectedTradeId) ?? null;
  }, [trades, selectedTradeId]);

  const selectTrade = useCallback(
    (tr: TradeItem | null) => {
      if (!tr) {
        setSelectedTradeId(null);
        return;
      }
      setSelectedTradeId(tr.id);
      if (
        chartData?.meta.is_sliced &&
        (tr.entry_time < chartData.meta.window_start || tr.exit_time > chartData.meta.window_end)
      ) {
        setCenterTime(tr.entry_time);
      }
    },
    [chartData]
  );

  const stepTrade = useCallback(
    (delta: number) => {
      if (trades.length === 0) return;
      if (selectedTradeId === null) {
        const idx = delta > 0 ? 0 : trades.length - 1;
        selectTrade(trades[idx]);
        return;
      }
      const curIdx = trades.findIndex((t) => t.id === selectedTradeId);
      const nextIdx = Math.max(0, Math.min(trades.length - 1, curIdx + delta));
      selectTrade(trades[nextIdx]);
    },
    [trades, selectedTradeId, selectTrade]
  );

  // Map results.csv rows for watchlist display
  const watchlistStats = useMemo(() => {
    const map = new Map<string, Record<string, unknown>>();
    for (const r of overview?.results ?? []) {
      if (r.strategy === strategy && r.timeframe === timeframe) {
        map.set(String(r.symbol), r);
      }
    }
    return map;
  }, [overview, strategy, timeframe]);

  const assets = overview?.config?.assets ?? [
    { symbol: "BTCUSDT", tick_size: 0.1, slippage_bps: 1.5 },
    { symbol: "ETHUSDT", tick_size: 0.01, slippage_bps: 1.5 },
    { symbol: "SOLUSDT", tick_size: 0.001, slippage_bps: 2.5 },
    { symbol: "XRPUSDT", tick_size: 0.0001, slippage_bps: 2.5 },
    { symbol: "DOGEUSDT", tick_size: 0.00001, slippage_bps: 3.0 },
    { symbol: "BNBUSDT", tick_size: 0.01, slippage_bps: 2.0 },
    { symbol: "ADAUSDT", tick_size: 0.0001, slippage_bps: 3.0 },
    { symbol: "AVAXUSDT", tick_size: 0.001, slippage_bps: 3.0 },
    { symbol: "LINKUSDT", tick_size: 0.001, slippage_bps: 3.0 },
    { symbol: "SUIUSDT", tick_size: 0.0001, slippage_bps: 3.0 },
  ];
  const timeframes = overview?.config?.timeframes ?? ["1m", "5m", "15m", "30m", "45m", "1h", "2h", "4h"];
  const strategies = overview?.config?.strategies ?? [];

  const allStats = chartData?.summary?.all;
  const longStats = chartData?.summary?.long;
  const shortStats = chartData?.summary?.short;
  const metrics = chartData?.metrics ?? {};

  const stage2FunnelCount = (overview?.funnel_counts as Record<string, number> | undefined)?.stage2_gate_pass ?? 0;
  const stage3SurvivorCount = overview?.survivors?.length ?? 0;
  const activeVerdict = strategy ? overview?.verdicts?.[strategy] ?? null : null;

  const handleDeleteStrategy = useCallback(
    async (stratId: string) => {
      if (!stratId || deletingStrat) return;
      setDeletingStrat(true);
      setErrorMsg(null);
      try {
        const res = await fetch(`/api/strategies/${encodeURIComponent(stratId)}`, { method: "DELETE" });
        if (!res.ok) throw new Error(`Delete HTTP ${res.status}`);
        const ovRes = await fetch("/api/overview");
        if (!ovRes.ok) throw new Error(`Overview HTTP ${ovRes.status}`);
        const nextOv: OverviewPayload = await ovRes.json();
        setOverview(nextOv);
        const rem = nextOv.config?.strategies ?? [];
        setStrategy(rem[0]?.id ?? "");
        setSelectedTradeId(null);
        setCenterTime(null);
        setLiveSimActive(false);
        setLivePlaying(false);
        setConfirmDeleteId(null);
      } catch (e) {
        setErrorMsg(String(e));
      } finally {
        setDeletingStrat(false);
      }
    },
    [deletingStrat]
  );

  const handleDeleteOptions = useCallback(async () => {
    const res = await fetch("/api/options-strategy", { method: "DELETE" });
    if (res.ok) {
      const next = await fetch("/api/options-results").then((r) => (r.ok ? r.json() : null));
      setOptionsData(next);
    }
  }, []);

  const handleDeleteMultiTime = useCallback(async () => {
    const res = await fetch("/api/multi-time-options", { method: "DELETE" });
    if (res.ok) {
      const next = await fetch("/api/multi-time-options").then((r) => (r.ok ? r.json() : null));
      setMultiTimeData(next);
    }
  }, []);

  const handleDeleteSupertrendOpt = useCallback(async () => {
    const res = await fetch("/api/supertrend-options", { method: "DELETE" });
    if (res.ok) {
      const next = await fetch("/api/supertrend-options").then((r) => (r.ok ? r.json() : null));
      setSupertrendOptData(next);
    }
  }, []);

  return (
    <div className="tv-shell">
      {/* Top TradingView Supercharts Toolbar */}
      <header className="tv-topbar">
        <div className="tv-group">
          <div style={{ display: "flex", alignItems: "center", gap: 6, paddingRight: 4 }}>
            <CandlestickChart size={18} color="#2962ff" />
            <span style={{ fontWeight: 800, fontSize: 13, letterSpacing: "-0.02em" }}>
              QUANT<span style={{ color: "#2962ff" }}>TV</span>
            </span>
          </div>

          <div className="tv-sep" />

          <div className="tv-group" style={{ gap: 2 }}>
            <button
              className={`tv-tf-btn ${terminalMode === "supertrend_opt" ? "active" : ""}`}
              onClick={() => setTerminalMode("supertrend_opt")}
            >
              Supertrend Options
            </button>
            <button
              className={`tv-tf-btn ${terminalMode === "multi_time" ? "active" : ""}`}
              onClick={() => setTerminalMode("multi_time")}
            >
              Multi-Time Options
            </button>
            <button
              className={`tv-tf-btn ${terminalMode === "options" ? "active" : ""}`}
              onClick={() => setTerminalMode("options")}
            >
              Weekly Calendar
            </button>
            <button
              className={`tv-tf-btn ${terminalMode === "futures" ? "active" : ""}`}
              onClick={() => setTerminalMode("futures")}
            >
              Perp Futures
            </button>
            {regStrategies.map((rs) => (
              <button
                key={rs.id}
                className={`tv-tf-btn ${terminalMode === "custom_strat" && activeRegStratId === rs.id ? "active" : ""}`}
                onClick={() => {
                  setActiveRegStratId(rs.id);
                  setTerminalMode("custom_strat");
                }}
              >
                {rs.name}
              </button>
            ))}
          </div>

          {terminalMode === "futures" && (
            <>
              <div className="tv-sep" />

              {/* Symbol Dropdown */}
              <select
                aria-label="Symbol"
                className="tv-select mono"
                style={{ fontWeight: 700 }}
                value={symbol}
                onChange={(e) => handleSelectMarket({ symbol: e.target.value })}
              >
                {assets.map((a) => (
                  <option key={a.symbol} value={a.symbol}>
                    {a.symbol}.P
                  </option>
                ))}
              </select>

              <div className="tv-sep" />

          {/* Timeframe Switcher */}
          <div className="tv-group" style={{ gap: 2 }}>
            {timeframes.map((tf) => (
              <button
                key={tf}
                className={`tv-tf-btn ${timeframe === tf ? "active" : ""}`}
                onClick={() => handleSelectMarket({ timeframe: tf })}
              >
                {tf}
              </button>
            ))}
          </div>

          <div className="tv-sep" />

          {/* Strategy Selector */}
          <select
            aria-label="Strategy"
            className="tv-select"
            value={strategy}
            onChange={(e) => {
              setConfirmDeleteId(null);
              handleSelectMarket({ strategy: e.target.value });
            }}
          >
            {strategies.length === 0 ? (
              <option value="">Clean Slate — 0 Passing Strategies</option>
            ) : (
              strategies.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))
            )}
          </select>

          {strategy && (
            confirmDeleteId === strategy ? (
              <div className="tv-group" style={{ gap: 3 }}>
                <button
                  className="tv-btn stress-on"
                  disabled={deletingStrat}
                  onClick={() => handleDeleteStrategy(strategy)}
                  title="Permanently delete this strategy from pipeline, engine, and dashboard"
                >
                  <Trash2 size={12} /> {deletingStrat ? "Deleting..." : "Confirm Delete"}
                </button>
                <button
                  className="tv-btn"
                  disabled={deletingStrat}
                  onClick={() => setConfirmDeleteId(null)}
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                className="tv-btn"
                style={{ borderColor: "rgba(242,54,69,0.45)", color: "#ff7a85" }}
                onClick={() => setConfirmDeleteId(strategy)}
                title="Delete this strategy from dashboard & research suite"
              >
                <Trash2 size={12} /> Delete Strategy
              </button>
            )
          )}

          {activeVerdict && (
            <span className={`tv-pill ${activeVerdict.status === "PASS" ? "green" : "red"}`}>
              {activeVerdict.status === "PASS" ? "STAGE 3: PASS" : "STAGE 3: FAIL"}
            </span>
          )}

          {/* Overlay toggles */}
          <button
            className={`tv-btn ${showMarkers ? "primary" : ""}`}
            onClick={() => setShowMarkers((v) => !v)}
            title="Toggle Buy/Sell Trade Markers"
          >
            <Crosshair size={13} /> Markers
          </button>
          <button
            className={`tv-btn ${showSma ? "primary" : ""}`}
            onClick={() => setShowSma((v) => !v)}
            title="Toggle 50 SMA Overlay"
          >
            <TrendingUp size={13} /> SMA 50
          </button>

          {/* Stress Cost Mode */}
          <button
            className={`tv-btn ${stress ? "stress-on" : ""}`}
            onClick={() => handleSelectMarket({ stress: !stress })}
            title="Switch between Base (0.045% + 1x slip) and Stress (0.090% + 2x slip)"
          >
            {stress ? "Cost: Stress 2x" : "Cost: Base"}
          </button>

          {/* Interactive Live Trading Simulation Replay */}
          <button
            className={`tv-btn ${liveSimActive ? "primary" : ""}`}
            style={
              liveSimActive
                ? { background: "#089981", borderColor: "#089981", color: "#fff" }
                : undefined
            }
            onClick={toggleLiveSim}
            disabled={!chartData || allCandles.length === 0}
            title="Start/Stop Candle-by-Candle Live Trading Simulation Replay"
          >
            <Radio size={13} /> {liveSimActive ? "Exit Live Sim" : "Live Sim"}
          </button>
            </>
          )}
        </div>

        {/* Right Watchlist Button */}
        {terminalMode === "futures" ? (
          <div className="tv-group">
          <div className="tv-group" style={{ gap: 3 }}>
            <button
              className="tv-btn"
              onClick={() => stepTrade(-1)}
              disabled={trades.length === 0}
              title="Previous Trade"
            >
              <ChevronLeft size={13} />
            </button>
            <span className="mono muted" style={{ fontSize: 11, minWidth: 84, textAlign: "center" }}>
              {selectedTrade ? `Trade #${selectedTrade.id}/${trades.length}` : `${trades.length} Trades`}
            </span>
            <button
              className="tv-btn"
              onClick={() => stepTrade(1)}
              disabled={trades.length === 0}
              title="Next Trade"
            >
              <ChevronRight size={13} />
            </button>
            {selectedTrade && (
              <button className="tv-btn" onClick={() => selectTrade(null)} title="Clear Selected Trade">
                Reset
              </button>
            )}
          </div>

          <div className="tv-sep" />

          <span className="tv-pill green" title="Lookahead, next-bar open fill, and 1m live parity passed">
            STAGE 0: PASS
          </span>
          <span className="tv-pill amber" title="2024-01-01 to 2025-12-31 locked against selection mining">
            <Lock size={10} style={{ display: "inline", marginRight: 3 }} />
            HOLDOUT LOCKED
          </span>
          <span className="tv-pill red" title="Strategies passing Stage 2 & Stage 3 out of tested pairs">
            SURVIVORS: {stage3SurvivorCount} / {overview?.funnel_rows?.length ?? 0}
          </span>
          <button
            className={`tv-btn ${showWatchlist ? "primary" : ""}`}
            onClick={() => setShowWatchlist((v) => !v)}
            title="Toggle Right Watchlist"
          >
            Watchlist
          </button>
          </div>
        ) : (
          <div className="tv-group">
            <span className="tv-pill green">DERIBIT 13.86M TRADES</span>
            <span className="tv-pill amber">
              {terminalMode === "custom_strat"
                ? (activeRegStratId === "ch6_5_vwap_straddle"
                    ? "VWAP STRADDLE | 5M MARK"
                    : activeRegStratId === "ch6_7_expiry_decay"
                    ? "2-DAY OTM STRANGLE"
                    : activeRegStratId === "ch6_8_combined_sl_strangle"
                    ? "COMBINED +40% SL"
                    : activeRegStratId === "ch6_9_theta_reentry"
                    ? "ATM THETA RE-ENTRY"
                    : activeRegStratId === "ch6_12_momentum_selling"
                    ? "MOMENTUM -10% SELL"
                    : "CRYPTO OPTIONS")
                : terminalMode === "supertrend_opt"
                ? "ST(10,3) ATM FLIP"
                : terminalMode === "multi_time"
                ? "4 UTC TRANCHES | 5M MARK"
                : "DVOL x 2 WEEKLY"}
            </span>
          </div>
        )}
      </header>

      {terminalMode === "custom_strat" && regStrategies.find((x) => x.id === activeRegStratId) ? (
        <AnalyticsPanel
          key={activeRegStratId ?? "none"}
          defaultAssetClass={regStrategies.find((x) => x.id === activeRegStratId)!.asset_class}
          defaultSymbol={regStrategies.find((x) => x.id === activeRegStratId)!.asset_class === "perp" ? "BTCUSDT" : "BTC"}
          lockedStrategyId={activeRegStratId}
          onRemoveStrategy={(rid) => {
            setRegStrategies((prev) => prev.filter((x) => x.id !== rid));
            setActiveRegStratId(null);
            setTerminalMode("supertrend_opt");
          }}
        />
      ) : terminalMode === "supertrend_opt" && supertrendOptData ? (
        <SupertrendOptionsPanel data={supertrendOptData} onDelete={handleDeleteSupertrendOpt} />
      ) : terminalMode === "multi_time" && multiTimeData ? (
        <MultiTimeOptionsPanel data={multiTimeData} onDelete={handleDeleteMultiTime} />
      ) : terminalMode === "options" && optionsData ? (
        <OptionsPanel data={optionsData} onDeleteOptions={handleDeleteOptions} />
      ) : (
        <>
          {/* Interactive Live Trading Simulation Replay Bar */}
      {liveSimActive && chartData && (
        <div
          style={{
            background: "#121722",
            borderBottom: "1px solid #2a2e39",
            padding: "6px 12px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            flexWrap: "wrap",
            flexShrink: 0,
          }}
        >
          <div className="tv-group" style={{ gap: 6 }}>
            <span className="tv-pill green" style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <Radio size={11} /> LIVE SIM REPLAY
            </span>
            <button
              className={`tv-btn ${livePlaying ? "stress-on" : "primary"}`}
              onClick={() => setLivePlaying((p) => !p)}
            >
              {livePlaying ? <Pause size={12} /> : <Play size={12} />}
              {livePlaying ? "Pause" : "Play"}
            </button>
            <button
              className="tv-btn"
              onClick={() => {
                setLivePlaying(false);
                setLiveCursor((c) => Math.min(allCandles.length - 1, c + 1));
              }}
              title="Advance 1 Candle"
            >
              <StepForward size={12} /> +1 Bar
            </button>
            <button
              className="tv-btn"
              onClick={stepNextTradeReplay}
              title="Jump to Next Trade Entry / Exit"
            >
              <SkipForward size={12} /> Next Trade
            </button>
            <button
              className="tv-btn"
              onClick={() => {
                setLivePlaying(false);
                setLiveCursor(Math.min(50, Math.max(0, allCandles.length - 1)));
              }}
              title="Reset Simulation to Start"
            >
              <RotateCcw size={12} /> Reset
            </button>

            <div className="tv-sep" />
            <span className="muted" style={{ fontSize: 11 }}>Speed:</span>
            {[1, 5, 15, 50].map((sp) => (
              <button
                key={sp}
                className={`tv-tf-btn ${liveSpeed === sp ? "active" : ""}`}
                onClick={() => setLiveSpeed(sp)}
              >
                {sp}x
              </button>
            ))}

            <input
              type="range"
              min={1}
              max={Math.max(1, allCandles.length - 1)}
              value={Math.min(liveCursor, Math.max(1, allCandles.length - 1))}
              onChange={(e) => {
                setLivePlaying(false);
                setLiveCursor(Number(e.target.value));
              }}
              style={{ width: 150, accentColor: "#2962ff", cursor: "pointer" }}
              title="Scrub Live Simulation Bar"
            />
          </div>

          <div className="tv-group mono" style={{ gap: 12, fontSize: 11.5 }}>
            <span className="muted">
              Clock:{" "}
              <b style={{ color: "#d1d4dc" }}>
                {currentReplayBar ? fmtTime(currentReplayBar.time) : "—"}
              </b>{" "}
              ({liveCursor + 1}/{allCandles.length})
            </span>
            <span>
              Equity:{" "}
              <b className={(liveStats?.equity ?? 10000) >= 10000 ? "pos" : "neg"}>
                ${fmtNum(liveStats?.equity ?? 10000, 2)}
              </b>
            </span>
            <span>
              Realized:{" "}
              <b className={(liveStats?.net_pnl ?? 0) >= 0 ? "pos" : "neg"}>
                {fmtUsd(liveStats?.net_pnl ?? 0)}
              </b>
            </span>
            {liveOpenPosition ? (
              <span className={`tv-pill ${liveOpenPosition.side === "Long" ? "green" : "red"}`}>
                OPEN {liveOpenPosition.side.toUpperCase()} #{liveOpenPosition.id} @{" "}
                {fmtPrice(liveOpenPosition.entry_price, chartData.meta.tick_size)} (uPnL:{" "}
                {fmtUsd(liveOpenPosition.unrealized_usd)})
              </span>
            ) : (
              <span className="muted">Position: FLAT</span>
            )}
          </div>
        </div>
      )}

      {/* Main Workspace */}
      <div className="tv-workspace">
        {/* Left Drawing / Navigation Icon Rail */}
        <aside className="tv-rail">
          <button
            className={`tv-rail-btn ${showMarkers ? "active" : ""}`}
            onClick={() => setShowMarkers((v) => !v)}
            title="Toggle Trade Entry/Exit Markers"
          >
            <Crosshair size={16} />
          </button>
          <button
            className={`tv-rail-btn ${showSma ? "active" : ""}`}
            onClick={() => setShowSma((v) => !v)}
            title="Toggle SMA 50 Overlay"
          >
            <TrendingUp size={16} />
          </button>
          <div style={{ width: 22, height: 1, background: "#2a2e39", margin: "4px 0" }} />
          <button
            className={`tv-rail-btn ${activeTab === "overview" ? "active" : ""}`}
            onClick={() => {
              setTesterExpanded(false);
              setActiveTab("overview");
            }}
            title="Strategy Overview & Equity"
          >
            <Activity size={16} />
          </button>
          <button
            className={`tv-rail-btn ${activeTab === "summary" ? "active" : ""}`}
            onClick={() => {
              setTesterExpanded(false);
              setActiveTab("summary");
            }}
            title="Performance Summary"
          >
            <BarChart2 size={16} />
          </button>
          <button
            className={`tv-rail-btn ${activeTab === "trades" ? "active" : ""}`}
            onClick={() => {
              setTesterExpanded(false);
              setActiveTab("trades");
            }}
            title="List of Trades"
          >
            <ListOrdered size={16} />
          </button>
          <button
            className={`tv-rail-btn ${activeTab === "funnel" ? "active" : ""}`}
            onClick={() => {
              setTesterExpanded(false);
              setActiveTab("funnel");
            }}
            title={`Research Funnel (${overview?.funnel_rows?.length ?? 0})`}
          >
            <Filter size={16} />
          </button>
          <button
            className={`tv-rail-btn ${activeTab === "yearly" ? "active" : ""}`}
            onClick={() => {
              setTesterExpanded(false);
              setActiveTab("yearly");
            }}
            title="Yearly & 1h Live Sim"
          >
            <Layers size={16} />
          </button>
          <button
            className={`tv-rail-btn ${activeTab === "data" ? "active" : ""}`}
            onClick={() => {
              setTesterExpanded(false);
              setActiveTab("data");
            }}
            title="Data Audit & Run Ledger"
          >
            <Database size={16} />
          </button>
        </aside>

        {/* Center Superchart + Bottom Strategy Tester */}
        <main className="tv-center" ref={centerColRef}>
          {/* Interactive Candlestick Chart */}
          {!testerExpanded && (
            <div
              className="tv-chart-area"
              style={{ height: `${chartHeightPct}%`, flexShrink: 0 }}
            >
              {chartData ? (
                <TradingChart
                  symbol={chartData.meta.symbol}
                  timeframe={chartData.meta.timeframe}
                  strategy={
                    strategies.find((s) => s.id === chartData.meta.strategy)?.name ??
                    chartData.meta.strategy
                  }
                  candles={effectiveCandles}
                  sma50={effectiveSma50}
                  trades={trades}
                  selectedTrade={selectedTrade}
                  liveOpenPosition={liveOpenPosition}
                  isLiveSim={liveSimActive}
                  showMarkers={showMarkers}
                  showSma={showSma}
                  tickSize={chartData.meta.tick_size}
                  onSelectTrade={selectTrade}
                />
              ) : (
                <div
                  style={{
                    height: "100%",
                    display: "grid",
                    placeItems: "center",
                    color: "#787b86",
                  }}
                >
                  {errorMsg ? `Error: ${errorMsg}` : "Loading Supercharts backtest engine..."}
                </div>
              )}

              {loadingChart && chartData && (
                <div
                  style={{
                    position: "absolute",
                    bottom: 10,
                    left: 12,
                    zIndex: 15,
                    background: "rgba(30,34,45,0.9)",
                    border: "1px solid #2a2e39",
                    borderRadius: 4,
                    padding: "3px 8px",
                    fontSize: 11,
                    color: "#7aa2ff",
                  }}
                >
                  Updating {symbol} {timeframe}...
                </div>
              )}
            </div>
          )}

          {/* Drag Splitter Handle */}
          {!testerExpanded && (
            <div
              onMouseDown={() => {
                draggingSplit.current = true;
              }}
              style={{
                height: 5,
                cursor: "row-resize",
                background: "#1e222d",
                borderBottom: "1px solid #2a2e39",
                flexShrink: 0,
              }}
              title="Drag to resize Chart vs Strategy Tester"
            />
          )}

          {/* Bottom Strategy Tester Panel */}
          <section className="tv-tester">
            <div className="tv-tester-tabs">
              <div className="tv-group" style={{ gap: 2 }}>
                <span
                  style={{
                    fontWeight: 700,
                    fontSize: 12,
                    color: "#d1d4dc",
                    marginRight: 10,
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 5,
                  }}
                >
                  <ShieldCheck size={14} color="#2962ff" />
                  Strategy Tester
                </span>
                {(
                  [
                    ["overview", "Overview"],
                    ["summary", "Performance Summary"],
                    ["trades", `List of Trades (${trades.length})`],
                    ["funnel", `Research Funnel (${overview?.funnel_rows?.length ?? 0})`],
                    ["yearly", "Yearly & 1h Live Sim"],
                    ["data", "Data & Ledger"],
                  ] as [TabKey, string][]
                ).map(([key, label]) => (
                  <button
                    key={key}
                    className={`tv-tab ${activeTab === key ? "active" : ""}`}
                    onClick={() => setActiveTab(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="tv-group">
                {chartData?.meta.is_sliced && (
                  <span className="muted" style={{ fontSize: 11 }}>
                    Showing {chartData.candles.length.toLocaleString()} /{" "}
                    {chartData.meta.total_bars.toLocaleString()} bars (click any trade to jump)
                  </span>
                )}
                <button
                  className="tv-btn"
                  onClick={() => setTesterExpanded((v) => !v)}
                  title={testerExpanded ? "Restore Chart" : "Maximize Strategy Tester"}
                >
                  {testerExpanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                  {testerExpanded ? "Restore Chart" : "Expand"}
                </button>
              </div>
            </div>

            <div className="tv-tester-body">
              {/* TAB 1: OVERVIEW */}
              {activeTab === "overview" && (
                <div>
                  <div className="tv-kpi-row">
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">{liveSimActive ? "Live Sim Net Profit" : "Net Profit (Selection)"}</div>
                      <div
                        className={`tv-kpi-v ${
                          ((liveSimActive ? liveStats?.net_pnl : allStats?.net_pnl) ?? 0) >= 0 ? "pos" : "neg"
                        }`}
                      >
                        {fmtUsd(liveSimActive ? liveStats?.net_pnl : allStats?.net_pnl)}
                      </div>
                      <div className="tv-kpi-s mono">
                        {liveSimActive
                          ? `Equity: $${fmtNum(liveStats?.equity ?? 10000)}`
                          : `${fmtNum(metrics.net_return_pct)}% on $10,000`}
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Total Closed Trades</div>
                      <div className="tv-kpi-v">{liveSimActive ? liveStats?.trades ?? 0 : allStats?.trades ?? 0}</div>
                      <div className="tv-kpi-s mono">
                        L: {liveSimActive ? liveStats?.longs ?? 0 : longStats?.trades ?? 0} / S:{" "}
                        {liveSimActive ? liveStats?.shorts ?? 0 : shortStats?.trades ?? 0}
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Percent Profitable</div>
                      <div className="tv-kpi-v">
                        {fmtNum(liveSimActive ? liveStats?.win_rate_pct : allStats?.win_rate_pct)}%
                      </div>
                      <div className="tv-kpi-s mono">
                        {liveSimActive ? liveStats?.wins ?? 0 : allStats?.wins ?? 0}W /{" "}
                        {liveSimActive ? liveStats?.losses ?? 0 : allStats?.losses ?? 0}L
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Profit Factor</div>
                      <div
                        className={`tv-kpi-v ${
                          ((liveSimActive ? liveStats?.profit_factor : allStats?.profit_factor) ?? 0) >= 1
                            ? "pos"
                            : "neg"
                        }`}
                      >
                        {fmtNum(liveSimActive ? liveStats?.profit_factor : allStats?.profit_factor, 3)}
                      </div>
                      <div className="tv-kpi-s mono">
                        W/L Ratio: {fmtNum(liveSimActive ? liveStats?.win_loss_ratio : allStats?.win_loss_ratio, 2)}
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Max Drawdown</div>
                      <div className="tv-kpi-v neg">
                        -{fmtNum(metrics.max_drawdown_pct, 2)}%
                      </div>
                      <div className="tv-kpi-s mono">
                        {fmtUsd(-(Number(metrics.max_drawdown_usd) || 0))}
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Avg Trade / Fees+Fund</div>
                      <div
                        className={`tv-kpi-v ${
                          ((liveSimActive ? liveStats?.avg_trade : allStats?.avg_trade) ?? 0) >= 0 ? "pos" : "neg"
                        }`}
                      >
                        {fmtUsd(liveSimActive ? liveStats?.avg_trade : allStats?.avg_trade)}
                      </div>
                      <div className="tv-kpi-s mono">
                        Fees: ${fmtNum(liveSimActive ? liveStats?.fees : allStats?.fees)} | Fund: $
                        {fmtNum(liveSimActive ? liveStats?.funding : allStats?.funding)}
                      </div>
                    </div>
                  </div>

                  {/* Pass / Fail Strategy Verdict & Full Reason Summary */}
                  {activeVerdict && (
                    <div
                      style={{
                        background: "#121722",
                        border: `1px solid ${
                          activeVerdict.status === "PASS"
                            ? "rgba(8, 153, 129, 0.45)"
                            : "rgba(242, 54, 69, 0.45)"
                        }`,
                        borderRadius: 6,
                        padding: "10px 12px",
                        marginBottom: 12,
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: 10,
                          flexWrap: "wrap",
                          marginBottom: 8,
                        }}
                      >
                        <div className="tv-group" style={{ gap: 8 }}>
                          <span className={`tv-pill ${activeVerdict.status === "PASS" ? "green" : "red"}`}>
                            {activeVerdict.status === "PASS" ? "PASSED" : "FAILED"}
                          </span>
                          <strong style={{ fontSize: 12.5 }}>{activeVerdict.headline}</strong>
                          <span className="muted mono" style={{ fontSize: 11 }}>
                            Best TF: {activeVerdict.best_timeframe} (PF{" "}
                            {fmtNum(activeVerdict.best_metrics?.median_pf, 3)})
                          </span>
                        </div>

                        {confirmDeleteId === activeVerdict.id ? (
                          <div className="tv-group" style={{ gap: 4 }}>
                            <button
                              className="tv-btn stress-on"
                              disabled={deletingStrat}
                              onClick={() => handleDeleteStrategy(activeVerdict.id)}
                            >
                              <Trash2 size={12} /> {deletingStrat ? "Deleting..." : "Confirm Delete"}
                            </button>
                            <button
                              className="tv-btn"
                              disabled={deletingStrat}
                              onClick={() => setConfirmDeleteId(null)}
                            >
                              Cancel
                            </button>
                          </div>
                        ) : (
                          <button
                            className="tv-btn stress-on"
                            onClick={() => setConfirmDeleteId(activeVerdict.id)}
                          >
                            <Trash2 size={12} /> Delete Strategy
                          </button>
                        )}
                      </div>

                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                          gap: 6,
                          marginBottom: 8,
                        }}
                      >
                        {activeVerdict.criteria.map((c) => (
                          <div
                            key={c.code}
                            style={{
                              background: "#161b26",
                              border: "1px solid #2a2e39",
                              borderRadius: 4,
                              padding: "5px 8px",
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              gap: 6,
                              fontSize: 11,
                            }}
                          >
                            <span>
                              <b>{c.code}</b>{" "}
                              <span className="muted">{c.label}</span>
                            </span>
                            <span className={`mono ${c.passed_best ? "pos" : "neg"}`} style={{ fontWeight: 700 }}>
                              {c.best_value} ({c.passed_best ? "PASS" : "FAIL"})
                            </span>
                          </div>
                        ))}
                      </div>

                      <ul style={{ margin: "0 0 6px 16px", padding: 0, fontSize: 11.5, color: "#d1d4dc" }}>
                        {activeVerdict.reasons.map((rsn, idx) => (
                          <li key={idx} style={{ marginBottom: 3 }}>
                            {rsn}
                          </li>
                        ))}
                      </ul>
                      <div className="muted" style={{ fontSize: 11 }}>
                        <b>Status &amp; Next Step:</b> {activeVerdict.next_action}
                      </div>
                    </div>
                  )}

                  {/* Equity Chart */}
                  <div
                    style={{
                      background: "#121722",
                      border: "1px solid #2a2e39",
                      borderRadius: 6,
                      padding: 10,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        marginBottom: 8,
                        fontSize: 11.5,
                      }}
                    >
                      <span style={{ fontWeight: 700 }}>
                        {liveSimActive ? "Live Sim " : ""}Equity Curve — {symbol} {timeframe} (
                        {stress ? "Stress 2x Costs" : "Base 0.045% Taker + Slip + Funding"})
                      </span>
                      <div className="tv-group mono muted" style={{ fontSize: 11, gap: 12 }}>
                        <span>SL: {chartData?.meta.exits_sl ?? 0}</span>
                        <span>TP: {chartData?.meta.exits_tp ?? 0}</span>
                        <span>Opp: {chartData?.meta.exits_opp ?? 0}</span>
                        <span>
                          Buy &amp; Hold:{" "}
                          <b className={(chartData?.meta.buy_and_hold_pct ?? 0) >= 0 ? "pos" : "neg"}>
                            {fmtNum(chartData?.meta.buy_and_hold_pct)}%
                          </b>
                        </span>
                      </div>
                    </div>
                    {chartData && <EquityChart data={effectiveEquity} />}
                  </div>
                </div>
              )}

              {/* TAB 2: PERFORMANCE SUMMARY */}
              {activeTab === "summary" && allStats && longStats && shortStats && (
                <div className="tv-table-wrap">
                  <table className="tv-table">
                    <thead>
                      <tr>
                        <th className="left">TradingView Metric</th>
                        <th>All Trades</th>
                        <th>Long</th>
                        <th>Short</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td className="left">Net Profit</td>
                        <td className={allStats.net_pnl >= 0 ? "pos" : "neg"}>{fmtUsd(allStats.net_pnl)}</td>
                        <td className={longStats.net_pnl >= 0 ? "pos" : "neg"}>{fmtUsd(longStats.net_pnl)}</td>
                        <td className={shortStats.net_pnl >= 0 ? "pos" : "neg"}>{fmtUsd(shortStats.net_pnl)}</td>
                      </tr>
                      <tr>
                        <td className="left">Gross Profit</td>
                        <td className="pos">{fmtUsd(allStats.gross_profit)}</td>
                        <td className="pos">{fmtUsd(longStats.gross_profit)}</td>
                        <td className="pos">{fmtUsd(shortStats.gross_profit)}</td>
                      </tr>
                      <tr>
                        <td className="left">Gross Loss</td>
                        <td className="neg">{fmtUsd(allStats.gross_loss)}</td>
                        <td className="neg">{fmtUsd(longStats.gross_loss)}</td>
                        <td className="neg">{fmtUsd(shortStats.gross_loss)}</td>
                      </tr>
                      <tr>
                        <td className="left">Profit Factor</td>
                        <td>{fmtNum(allStats.profit_factor, 3)}</td>
                        <td>{fmtNum(longStats.profit_factor, 3)}</td>
                        <td>{fmtNum(shortStats.profit_factor, 3)}</td>
                      </tr>
                      <tr>
                        <td className="left">Total Closed Trades</td>
                        <td>{allStats.trades}</td>
                        <td>{longStats.trades}</td>
                        <td>{shortStats.trades}</td>
                      </tr>
                      <tr>
                        <td className="left">Winning / Losing Trades</td>
                        <td>{allStats.wins} / {allStats.losses}</td>
                        <td>{longStats.wins} / {longStats.losses}</td>
                        <td>{shortStats.wins} / {shortStats.losses}</td>
                      </tr>
                      <tr>
                        <td className="left">Percent Profitable</td>
                        <td>{fmtNum(allStats.win_rate_pct)}%</td>
                        <td>{fmtNum(longStats.win_rate_pct)}%</td>
                        <td>{fmtNum(shortStats.win_rate_pct)}%</td>
                      </tr>
                      <tr>
                        <td className="left">Avg Trade</td>
                        <td className={allStats.avg_trade >= 0 ? "pos" : "neg"}>{fmtUsd(allStats.avg_trade)}</td>
                        <td className={longStats.avg_trade >= 0 ? "pos" : "neg"}>{fmtUsd(longStats.avg_trade)}</td>
                        <td className={shortStats.avg_trade >= 0 ? "pos" : "neg"}>{fmtUsd(shortStats.avg_trade)}</td>
                      </tr>
                      <tr>
                        <td className="left">Avg Winning Trade</td>
                        <td className="pos">{fmtUsd(allStats.avg_win)}</td>
                        <td className="pos">{fmtUsd(longStats.avg_win)}</td>
                        <td className="pos">{fmtUsd(shortStats.avg_win)}</td>
                      </tr>
                      <tr>
                        <td className="left">Avg Losing Trade</td>
                        <td className="neg">{fmtUsd(allStats.avg_loss)}</td>
                        <td className="neg">{fmtUsd(longStats.avg_loss)}</td>
                        <td className="neg">{fmtUsd(shortStats.avg_loss)}</td>
                      </tr>
                      <tr>
                        <td className="left">Ratio Avg Win / Avg Loss</td>
                        <td>{fmtNum(allStats.win_loss_ratio, 3)}</td>
                        <td>{fmtNum(longStats.win_loss_ratio, 3)}</td>
                        <td>{fmtNum(shortStats.win_loss_ratio, 3)}</td>
                      </tr>
                      <tr>
                        <td className="left">Largest Winning / Losing Trade</td>
                        <td>{fmtUsd(allStats.largest_win)} / {fmtUsd(allStats.largest_loss)}</td>
                        <td>{fmtUsd(longStats.largest_win)} / {fmtUsd(longStats.largest_loss)}</td>
                        <td>{fmtUsd(shortStats.largest_win)} / {fmtUsd(shortStats.largest_loss)}</td>
                      </tr>
                      <tr>
                        <td className="left">Avg # Bars in Trades</td>
                        <td>{fmtNum(allStats.avg_bars, 1)}</td>
                        <td>{fmtNum(longStats.avg_bars, 1)}</td>
                        <td>{fmtNum(shortStats.avg_bars, 1)}</td>
                      </tr>
                      <tr>
                        <td className="left">Commission &amp; Funding Paid</td>
                        <td>${fmtNum(allStats.fees)} / ${fmtNum(allStats.funding)}</td>
                        <td>${fmtNum(longStats.fees)} / ${fmtNum(longStats.funding)}</td>
                        <td>${fmtNum(shortStats.fees)} / ${fmtNum(shortStats.funding)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}

              {/* TAB 3: LIST OF TRADES */}
              {activeTab === "trades" && (
                <div>
                  <div
                    className="tv-group"
                    style={{ justifyContent: "space-between", marginBottom: 8 }}
                  >
                    <div className="tv-group" style={{ gap: 4 }}>
                      {(
                        [
                          ["all", `All (${trades.length})`],
                          ["Long", `Long (${longStats?.trades ?? 0})`],
                          ["Short", `Short (${shortStats?.trades ?? 0})`],
                          ["win", `Winners (${allStats?.wins ?? 0})`],
                          ["loss", `Losers (${allStats?.losses ?? 0})`],
                        ] as [TradeFilter, string][]
                      ).map(([k, lbl]) => (
                        <button
                          key={k}
                          className={`tv-btn ${tradeFilter === k ? "primary" : ""}`}
                          onClick={() => setTradeFilter(k)}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                    <span className="muted" style={{ fontSize: 11 }}>
                      Click any trade row to zoom the candlestick chart to Entry, Exit, SL &amp; TP
                    </span>
                  </div>

                  <div className="tv-table-wrap" style={{ maxHeight: 360 }}>
                    <table className="tv-table">
                      <thead>
                        <tr>
                          <th>Trade #</th>
                          <th className="left">Type</th>
                          <th className="left">Entry Time (UTC)</th>
                          <th>Entry</th>
                          <th>SL</th>
                          <th>TP</th>
                          <th className="left">Exit Time (UTC)</th>
                          <th>Exit</th>
                          <th className="left">Exit Reason</th>
                          <th>Fees+Fund</th>
                          <th>Net P&amp;L</th>
                          <th>Ret %</th>
                          <th>Cum. P&amp;L</th>
                          <th>Bars</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredTrades.map((t) => {
                          const tick = chartData?.meta.tick_size ?? 0.01;
                          const isSelected = selectedTradeId === t.id;
                          return (
                            <tr
                              key={t.id}
                              className={`clickable ${isSelected ? "active-row" : ""}`}
                              onClick={() => selectTrade(t)}
                            >
                              <td>#{t.id}</td>
                              <td className={`left ${t.side === "Long" ? "pos" : "neg"}`}>
                                {t.side}
                              </td>
                              <td className="left">{fmtTime(t.entry_time)}</td>
                              <td>{fmtPrice(t.entry_price, tick)}</td>
                              <td>{t.sl_price ? fmtPrice(t.sl_price, tick) : "—"}</td>
                              <td>{t.tp_price ? fmtPrice(t.tp_price, tick) : "—"}</td>
                              <td className="left">{fmtTime(t.exit_time)}</td>
                              <td>{fmtPrice(t.exit_price, tick)}</td>
                              <td className="left">{t.exit_reason}</td>
                              <td>${fmtNum(t.fees_usd + t.funding_paid_usd)}</td>
                              <td className={t.net_pnl_usd >= 0 ? "pos" : "neg"}>
                                {fmtUsd(t.net_pnl_usd)}
                              </td>
                              <td className={t.return_pct >= 0 ? "pos" : "neg"}>
                                {fmtNum(t.return_pct)}%
                              </td>
                              <td className={t.cum_pnl_usd >= 0 ? "pos" : "neg"}>
                                {fmtUsd(t.cum_pnl_usd)}
                              </td>
                              <td>{t.bars_held}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* TAB 4: RESEARCH FUNNEL */}
              {activeTab === "funnel" && (
                <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  <div className="tv-kpi-row">
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Stage 1 Grid Pairs</div>
                      <div className="tv-kpi-v">{overview?.funnel_rows?.length ?? 32}</div>
                      <div className="tv-kpi-s">
                        {strategies.length} strategies x {timeframes.length} timeframes
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Stage 2 Gate Survivors</div>
                      <div className="tv-kpi-v neg">
                        {stage2FunnelCount} / {overview?.funnel_rows?.length ?? 32}
                      </div>
                      <div className="tv-kpi-s">Strict C1–C7 out-of-sample criteria</div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Stage 3 Survivors</div>
                      <div className="tv-kpi-v neg">
                        {stage3SurvivorCount} / {overview?.funnel_rows?.length ?? 32}
                      </div>
                      <div className="tv-kpi-s">
                        {stage3SurvivorCount === 0
                          ? "0 strategies advance to Holdout"
                          : `${stage3SurvivorCount} survivor(s) advance to Holdout`}
                      </div>
                    </div>
                    <div className="tv-kpi">
                      <div className="tv-kpi-l">Null Pass Rate</div>
                      <div className="tv-kpi-v pos">
                        {fmtNum(
                          Number((overview?.funnel_counts as Record<string, number> | undefined)?.null_pass_rate ?? 0) *
                            100,
                          1
                        )}
                        %
                      </div>
                      <div className="tv-kpi-s">
                        {Number(
                          (overview?.funnel_counts as Record<string, number> | undefined)?.null_trials_evaluated ?? 6400
                        ).toLocaleString()}{" "}
                        null block-bootstraps
                      </div>
                    </div>
                  </div>

                  {/* Post-Stage-3 Survivor Monte Carlo (1,000 Trade Shuffles) */}
                  <div
                    style={{
                      background: "#121722",
                      border: "1px solid #2a2e39",
                      borderRadius: 6,
                      padding: 10,
                    }}
                  >
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        marginBottom: 6,
                        gap: 8,
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ fontWeight: 700, fontSize: 12 }}>
                        Post-Stage 3 Monte Carlo — 1,000 Trade-Sequence Shuffles (Live Drawdown Budget)
                      </span>
                      <span className="muted" style={{ fontSize: 11 }}>
                        {overview?.stage3_monte_carlo?.guidance ??
                          "The 95th percentile drawdown is the number to budget for in live trading, not the backtest drawdown."}
                      </span>
                    </div>
                    {(overview?.stage3_monte_carlo?.rows ?? []).length === 0 ? (
                      <div className="muted" style={{ fontSize: 11.5 }}>
                        Status: <b>{overview?.stage3_monte_carlo?.status ?? "NO_SURVIVORS"}</b> — `0` strategies
                        passed all 7 Stage 3 criteria, so no survivor qualified for 1,000-shuffle live drawdown
                        budgeting or Stage 4 Holdout.
                      </div>
                    ) : (
                      <div className="tv-table-wrap">
                        <table className="tv-table">
                          <thead>
                            <tr>
                              <th className="left">Strategy</th>
                              <th className="left">TF</th>
                              <th className="left">Symbol</th>
                              <th>Trades</th>
                              <th>Backtest Ret %</th>
                              <th>5th %ile Ret %</th>
                              <th>Backtest DD %</th>
                              <th>95th %ile DD % (Live Budget)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {(overview?.stage3_monte_carlo?.rows ?? []).map((mc, idx) => (
                              <tr key={idx}>
                                <td className="left">{String(mc.strategy)}</td>
                                <td className="left">{String(mc.timeframe)}</td>
                                <td className="left">{String(mc.symbol)}</td>
                                <td>{String(mc.trades)}</td>
                                <td className={Number(mc.backtest_return_pct) >= 0 ? "pos" : "neg"}>
                                  {fmtNum(mc.backtest_return_pct)}%
                                </td>
                                <td className={Number(mc.mc_p5_return_pct) >= 0 ? "pos" : "neg"}>
                                  {fmtNum(mc.mc_p5_return_pct)}%
                                </td>
                                <td className="neg">-{fmtNum(mc.backtest_max_dd_pct)}%</td>
                                <td className="neg" style={{ fontWeight: 700 }}>
                                  -{fmtNum(mc.mc_p95_drawdown_pct)}%
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  <div className="tv-table-wrap">
                    <table className="tv-table">
                      <thead>
                        <tr>
                          <th className="left">Strategy</th>
                          <th className="left">TF</th>
                          <th>Med PF</th>
                          <th>PF&gt;1 %</th>
                          <th>Min Tr</th>
                          <th>Pos Yr %</th>
                          <th>Ex-Top5 PnL</th>
                          <th>Adj PF</th>
                          <th>Stress PF</th>
                          <th>MC %ile</th>
                          <th className="left">C1..C7</th>
                          <th className="left">Passed</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(overview?.funnel_rows ?? []).map((r, i) => {
                          const sId = String(r.strategy);
                          const tf = String(r.timeframe);
                          const isCurrent = sId === strategy && tf === timeframe;
                          const checks = [
                            r.c1_pf_breadth,
                            r.c2_min_trades,
                            r.c3_pos_years,
                            r.c4_ex_top5,
                            r.c5_adj_plateau,
                            r.c6_stress_pf,
                            r.c7_random_95,
                          ]
                            .map((b, idx) => (b ? `C${idx + 1}` : null))
                            .filter(Boolean)
                            .join(",");
                          return (
                            <tr
                              key={`${sId}-${tf}-${i}`}
                              className={`clickable ${isCurrent ? "active-row" : ""}`}
                              onClick={() => handleSelectMarket({ strategy: sId, timeframe: tf })}
                            >
                              <td className="left">{sId}</td>
                              <td className="left">{tf}</td>
                              <td className={Number(r.median_pf) >= 1 ? "pos" : "neg"}>
                                {fmtNum(r.median_pf, 3)}
                              </td>
                              <td>{fmtNum(Number(r.pct_assets_pf_gt_1) * 100, 0)}%</td>
                              <td>{String(r.min_trades ?? 0)}</td>
                              <td>{fmtNum(Number(r.pct_positive_years) * 100, 0)}%</td>
                              <td className={Number(r.portfolio_ex_top5_usd) >= 0 ? "pos" : "neg"}>
                                {fmtUsd(r.portfolio_ex_top5_usd)}
                              </td>
                              <td>{fmtNum(r.adj_best_median_pf, 3)}</td>
                              <td className={Number(r.stress_median_pf) >= 1 ? "pos" : "neg"}>
                                {fmtNum(r.stress_median_pf, 3)}
                              </td>
                              <td>{fmtNum(r.random_baseline_pctile, 1)}%</td>
                              <td className="left muted">{checks || "none"}</td>
                              <td className={`left ${r.passed_all ? "pos" : "neg"}`}>
                                {r.passed_all ? "PASS" : "FAIL"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* TAB 5: YEARLY & 1H LIVE SIM */}
              {activeTab === "yearly" && (
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  <div className="muted" style={{ fontSize: 11.5 }}>
                    Full-Sample (2019–2026) <b style={{ color: "#d1d4dc" }}>Live 1m Tick-by-Tick Simulation</b> vs{" "}
                    <b style={{ color: "#d1d4dc" }}>TradingView 1h Bar-Close Replay</b> across all 10 perpetuals for{" "}
                    <b style={{ color: "#7aa2ff" }}>{strategy}</b>. Use the <b style={{ color: "#26c6a9" }}>Live Sim</b>{" "}
                    button in the top toolbar to replay candles &amp; trades tick/bar-by-bar directly on the chart.
                  </div>

                  {/* Yearly Aggregate Paired Comparison */}
                  <div className="tv-table-wrap">
                    <table className="tv-table">
                      <thead>
                        <tr>
                          <th className="left">Year</th>
                          <th>Coins</th>
                          <th>Live 1m Trades</th>
                          <th>Live 1m Net P&amp;L</th>
                          <th>Live 1m PF</th>
                          <th>Live 1m Win %</th>
                          <th>TV 1h Trades</th>
                          <th>TV 1h Net P&amp;L</th>
                          <th>TV 1h PF</th>
                          <th className="left">Best / Worst Coin (Live 1m)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(() => {
                          const raw = legacyData?.yearly_aggregate ?? [];
                          if (raw.length === 0) {
                            return (
                              <tr>
                                <td colSpan={10} className="left muted">
                                  Loading 1m Live Tick-by-Tick &amp; TV 1h yearly simulation data...
                                </td>
                              </tr>
                            );
                          }
                          const byYear = new Map<
                            string,
                            { live?: Record<string, unknown>; tv?: Record<string, unknown> }
                          >();
                          for (const r of raw) {
                            const yr = String(r.year ?? "");
                            if (!yr) continue;
                            const entry = byYear.get(yr) ?? {};
                            if (String(r.mode) === "Live 1m") entry.live = r;
                            else if (String(r.mode) === "TV 1h") entry.tv = r;
                            byYear.set(yr, entry);
                          }
                          return Array.from(byYear.entries())
                            .sort((a, b) => Number(a[0]) - Number(b[0]))
                            .map(([yr, { live, tv }]) => {
                              const lNet = Number(live?.net_profit ?? 0);
                              const tNet = Number(tv?.net_profit ?? 0);
                              return (
                                <tr key={yr}>
                                  <td className="left" style={{ fontWeight: 700 }}>{yr}</td>
                                  <td>{String(live?.coins_active ?? tv?.coins_active ?? "—")}</td>
                                  <td>{live ? Number(live.trades).toLocaleString() : "—"}</td>
                                  <td className={lNet >= 0 ? "pos" : "neg"}>
                                    {live ? `${fmtUsd(lNet)} (${fmtNum(live.net_profit_pct)}%)` : "—"}
                                  </td>
                                  <td>{live ? fmtNum(live.profit_factor, 3) : "—"}</td>
                                  <td>{live ? `${fmtNum(live.win_rate_pct, 1)}%` : "—"}</td>
                                  <td>{tv ? Number(tv.trades).toLocaleString() : "—"}</td>
                                  <td className={tNet >= 0 ? "pos" : "neg"}>
                                    {tv ? `${fmtUsd(tNet)} (${fmtNum(tv.net_profit_pct)}%)` : "—"}
                                  </td>
                                  <td>{tv ? fmtNum(tv.profit_factor, 3) : "—"}</td>
                                  <td className="left">
                                    {live ? (
                                      <span>
                                        <span className="pos">
                                          {String(live.best_coin)} {fmtNum(live.best_coin_pct, 1)}%
                                        </span>{" "}
                                        /{" "}
                                        <span className="neg">
                                          {String(live.worst_coin)} {fmtNum(live.worst_coin_pct, 1)}%
                                        </span>
                                      </span>
                                    ) : (
                                      "—"
                                    )}
                                  </td>
                                </tr>
                              );
                            });
                        })()}
                      </tbody>
                    </table>
                  </div>

                  {/* Per-Coin Live 1m Tick-by-Tick vs TV 1h Table */}
                  <div className="tv-table-wrap">
                    <table className="tv-table">
                      <thead>
                        <tr>
                          <th className="left">Coin (2019–2026)</th>
                          <th>Bars (1h)</th>
                          <th>Live 1m Trades</th>
                          <th>Live 1m Net P&amp;L</th>
                          <th>Live 1m PF</th>
                          <th>Live 1m Win %</th>
                          <th>Max DD %</th>
                          <th>TV 1h Net P&amp;L</th>
                          <th>TV 1h PF</th>
                          <th>SL / TP / Opp</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(legacyData?.live_1m ?? []).map((lr, idx) => {
                          const sym = String(lr.symbol ?? "");
                          const tr = (legacyData?.tv_1h ?? []).find((x) => String(x.symbol) === sym);
                          const lAll = (lr.all as Record<string, number>) ?? {};
                          const tAll = (tr?.all as Record<string, number>) ?? {};
                          const lNet = Number(lr.net_profit ?? lAll.net_pnl ?? 0);
                          const tNet = Number(tr?.net_profit ?? tAll.net_pnl ?? 0);
                          return (
                            <tr
                              key={`${sym}-${idx}`}
                              className={`clickable ${sym === symbol ? "active-row" : ""}`}
                              onClick={() => handleSelectMarket({ symbol: sym, timeframe: "1h" })}
                              title={`Load ${sym} 1h on Superchart`}
                            >
                              <td className="left" style={{ fontWeight: 700 }}>{sym}</td>
                              <td>{Number(lr.bars ?? 0).toLocaleString()}</td>
                              <td>{lAll.trades ?? "—"}</td>
                              <td className={lNet >= 0 ? "pos" : "neg"}>{fmtUsd(lNet)}</td>
                              <td>{fmtNum(lAll.profit_factor, 3)}</td>
                              <td>{fmtNum(lAll.win_rate_pct, 1)}%</td>
                              <td className="neg">{fmtNum(lr.max_dd_intra_pct, 2)}%</td>
                              <td className={tNet >= 0 ? "pos" : "neg"}>{tr ? fmtUsd(tNet) : "—"}</td>
                              <td>{tr ? fmtNum(tAll.profit_factor, 3) : "—"}</td>
                              <td>
                                {String(lr.exits_sl ?? 0)} / {String(lr.exits_tp ?? 0)} /{" "}
                                {String(lr.exits_opp_div ?? 0)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* TAB 6: DATA AUDIT & RUN LEDGER */}
              {activeTab === "data" && (
                <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                  <div className="tv-table-wrap">
                    <table className="tv-table">
                      <thead>
                        <tr>
                          <th className="left">Symbol</th>
                          <th className="left">First 1m Candle</th>
                          <th className="left">Last 1m Candle</th>
                          <th>1m Bars</th>
                          <th>1h Bars</th>
                          <th>4h Bars</th>
                          <th>Gaps / Dups / Spikes</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(dataAudit?.data_quality ?? []).map((d, i) => {
                          const tfCounts = (d.timeframe_counts as Record<string, number>) ?? {};
                          return (
                            <tr key={i} className="clickable" onClick={() => handleSelectMarket({ symbol: String(d.symbol) })}>
                              <td className="left">{String(d.symbol)}</td>
                              <td className="left">{String(d.start_utc ?? "").slice(0, 10)}</td>
                              <td className="left">{String(d.end_utc ?? "").slice(0, 10)}</td>
                              <td>{Number(d.raw_1m_rows ?? 0).toLocaleString()}</td>
                              <td>{Number(tfCounts["1h"] ?? 0).toLocaleString()}</td>
                              <td>{Number(tfCounts["4h"] ?? 0).toLocaleString()}</td>
                              <td>
                                {String(d.gap_minutes_missing ?? 0)} / {String(d.duplicates_removed ?? 0)} /{" "}
                                {String(d.bad_ticks_cleaned ?? 0)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  <div className="tv-table-wrap">
                    <table className="tv-table">
                      <thead>
                        <tr>
                          <th className="left">Timestamp</th>
                          <th className="left">Stage</th>
                          <th className="left">Git Commit</th>
                          <th className="left">Config SHA256</th>
                          <th className="left">Note</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(overview?.ledger ?? []).map((l, idx) => (
                          <tr key={idx}>
                            <td className="left">{String(l.timestamp_utc ?? "")}</td>
                            <td className="left">{String(l.stage ?? "")}</td>
                            <td className="left">{String(l.git_commit ?? "").slice(0, 8)}</td>
                            <td className="left">{String(l.config_sha256 ?? "").slice(0, 12)}</td>
                            <td className="left">{String(l.note ?? "")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </section>
        </main>

        {/* Right TradingView Asset Watchlist */}
        {showWatchlist && (
          <aside className="tv-watchlist">
            <div className="tv-wl-head">
              <span>Watchlist (10 Perps)</span>
              <span className="muted mono" style={{ fontSize: 10.5 }}>
                {timeframe} | {stress ? "Stress" : "Base"}
              </span>
            </div>
            <div className="tv-wl-list">
              {assets.map((a) => {
                const row = watchlistStats.get(a.symbol);
                const netPnl = row ? Number(stress ? row.stress_net_pnl_usd : row.net_pnl_usd) : null;
                const pf = row ? Number(stress ? row.stress_profit_factor : row.profit_factor) : null;
                const trCount = row ? Number(row.trades) : null;
                const isActive = a.symbol === symbol;
                return (
                  <div
                    key={a.symbol}
                    className={`tv-wl-row ${isActive ? "active" : ""}`}
                    onClick={() => handleSelectMarket({ symbol: a.symbol })}
                  >
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 12 }}>
                        {a.symbol}
                        <span className="muted" style={{ fontSize: 10, marginLeft: 4 }}>
                          PERP
                        </span>
                      </div>
                      <div className="muted mono" style={{ fontSize: 10.5 }}>
                        {trCount !== null ? `${trCount} tr` : a.onboard_date ?? ""} | slip {a.slippage_bps}bp
                      </div>
                    </div>
                    <div style={{ textAlign: "right" }} className="mono">
                      <div
                        className={netPnl !== null ? (netPnl >= 0 ? "pos" : "neg") : "muted"}
                        style={{ fontWeight: 700, fontSize: 11.5 }}
                      >
                        {netPnl !== null ? fmtUsd(netPnl) : "—"}
                      </div>
                      <div className="muted" style={{ fontSize: 10.5 }}>
                        PF {pf !== null ? fmtNum(pf, 2) : "—"}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </aside>
        )}
      </div>
        </>
      )}
    </div>
  );
}
