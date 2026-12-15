"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Editor from "@monaco-editor/react";
import { ColorType, createChart, IChartApi } from "lightweight-charts";
import {
  AlertTriangle,
  BarChart2,
  CheckCircle2,
  Code2,
  FlaskConical,
  History,
  Play,
  Plus,
  Save,
  ShieldAlert,
  Trash2,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8500";

interface StudioStrategy {
  id: string;
  name: string;
  asset_class: "perp" | "options";
  code: string;
  params: Record<string, unknown>;
  variants_tried: number;
}

interface MetricCard {
  value: number | string;
  sample_size: number;
  flag: "green" | "amber" | "red";
  noise: boolean;
}

interface UnifiedResult {
  status: "ok" | "no_trades" | "error";
  equity: { time: number; equity?: number; value?: number }[];
  drawdown: { time: number; drawdown_pct: number }[];
  trades: Record<string, unknown>[];
  metrics: Record<string, unknown> & { cards?: Record<string, MetricCard>; sample_size?: number; noise_flag?: boolean };
  robustness: {
    cost_stress_1x_vs_2x?: { pf_1x: number; pf_2x: number; net_1x_usd?: number; net_2x_usd?: number; passed: boolean };
    is_oos_walk_forward?: { is_pf: number; oos_pf: number; degradation_pct: number; passed: boolean };
    random_entry_baseline?: { sims: number; percentile: number; median_random_pf: number; passed: boolean };
    monte_carlo?: { seed: number; iterations: number; p5_return_pct: number; median_return_pct: number; p95_max_dd_pct: number; prob_ruin_pct: number; dd_histogram?: { bin_label: string; count: number; pct: number }[]; passed: boolean };
    parameter_sensitivity?: { rows: { param: string; value: number; pf: number; net_usd: number }[]; passed: boolean };
    regime_heatmap?: { year: number; session: string; hmm_state: number; trades: number; noise: boolean; win_rate_pct: number; profit_factor: number; net_pnl_usd: number }[];
    ablation?: { component: string; toggled_to: boolean; pf: number; delta_pf: number; delta_sharpe: number }[];
    deflated_sharpe?: { sharpe: number; variants_tried: number; sr_benchmark: number; deflated_sharpe_prob: number; passed: boolean };
    lookahead_test?: { passed: boolean; checked_bars?: number };
    hmm_hindsight_check?: { available: boolean; walk_forward_pf?: number; walk_forward_net_usd?: number; full_history_pf?: number; full_history_net_usd?: number; leakage_gap_usd?: number };
    hmm_stability?: Record<string, unknown>[];
  };
  verdict: { status: "PASS" | "CONDITIONAL" | "FAIL"; reasons: string[]; criteria_locked?: boolean };
  warnings: string[];
  candles: { time: number; open: number; high: number; low: number; close: number }[];
  variant?: { variant_index?: number; code_hash?: string };
}

function flagColor(flag: string): string {
  if (flag === "green") return "#26a69a";
  if (flag === "red") return "#ef5350";
  return "#f59e0b";
}

function fmtUsd(v: unknown): string {
  const n = Number(v || 0);
  const abs = Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  return n < 0 ? `-$${abs}` : n > 0 ? `+$${abs}` : `$${abs}`;
}

export default function QuantStudioPanel() {
  const [strategies, setStrategies] = useState<StudioStrategy[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [name, setName] = useState<string>("EMA Crossover (Perp)");
  const [assetClass, setAssetClass] = useState<"perp" | "options">("perp");
  const [code, setCode] = useState<string>("");
  const [paramsText, setParamsText] = useState<string>('{"fast": 12, "slow": 26, "use_hmm_filter": false}');

  const [perpAssets, setPerpAssets] = useState<string[]>(["BTCUSDT", "ETHUSDT", "SOLUSDT"]);
  const [optionsAssets, setOptionsAssets] = useState<string[]>(["BTC"]);
  const [timeframes, setTimeframes] = useState<string[]>(["5m", "15m", "30m", "1h", "2h", "4h"]);
  const [symbol, setSymbol] = useState<string>("BTCUSDT");
  const [timeframe, setTimeframe] = useState<string>("4h");
  const [splitMode, setSplitMode] = useState<"selection" | "holdout" | "walk_forward">("selection");
  const [allowHoldout, setAllowHoldout] = useState<boolean>(false);
  const [startDate, setStartDate] = useState<string>("2024-11-21");
  const [endDate, setEndDate] = useState<string>("2024-12-05");

  const [costPreset, setCostPreset] = useState<"1x" | "2x" | "custom">("1x");
  const [feeMult, setFeeMult] = useState<number>(1.0);
  const [slipMult, setSlipMult] = useState<number>(1.0);
  const [fundingOn, setFundingOn] = useState<boolean>(true);
  const [makerFills, setMakerFills] = useState<boolean>(false);

  const [hmmEnabled, setHmmEnabled] = useState<boolean>(true);
  const [hmmTrainWin, setHmmTrainWin] = useState<number>(500);
  const [hmmTestWin, setHmmTestWin] = useState<number>(200);
  const [hmmEmbargo, setHmmEmbargo] = useState<number>(5);
  const [useHmmFilter, setUseHmmFilter] = useState<boolean>(false);

  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [result, setResult] = useState<UnifiedResult | null>(null);
  const [subTab, setSubTab] = useState<"metrics" | "robustness" | "hmm" | "trades">("metrics");

  const [newModalOpen, setNewModalOpen] = useState<boolean>(false);
  const [newModalClass, setNewModalClass] = useState<"perp" | "options">("perp");
  const [newModalName, setNewModalName] = useState<string>("");

  const candleRef = useRef<HTMLDivElement | null>(null);
  const eqRef = useRef<HTMLDivElement | null>(null);
  const selectedIdRef = useRef<string>("");
  selectedIdRef.current = selectedId;

  const checkHealth = useCallback(async () => {
    try {
      const r = await fetch(`${API_BASE}/health`);
      setBackendOnline(r.ok);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const loadInit = useCallback(async (forceId?: string) => {
    try {
      const [cRes, sRes] = await Promise.all([
        fetch(`${API_BASE}/api/studio/config`),
        fetch(`${API_BASE}/api/studio/strategies`),
      ]);
      if (cRes.ok) {
        const c = await cRes.json();
        if (c.perp_assets?.length) setPerpAssets(c.perp_assets);
        if (c.options_assets?.length) setOptionsAssets(c.options_assets);
        if (c.timeframes?.length) setTimeframes(c.timeframes);
      }
      if (sRes.ok) {
        const d = await sRes.json();
        const list: StudioStrategy[] = d.strategies || [];
        setStrategies(list);
        const tgt = list.find((x) => x.id === (forceId || selectedIdRef.current)) || list[0];
        if (tgt && (!selectedIdRef.current || forceId)) {
          setSelectedId(tgt.id);
          setName(tgt.name);
          setAssetClass(tgt.asset_class);
          setCode(tgt.code);
          setParamsText(JSON.stringify(tgt.params || {}, null, 2));
          setUseHmmFilter(Boolean(tgt.params?.use_hmm_filter));
          setSymbol(tgt.asset_class === "perp" ? "BTCUSDT" : "BTC");
        }
      }
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    checkHealth();
    loadInit();
    const id = setInterval(checkHealth, 10000);
    return () => clearInterval(id);
  }, [checkHealth, loadInit]);

  const executeRun = useCallback(async (overrideParams?: Record<string, unknown>) => {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = overrideParams || JSON.parse(paramsText || "{}");
    } catch (e) {
      setErrorMsg(`Invalid JSON params: ${e instanceof Error ? e.message : String(e)}`);
      return;
    }
    setRunning(true);
    setErrorMsg(null);
    setStatusMsg("Submitting background job...");
    try {
      const sRes = await fetch(`${API_BASE}/api/studio/jobs/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          strategy_id: selectedId || `custom_${Date.now().toString(36)}`,
          name,
          asset_class: assetClass,
          symbol,
          timeframe,
          split: splitMode === "holdout" ? "holdout" : "selection",
          allow_holdout: allowHoldout,
          start_date: assetClass === "options" ? startDate : undefined,
          end_date: assetClass === "options" ? endDate : undefined,
          code,
          params: parsed,
          cost_cfg: {
            preset: costPreset,
            fee_mult: costPreset === "2x" ? 2.0 : costPreset === "1x" ? 1.0 : feeMult,
            slip_mult: costPreset === "2x" ? 2.0 : costPreset === "1x" ? 1.0 : slipMult,
            funding_on: fundingOn,
            maker_fills: makerFills,
          },
          hmm_enabled: hmmEnabled,
          hmm_config: { train_window: hmmTrainWin, test_window: hmmTestWin, embargo_bars: hmmEmbargo, refit_step: hmmTestWin },
          initial_capital: 10000,
          seed: 42,
        }),
      });
      const sJson = await sRes.json();
      if (!sRes.ok) {
        setErrorMsg(sJson?.detail?.error || sJson?.error || "Failed to start job");
        return;
      }
      const jid = sJson.job_id;
      while (true) {
        await new Promise((r) => setTimeout(r, 500));
        const pRes = await fetch(`${API_BASE}/api/studio/jobs/${encodeURIComponent(jid)}`);
        const pJson = await pRes.json();
        if (pJson.status === "completed") {
          setResult(pJson.result);
          setStatusMsg(`Run complete (${pJson.result.status}) — Verdict: ${pJson.result.verdict.status}`);
          break;
        }
        if (pJson.status === "failed") {
          setErrorMsg(`${pJson.error || "Run failed"}${pJson.traceback ? "\n" + String(pJson.traceback).slice(-400) : ""}`);
          break;
        }
      }
    } catch (e) {
      setErrorMsg(`Network error: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setRunning(false);
    }
  }, [selectedId, name, assetClass, symbol, timeframe, splitMode, allowHoldout, startDate, endDate, code, paramsText, costPreset, feeMult, slipMult, fundingOn, makerFills, hmmEnabled, hmmTrainWin, hmmTestWin, hmmEmbargo]);

  const handleToggleHmmFilter = (checked: boolean) => {
    setUseHmmFilter(checked);
    try {
      const p = JSON.parse(paramsText || "{}");
      p.use_hmm_filter = checked;
      setParamsText(JSON.stringify(p, null, 2));
      if (result) executeRun(p);
    } catch {
      /* ignore */
    }
  };

  const handleCreateNew = async () => {
    const trimmed = newModalName.trim();
    if (!trimmed) return;
    const starter = newModalClass === "perp"
      ? `import pandas as pd\n\ndef signals(df, params):\n    fast = df["close"].ewm(span=int(params.get("fast", 12)), adjust=False).mean()\n    slow = df["close"].ewm(span=int(params.get("slow", 26)), adjust=False).mean()\n    long_sig, short_sig = fast > slow, fast < slow\n    if params.get("use_hmm_filter") and "regime" in df.columns:\n        ok = df["regime"] != 2\n        long_sig, short_sig = long_sig & ok, short_sig & ok\n    return {"long": long_sig, "short": short_sig, "exit": pd.Series(False, index=df.index)}\n`
      : `def on_bar(ctx):\n    if ctx.positions or ctx.regime == 2:\n        return\n    c = ctx.chain.pick(type="C", dte=7, delta=0.25)\n    p = ctx.chain.pick(type="P", dte=7, delta=-0.25)\n    if c and p:\n        ctx.sell(c, qty=0.1)\n        ctx.sell(p, qty=0.1)\n`;
    const res = await fetch(`${API_BASE}/api/studio/strategies`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: trimmed, asset_class: newModalClass, code: starter, params: newModalClass === "perp" ? { fast: 12, slow: 26, use_hmm_filter: false } : { target_delta: 0.25 }, record_on_save: false }),
    });
    const d = await res.json();
    if (res.ok) {
      setNewModalOpen(false);
      await loadInit(d.id);
    } else {
      setErrorMsg(d?.detail?.error || "Create failed");
    }
  };

  const handleSave = async () => {
    let parsed = {};
    try { parsed = JSON.parse(paramsText || "{}"); } catch { setErrorMsg("Invalid JSON params"); return; }
    const res = await fetch(`${API_BASE}/api/studio/strategies`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: selectedId, name, asset_class: assetClass, code, params: parsed, record_on_save: true }),
    });
    const d = await res.json();
    if (!res.ok) setErrorMsg(d?.detail?.error || "Save failed");
    else { setStatusMsg(`Saved '${d.name}' (Variants Tried: ${d.variants_tried})`); loadInit(d.id); }
  };

  const handleDelete = async () => {
    if (!selectedId || !window.confirm(`Delete '${name}'?`)) return;
    await fetch(`${API_BASE}/api/studio/strategies/${encodeURIComponent(selectedId)}`, { method: "DELETE" });
    setSelectedId("");
    setResult(null);
    loadInit();
  };

  useEffect(() => {
    if (!candleRef.current || !result?.candles?.length || subTab !== "metrics") return;
    const chart: IChartApi = createChart(candleRef.current, {
      layout: { background: { type: ColorType.Solid, color: "#131722" }, textColor: "#9ca3af" },
      grid: { vertLines: { color: "#1e222d" }, horzLines: { color: "#1e222d" } },
      width: candleRef.current.clientWidth,
      height: 260,
      timeScale: { timeVisible: true },
    });
    const s = chart.addCandlestickSeries({ upColor: "#26a69a", downColor: "#ef5350", borderVisible: false, wickUpColor: "#26a69a", wickDownColor: "#ef5350" });
    const sorted = [...result.candles].sort((a, b) => a.time - b.time).filter((c, i, a) => i === 0 || c.time > a[i - 1].time);
    s.setData(sorted.map((c) => ({ ...c, time: c.time as unknown as import("lightweight-charts").UTCTimestamp })));
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [result, subTab]);

  useEffect(() => {
    if (!eqRef.current || !result?.equity?.length || subTab !== "metrics") return;
    const chart: IChartApi = createChart(eqRef.current, {
      layout: { background: { type: ColorType.Solid, color: "#131722" }, textColor: "#9ca3af" },
      grid: { vertLines: { color: "#1e222d" }, horzLines: { color: "#1e222d" } },
      width: eqRef.current.clientWidth,
      height: 260,
      timeScale: { timeVisible: true },
    });
    const s = chart.addAreaSeries({ lineColor: "#26a69a", topColor: "rgba(38,166,154,0.28)", bottomColor: "rgba(38,166,154,0.02)", lineWidth: 2 });
    const pts = result.equity.map((e) => ({ time: (e.time > 10_000_000_000 ? Math.floor(e.time / 1000) : e.time) as unknown as import("lightweight-charts").UTCTimestamp, value: Number(e.equity ?? e.value ?? 10000) })).sort((a, b) => Number(a.time) - Number(b.time)).filter((p, i, a) => i === 0 || Number(p.time) > Number(a[i - 1].time));
    s.setData(pts);
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [result, subTab]);

  const m = useMemo(() => result?.metrics || {}, [result]);
  const rob = result?.robustness || {};
  const sampleN = Number(m.sample_size || 0);
  const isNoise = sampleN < 100;

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 44px)", background: "#0b0e14", color: "#d1d4dc", overflow: "auto", padding: 10, gap: 10 }}>
      {/* Header Bar */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", justifyContent: "space-between", paddingBottom: 8, borderBottom: "1px solid #2a2e39" }}>
        <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          <span className="tv-pill blue"><Code2 size={13} /> Strategy Studio</span>
          <button className="tv-tf-btn" onClick={() => { setNewModalClass("perp"); setNewModalName(""); setNewModalOpen(true); }}><Plus size={12} /> New Perp</button>
          <button className="tv-tf-btn" onClick={() => { setNewModalClass("options"); setNewModalName(""); setNewModalOpen(true); }}><Plus size={12} /> New Options</button>
          <select className="tv-select" value={selectedId} onChange={(e) => {
            const f = strategies.find((x) => x.id === e.target.value);
            if (f) { setSelectedId(f.id); setName(f.name); setAssetClass(f.asset_class); setCode(f.code); setParamsText(JSON.stringify(f.params || {}, null, 2)); setSymbol(f.asset_class === "perp" ? "BTCUSDT" : "BTC"); }
          }}>
            {strategies.map((s) => <option key={s.id} value={s.id}>[{s.asset_class.toUpperCase()}] {s.name} ({s.variants_tried}v)</option>)}
          </select>
          <button className="tv-tf-btn" onClick={handleSave}><Save size={13} /> Save</button>
          <button className="tv-tf-btn" style={{ color: "#ef5350" }} onClick={handleDelete}><Trash2 size={13} /> Delete</button>
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span className={`tv-pill ${backendOnline ? "green" : "red"}`}>{backendOnline ? "Backend connected" : `Backend offline (${API_BASE})`}</span>
          <button className="tv-tf-btn active" disabled={running} onClick={() => executeRun()}><Play size={13} /> {running ? "Running..." : "Run Backtest"}</button>
        </div>
      </div>

      {/* Editor + Controls */}
      <div style={{ display: "grid", gridTemplateColumns: "1.5fr 1fr", gap: 10 }}>
        <div style={{ border: "1px solid #2a2e39", borderRadius: 6, overflow: "hidden", background: "#131722" }}>
          <Editor height="220px" defaultLanguage="python" theme="vs-dark" value={code} onChange={(v) => setCode(v || "")} options={{ minimap: { enabled: false }, fontSize: 12 }} />
        </div>
        <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, display: "flex", flexDirection: "column", gap: 6, fontSize: 11 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <label>Asset
              <select className="tv-select" style={{ width: "100%" }} value={symbol} onChange={(e) => setSymbol(e.target.value)}>
                {(assetClass === "perp" ? perpAssets : optionsAssets).map((a) => <option key={a} value={a}>{a}</option>)}
              </select>
            </label>
            {assetClass === "perp" ? (
              <label>Timeframe
                <select className="tv-select" style={{ width: "100%" }} value={timeframe} onChange={(e) => setTimeframe(e.target.value)}>
                  {timeframes.map((tf) => <option key={tf} value={tf}>{tf}</option>)}
                </select>
              </label>
            ) : (
              <label>Options Window
                <div style={{ display: "flex", gap: 4 }}>
                  <input className="tv-select" style={{ width: "50%" }} value={startDate} onChange={(e) => setStartDate(e.target.value)} />
                  <input className="tv-select" style={{ width: "50%" }} value={endDate} onChange={(e) => setEndDate(e.target.value)} />
                </div>
              </label>
            )}
          </div>

          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
            <span>Costs:</span>
            {(["1x", "2x", "custom"] as const).map((p) => (
              <button key={p} className={`tv-tf-btn ${costPreset === p ? "active" : ""}`} onClick={() => setCostPreset(p)}>{p}</button>
            ))}
            {costPreset === "custom" && (
              <>
                <input type="number" step="0.5" className="tv-select" style={{ width: 52 }} value={feeMult} onChange={(e) => setFeeMult(Number(e.target.value))} />
                <input type="number" step="0.5" className="tv-select" style={{ width: 52 }} value={slipMult} onChange={(e) => setSlipMult(Number(e.target.value))} />
              </>
            )}
            <label><input type="checkbox" checked={fundingOn} onChange={(e) => setFundingOn(e.target.checked)} /> Funding</label>
            {assetClass === "options" && <label><input type="checkbox" checked={makerFills} onChange={(e) => setMakerFills(e.target.checked)} /> Maker</label>}
          </div>

          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
            <span>Split:</span>
            <button className={`tv-tf-btn ${splitMode === "selection" ? "active" : ""}`} onClick={() => setSplitMode("selection")}>IS (Selection)</button>
            <button className={`tv-tf-btn ${splitMode === "holdout" ? "active" : ""}`} onClick={() => setSplitMode("holdout")}>OOS (Holdout)</button>
            <button className={`tv-tf-btn ${splitMode === "walk_forward" ? "active" : ""}`} onClick={() => setSplitMode("walk_forward")}>Walk-Forward</button>
            <label><input type="checkbox" checked={allowHoldout} onChange={(e) => setAllowHoldout(e.target.checked)} /> Unlock Stage 4</label>
          </div>

          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
            <label><input type="checkbox" checked={hmmEnabled} onChange={(e) => setHmmEnabled(e.target.checked)} /> Walk-Forward HMM</label>
            <label><input type="checkbox" checked={useHmmFilter} onChange={(e) => handleToggleHmmFilter(e.target.checked)} /> Filter High-Vol State</label>
            <span>Train:</span><input type="number" className="tv-select" style={{ width: 54 }} value={hmmTrainWin} onChange={(e) => setHmmTrainWin(Number(e.target.value))} />
            <span>Test:</span><input type="number" className="tv-select" style={{ width: 50 }} value={hmmTestWin} onChange={(e) => setHmmTestWin(Number(e.target.value))} />
            <span>Embargo:</span><input type="number" className="tv-select" style={{ width: 42 }} value={hmmEmbargo} onChange={(e) => setHmmEmbargo(Number(e.target.value))} />
          </div>

          <textarea className="tv-select mono" style={{ width: "100%", height: 58, padding: 6 }} value={paramsText} onChange={(e) => setParamsText(e.target.value)} />
        </div>
      </div>

      {errorMsg && (
        <div style={{ padding: "8px 12px", background: "rgba(239,83,80,0.12)", border: "1px solid #ef5350", borderRadius: 6, color: "#ff8a80", fontSize: 12, whiteSpace: "pre-wrap" }}>
          <ShieldAlert size={14} /> {errorMsg}
        </div>
      )}
      {statusMsg && !errorMsg && (
        <div style={{ padding: "6px 12px", background: "rgba(38,166,154,0.12)", border: "1px solid #26a69a", borderRadius: 6, color: "#80cbc4", fontSize: 12 }}>
          <CheckCircle2 size={14} /> {statusMsg}
        </div>
      )}

      {result && (
        <>
          {/* Warnings Banner */}
          {result.warnings.length > 0 && (
            <div style={{ padding: "6px 12px", background: "rgba(245,158,11,0.12)", border: "1px solid #f59e0b", borderRadius: 6, color: "#fcd34d", fontSize: 11 }}>
              <AlertTriangle size={13} /> {result.warnings.join(" · ")}
            </div>
          )}

          {/* Verdict Card */}
          <div style={{ padding: "10px 14px", background: "#131722", borderRadius: 6, border: `1px solid ${result.verdict.status === "PASS" ? "#26a69a" : result.verdict.status === "CONDITIONAL" ? "#f59e0b" : "#ef5350"}`, display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className={`tv-pill ${result.verdict.status === "PASS" ? "green" : result.verdict.status === "CONDITIONAL" ? "amber" : "red"}`}>
                VERDICT: {result.verdict.status}
              </span>
              <span style={{ fontSize: 12 }}>{result.verdict.reasons.join(" · ")}</span>
            </div>
            <span className="mono" style={{ fontSize: 11, color: "#9ca3af" }}>
              Status: {result.status} · Criteria: {result.verdict.criteria_locked ? "LOCKED" : "OPEN"} · Lookahead: {rob.lookahead_test?.passed ? "PASS" : "FAIL"}
            </span>
          </div>

          {/* Sub-tabs */}
          <div style={{ display: "flex", gap: 6, borderBottom: "1px solid #2a2e39", paddingBottom: 6 }}>
            <button className={`tv-tf-btn ${subTab === "metrics" ? "active" : ""}`} onClick={() => setSubTab("metrics")}><BarChart2 size={13} /> Grouped Metrics &amp; Charts</button>
            <button className={`tv-tf-btn ${subTab === "robustness" ? "active" : ""}`} onClick={() => setSubTab("robustness")}><FlaskConical size={13} /> Robustness &amp; Heatmap</button>
            <button className={`tv-tf-btn ${subTab === "hmm" ? "active" : ""}`} onClick={() => setSubTab("hmm")}>HMM Regime Stability &amp; Hindsight</button>
            <button className={`tv-tf-btn ${subTab === "trades" ? "active" : ""}`} onClick={() => setSubTab("trades")}><History size={13} /> Trades ({result.trades.length})</button>
          </div>

          {subTab === "metrics" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {/* 6 Grouped Metric Cards: Returns / Risk / Trade Stats / Costs / Tail / Robustness */}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(6, 1fr)", gap: 8, opacity: isNoise ? 0.72 : 1 }}>
                <div className="tv-kpi-card">
                  <div className="tv-kpi-label">Returns (n={sampleN}) {isNoise && <span className="tv-pill amber">noise</span>}</div>
                  <div className="tv-kpi-value mono" style={{ color: flagColor(m.cards?.net_return_pct?.flag || "amber") }}>{fmtUsd(m.net_profit_usd)}</div>
                  <div className="tv-kpi-sub mono">CAGR {String(m.cagr_pct ?? 0)}% | B&amp;H {String(m.buy_and_hold_pct ?? 0)}%</div>
                </div>
                <div className="tv-kpi-card">
                  <div className="tv-kpi-label">Risk (n={sampleN})</div>
                  <div className="tv-kpi-value mono" style={{ color: flagColor(m.cards?.max_drawdown_pct?.flag || "amber") }}>-{String(m.max_drawdown_pct ?? 0)}% DD</div>
                  <div className="tv-kpi-sub mono">Sharpe {String(m.sharpe ?? 0)} | Ulcer {String(m.ulcer_index ?? 0)}</div>
                </div>
                <div className="tv-kpi-card">
                  <div className="tv-kpi-label">Trade Stats (n={sampleN})</div>
                  <div className="tv-kpi-value mono" style={{ color: flagColor(m.cards?.profit_factor?.flag || "amber") }}>PF {String(m.profit_factor ?? 0)}</div>
                  <div className="tv-kpi-sub mono">WR {String(m.win_rate_pct ?? 0)}% | Exp {fmtUsd(m.expectancy_usd)}</div>
                </div>
                <div className="tv-kpi-card">
                  <div className="tv-kpi-label">Costs (n={sampleN})</div>
                  <div className="tv-kpi-value mono">{fmtUsd(-(Number(m.total_fees_usd || 0)))}</div>
                  <div className="tv-kpi-sub mono">{assetClass === "perp" ? `Fund ${fmtUsd(m.funding_net_usd)}` : `Deliv ${fmtUsd(m.delivery_fees_usd)} | Cap ${String(m.fee_cap_hit_rate_pct ?? 0)}%`}</div>
                </div>
                <div className="tv-kpi-card">
                  <div className="tv-kpi-label">Tail (n={sampleN})</div>
                  <div className="tv-kpi-value mono" style={{ color: flagColor(m.cards?.cvar_95_pct?.flag || "amber") }}>CVaR {String(m.cvar_95_pct ?? m.cvar_95_usd ?? 0)}</div>
                  <div className="tv-kpi-sub mono">Skew {String(m.skew ?? 0)} | ExTop5 {fmtUsd(m.pnl_ex_top5_usd)}</div>
                </div>
                <div className="tv-kpi-card">
                  <div className="tv-kpi-label">Robustness (n={sampleN})</div>
                  <div className="tv-kpi-value mono" style={{ color: rob.cost_stress_1x_vs_2x?.passed ? "#26a69a" : "#ef5350" }}>2x PF {String(rob.cost_stress_1x_vs_2x?.pf_2x ?? 0)}</div>
                  <div className="tv-kpi-sub mono">MC P95 DD {String(rob.monte_carlo?.p95_max_dd_pct ?? 0)}% | DSR {String(rob.deflated_sharpe?.deflated_sharpe_prob ?? 0)}</div>
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10 }}>
                  <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>{symbol} Price Chart</div>
                  <div ref={candleRef} style={{ width: "100%", height: 260 }} />
                </div>
                <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10 }}>
                  <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 4 }}>Equity Curve</div>
                  <div ref={eqRef} style={{ width: "100%", height: 260 }} />
                </div>
              </div>
            </div>
          )}

          {subTab === "robustness" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, fontSize: 11 }}>
              <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10 }}>
                <div style={{ fontWeight: 700, marginBottom: 6 }}>Robustness Gates</div>
                <div className="mono">1x vs 2x Cost: PF {rob.cost_stress_1x_vs_2x?.pf_1x} -&gt; {rob.cost_stress_1x_vs_2x?.pf_2x} [{rob.cost_stress_1x_vs_2x?.passed ? "PASS" : "FAIL"}]</div>
                <div className="mono">IS vs OOS WF: IS PF {rob.is_oos_walk_forward?.is_pf} -&gt; OOS PF {rob.is_oos_walk_forward?.oos_pf} (Deg {rob.is_oos_walk_forward?.degradation_pct}%) [{rob.is_oos_walk_forward?.passed ? "PASS" : "FAIL"}]</div>
                <div className="mono">Random Baseline ({rob.random_entry_baseline?.sims} sims): {rob.random_entry_baseline?.percentile}%ile (Med {rob.random_entry_baseline?.median_random_pf}) [{rob.random_entry_baseline?.passed ? "PASS" : "FAIL"}]</div>
                <div className="mono">Monte Carlo (1,000x): P5 Ret {rob.monte_carlo?.p5_return_pct}% | P95 DD {rob.monte_carlo?.p95_max_dd_pct}% | Ruin {rob.monte_carlo?.prob_ruin_pct}%</div>
                <div className="mono">Deflated Sharpe (N={rob.deflated_sharpe?.variants_tried} variants): Prob {rob.deflated_sharpe?.deflated_sharpe_prob} [{rob.deflated_sharpe?.passed ? "PASS" : "FAIL"}]</div>
              </div>
              <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10 }}>
                <div style={{ fontWeight: 700, marginBottom: 6 }}>Regime Heatmap (Year x Session x HMM, &lt;100t noise greyed)</div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6, maxHeight: 220, overflow: "auto" }}>
                  {rob.regime_heatmap?.map((c, i) => (
                    <div key={i} style={{ padding: 6, borderRadius: 4, border: "1px solid #2a2e39", opacity: c.noise ? 0.45 : 1, background: c.net_pnl_usd >= 0 ? "rgba(38,166,154,0.12)" : "rgba(239,83,80,0.12)" }}>
                      <div className="mono">{c.year} {c.session} HMM{c.hmm_state}</div>
                      <div className="mono">{c.trades}t {c.noise ? "(noise)" : ""} · PF {c.profit_factor}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {subTab === "hmm" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, fontSize: 11 }}>
              <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10 }}>
                <div style={{ fontWeight: 700, marginBottom: 6 }}>Hindsight Check: Walk-Forward HMM vs Full-History HMM</div>
                {rob.hmm_hindsight_check?.available ? (
                  <div className="mono">
                    <div>Walk-Forward (Causal, Verdict): PF {rob.hmm_hindsight_check.walk_forward_pf} | Net {fmtUsd(rob.hmm_hindsight_check.walk_forward_net_usd)}</div>
                    <div>Full-History (Leaky Baseline): PF {rob.hmm_hindsight_check.full_history_pf} | Net {fmtUsd(rob.hmm_hindsight_check.full_history_net_usd)}</div>
                    <div style={{ color: "#f59e0b" }}>Leakage Gap: {fmtUsd(rob.hmm_hindsight_check.leakage_gap_usd)}</div>
                  </div>
                ) : (
                  <div style={{ color: "#9ca3af" }}>Run Perp with Walk-Forward HMM enabled to view Hindsight Comparison.</div>
                )}
              </div>
              <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, maxHeight: 260, overflow: "auto" }}>
                <div style={{ fontWeight: 700, marginBottom: 6 }}>Regime Stability Report (Per Refit)</div>
                <pre className="mono" style={{ fontSize: 10 }}>{JSON.stringify(rob.hmm_stability || [], null, 2)}</pre>
              </div>
            </div>
          )}

          {subTab === "trades" && (
            <div style={{ background: "#131722", border: "1px solid #2a2e39", borderRadius: 6, padding: 10, maxHeight: 300, overflow: "auto" }}>
              <table className="tv-table mono" style={{ width: "100%", fontSize: 11 }}>
                <thead><tr><th>#</th><th>Side/Inst</th><th>Entry</th><th>Exit</th><th>HMM</th><th>Fees</th><th>Net PnL</th><th>Reason</th></tr></thead>
                <tbody>
                  {result.trades.map((t, i) => (
                    <tr key={i}>
                      <td>{String(t.trade_id ?? i + 1)}</td>
                      <td>{String(t.instrument_name || t.side || "")}</td>
                      <td>{String(t.entry_price ?? "")}</td>
                      <td>{String(t.exit_price ?? "")}</td>
                      <td>{String(t.hmm_regime ?? -1)}</td>
                      <td>{fmtUsd(-(Number(t.fees_usd || 0) + Number(t.delivery_fee_usd || 0)))}</td>
                      <td style={{ color: Number(t.net_pnl_usd || 0) >= 0 ? "#26a69a" : "#ef5350" }}>{fmtUsd(t.net_pnl_usd)}</td>
                      <td>{String(t.exit_reason || "")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}

      {newModalOpen && (
        <div style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.65)", display: "flex", alignItems: "center", justifyContent: "center", zIndex: 100 }}>
          <div style={{ width: 380, background: "#131722", border: "1px solid #2a2e39", borderRadius: 8, padding: 16, display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ fontWeight: 700 }}>New {newModalClass.toUpperCase()} Strategy</div>
            <input autoFocus className="tv-select" value={newModalName} onChange={(e) => setNewModalName(e.target.value)} placeholder="Strategy Name" />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button className="tv-tf-btn" onClick={() => setNewModalOpen(false)}>Cancel</button>
              <button className="tv-tf-btn active" onClick={handleCreateNew}>Create</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
