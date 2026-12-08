"use client";

import { useEffect, useRef, useState } from "react";
import {
  createChart,
  IChartApi,
  IPriceLine,
  ISeriesApi,
  SeriesMarker,
  Time,
} from "lightweight-charts";

export interface Candle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface TradeItem {
  id: number;
  side: "Long" | "Short";
  entry_bar: number;
  exit_bar: number;
  entry_time: number;
  exit_time: number;
  entry_price: number;
  exit_price: number;
  sl_price: number | null;
  tp_price: number | null;
  qty: number;
  fees_usd: number;
  funding_paid_usd: number;
  gross_pnl_usd: number;
  net_pnl_usd: number;
  return_pct: number;
  cum_pnl_usd: number;
  bars_held: number;
  exit_reason: string;
}

export interface LiveOpenPosition {
  id: number;
  side: "Long" | "Short";
  entry_time: number;
  entry_price: number;
  sl_price: number | null;
  tp_price: number | null;
  qty: number;
  unrealized_usd: number;
}

interface Props {
  symbol: string;
  timeframe: string;
  strategy: string;
  candles: Candle[];
  sma50: { time: number; value: number }[];
  trades: TradeItem[];
  selectedTrade: TradeItem | null;
  liveOpenPosition?: LiveOpenPosition | null;
  isLiveSim?: boolean;
  showMarkers: boolean;
  showSma: boolean;
  tickSize: number;
  onSelectTrade: (tr: TradeItem | null) => void;
}

function fmtPrice(p: number, tick: number): string {
  const decimals = tick < 1 ? Math.min(8, Math.max(2, Math.ceil(-Math.log10(tick)))) : 2;
  return p.toFixed(decimals);
}

export default function TradingChart({
  symbol,
  timeframe,
  strategy,
  candles,
  sma50,
  trades,
  selectedTrade,
  liveOpenPosition = null,
  isLiveSim = false,
  showMarkers,
  showSma,
  tickSize,
  onSelectTrade,
}: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const smaSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);

  const [hoverBar, setHoverBar] = useState<Candle | null>(null);
  const [hoverSma, setHoverSma] = useState<number | null>(null);

  // Initialize chart once
  useEffect(() => {
    if (!containerRef.current) return;
    const chart = createChart(containerRef.current, {
      layout: {
        background: { color: "#0d1117" },
        textColor: "#b2b5be",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(42, 46, 57, 0.5)" },
        horzLines: { color: "rgba(42, 46, 57, 0.5)" },
      },
      crosshair: {
        mode: 0,
        vertLine: { color: "#758696", width: 1, style: 3, labelBackgroundColor: "#2962ff" },
        horzLine: { color: "#758696", width: 1, style: 3, labelBackgroundColor: "#2962ff" },
      },
      rightPriceScale: {
        borderColor: "#2a2e39",
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: "#2a2e39",
        timeVisible: true,
        secondsVisible: false,
      },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#089981",
      downColor: "#f23645",
      borderVisible: false,
      wickUpColor: "#089981",
      wickDownColor: "#f23645",
    });

    const volSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "vol",
    });
    chart.priceScale("vol").applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
    });

    const smaSeries = chart.addLineSeries({
      color: "#2962ff",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volSeriesRef.current = volSeries;
    smaSeriesRef.current = smaSeries;

    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        chart.applyOptions({ width, height });
      }
    });
    ro.observe(containerRef.current);

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHoverBar(null);
        setHoverSma(null);
        return;
      }
      const cData = param.seriesData.get(candleSeries) as Candle | undefined;
      const vData = param.seriesData.get(volSeries) as { value: number } | undefined;
      const sData = param.seriesData.get(smaSeries) as { value: number } | undefined;
      if (cData) {
        setHoverBar({ ...cData, volume: vData?.value ?? 0 });
      }
      setHoverSma(sData?.value ?? null);
    });

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, []);

  // Update series data & trade markers
  useEffect(() => {
    const cs = candleSeriesRef.current;
    const vs = volSeriesRef.current;
    const ss = smaSeriesRef.current;
    const chart = chartRef.current;
    if (!cs || !vs || !ss || !chart) return;

    const minMove = tickSize;
    const precision = tickSize < 1 ? Math.min(8, Math.max(2, Math.ceil(-Math.log10(tickSize)))) : 2;
    cs.applyOptions({
      priceFormat: { type: "price", precision, minMove },
    });

    cs.setData(candles.map((c) => ({ time: c.time as Time, open: c.open, high: c.high, low: c.low, close: c.close })));
    vs.setData(
      candles.map((c) => ({
        time: c.time as Time,
        value: c.volume,
        color: c.close >= c.open ? "rgba(8, 153, 129, 0.35)" : "rgba(242, 54, 69, 0.35)",
      }))
    );
    ss.setData(showSma && (strategy === "force_index" || strategy.includes("Force Index")) ? sma50.map((p) => ({ time: p.time as Time, value: p.value })) : []);

    if (showMarkers && candles.length > 0) {
      const minT = candles[0].time;
      const maxT = candles[candles.length - 1].time;
      const markers: SeriesMarker<Time>[] = [];
      for (const tr of trades) {
        if (tr.entry_time >= minT && tr.entry_time <= maxT) {
          markers.push({
            time: tr.entry_time as Time,
            position: tr.side === "Long" ? "belowBar" : "aboveBar",
            color: tr.side === "Long" ? "#089981" : "#f23645",
            shape: tr.side === "Long" ? "arrowUp" : "arrowDown",
            text: `${tr.side === "Long" ? "L" : "S"}#${tr.id}`,
          });
        }
        if (tr.exit_time >= minT && tr.exit_time <= maxT) {
          const isWin = tr.net_pnl_usd > 0;
          const shortTag = tr.exit_reason === "Take Profit" ? "TP" : tr.exit_reason === "Stop Loss" ? "SL" : "OPP";
          markers.push({
            time: tr.exit_time as Time,
            position: tr.side === "Long" ? "aboveBar" : "belowBar",
            color: isWin ? "#26c6a9" : "#ff6b78",
            shape: "circle",
            text: `${shortTag}#${tr.id}`,
          });
        }
      }
      if (liveOpenPosition && liveOpenPosition.entry_time >= minT && liveOpenPosition.entry_time <= maxT) {
        markers.push({
          time: liveOpenPosition.entry_time as Time,
          position: liveOpenPosition.side === "Long" ? "belowBar" : "aboveBar",
          color: liveOpenPosition.side === "Long" ? "#089981" : "#f23645",
          shape: liveOpenPosition.side === "Long" ? "arrowUp" : "arrowDown",
          text: `${liveOpenPosition.side === "Long" ? "L" : "S"}#${liveOpenPosition.id}`,
        });
      }
      markers.sort((a, b) => Number(a.time) - Number(b.time));
      cs.setMarkers(markers);
    } else {
      cs.setMarkers([]);
    }

    if (!selectedTrade && candles.length > 0) {
      const len = candles.length;
      const windowBars = isLiveSim ? 180 : 320;
      const fromIdx = Math.max(0, len - windowBars);
      chart.timeScale().setVisibleRange({
        from: candles[fromIdx].time as Time,
        to: candles[len - 1].time as Time,
      });
    }
  }, [candles, sma50, trades, liveOpenPosition, isLiveSim, showMarkers, showSma, strategy, tickSize, selectedTrade]);

  // Draw Entry / SL / TP price lines & zoom to selected trade or live open position
  useEffect(() => {
    const cs = candleSeriesRef.current;
    const chart = chartRef.current;
    if (!cs || !chart) return;

    for (const pl of priceLinesRef.current) {
      cs.removePriceLine(pl);
    }
    priceLinesRef.current = [];

    const activePos = selectedTrade ?? liveOpenPosition;
    if (!activePos) return;

    const entryLine = cs.createPriceLine({
      price: activePos.entry_price,
      color: "#2962ff",
      lineWidth: 1,
      lineStyle: 0,
      axisLabelVisible: true,
      title: `${selectedTrade ? "Entry" : "LIVE"} #${activePos.id}`,
    });
    priceLinesRef.current.push(entryLine);

    if (activePos.sl_price !== null) {
      priceLinesRef.current.push(
        cs.createPriceLine({
          price: activePos.sl_price,
          color: "#f23645",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: `SL #${activePos.id}`,
        })
      );
    }
    if (activePos.tp_price !== null) {
      priceLinesRef.current.push(
        cs.createPriceLine({
          price: activePos.tp_price,
          color: "#089981",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: `TP #${activePos.id}`,
        })
      );
    }

    if (selectedTrade && candles.length > 0) {
      const span = Math.max(3600 * 6, (selectedTrade.exit_time - selectedTrade.entry_time) * 1.4);
      const fromT = Math.max(candles[0].time, selectedTrade.entry_time - span);
      const toT = Math.min(candles[candles.length - 1].time, selectedTrade.exit_time + span);
      if (fromT < toT) {
        chart.timeScale().setVisibleRange({ from: fromT as Time, to: toT as Time });
      }
    }
  }, [selectedTrade, liveOpenPosition, candles]);

  const activeBar = hoverBar ?? (candles.length > 0 ? candles[candles.length - 1] : null);
  const up = activeBar ? activeBar.close >= activeBar.open : true;

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      <div className="tv-legend">
        <div className="tv-legend-row mono">
          <strong style={{ color: "#fff" }}>{symbol}.P</strong>
          <span className="muted">· {timeframe} · Binance USDT-M</span>
          {activeBar && (
            <>
              <span>O <span className={up ? "pos" : "neg"}>{fmtPrice(activeBar.open, tickSize)}</span></span>
              <span>H <span className={up ? "pos" : "neg"}>{fmtPrice(activeBar.high, tickSize)}</span></span>
              <span>L <span className={up ? "pos" : "neg"}>{fmtPrice(activeBar.low, tickSize)}</span></span>
              <span>C <span className={up ? "pos" : "neg"}>{fmtPrice(activeBar.close, tickSize)}</span></span>
              <span>V <span className="muted">{activeBar.volume.toLocaleString(undefined, { maximumFractionDigits: 1 })}</span></span>
            </>
          )}
        </div>
        <div className="tv-legend-row mono">
          <span style={{ color: "#2962ff" }}>
            {strategy === "force_index" || strategy.includes("Force Index")
              ? "Force Index Div (50,13,5,3)"
              : strategy === "vo_div" || strategy.includes("VO Divergence")
              ? "VO Divergence (5,10,Pct,SR15)"
              : strategy === "vo_macd" || strategy.includes("VO-MACD")
              ? "VO-MACD (5,10 | 12,26,9)"
              : strategy === "commodity_corr_p1" || strategy.includes("Commodity Correlation")
              ? "S/R Breakout + 2x ATR (30, 0.5%, 1:3)"
              : "PVO-MACD (12,26,9)"}
          </span>
          {showSma && (strategy === "force_index" || strategy.includes("Force Index")) && hoverSma !== null && (
            <span style={{ color: "#7aa2ff" }}>SMA 50: {fmtPrice(hoverSma, tickSize)}</span>
          )}
          <span className="muted">Trades shown: {trades.length}</span>
        </div>
      </div>

      {!selectedTrade && liveOpenPosition && (
        <div className="tv-trade-ticket mono" style={{ borderColor: "#2962ff" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 5 }}>
            <span>
              <strong>LIVE POS #{liveOpenPosition.id}</strong>{" "}
              <span className={`tv-pill ${liveOpenPosition.side === "Long" ? "green" : "red"}`}>
                {liveOpenPosition.side}
              </span>
            </span>
            <span className="tv-pill blue">OPEN</span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "3px 10px" }}>
            <span className="muted">Entry:</span><span>{fmtPrice(liveOpenPosition.entry_price, tickSize)}</span>
            <span className="muted">Qty:</span><span>{liveOpenPosition.qty.toFixed(4)}</span>
            <span className="muted">SL / TP:</span>
            <span>
              <span className="neg">{liveOpenPosition.sl_price ? fmtPrice(liveOpenPosition.sl_price, tickSize) : "—"}</span>
              {" / "}
              <span className="pos">{liveOpenPosition.tp_price ? fmtPrice(liveOpenPosition.tp_price, tickSize) : "—"}</span>
            </span>
            <span className="muted">Unrealized:</span>
            <span className={liveOpenPosition.unrealized_usd >= 0 ? "pos" : "neg"}>
              {liveOpenPosition.unrealized_usd >= 0 ? "+" : ""}${liveOpenPosition.unrealized_usd.toFixed(2)}
            </span>
          </div>
        </div>
      )}

      {selectedTrade && (
        <div className="tv-trade-ticket mono">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 5 }}>
            <span>
              <strong>Trade #{selectedTrade.id}</strong>{" "}
              <span className={`tv-pill ${selectedTrade.side === "Long" ? "green" : "red"}`}>{selectedTrade.side}</span>
            </span>
            <button
              onClick={() => onSelectTrade(null)}
              style={{ background: "transparent", border: "none", color: "#787b86", cursor: "pointer", fontSize: 12 }}
            >
              ✕
            </button>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "3px 10px" }}>
            <span className="muted">Entry:</span><span>{fmtPrice(selectedTrade.entry_price, tickSize)}</span>
            <span className="muted">Exit:</span><span>{fmtPrice(selectedTrade.exit_price, tickSize)}</span>
            <span className="muted">SL / TP:</span>
            <span>
              <span className="neg">{selectedTrade.sl_price ? fmtPrice(selectedTrade.sl_price, tickSize) : "—"}</span>
              {" / "}
              <span className="pos">{selectedTrade.tp_price ? fmtPrice(selectedTrade.tp_price, tickSize) : "—"}</span>
            </span>
            <span className="muted">Net PnL:</span>
            <span className={selectedTrade.net_pnl_usd >= 0 ? "pos" : "neg"}>
              {selectedTrade.net_pnl_usd >= 0 ? "+" : ""}${selectedTrade.net_pnl_usd.toFixed(2)} ({selectedTrade.return_pct >= 0 ? "+" : ""}{selectedTrade.return_pct.toFixed(2)}%)
            </span>
            <span className="muted">Fees / Fund:</span><span>${selectedTrade.fees_usd.toFixed(2)} / ${selectedTrade.funding_paid_usd.toFixed(2)}</span>
            <span className="muted">Exit Reason:</span><span>{selectedTrade.exit_reason} ({selectedTrade.bars_held}b)</span>
          </div>
        </div>
      )}

      <div ref={containerRef} style={{ width: "100%", height: "100%" }} />
    </div>
  );
}
