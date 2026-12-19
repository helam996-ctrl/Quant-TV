import { useEffect, useRef, useState } from "react";
import {
  ColorType,
  CrosshairMode,
  IChartApi,
  IPriceLine,
  ISeriesApi,
  LineStyle,
  SeriesMarker,
  Time,
  createChart,
} from "lightweight-charts";
import type { CandleBar, EngineTrade } from "../types/engine";

interface Props {
  symbol: string;
  timeframe: string;
  strategyName: string;
  bars: CandleBar[];
  trades: EngineTrade[];
  plotSeries: Record<string, { time: string; value: number; pane: string; color: string }[]>;
  focusedTrade: EngineTrade | null;
  onRestoreZoom: () => void;
  height?: number;
}

function parseUtcSec(tStr: string): number {
  const iso = tStr.includes("T") ? tStr : tStr.replace(" ", "T") + ":00Z";
  const ms = Date.parse(iso.endsWith("Z") ? iso : iso + "Z");
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : 0;
}

function snapToBarTime(ts: number, barTimes: number[]): number {
  if (barTimes.length === 0) return ts;
  let lo = 0;
  let hi = barTimes.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (barTimes[mid] <= ts) lo = mid;
    else hi = mid - 1;
  }
  return barTimes[lo];
}

export default function PerpCandlestickChart({
  symbol,
  timeframe,
  strategyName,
  bars,
  trades,
  plotSeries,
  focusedTrade,
  onRestoreZoom,
  height = 360,
}: Props) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const overlayRef = useRef<ISeriesApi<"Line"> | null>(null);
  const priceLinesRef = useRef<IPriceLine[]>([]);
  const [showMarkers, setShowMarkers] = useState(true);
  const [legend, setLegend] = useState<CandleBar | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height,
      layout: {
        background: { type: ColorType.Solid, color: "#0b0e14" },
        textColor: "#787b86",
        fontFamily: "'JetBrains Mono', monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "#151a24" },
        horzLines: { color: "#151a24" },
      },
      crosshair: { mode: CrosshairMode.Normal },
      timeScale: {
        borderColor: "#2a2e39",
        timeVisible: true,
        secondsVisible: false,
        minBarSpacing: 0.05,
      },
      rightPriceScale: { borderColor: "#2a2e39" },
    });

    const candles = chart.addCandlestickSeries({
      upColor: "#26a69a",
      downColor: "#ef5350",
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
      borderVisible: false,
    });
    const vol = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    vol.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

    const overlay = chart.addLineSeries({
      color: "#2962ff",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    candleRef.current = candles;
    volRef.current = vol;
    overlayRef.current = overlay;

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) return;
      const bar = param.seriesData.get(candles) as { open: number; high: number; low: number; close: number } | undefined;
      const vBar = param.seriesData.get(vol) as { value: number } | undefined;
      if (bar) {
        setLegend({
          time: Number(param.time),
          open: bar.open,
          high: bar.high,
          low: bar.low,
          close: bar.close,
          volume: vBar?.value ?? 0,
        });
      }
    });

    const ro = new ResizeObserver(() => {
      if (hostRef.current) {
        chart.applyOptions({ width: hostRef.current.clientWidth });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      candleRef.current = null;
      volRef.current = null;
      overlayRef.current = null;
      priceLinesRef.current = [];
    };
  }, []);

  useEffect(() => {
    chartRef.current?.applyOptions({ height });
  }, [height]);

  useEffect(() => {
    const candles = candleRef.current;
    const vol = volRef.current;
    const overlay = overlayRef.current;
    const chart = chartRef.current;
    if (!candles || !vol || !overlay || !chart) return;

    candles.setData(
      bars.map((b) => ({
        time: b.time as Time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );
    vol.setData(
      bars.map((b) => ({
        time: b.time as Time,
        value: b.volume,
        color: b.close >= b.open ? "rgba(38,166,154,0.32)" : "rgba(239,83,80,0.32)",
      }))
    );
    if (bars.length > 0) setLegend(bars[bars.length - 1]);

    // First available overlay series (e.g. Supertrend / Support) snapped cleanly to candle range
    const minT = bars.length > 0 ? bars[0].time : 0;
    const maxT = bars.length > 0 ? bars[bars.length - 1].time : Number.MAX_SAFE_INTEGER;
    const barTimes = bars.map((b) => b.time);
    const firstKey = Object.keys(plotSeries)[0];
    if (firstKey && plotSeries[firstKey]?.length && barTimes.length > 0) {
      const seen = new Set<number>();
      const pts = plotSeries[firstKey]
        .map((p) => ({ time: parseUtcSec(p.time), value: p.value }))
        .filter((p) => p.time >= minT && p.time <= maxT)
        .map((p) => ({ time: snapToBarTime(p.time, barTimes), value: p.value }))
        .sort((a, b) => a.time - b.time)
        .filter((p) => {
          if (seen.has(p.time)) return false;
          seen.add(p.time);
          return true;
        })
        .map((p) => ({ time: p.time as Time, value: p.value }));
      overlay.setData(pts);
    } else {
      overlay.setData([]);
    }

    // Trade markers within visible bars (snapped to bucket bar times & decluttered if >120 markers)
    if (showMarkers && bars.length > 0) {
      const rawMarkers: SeriesMarker<Time>[] = [];
      const inRange = trades.filter((t) => {
        const ts = parseUtcSec(t.entry_time);
        return ts >= minT && ts <= maxT;
      });
      const step = inRange.length > 50 ? Math.ceil(inRange.length / 40) : 1;
      for (let i = 0; i < inRange.length; i += step) {
        const t = inRange[i];
        const tsIn = parseUtcSec(t.entry_time);
        const tsOut = parseUtcSec(t.exit_time);
        const isLong = t.side === "long";
        if (tsIn >= minT && tsIn <= maxT) {
          rawMarkers.push({
            time: snapToBarTime(tsIn, barTimes) as Time,
            position: isLong ? "belowBar" : "aboveBar",
            color: isLong ? "#26a69a" : "#ef5350",
            shape: isLong ? "arrowUp" : "arrowDown",
            text: `${isLong ? "L" : "S"}#${t.trade_id}`,
          });
        }
        if (tsOut >= minT && tsOut <= maxT) {
          rawMarkers.push({
            time: snapToBarTime(tsOut, barTimes) as Time,
            position: isLong ? "aboveBar" : "belowBar",
            color: t.net_pnl_usd >= 0 ? "#26a69a" : "#ef5350",
            shape: "circle",
            text: `${t.exit_reason === "stop_loss" ? "SL" : "EX"}#${t.trade_id}`,
          });
        }
      }
      rawMarkers.sort((a, b) => Number(a.time) - Number(b.time));
      candles.setMarkers(rawMarkers);
    } else {
      candles.setMarkers([]);
    }

    if (!focusedTrade) {
      chart.timeScale().fitContent();
    } else if (bars.length > 0) {
      const tIn = parseUtcSec(focusedTrade.entry_time);
      const tOut = parseUtcSec(focusedTrade.exit_time);
      const pad = Math.max(3600 * 24, Math.round((tOut - tIn) * 0.8));
      if (tIn >= bars[0].time && tOut <= bars[bars.length - 1].time) {
        chart.timeScale().setVisibleRange({
          from: Math.max(bars[0].time, tIn - pad) as Time,
          to: Math.min(bars[bars.length - 1].time, tOut + pad) as Time,
        });
      }
    }
  }, [bars, trades, plotSeries, showMarkers, focusedTrade]);

  useEffect(() => {
    const chart = chartRef.current;
    const candles = candleRef.current;
    if (!chart || !candles) return;

    for (const pl of priceLinesRef.current) {
      candles.removePriceLine(pl);
    }
    priceLinesRef.current = [];

    if (!focusedTrade) return;
    const tIn = parseUtcSec(focusedTrade.entry_time);
    const tOut = parseUtcSec(focusedTrade.exit_time);
    const pad = Math.max(3600 * 24, Math.round((tOut - tIn) * 0.6));
    if (tIn > 0 && tOut > 0) {
      chart.timeScale().setVisibleRange({
        from: (tIn - pad) as Time,
        to: (tOut + pad) as Time,
      });
    }

    priceLinesRef.current.push(
      candles.createPriceLine({
        price: focusedTrade.entry_price,
        color: "#2962ff",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `Entry #${focusedTrade.trade_id}`,
      }),
      candles.createPriceLine({
        price: focusedTrade.exit_price,
        color: focusedTrade.net_pnl_usd >= 0 ? "#26a69a" : "#ef5350",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `Exit #${focusedTrade.trade_id}`,
      })
    );
    if (focusedTrade.stop_price !== null) {
      priceLinesRef.current.push(
        candles.createPriceLine({
          price: focusedTrade.stop_price,
          color: "#ef5350",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: "SL",
        })
      );
    }
    if (focusedTrade.tp_price !== null) {
      priceLinesRef.current.push(
        candles.createPriceLine({
          price: focusedTrade.tp_price,
          color: "#26a69a",
          lineWidth: 1,
          lineStyle: LineStyle.Dotted,
          axisLabelVisible: true,
          title: "TP",
        })
      );
    }
  }, [focusedTrade]);

  return (
    <div
      style={{
        position: "relative",
        border: "1px solid var(--border)",
        borderRadius: 6,
        background: "#0b0e14",
        overflow: "hidden",
      }}
      data-testid="perp-candlestick-chart"
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "6px 10px",
          borderBottom: "1px solid var(--border-subtle)",
          fontSize: 11,
          gap: 8,
          flexWrap: "wrap",
        }}
      >
        <div className="mono" style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <strong>{symbol}.P · {timeframe} · Binance USDT-M</strong>
          {legend && (
            <span className="muted">
              O <span className="pos">{legend.open.toFixed(2)}</span>{" "}
              H <span className="pos">{legend.high.toFixed(2)}</span>{" "}
              L <span className="neg">{legend.low.toFixed(2)}</span>{" "}
              C <span style={{ color: "#d1d4dc" }}>{legend.close.toFixed(2)}</span>{" "}
              V {Math.round(legend.volume).toLocaleString("en-US")}
            </span>
          )}
          <span style={{ color: "#5b9cf6" }}>{strategyName}</span>
          <span className="muted">Trades: {trades.length}</span>
        </div>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <label className="muted" style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={showMarkers}
              onChange={(e) => setShowMarkers(e.target.checked)}
              data-testid="toggle-chart-markers"
            />
            Markers
          </label>
          {focusedTrade && (
            <button
              type="button"
              className="tv-btn"
              data-testid="btn-restore-chart"
              onClick={onRestoreZoom}
            >
              Restore Chart
            </button>
          )}
        </div>
      </div>

      <div ref={hostRef} style={{ width: "100%", height }} />
    </div>
  );
}
