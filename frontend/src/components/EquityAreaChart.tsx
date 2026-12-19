import { useEffect, useRef } from "react";
import { ColorType, IChartApi, ISeriesApi, LineStyle, Time, createChart } from "lightweight-charts";
import type { EquityPoint } from "../types/engine";

interface Props {
  title: string;
  equityCurve: EquityPoint[];
  initialCapital?: number;
  height?: number;
}

function parseUtcSec(tStr: string): number {
  const iso = tStr.includes("T") ? tStr : tStr.replace(" ", "T") + ":00Z";
  const ms = Date.parse(iso.endsWith("Z") ? iso : iso + "Z");
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : 0;
}

export default function EquityAreaChart({ title, equityCurve, initialCapital = 10000, height = 310 }: Props) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const areaRef = useRef<ISeriesApi<"Area"> | null>(null);
  const bhRef = useRef<ISeriesApi<"Line"> | null>(null);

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
      grid: { vertLines: { color: "#151a24" }, horzLines: { color: "#151a24" } },
      timeScale: { borderColor: "#2a2e39", timeVisible: true, minBarSpacing: 0.05 },
      rightPriceScale: { borderColor: "#2a2e39" },
    });

    const area = chart.addAreaSeries({
      lineColor: "#26a69a",
      topColor: "rgba(38, 166, 154, 0.30)",
      bottomColor: "rgba(38, 166, 154, 0.02)",
      lineWidth: 2,
    });
    area.createPriceLine({
      price: initialCapital,
      color: "#787b86",
      lineWidth: 1,
      lineStyle: LineStyle.Dotted,
      axisLabelVisible: true,
      title: "Start",
    });

    const bh = chart.addLineSeries({
      color: "#f59e0b",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    areaRef.current = area;
    bhRef.current = bh;

    const ro = new ResizeObserver(() => {
      if (hostRef.current) chart.applyOptions({ width: hostRef.current.clientWidth });
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [initialCapital]);

  useEffect(() => {
    chartRef.current?.applyOptions({ height });
  }, [height]);

  useEffect(() => {
    const area = areaRef.current;
    const bh = bhRef.current;
    const chart = chartRef.current;
    if (!area || !bh || !chart) return;

    const seen = new Set<number>();
    const pts: { time: Time; value: number }[] = [];
    const bhPts: { time: Time; value: number }[] = [];
    for (const p of equityCurve) {
      const ts = parseUtcSec(p.time);
      if (!ts || seen.has(ts)) continue;
      seen.add(ts);
      pts.push({ time: ts as Time, value: p.equity });
      if (p.buy_hold_equity !== null) bhPts.push({ time: ts as Time, value: p.buy_hold_equity });
    }
    pts.sort((a, b) => Number(a.time) - Number(b.time));
    bhPts.sort((a, b) => Number(a.time) - Number(b.time));

    const finalEq = pts.length > 0 ? pts[pts.length - 1].value : initialCapital;
    const isPos = finalEq >= initialCapital;
    area.applyOptions({
      lineColor: isPos ? "#26a69a" : "#ef5350",
      topColor: isPos ? "rgba(38, 166, 154, 0.30)" : "rgba(239, 83, 80, 0.30)",
      bottomColor: isPos ? "rgba(38, 166, 154, 0.02)" : "rgba(239, 83, 80, 0.02)",
    });

    area.setData(pts);
    bh.setData(bhPts);
    chart.timeScale().fitContent();
  }, [equityCurve, initialCapital]);

  return (
    <div
      style={{
        border: "1px solid var(--border)",
        borderRadius: 6,
        background: "#0b0e14",
        overflow: "hidden",
      }}
      data-testid="equity-area-chart"
    >
      <div
        style={{
          padding: "6px 10px",
          borderBottom: "1px solid var(--border-subtle)",
          display: "flex",
          justifyContent: "space-between",
          fontSize: 11,
        }}
      >
        <strong className="mono">{title}</strong>
        <span className="muted mono">Teal/Red = Strategy Equity | Amber = Buy &amp; Hold</span>
      </div>
      <div ref={hostRef} style={{ width: "100%", height }} />
    </div>
  );
}
