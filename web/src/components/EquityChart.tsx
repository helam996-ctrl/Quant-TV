"use client";

import { useEffect, useRef } from "react";
import { createChart, Time } from "lightweight-charts";

export default function EquityChart({ data }: { data: { time: number; value: number }[] }) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    const chart = createChart(ref.current, {
      layout: { background: { color: "#181c27" }, textColor: "#9598a1", fontSize: 11 },
      grid: {
        vertLines: { color: "rgba(42, 46, 57, 0.45)" },
        horzLines: { color: "rgba(42, 46, 57, 0.45)" },
      },
      rightPriceScale: { borderColor: "#2a2e39" },
      timeScale: { borderColor: "#2a2e39", timeVisible: true },
      height: 210,
    });

    const series = chart.addBaselineSeries({
      baseValue: { type: "price", price: 10000 },
      topLineColor: "#089981",
      topFillColor1: "rgba(8, 153, 129, 0.28)",
      topFillColor2: "rgba(8, 153, 129, 0.02)",
      bottomLineColor: "#f23645",
      bottomFillColor1: "rgba(242, 54, 69, 0.02)",
      bottomFillColor2: "rgba(242, 54, 69, 0.28)",
      lineWidth: 2,
    });
    series.setData(data.map((d) => ({ time: d.time as Time, value: d.value })));
    chart.timeScale().fitContent();

    const ro = new ResizeObserver((entries) => {
      for (const e of entries) chart.applyOptions({ width: e.contentRect.width });
    });
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      chart.remove();
    };
  }, [data]);

  return <div ref={ref} style={{ width: "100%", height: 210 }} />;
}
