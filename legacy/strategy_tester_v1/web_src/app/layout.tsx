import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TradingView Quant Terminal — Strategy Tester",
  description: "Interactive candlestick chart, trade marker explorer, and quantitative strategy research pipeline.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark" style={{ colorScheme: "dark" }}>
      <body style={{ backgroundColor: "#0d1117", color: "#d1d4dc" }}>{children}</body>
    </html>
  );
}
