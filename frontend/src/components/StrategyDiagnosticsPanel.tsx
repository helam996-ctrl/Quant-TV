import type { UnifiedMetrics } from "../types/engine";
import { fmtSignedPct, fmtSignedUsd } from "../utils/format";

export interface StrategyDescriptionMeta {
  title?: string;
  subtitle?: string;
  badge_text?: string;
  cards?: { title: string; body: string }[];
  filter_pills?: string[];
}

export function StrategyDescriptionBanner({
  name,
  assetLabel,
  timeframe,
  isFailedGate,
  loading,
  description,
  parameters,
  metrics,
  rightHeaderNote,
  testId = "strategy-description-banner",
}: {
  name: string;
  assetLabel: string;
  timeframe: string;
  isFailedGate: boolean;
  loading?: boolean;
  description?: StrategyDescriptionMeta;
  parameters?: { PARAMS?: Record<string, unknown>; DEFAULT_FILTERS?: Record<string, boolean> };
  metrics?: UnifiedMetrics | null;
  rightHeaderNote: string;
  testId?: string;
}) {
  const paramEntries = Object.entries(parameters?.PARAMS ?? {});
  const filterEntries = Object.entries(parameters?.DEFAULT_FILTERS ?? {});

  return (
    <div
      className="tv-card"
      style={{
        borderColor: isFailedGate ? "rgba(239,83,80,0.45)" : "rgba(38,166,154,0.45)",
        background: isFailedGate ? "rgba(239,83,80,0.06)" : "rgba(38,166,154,0.06)",
        display: "flex",
        flexDirection: "column",
        gap: 8,
      }}
      data-testid={testId}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <strong className={isFailedGate ? "neg" : "pos"} style={{ fontSize: 12 }}>
            {loading
              ? `COMPUTING ${name.toUpperCase()} (${assetLabel} ${timeframe})...`
              : isFailedGate
              ? `FAILED ROBUSTNESS GATES — ${name} (${assetLabel} ${timeframe}: PF ${(metrics?.profit_factor ?? 0).toFixed(2)}, Ex-Top-5 ${fmtSignedUsd(metrics?.ex_top5_pnl_usd)})`
              : `PASSED RESEARCH GATES — ${name} (${assetLabel} ${timeframe}: PF ${(metrics?.profit_factor ?? 0).toFixed(2)})`}
          </strong>
        </div>
        <span className="muted mono" style={{ fontSize: 11 }}>{rightHeaderNote}</span>
      </div>

      {(description?.cards?.length ?? 0) > 0 && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8 }}>
          {description?.cards?.map((c) => (
            <div
              key={c.title}
              style={{
                background: "var(--bg-panel)",
                border: "1px solid var(--border-subtle)",
                borderRadius: 5,
                padding: "8px 10px",
              }}
            >
              <div className="muted" style={{ fontSize: 10.5, fontWeight: 700, marginBottom: 4 }}>
                {c.title}
              </div>
              <div style={{ fontSize: 11.5, lineHeight: 1.4 }}>{c.body}</div>
            </div>
          ))}
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
        <span className="muted mono" style={{ fontSize: 11 }}>
          {description?.subtitle || `${name} unified causal backtest`}
        </span>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {paramEntries.map(([k, v]) => (
            <span key={k} className="tv-pill grey mono" style={{ fontSize: 10 }}>
              {k}={String(v)}
            </span>
          ))}
          {filterEntries.map(([k, v]) => (
            <span key={k} className={`tv-pill mono ${v ? "blue" : "grey"}`} style={{ fontSize: 10 }}>
              {k}: {v ? "ON" : "OFF"}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

export function FullAnalyticsGrid({
  metrics,
  isOptions,
}: {
  metrics: UnifiedMetrics;
  isOptions: boolean;
}) {
  const lossEntries = Object.entries(metrics.loss_cause_breakdown ?? {}).sort((a, b) => b[1] - a[1]);
  const yearlyEntries = Object.entries(metrics.yearly_pnl ?? {});

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 8 }} data-testid="full-analytics-grid">
      {/* 1. Risk & Ratios */}
      <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 5 }}>
        <strong style={{ fontSize: 11.5, borderBottom: "1px solid var(--border-subtle)", paddingBottom: 4 }}>
          Risk-Adjusted Ratios
        </strong>
        <div className="mono" style={{ fontSize: 11, display: "grid", gridTemplateColumns: "1fr auto", gap: "3px 8px" }}>
          <span className="muted">CAGR / Buy&amp;Hold</span>
          <span>{fmtSignedPct(metrics.cagr_pct)} / {fmtSignedPct(metrics.buy_and_hold_return_pct)}</span>
          <span className="muted">Sharpe / Sortino</span>
          <span>{metrics.sharpe.toFixed(2)} / {metrics.sortino.toFixed(2)}</span>
          <span className="muted">Calmar / Omega</span>
          <span>{metrics.calmar.toFixed(2)} / {metrics.omega.toFixed(2)}</span>
          <span className="muted">Ulcer / Max DD Days</span>
          <span>{metrics.ulcer_index.toFixed(2)} / {metrics.longest_dd_days.toFixed(0)}d</span>
          <span className="muted">VaR 95% / CVaR 95%</span>
          <span className="neg">{fmtSignedPct(metrics.var_95_pct)} / {fmtSignedPct(metrics.cvar_95_pct)}</span>
          <span className="muted">Skew / Kurtosis</span>
          <span>{metrics.skew.toFixed(2)} / {metrics.kurtosis.toFixed(2)}</span>
        </div>
      </div>

      {/* 2. Trade Edge & Splits */}
      <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 5 }}>
        <strong style={{ fontSize: 11.5, borderBottom: "1px solid var(--border-subtle)", paddingBottom: 4 }}>
          Edge Splits &amp; Streaks
        </strong>
        <div className="mono" style={{ fontSize: 11, display: "grid", gridTemplateColumns: "1fr auto", gap: "3px 8px" }}>
          <span className="muted">Ex-Top-5 Winners</span>
          <span className={metrics.ex_top5_pnl_usd >= 0 ? "pos" : "neg"}>{fmtSignedUsd(metrics.ex_top5_pnl_usd)}</span>
          <span className="muted">H1 Split / H2 Split</span>
          <span>{fmtSignedUsd(metrics.h1_pnl_usd, 0)} / {fmtSignedUsd(metrics.h2_pnl_usd, 0)}</span>
          <span className="muted">Avg Win / Avg Loss</span>
          <span>{fmtSignedUsd(metrics.avg_win_usd, 0)} / {fmtSignedUsd(-metrics.avg_loss_usd, 0)}</span>
          <span className="muted">Largest W / L</span>
          <span>{fmtSignedUsd(metrics.largest_win_usd, 0)} / {fmtSignedUsd(metrics.largest_loss_usd, 0)}</span>
          <span className="muted">Max Streak (W / L)</span>
          <span>{metrics.max_consecutive_wins}W / {metrics.max_consecutive_losses}L</span>
          <span className="muted">Avg / Med Hold</span>
          <span>{metrics.avg_holding_hours.toFixed(1)}h / {metrics.median_holding_hours.toFixed(1)}h</span>
        </div>
      </div>

      {/* 3. Side, Attribution & Costs */}
      <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 5 }}>
        <strong style={{ fontSize: 11.5, borderBottom: "1px solid var(--border-subtle)", paddingBottom: 4 }}>
          {isOptions ? "Greeks Attribution & Costs" : "Side Attribution & Costs"}
        </strong>
        <div className="mono" style={{ fontSize: 11, display: "grid", gridTemplateColumns: "1fr auto", gap: "3px 8px" }}>
          {isOptions ? (
            <>
              <span className="muted">Delta / Gamma P&amp;L</span>
              <span>{fmtSignedUsd(metrics.delta_pnl_usd, 0)} / {fmtSignedUsd(metrics.gamma_pnl_usd, 0)}</span>
              <span className="muted">Theta / Vega P&amp;L</span>
              <span>{fmtSignedUsd(metrics.theta_pnl_usd, 0)} / {fmtSignedUsd(metrics.vega_pnl_usd, 0)}</span>
              <span className="muted">Peak Margin / ROM</span>
              <span>${metrics.peak_margin_used_usd.toLocaleString("en-US", { maximumFractionDigits: 0 })} / {fmtSignedPct(metrics.return_on_margin_pct)}</span>
              <span className="muted">Calls / Puts P&amp;L</span>
              <span>{fmtSignedUsd(metrics.calls_pnl_usd, 0)} / {fmtSignedUsd(metrics.puts_pnl_usd, 0)}</span>
            </>
          ) : (
            <>
              <span className="muted">Long / Short P&amp;L</span>
              <span>{fmtSignedUsd(metrics.long_pnl_usd, 0)} / {fmtSignedUsd(metrics.short_pnl_usd, 0)}</span>
              <span className="muted">Exposure / Turnover</span>
              <span>{metrics.exposure_pct.toFixed(1)}% / ${(metrics.turnover_usd / 1000).toFixed(0)}k</span>
              <span className="muted">Funding / Slippage</span>
              <span>{fmtSignedUsd(metrics.total_funding_usd)} / {fmtSignedUsd(-metrics.total_slippage_usd)}</span>
              <span className="muted">Liquidations</span>
              <span>{metrics.liquidations_count}</span>
            </>
          )}
          <span className="muted">Total Fees / Drag</span>
          <span className="neg">{fmtSignedUsd(-metrics.total_fees_usd)} ({metrics.fee_drag_pct_gross.toFixed(1)}%)</span>
        </div>
      </div>

      {/* 4. Yearly & Loss-Cause Taxonomy */}
      <div className="tv-card" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        <strong style={{ fontSize: 11.5, borderBottom: "1px solid var(--border-subtle)", paddingBottom: 4 }}>
          Yearly P&amp;L &amp; Loss Causes
        </strong>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {yearlyEntries.map(([yr, pnl]) => (
            <span key={yr} className={`tv-pill mono ${pnl >= 0 ? "green" : "red"}`} style={{ fontSize: 10 }}>
              {yr}: {fmtSignedUsd(pnl, 0)}
            </span>
          ))}
        </div>
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {lossEntries.slice(0, 6).map(([cause, cnt]) => (
            <span key={cause} className={`tv-pill mono ${cause === "WINNER" ? "green" : "amber"}`} style={{ fontSize: 10 }}>
              {cause}: {cnt}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
