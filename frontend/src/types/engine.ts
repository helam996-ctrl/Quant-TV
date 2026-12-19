export interface EngineTrade {
  trade_id: number;
  asset: string;
  instrument_class: string;
  side: string;
  qty: number;
  entry_time: string;
  exit_time: string;
  entry_price: number;
  exit_price: number;
  stop_price: number | null;
  tp_price: number | null;
  notional_usd: number;
  gross_pnl_usd: number;
  fee_usd: number;
  slippage_usd: number;
  funding_usd: number;
  borrow_usd: number;
  delivery_fee_usd: number;
  net_pnl_usd: number;
  return_pct: number;
  r_multiple: number | null;
  holding_hours: number;
  mae_pct: number;
  mfe_pct: number;
  delta_pnl_usd: number;
  gamma_pnl_usd: number;
  vega_pnl_usd: number;
  theta_pnl_usd: number;
  residual_pnl_usd: number;
  margin_used_usd: number;
  cap_hits: number;
  liquidated: boolean;
  exit_reason: string;
  entry_reason: string;
  loss_cause: string;
  equity_after_usd: number;
  legs?: Record<string, unknown>[];
  metadata?: Record<string, unknown>;
}

export interface EquityPoint {
  time: string;
  equity: number;
  drawdown_pct: number;
  buy_hold_equity: number | null;
  margin_used_usd: number;
}

export interface UnifiedMetrics {
  status: string;
  initial_capital: number;
  final_equity: number;
  net_profit_usd: number;
  net_profit_pct: number;
  cagr_pct: number;
  gross_profit_usd: number;
  gross_loss_usd: number;
  profit_factor: number;
  trades_count: number;
  win_count: number;
  loss_count: number;
  win_rate_pct: number;
  avg_win_usd: number;
  avg_loss_usd: number;
  payoff_ratio: number;
  expectancy_usd: number;
  expectancy_r: number | null;
  largest_win_usd: number;
  largest_loss_usd: number;
  max_consecutive_wins: number;
  max_consecutive_losses: number;
  avg_holding_hours: number;
  median_holding_hours: number;
  exposure_pct: number;
  turnover_usd: number;
  max_drawdown_usd: number;
  max_drawdown_pct: number;
  longest_dd_days: number;
  ulcer_index: number;
  sharpe: number;
  sortino: number;
  calmar: number;
  omega: number;
  var_95_pct: number;
  cvar_95_pct: number;
  skew: number;
  kurtosis: number;
  total_fees_usd: number;
  total_slippage_usd: number;
  total_funding_usd: number;
  total_borrow_usd: number;
  total_delivery_fees_usd: number;
  fee_drag_pct_gross: number;
  fee_cap_hits: number;
  long_pnl_usd: number;
  short_pnl_usd: number;
  calls_pnl_usd: number;
  puts_pnl_usd: number;
  ex_top5_pnl_usd: number;
  h1_pnl_usd: number;
  h2_pnl_usd: number;
  yearly_pnl: Record<string, number>;
  monthly_returns: Record<string, number>;
  buy_and_hold_return_pct: number;
  alpha_annual_pct: number;
  beta: number;
  delta_pnl_usd: number;
  gamma_pnl_usd: number;
  vega_pnl_usd: number;
  theta_pnl_usd: number;
  residual_pnl_usd: number;
  avg_margin_used_usd: number;
  peak_margin_used_usd: number;
  return_on_margin_pct: number;
  liquidations_count: number;
  noise_flag: boolean;
  loss_cause_breakdown: Record<string, number>;
}

export interface EngineRunResult {
  run_id: string | null;
  strategy_id: string;
  asset: string;
  timeframe: string;
  instrument_class: string;
  cost_mode: string;
  status: string;
  error_message: string | null;
  metrics: UnifiedMetrics;
  trades: EngineTrade[];
  equity_curve: EquityPoint[];
  plot_series: Record<string, { time: string; value: number; pane: string; color: string }[]>;
  warnings: string[];
}

export interface CandleBar {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface WatchlistItem {
  symbol: string;
  trades_count: number;
  slippage_bps: number;
  profit_factor: number;
  net_profit_usd: number;
  max_drawdown_pct: number;
}

export interface PerfSummaryRow {
  metric: string;
  all_trades: string;
  long_trades: string;
  short_trades: string;
  kind: string;
}
