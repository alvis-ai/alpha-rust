// types.ts — 与 alpha-server 路由响应逐字段对齐（见 crates/alpha-server/src/routes_*.rs）

export type JobState = 'idle' | 'running' | 'done' | 'stopped' | 'error'

export interface HealthResp {
  ok: boolean
  name: string
  version: string
  vocab_version: string
}

export interface DataFile {
  filename: string
  symbol: string | null
  timeframe: string | null
  size: number
  warning?: string
}

export interface TrainingCurves {
  step: number[]
  best_score: number[]
  avg_reward: number[]
  avg_val: number[]
  ic_mean: number[]
  entropy: number[]
}

export interface TrainingStatus {
  state: JobState
  step: number
  end_step: number
  best_score: number | null
  data_file: string | null
  from_scratch: boolean
  resumed_from: number | null
  error: string | null
  curves: TrainingCurves
  log_tail: string[]
}

export interface StrategySummary {
  file: string
  symbol: string | null
  timeframe: string | null
  best_score: number | null
  train_steps: number | null
  formula_decoded: string | null
  vocab_version: string
  data_file: string | null
}

export interface BacktestStatus {
  state: JobState
  strategy_file: string | null
  data_file: string | null
  error: string | null
  has_report: boolean
  log_tail: string[]
}

export interface BacktestReport {
  symbol: string
  timeframe: string
  data_file: string
  formula_decoded: string
  bars: number
  periods_per_year: number
  cost_rate: number
  total_return: number
  annualized: number
  sharpe: number
  sortino: number
  /** null 表示 ∞（无亏损 bar） */
  profit_factor: number | null
  max_drawdown: number
  score: number
}

export interface EquityCurve {
  time: number[]
  equity: number[]
  /** 前 window 根为 null */
  rolling_sharpe: (number | null)[]
  window: number
}

export interface SourceInfo {
  id: string
  name: string
}

export interface RtStrategy {
  symbol: string
  timeframe: string | null
  best_score: number | null
  watching: boolean
}

export interface SignalCard {
  symbol: string
  source: string
  timeframe: string
  /** +1 看涨 / -1 看跌 / 0 观望 */
  direction: number
  direction_text: string
  confidence: number
  position: number
  factor_value: number
  close_time: number
  updated_at: number
}

export interface WatchState {
  symbol: string
  source: string
  timeframe: string
  card: SignalCard | null
  last_error: string | null
}

export interface FeishuConfig {
  webhook: string
  enabled: boolean
}

/** alpha-server ApiError 响应体 {error, kind} */
export interface ApiErrorBody {
  error: string
  kind: string
}
