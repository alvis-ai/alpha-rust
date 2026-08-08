// api.ts — 轻量类型化 API 客户端（Taro.request 封装）
// 生产：与 alpha-server 同源；开发：config/dev.ts 已配 /api → 127.0.0.1:8765 代理。

import Taro from '@tarojs/taro'
import type {
  ApiErrorBody,
  BacktestReport,
  BacktestStatus,
  DataFile,
  EquityCurve,
  FeishuConfig,
  HealthResp,
  RtStrategy,
  SourceInfo,
  StrategySummary,
  TrainingStatus,
  WatchState
} from './types'

// 同源部署：生产由 alpha-server 托管 dist，开发走 devServer /api 代理，均为空 base。
// 不引用 process.env（webpack5 不再注入 process，裸引用会导致 H5 运行时崩溃）。
const BASE = ''

export class ApiError extends Error {
  status: number
  kind: string

  constructor(status: number, kind: string, message: string) {
    super(message)
    this.status = status
    this.kind = kind
  }
}

type Method = 'GET' | 'POST' | 'PUT'

async function request<T>(method: Method, url: string, data?: unknown): Promise<T> {
  let resp
  try {
    resp = await Taro.request({
      url: `${BASE}${url}`,
      method,
      data: data as any,
      header: { 'content-type': 'application/json' },
      timeout: 30000
    })
  } catch (e: any) {
    throw new ApiError(0, 'network', `网络错误：${e?.errMsg || e?.message || e}`)
  }
  if (resp.statusCode >= 400) {
    const body = resp.data as Partial<ApiErrorBody> | undefined
    throw new ApiError(
      resp.statusCode,
      body?.kind || 'error',
      body?.error || `HTTP ${resp.statusCode}`
    )
  }
  return resp.data as T
}

export const api = {
  health: () => request<HealthResp>('GET', '/api/health'),

  dataFiles: () => request<{ files: DataFile[] }>('GET', '/api/data-files'),

  trainingStart: (data_file: string, from_scratch: boolean) =>
    request<{ ok: boolean; state: string; end_step: number }>('POST', '/api/training/start', {
      data_file,
      from_scratch
    }),
  trainingStop: () => request<{ ok: boolean }>('POST', '/api/training/stop', {}),
  trainingStatus: () => request<TrainingStatus>('GET', '/api/training/status'),

  strategies: () => request<{ strategies: StrategySummary[] }>('GET', '/api/strategies'),
  /** 策略导出下载地址（浏览器直接打开即下载） */
  strategyExportUrl: (symbol: string) => `${BASE}/api/strategies/${encodeURIComponent(symbol)}/export`,

  backtestStart: (
    strategy_file: string,
    data_file: string | undefined,
    commission_pct: number,
    slippage_pct: number
  ) =>
    request<{ ok: boolean; state: string }>('POST', '/api/backtest/start', {
      strategy_file,
      data_file,
      commission_pct,
      slippage_pct
    }),
  backtestStatus: () => request<BacktestStatus>('GET', '/api/backtest/status'),
  backtestReport: () => request<BacktestReport>('GET', '/api/backtest/report'),
  backtestEquity: () => request<EquityCurve>('GET', '/api/backtest/equity'),

  rtSources: () => request<{ sources: SourceInfo[] }>('GET', '/api/realtime/sources'),
  rtStrategies: () => request<{ strategies: RtStrategy[] }>('GET', '/api/realtime/strategies'),
  rtWatch: (symbol: string, source: string) =>
    request<{ ok: boolean; watching: string }>('POST', '/api/realtime/watch', { symbol, source }),
  rtUnwatch: (symbol: string) =>
    request<{ ok: boolean; unwatched: string }>('POST', '/api/realtime/unwatch', { symbol }),
  rtStatus: () => request<{ watches: WatchState[] }>('GET', '/api/realtime/status'),

  feishuGet: () => request<FeishuConfig>('GET', '/api/realtime/feishu'),
  feishuPut: (cfg: Partial<FeishuConfig>) =>
    request<FeishuConfig>('PUT', '/api/realtime/feishu', cfg),
  feishuTest: () => request<{ ok: boolean; response: unknown }>('POST', '/api/realtime/feishu/test', {})
}

/** 错误消息提取（供页面提示） */
export function errMsg(e: unknown): string {
  if (e instanceof ApiError) return e.message
  if (e instanceof Error) return e.message
  return String(e)
}
