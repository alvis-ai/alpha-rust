// pages/backtest — 02 策略回测（对应原版 page-backtest）
//
// 策略选择（GET /api/strategies）、手续费/滑点、开始回测（POST /api/backtest/start）、
// 1s 轮询 /api/backtest/status → 完成后拉取 /api/backtest/report + /api/backtest/equity。

import { useCallback, useEffect, useState } from 'react'
import { View, Text } from '@tarojs/components'
import { api, errMsg } from '../../api'
import type { BacktestReport, BacktestStatus, EquityCurve, StrategySummary } from '../../types'
import { fmtTime, pct, signClass } from '../../format'
import { Header } from '../../components/Header'
import { Stepper } from '../../components/Stepper'
import { Panel } from '../../components/Panel'
import { LineChart } from '../../components/LineChart'

const POLL_MS = 1000

interface Metric {
  label: string
  value: string
  cls: string
  sub?: string
}

export default function BacktestPage() {
  const [strategies, setStrategies] = useState<StrategySummary[]>([])
  const [selected, setSelected] = useState<string>('') // strategy file
  const [pickerOpen, setPickerOpen] = useState(false)
  const [commission, setCommission] = useState('0.02')
  const [slippage, setSlippage] = useState('0.01')
  const [status, setStatus] = useState<BacktestStatus | null>(null)
  const [report, setReport] = useState<BacktestReport | null>(null)
  const [equity, setEquity] = useState<EquityCurve | null>(null)
  const [error, setError] = useState('')

  const running = status?.state === 'running'

  const refreshStrategies = useCallback(async () => {
    try {
      const r = await api.strategies()
      setStrategies(r.strategies)
    } catch (e) {
      setError(errMsg(e))
    }
  }, [])

  const refreshReport = useCallback(async () => {
    try {
      const [r, e] = await Promise.all([api.backtestReport(), api.backtestEquity()])
      setReport(r)
      setEquity(e)
    } catch {
      /* 尚无报告 */
    }
  }, [])

  const refreshStatus = useCallback(async () => {
    try {
      const st = await api.backtestStatus()
      setStatus(st)
      return st
    } catch (e) {
      setError(errMsg(e))
      return null
    }
  }, [])

  useEffect(() => {
    refreshStrategies()
    refreshStatus().then((st) => {
      if (st?.has_report) refreshReport()
    })
  }, [refreshStrategies, refreshStatus, refreshReport])

  // 运行中 1s 轮询；完成 → 拉报告与资金曲线
  useEffect(() => {
    if (!running) return
    const timer = setInterval(async () => {
      const st = await refreshStatus()
      if (st && st.state === 'done') {
        await refreshReport()
      }
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [running, refreshStatus, refreshReport])

  const selectedStrategy = strategies.find((s) => s.file === selected)

  const start = async () => {
    if (!selected || running) return
    setError('')
    try {
      await api.backtestStart(
        selected,
        undefined, // 优先读策略内 data_file
        parseFloat(commission) || 0,
        parseFloat(slippage) || 0
      )
      setReport(null)
      setEquity(null)
      await refreshStatus()
    } catch (e) {
      setError(errMsg(e))
    }
  }

  const costSum = ((parseFloat(commission) || 0) + (parseFloat(slippage) || 0)).toFixed(2)

  const metrics: Metric[] = report
    ? [
        { label: '总收益', value: pct(report.total_return), cls: signClass(report.total_return), sub: `${report.bars} bars` },
        { label: '年化收益', value: pct(report.annualized), cls: signClass(report.annualized), sub: `${report.periods_per_year} bar/年` },
        { label: '夏普比率', value: report.sharpe.toFixed(3), cls: signClass(report.sharpe) },
        { label: '索提诺', value: report.sortino.toFixed(3), cls: signClass(report.sortino) },
        {
          label: '盈亏比',
          value: report.profit_factor == null ? '∞' : report.profit_factor.toFixed(3),
          cls: report.profit_factor == null || report.profit_factor >= 1 ? 'pos' : 'neg',
          sub: report.profit_factor == null ? '无亏损 bar' : undefined
        },
        { label: '最大回撤', value: pct(-report.max_drawdown), cls: 'neg' }
      ]
    : []

  const equityLabels = equity?.time.map((t) => fmtTime(t))

  return (
    <View className='app'>
      <Header state={status?.state || 'idle'} meta={status?.strategy_file ? `策略 ${status.strategy_file}` : '—'} />
      <Stepper active='backtest' />

      {error && (
        <View className='banner'>
          <Text>{error}</Text>
          <Text className='banner-close' onClick={() => setError('')}>✕</Text>
        </View>
      )}

      {/* 启动回测 */}
      <Panel className='launch-panel'>
        <Text className='h2'>启动回测</Text>
        <View className='launch-row launch-row-main'>
          <View className='btn btn-secondary' onClick={() => setPickerOpen(!pickerOpen)}>
            选择策略
          </View>
          <View className='data-file-card'>
            {selectedStrategy ? (
              <View>
                <View className='data-file-name'>{selectedStrategy.file}</View>
                <View className='data-file-meta'>
                  {selectedStrategy.symbol} · {selectedStrategy.timeframe} · 分数 {selectedStrategy.best_score?.toFixed(3) ?? '—'}
                </View>
              </View>
            ) : (
              <View className='data-file-empty'>尚未选择策略文件</View>
            )}
          </View>
          <View className='launch-actions'>
            <View
              className={`btn btn-primary ${!selected || running ? 'btn-disabled' : ''}`}
              onClick={start}
            >
              开始回测
            </View>
          </View>
        </View>
        {pickerOpen && (
          <View className='picker-list'>
            {strategies.length === 0 && (
              <View className='picker-item'>
                <Text className='picker-meta'>暂无已保存策略（先在训练页完成训练）</Text>
              </View>
            )}
            {strategies.map((s) => (
              <View
                key={s.file}
                className='picker-item'
                onClick={() => {
                  setSelected(s.file)
                  setPickerOpen(false)
                }}
              >
                <Text>{s.file}</Text>
                <Text className='picker-meta'>{s.symbol} · {s.timeframe}</Text>
              </View>
            ))}
          </View>
        )}
        <View className='launch-row bt-cost-row'>
          <label className='bt-cost-field'>
            <span>手续费（单边 %）</span>
            <input
              className='input'
              type='number'
              min={0}
              max={5}
              step={0.01}
              value={commission}
              onChange={(e) => setCommission(e.target.value)}
            />
          </label>
          <label className='bt-cost-field'>
            <span>滑点（单边 %）</span>
            <input
              className='input'
              type='number'
              min={0}
              max={5}
              step={0.01}
              value={slippage}
              onChange={(e) => setSlippage(e.target.value)}
            />
          </label>
          <Text className='bt-cost-sum'>合计单边成本 {costSum}%</Text>
        </View>
        <Text className='field-hint'>
          回测优先读策略内 data_file；没有则回退训练页同品种文件。单边手续费/滑点开平仓各扣一次。
        </Text>
      </Panel>

      {/* 回测绩效 */}
      <Panel className='bt-summary-panel'>
        <View className='panel-head'>
          <Text className='h2'>回测绩效</Text>
          <Text className='hint'>
            {running ? '回测运行中…' : report ? `${report.symbol} · ${report.timeframe}` : '尚未运行回测'}
          </Text>
        </View>
        {metrics.length > 0 ? (
          <View className='metric-grid'>
            {metrics.map((m) => (
              <View key={m.label} className='metric-card'>
                <View className='metric-label'>{m.label}</View>
                <View className={`metric-value ${m.cls}`}>{m.value}</View>
                {m.sub && <View className='metric-sub'>{m.sub}</View>}
              </View>
            ))}
          </View>
        ) : (
          <View className='metric-empty'>运行回测后显示收益、夏普、盈亏比等指标</View>
        )}
      </Panel>

      <View className='split'>
        {/* 绩效明细 */}
        <Panel className='bt-table-panel'>
          <View className='panel-head'>
            <Text className='h2'>绩效明细</Text>
            <Text className='hint'>{report ? `成本 ${(report.cost_rate * 100).toFixed(2)}%` : '—'}</Text>
          </View>
          <View className='table-wrap'>
            <table className='bt-table'>
              <thead>
                <tr>
                  <th>品种</th>
                  <th>收益</th>
                  <th>Sharpe</th>
                  <th>Sortino</th>
                  <th>盈亏比</th>
                  <th>交易数</th>
                  <th>胜率</th>
                </tr>
              </thead>
              <tbody>
                {!report && (
                  <tr className='empty-row'>
                    <td colSpan={7}>暂无回测结果</td>
                  </tr>
                )}
                {report && (
                  <tr>
                    <td>{report.symbol}</td>
                    <td className={signClass(report.total_return)}>{pct(report.total_return)}</td>
                    <td>{report.sharpe.toFixed(3)}</td>
                    <td>{report.sortino.toFixed(3)}</td>
                    <td>{report.profit_factor == null ? '∞' : report.profit_factor.toFixed(3)}</td>
                    <td>—</td>
                    <td>—</td>
                  </tr>
                )}
              </tbody>
            </table>
          </View>
        </Panel>

        {/* 回测日志 */}
        <Panel className='log-panel'>
          <View className='panel-head'>
            <Text className='h2'>回测日志</Text>
            <Text className='hint'>{status?.state || '—'}</Text>
          </View>
          <pre className='log-view'>
            {status && status.log_tail.length > 0 ? status.log_tail.join('\n') : '等待任务…'}
          </pre>
        </Panel>
      </View>

      {/* 资金曲线 */}
      <Panel className='bt-charts-panel'>
        <View className='panel-head'>
          <Text className='h2'>资金曲线</Text>
          <Text className='hint'>{equity ? `${equity.equity.length} 点` : '回测完成后展示资金曲线'}</Text>
        </View>
        {equity && equity.equity.length > 0 ? (
          <View>
            <View className='equity-block'>
              <View className='equity-axis-label'>净值（exp 复利）</View>
              <LineChart
                height={260}
                area
                xLabels={equityLabels}
                series={[{ name: '净值', color: '#34d399', points: equity.equity }]}
                yFormat={(v) => v.toFixed(3)}
              />
            </View>
            <View className='equity-block'>
              <View className='equity-axis-label'>滚动夏普 · Rolling Sharpe（窗口 {equity.window}）</View>
              <LineChart
                height={180}
                xLabels={equityLabels}
                series={[{ name: '滚动夏普', color: '#60a5fa', points: equity.rolling_sharpe }]}
                yFormat={(v) => v.toFixed(1)}
              />
            </View>
          </View>
        ) : (
          <View className='metric-empty'>回测完成后展示资金曲线</View>
        )}

        <details className='chart-metrics-help bt-howto' open>
          <summary>回测是怎么算的？（一看就懂）</summary>
          <ol className='bt-howto-list'>
            <li>
              <strong>先拿历史行情“假装交易”</strong>
              <p>回测不会真的下单。它把过去很多天的价格拿出来，按策略规则一步步走一遍，看看如果当时真做了，钱会变多还是变少。</p>
            </li>
            <li>
              <strong>因子先打一个“信号分”</strong>
              <p>策略公式会给每一根 K 线打分：正分偏向看涨，负分偏向看跌，靠近 0 就先别乱动。</p>
              <p>分数的绝对值越大，信号就越明确。比如 +3 比 +0.2 更坚决地看涨，-3 比 -0.2 更坚决地看跌。</p>
            </li>
            <li>
              <strong>信号分越大，仓位就越大</strong>
              <p>仓位不是只有“全仓 / 空仓”两档，而是用 <code>tanh(信号分)</code> 压到大约 -1 到 +1 之间。</p>
              <ul>
                <li>正分越大 → 做多越多（最多接近满仓 +1）</li>
                <li>负分越小 → 做空越多（最多接近满仓 -1）</li>
                <li>分数很弱 → 仓位接近 0（几乎不持仓）</li>
              </ul>
              <p>可以把它想成：信心越大，下注越多；但再大也不会超过“一整份仓位”。</p>
            </li>
            <li>
              <strong>赚亏怎么算</strong>
              <p>这一步大概赚多少 ≈ 仓位 × 价格涨跌。仓位大，涨了赚得多，跌了也亏得多。换仓时还会扣掉你设的手续费和滑点。</p>
            </li>
            <li>
              <strong>上面那些图在说什么</strong>
              <ul>
                <li>资金曲线：把每一步赚亏累加起来，看账户是往上爬还是往下掉。</li>
                <li>滚动夏普：看最近一段时间“赚得稳不稳”，越高通常越好。</li>
              </ul>
            </li>
          </ol>
        </details>
      </Panel>
    </View>
  )
}
