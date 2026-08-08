// pages/train — 01 模型训练（对应原版 page-train）
//
// 数据文件选择（GET /api/data-files）、开始/重新训练/停止/导出策略、
// 训练曲线（最优分数 + 验证分数，1s 轮询 /api/training/status）、日志尾、已保存策略表。

import { useCallback, useEffect, useState } from 'react'
import { View, Text } from '@tarojs/components'
import { api, errMsg } from '../../api'
import type { DataFile, StrategySummary, TrainingStatus } from '../../types'
import { Header } from '../../components/Header'
import { Stepper } from '../../components/Stepper'
import { Panel } from '../../components/Panel'
import { LineChart } from '../../components/LineChart'

const POLL_MS = 1000

export default function TrainPage() {
  const [files, setFiles] = useState<DataFile[]>([])
  const [selected, setSelected] = useState<string>('')
  const [pickerOpen, setPickerOpen] = useState(false)
  const [status, setStatus] = useState<TrainingStatus | null>(null)
  const [strategies, setStrategies] = useState<StrategySummary[]>([])
  const [error, setError] = useState('')

  const running = status?.state === 'running'

  const refreshFiles = useCallback(async () => {
    try {
      const r = await api.dataFiles()
      setFiles(r.files.filter((f) => f.symbol))
    } catch (e) {
      setError(errMsg(e))
    }
  }, [])

  const refreshStrategies = useCallback(async () => {
    try {
      const r = await api.strategies()
      setStrategies(r.strategies)
    } catch {
      /* 列表为空亦可 */
    }
  }, [])

  const refreshStatus = useCallback(async () => {
    try {
      const st = await api.trainingStatus()
      setStatus(st)
      return st
    } catch (e) {
      setError(errMsg(e))
      return null
    }
  }, [])

  // 首屏加载
  useEffect(() => {
    refreshFiles()
    refreshStrategies()
    refreshStatus()
  }, [refreshFiles, refreshStrategies, refreshStatus])

  // 运行中 1s 轮询；结束后补拉一次文件与策略
  useEffect(() => {
    if (!running) return
    const timer = setInterval(async () => {
      const st = await refreshStatus()
      if (st && st.state !== 'running') {
        refreshFiles()
        refreshStrategies()
      }
    }, POLL_MS)
    return () => clearInterval(timer)
  }, [running, refreshStatus, refreshFiles, refreshStrategies])

  const selectedFile = files.find((f) => f.filename === selected)
  const selectedSymbol = selectedFile?.symbol || null

  // 最优公式：取当前品种已保存策略（服务端 status 不含公式文本）
  const bestStrategy =
    strategies.find((s) => s.symbol && s.symbol === selectedSymbol) || strategies[0]

  const start = async (fromScratch: boolean) => {
    if (!selected) return
    setError('')
    try {
      await api.trainingStart(selected, fromScratch)
      await refreshStatus()
    } catch (e) {
      setError(errMsg(e))
    }
  }

  const stop = async () => {
    setError('')
    try {
      await api.trainingStop()
      await refreshStatus()
    } catch (e) {
      setError(errMsg(e))
    }
  }

  const exportStrategy = () => {
    const symbol = selectedSymbol || bestStrategy?.symbol
    if (!symbol) return
    if (typeof document !== 'undefined') {
      const a = document.createElement('a')
      a.href = api.strategyExportUrl(symbol)
      a.download = `best_${symbol}.json`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
    }
  }

  const curves = status?.curves
  const stepLabels = curves?.step.map((s) => `#${s}`)

  return (
    <View className='app'>
      <Header
        state={status?.state || 'idle'}
        meta={status?.data_file ? `数据 ${status.data_file}` : '—'}
      />
      <Stepper active='train' />

      {error && (
        <View className='banner'>
          <Text>{error}</Text>
          <Text className='banner-close' onClick={() => setError('')}>✕</Text>
        </View>
      )}

      {/* 启动训练 */}
      <Panel className='launch-panel'>
        <Text className='h2'>启动训练</Text>
        <View className='launch-row launch-row-main'>
          <View className='btn btn-secondary' onClick={() => setPickerOpen(!pickerOpen)}>
            选择数据文件
          </View>
          <View className='data-file-card'>
            {selectedFile ? (
              <View>
                <View className='data-file-name'>{selectedFile.filename}</View>
                <View className='data-file-meta'>
                  {selectedFile.symbol} · {selectedFile.timeframe} · {(selectedFile.size / 1024 / 1024).toFixed(2)} MB
                </View>
              </View>
            ) : (
              <View className='data-file-empty'>尚未选择数据文件</View>
            )}
          </View>
        </View>
        {pickerOpen && (
          <View className='picker-list'>
            {files.length === 0 && (
              <View className='picker-item'>
                <Text className='picker-meta'>数据目录下没有可用文件（{'{品种}_{周期}'}.parquet/.csv）</Text>
              </View>
            )}
            {files.map((f) => (
              <View
                key={f.filename}
                className='picker-item'
                onClick={() => {
                  setSelected(f.filename)
                  setPickerOpen(false)
                }}
              >
                <Text>{f.filename}</Text>
                <Text className='picker-meta'>{f.symbol} · {f.timeframe}</Text>
              </View>
            ))}
          </View>
        )}
        <View className='launch-actions'>
          <View
            className={`btn btn-primary ${!selected || running ? 'btn-disabled' : ''}`}
            onClick={() => selected && !running && start(false)}
          >
            开始训练
          </View>
          <View
            className={`btn btn-secondary ${!selected || running ? 'btn-disabled' : ''}`}
            onClick={() => selected && !running && start(true)}
          >
            重新训练
          </View>
          <View
            className={`btn btn-danger ${!running ? 'btn-disabled' : ''}`}
            onClick={() => running && stop()}
          >
            停止
          </View>
          <View className='action-sep' />
          <View
            className={`btn btn-secondary ${!selectedSymbol && !bestStrategy ? 'btn-disabled' : ''}`}
            onClick={exportStrategy}
          >
            导出策略
          </View>
        </View>
        <Text className='field-hint'>
          只用本地 Parquet/CSV。命名：{'{品种}_{周期}'}.parquet，如 XAUUSD_H1.parquet / 002008_60min.parquet（60min/1h 等同 H1）。
          「开始训练」从检查点续训；「重新训练」清除检查点从头再搜（保留已有更优策略）。
        </Text>
      </Panel>

      <View className='split'>
        {/* 训练曲线 */}
        <Panel className='chart-panel'>
          <View className='panel-head'>
            <Text className='h2'>训练曲线</Text>
            <Text className='hint'>
              {running
                ? `第 ${status?.step ?? 0} / ${status?.end_step ?? 0} 步`
                : status?.state === 'done'
                  ? `已完成 ${status.end_step} 步`
                  : '选择文件并开始训练后显示'}
            </Text>
          </View>
          <View className='chart-wrap'>
            {curves && curves.step.length > 0 ? (
              <LineChart
                height={280}
                xLabels={stepLabels}
                series={[
                  { name: '最优分数', color: '#34d399', points: curves.best_score },
                  { name: '验证分数', color: '#60a5fa', points: curves.avg_val }
                ]}
              />
            ) : (
              <View className='chart-empty'>暂无训练数据</View>
            )}
          </View>
          <View className='chart-legend'>
            <View className='chart-legend-item'>
              <Text className='chart-legend-swatch' style={{ background: '#34d399' }} />
              最优分数
            </View>
            <View className='chart-legend-item'>
              <Text className='chart-legend-swatch' style={{ background: '#60a5fa' }} />
              验证分数
            </View>
          </View>
          <details className='chart-metrics-help' open>
            <summary>指标说明</summary>
            <ul className='metrics-list'>
              <li>
                <span className='metric-swatch' style={{ ['--swatch' as any]: '#34d399' }} />
                <div>
                  <strong>最优分数</strong>
                  <p>到目前为止找到的最好因子公式得分，越高表示回测表现越好，曲线阶梯上升说明发现了更优公式。</p>
                </div>
              </li>
              <li>
                <span className='metric-swatch' style={{ ['--swatch' as any]: '#60a5fa' }} />
                <div>
                  <strong>验证分数</strong>
                  <p>当前这一步在验证集上的平均得分，反映近期一批公式的整体质量，会有起伏属正常。</p>
                </div>
              </li>
            </ul>
          </details>
          <View className='formula-box'>
            <Text className='formula-label'>最优公式</Text>
            <code>{bestStrategy?.formula_decoded || '—'}</code>
          </View>
        </Panel>

        {/* 训练日志 */}
        <Panel className='log-panel'>
          <View className='panel-head'>
            <Text className='h2'>训练日志</Text>
            <Text className='hint'>
              {status?.best_score != null ? `最优 ${status.best_score.toFixed(3)}` : '—'}
            </Text>
          </View>
          <pre className='log-view'>
            {status && status.log_tail.length > 0 ? status.log_tail.join('\n') : '等待任务…'}
          </pre>
        </Panel>
      </View>

      {/* 训练说明 */}
      <Panel className='howto-panel'>
        <details className='chart-metrics-help bt-howto' open>
          <summary>训练说明：并行？最优分数 / 验证分数是什么？</summary>
          <ol className='bt-howto-list'>
            <li>
              <strong>单品种单周期就已经把 CPU 吃满了</strong>
              <p>挖因子这一步计算很重：特征、公式搜索、回测验证会把机器算力用到接近满载。这时再并行开第二个品种或另一个周期，大家只是在抢同一批 CPU，谁也跑不快。</p>
            </li>
            <li>
              <strong>并行并不等于整体更快</strong>
              <p>两路一起跑，往往各自都变慢，总完工时间通常不比「先训完一个再训下一个」更短，有时还更拖。所以默认一次只训一路，把算力集中用在当前任务上更划算。</p>
            </li>
            <li>
              <strong>只盯一个品种，更好观察训练情况</strong>
              <p>曲线、日志、最优公式都只对应这一组数据，涨没涨分一眼能看清。多品种并行时页面和日志会搅在一起，反而不容易判断「这个品种还值不值得继续挖」。</p>
            </li>
            <li>
              <strong>最优分数是什么</strong>
              <p>到目前为止挖到的<strong>最好那条公式</strong>的得分。它一般只升不降：一旦发现更好的公式，这个数就会抬一截；长时间不动，说明这段时间还没挖到更强的。</p>
            </li>
            <li>
              <strong>验证分数是什么</strong>
              <p>当前这一步在<strong>验证集</strong>上算出来的平均表现，反映「最近这批公式整体好不好」。它会上下波动很正常；更值得看的是整体有没有慢慢抬高，而不是盯着单次跳动。</p>
            </li>
            <li>
              <strong>为什么验证曲线会一截一截地掉下去再爬起来？</strong>
              <p>图上的验证分数不是「当前最优那一条」的得分，而是<strong>这一步随机抽出来的一整批公式的平均分</strong>。挖着挖着，模型会越来越爱重复同一类公式（探索变少），系统就会主动「搅一搅」——加大随机、换一批新配方继续搜。刚搅完时，新配方里好坏掺半，平均值会突然掉一截；随后又慢慢学到更好的组合，曲线再往上爬。所以会看到锯齿状起伏。</p>
              <p>绿色的最优分数只记「历史最好的那一次」，所以不会跟着掉下去，只会阶梯往上抬。锯齿本身多半是在重新探索，不等于训练坏了。</p>
            </li>
            <li>
              <strong>重新训练有机会找出更好的量化因子</strong>
              <p>「开始训练」会接着上次的检查点继续挖；「重新训练」会清掉检查点，从零换一条随机路径再搜一遍。因为搜索带随机性，有时能挖到比现在更高的分数。</p>
              <p>已有的最优策略会当作分数下限留着——只有找到更好的才会覆盖，不会一开局就被弱公式冲掉。代价是要再花一整轮算力，适合本轮训完或最优分数长期不动时再用。</p>
            </li>
          </ol>
        </details>
      </Panel>

      {/* 已保存策略 */}
      <Panel className='strategies-panel'>
        <Text className='h2'>已保存策略</Text>
        <View className='table-wrap'>
          <table>
            <thead>
              <tr>
                <th>品种</th>
                <th>周期</th>
                <th>分数</th>
                <th>公式</th>
              </tr>
            </thead>
            <tbody>
              {strategies.length === 0 && (
                <tr className='empty-row'>
                  <td colSpan={4}>暂无已保存策略</td>
                </tr>
              )}
              {strategies.map((s) => (
                <tr key={s.file}>
                  <td>{s.symbol || '—'}</td>
                  <td>{s.timeframe || '—'}</td>
                  <td>{s.best_score != null ? s.best_score.toFixed(3) : '—'}</td>
                  <td className='mono-formula'>{s.formula_decoded || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </View>
      </Panel>
    </View>
  )
}
