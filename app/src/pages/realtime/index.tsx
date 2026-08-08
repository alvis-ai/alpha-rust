// pages/realtime — 03 实时分析（对应原版 page-realtime）
//
// 数据源 + 因子来源（策略）选择 → POST /api/realtime/watch；
// 信号雷达卡片轮询 /api/realtime/status（6s）；
// 飞书转折提醒设置（GET/PUT /api/realtime/feishu + 发送测试）。

import { useCallback, useEffect, useState } from 'react'
import { View, Text } from '@tarojs/components'
import { api, errMsg } from '../../api'
import type { FeishuConfig, RtStrategy, SourceInfo, WatchState } from '../../types'
import { confidenceText, fmtTimeFull } from '../../format'
import { Header } from '../../components/Header'
import { Stepper } from '../../components/Stepper'
import { Panel } from '../../components/Panel'

const POLL_MS = 6000

/** 把握度半环（SVG，stroke-dasharray 表示填充比例） */
function ConfidenceRing({ confidence, direction }: { confidence: number; direction: number }) {
  const r = 34
  const c = 2 * Math.PI * r
  const filled = c * Math.min(Math.max(confidence, 0), 1)
  const color = direction > 0 ? '#34d399' : direction < 0 ? '#ef6461' : '#8a93a3'
  return (
    <svg className='rt-ring' width='84' height='84' viewBox='0 0 84 84'>
      <circle className='rt-ring-bg' cx='42' cy='42' r={r} fill='none' strokeWidth='7' />
      <circle
        cx='42'
        cy='42'
        r={r}
        fill='none'
        stroke={color}
        strokeWidth='7'
        strokeLinecap='round'
        strokeDasharray={`${filled.toFixed(1)} ${c.toFixed(1)}`}
        transform='rotate(-90 42 42)'
      />
      <text x='42' y='47' textAnchor='middle' fill={color} fontSize='17' fontWeight='700'>
        {`${Math.round(confidence * 100)}%`}
      </text>
    </svg>
  )
}

export default function RealtimePage() {
  const [sources, setSources] = useState<SourceInfo[]>([])
  const [strategies, setStrategies] = useState<RtStrategy[]>([])
  const [watches, setWatches] = useState<WatchState[]>([])
  const [source, setSource] = useState('')
  const [symbol, setSymbol] = useState('')
  const [feishu, setFeishu] = useState<FeishuConfig>({ webhook: '', enabled: false })
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [testing, setTesting] = useState(false)

  const refreshSources = useCallback(async () => {
    try {
      const r = await api.rtSources()
      setSources(r.sources)
      if (r.sources.length > 0) setSource((cur) => cur || r.sources[0].id)
    } catch (e) {
      setError(errMsg(e))
    }
  }, [])

  const refreshStrategies = useCallback(async () => {
    try {
      const r = await api.rtStrategies()
      setStrategies(r.strategies)
    } catch {
      /* 忽略 */
    }
  }, [])

  const refreshStatus = useCallback(async () => {
    try {
      const r = await api.rtStatus()
      setWatches(r.watches)
    } catch (e) {
      setError(errMsg(e))
    }
  }, [])

  const refreshFeishu = useCallback(async () => {
    try {
      setFeishu(await api.feishuGet())
    } catch {
      /* 忽略 */
    }
  }, [])

  useEffect(() => {
    refreshSources()
    refreshStrategies()
    refreshStatus()
    refreshFeishu()
  }, [refreshSources, refreshStrategies, refreshStatus, refreshFeishu])

  // 信号雷达轮询（6s），卸载自动停止
  useEffect(() => {
    const timer = setInterval(refreshStatus, POLL_MS)
    return () => clearInterval(timer)
  }, [refreshStatus])

  const watch = async () => {
    if (!symbol || !source) return
    setError('')
    setNotice('')
    try {
      await api.rtWatch(symbol, source)
      setNotice(`已加入监控：${symbol}`)
      await refreshStatus()
      await refreshStrategies()
    } catch (e) {
      setError(errMsg(e))
    }
  }

  const unwatch = async (sym: string) => {
    setError('')
    try {
      await api.rtUnwatch(sym)
      await refreshStatus()
      await refreshStrategies()
    } catch (e) {
      setError(errMsg(e))
    }
  }

  const saveFeishu = async () => {
    setError('')
    setNotice('')
    try {
      const r = await api.feishuPut(feishu)
      setFeishu(r)
      setNotice('飞书设置已保存')
    } catch (e) {
      setError(errMsg(e))
    }
  }

  const testFeishu = async () => {
    setError('')
    setNotice('')
    setTesting(true)
    try {
      await api.feishuTest()
      setNotice('测试消息已发送到飞书')
    } catch (e) {
      setError(errMsg(e))
    } finally {
      setTesting(false)
    }
  }

  const picked = strategies.find((s) => s.symbol === symbol)

  return (
    <View className='app'>
      <Header state='idle' meta={`监控 ${watches.length} 项`} />
      <Stepper active='realtime' />

      {error && (
        <View className='banner'>
          <Text>{error}</Text>
          <Text className='banner-close' onClick={() => setError('')}>✕</Text>
        </View>
      )}
      {notice && (
        <View className='banner banner-ok'>
          <Text>{notice}</Text>
          <Text className='banner-close' onClick={() => setNotice('')}>✕</Text>
        </View>
      )}

      {/* 添加监控 */}
      <Panel className='launch-panel'>
        <Text className='h2'>添加监控</Text>
        <View className='rt-form'>
          <label className='rt-field'>
            <span>数据源</span>
            <select className='select' value={source} onChange={(e) => setSource(e.target.value)}>
              {sources.length === 0 && <option value=''>加载中…</option>}
              {sources.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))}
            </select>
          </label>
          <label className='rt-field rt-field-wide'>
            <span>因子来源（策略）</span>
            <select className='select' value={symbol} onChange={(e) => setSymbol(e.target.value)}>
              <option value=''>请选择已保存策略…</option>
              {strategies.map((s) => (
                <option key={s.symbol} value={s.symbol}>
                  {s.symbol} · {s.timeframe || '—'} · 分数 {s.best_score?.toFixed(3) ?? '—'}
                  {s.watching ? '（监控中）' : ''}
                </option>
              ))}
            </select>
          </label>
          <View className='rt-actions'>
            <View
              className={`btn btn-primary ${!symbol || !source ? 'btn-disabled' : ''}`}
              onClick={() => symbol && source && watch()}
            >
              加入监控
            </View>
          </View>
        </View>
        <View className='rt-form-foot'>
          <Text className='rt-source-hint'>
            {picked ? `品种 ${picked.symbol} · 周期 ${picked.timeframe || 'H1'}（跟随策略文件）` : '实时源仅 OKX（REST 公开接口）'}
          </Text>
          <Text className='rt-thr-hint'>无信号阈值 |tanh(因子)| &lt; 0.05</Text>
        </View>
        <Text className='field-hint'>
          因子来源：从已保存策略下拉选择（周期与策略文件记录一致）。信号取最后已收盘 bar。
        </Text>
      </Panel>

      {/* 信号雷达 */}
      <Panel className='rt-radar-panel'>
        <View className='panel-head'>
          <Text className='h2'>信号雷达</Text>
          <Text className='hint'>{watches.length > 0 ? `${watches.length} 项监控中 · ${POLL_MS / 1000}s 刷新` : '未启动'}</Text>
        </View>
        {watches.length === 0 ? (
          <View className='metric-empty'>尚无监控项。添加「数据源 + 因子」后开始实时分析。</View>
        ) : (
          <View className='rt-grid'>
            {watches.map((w) => {
              const card = w.card
              const dirCls = card ? (card.direction > 0 ? 'long' : card.direction < 0 ? 'short' : 'neutral') : 'neutral'
              return (
                <View key={w.symbol} className={`rt-card ${dirCls === 'neutral' ? '' : dirCls}`}>
                  <View className='rt-card-head'>
                    <Text className='rt-card-symbol'>{w.symbol}</Text>
                    <Text className='rt-card-meta'>{w.source} · {w.timeframe}</Text>
                  </View>
                  {card ? (
                    <View>
                      <View className='rt-card-body'>
                        <ConfidenceRing confidence={card.confidence} direction={card.direction} />
                        <View>
                          <View className={`rt-card-dir ${dirCls}`}>{card.direction_text}</View>
                          <View className='rt-card-conf-text'>
                            {confidenceText(card.confidence, card.direction)}
                          </View>
                        </View>
                      </View>
                      <View className='rt-card-rows'>
                        <View className='row'>
                          <Text>因子</Text>
                          <Text>{card.factor_value >= 0 ? '+' : ''}{card.factor_value.toFixed(3)}</Text>
                        </View>
                        <View className='row'>
                          <Text>仓位</Text>
                          <Text>{card.position >= 0 ? '+' : ''}{card.position.toFixed(3)}</Text>
                        </View>
                        <View className='row'>
                          <Text>最新收盘</Text>
                          <Text>{fmtTimeFull(card.close_time)}</Text>
                        </View>
                      </View>
                    </View>
                  ) : (
                    <View className='metric-empty'>等待首次计算…</View>
                  )}
                  {w.last_error && <View className='rt-card-error'>{w.last_error}</View>}
                  <View className='rt-card-foot'>
                    <View className='btn btn-danger btn-sm' onClick={() => unwatch(w.symbol)}>
                      取消监控
                    </View>
                  </View>
                </View>
              )
            })}
          </View>
        )}

        <details className='chart-metrics-help bt-howto' open>
          <summary>怎么看信号？还有哪些要注意</summary>
          <ol className='bt-howto-list'>
            <li>
              <strong>这张卡怎么看？（一眼看懂）</strong>
              <ul>
                <li>先看方向：<strong>看涨</strong>（偏多，绿色）或<strong>看跌</strong>（偏空，红色）。</li>
                <li>再看大字把握：策略对这个方向有多坚决——一点把握 → 把握不大 → 一半把握 → 比较有把握 → 很有把握。圆环亮得越满，把握越大。</li>
                <li>若显示「观望 / 没把握」，表示信号太弱，先别当买卖依据。</li>
                <li>「因子」是内部算出来的分数，负的偏空、正的偏多，一般不用盯着它；看方向 + 把握就够了。</li>
                <li>这不是「猜对的概率」，只是策略此刻有多坚决。</li>
              </ul>
            </li>
            <li>
              <strong>只在「当前周期」那根 K 线收盘后才重新判断</strong>
              <p>例如选的是 1 小时周期，就等这一小时走完、K 线正式收盘，才会用最新已收盘的数据重算方向和把握；盘中正在走的那根（未收盘）不会拿来改信号。</p>
            </li>
            <li>
              <strong>为什么这样设计</strong>
              <p>训练和回测用的都是「已经收盘」的完整 K 线。若盘中用还在变动的价格去算，同一根线里信号会来回跳，也和回测看到的历史不一致，容易误判、频繁改仓。</p>
              <p>等收盘再用完整 OHLC，信号更稳，也和策略当初学到的数据口径一致。</p>
            </li>
            <li>
              <strong>相同品种、不同周期，能不能套同一个策略？</strong>
              <p>不建议。策略是按<strong>训练时的那个周期</strong>学出来的；公式里的「10 根、20 根」指的是该周期的 K 线根数，不是固定的钟表时间。</p>
              <p>同品种换周期应重新训练（或至少用该周期单独回测验证）；实时监控时，周期尽量与策略文件里记录的周期一致。</p>
            </li>
          </ol>
        </details>
      </Panel>

      {/* 飞书转折提醒 */}
      <Panel className='rt-feishu-panel'>
        <Text className='h2'>飞书转折提醒</Text>
        <Text className='rt-feishu-desc'>
          仅在信号方向发生变化时推送文字提醒（例如看涨 → 观望 / 看跌）。在飞书群添加自定义机器人后，把 Webhook 地址填到下面。
        </Text>
        <View className='rt-feishu-form'>
          <label className='checkbox-label'>
            <input
              type='checkbox'
              checked={feishu.enabled}
              onChange={(e) => setFeishu({ ...feishu, enabled: e.target.checked })}
            />
            <span>启用飞书提醒</span>
          </label>
          <label className='rt-field rt-field-wide'>
            <span>Webhook URL</span>
            <input
              className='input'
              type='text'
              placeholder='https://open.feishu.cn/open-apis/bot/v2/hook/…'
              value={feishu.webhook}
              onChange={(e) => setFeishu({ ...feishu, webhook: e.target.value })}
            />
          </label>
          <View className='rt-actions rt-feishu-actions'>
            <View
              className={`btn btn-secondary ${testing ? 'btn-disabled' : ''}`}
              onClick={() => !testing && testFeishu()}
            >
              {testing ? '发送中…' : '发送测试'}
            </View>
            <View className='btn btn-primary' onClick={saveFeishu}>
              保存
            </View>
          </View>
        </View>
        <Text className='field-hint'>保存后，监控项方向转折时会自动推送到飞书群。</Text>
      </Panel>
    </View>
  )
}
