// LineChart.tsx — 自绘 SVG 折线图（跨端，无重型图表依赖，见 DESIGN.md 前端节）
//
// 支持多序列、null 断点（滚动夏普前 window 根）、网格线、Y 轴刻度、X 轴标签。
// 逻辑坐标系 1000×H，CSS 宽度 100% 自适应。

import { useMemo } from 'react'

export interface LineSeries {
  name: string
  color: string
  points: (number | null)[]
}

interface Props {
  series: LineSeries[]
  height?: number
  /** Y 轴刻度格式化 */
  yFormat?: (v: number) => string
  /** X 轴标签（与点等长；缺省显示序号） */
  xLabels?: (string | null)[]
  /** 是否填充首条序列下方区域 */
  area?: boolean
}

const W = 1000
const PAD_L = 64
const PAD_R = 16
const PAD_T = 16
const PAD_B = 28
const TICKS_Y = 4
const TICKS_X = 5

function niceNum(v: number): string {
  const abs = Math.abs(v)
  if (abs >= 1000) return v.toFixed(0)
  if (abs >= 100) return v.toFixed(1)
  if (abs >= 1) return v.toFixed(2)
  return v.toFixed(3)
}

export function LineChart({ series, height = 260, yFormat, xLabels, area = false }: Props) {
  const model = useMemo(() => {
    const H = height
    let min = Infinity
    let max = -Infinity
    let count = 0
    for (const s of series) {
      for (const p of s.points) {
        if (p == null || !isFinite(p)) continue
        count += 1
        if (p < min) min = p
        if (p > max) max = p
      }
    }
    if (count === 0) return null
    if (!isFinite(min) || !isFinite(max)) return null
    if (max - min < 1e-12) {
      min -= 1
      max += 1
    }
    const pad = (max - min) * 0.08
    min -= pad
    max += pad

    const n = Math.max(...series.map((s) => s.points.length))
    const iw = W - PAD_L - PAD_R
    const ih = H - PAD_T - PAD_B
    const x = (i: number) => PAD_L + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw)
    const y = (v: number) => PAD_T + (1 - (v - min) / (max - min)) * ih

    const yTicks = Array.from({ length: TICKS_Y + 1 }, (_, i) => min + ((max - min) * i) / TICKS_Y)
    const xTickIdx = Array.from({ length: Math.min(TICKS_X, n) }, (_, i) =>
      Math.round((i * (n - 1)) / Math.max(TICKS_X - 1, 1))
    )

    const paths = series.map((s) => {
      let d = ''
      let pen = false
      s.points.forEach((p, i) => {
        if (p == null || !isFinite(p)) {
          pen = false
          return
        }
        d += `${pen ? 'L' : 'M'}${x(i).toFixed(1)},${y(p).toFixed(1)}`
        pen = true
      })
      return d
    })

    // 区域填充（首序列，闭合到零线/底边）
    let areaPath = ''
    if (area && series.length > 0) {
      const s = series[0]
      const y0 = y(Math.max(min, Math.min(max, 0)))
      let d = ''
      let startX = 0
      let endX = 0
      let pen = false
      s.points.forEach((p, i) => {
        if (p == null || !isFinite(p)) return
        const px = x(i)
        if (!pen) startX = px
        endX = px
        d += `${pen ? 'L' : 'M'}${px.toFixed(1)},${y(p).toFixed(1)}`
        pen = true
      })
      if (pen) {
        areaPath = `${d}L${endX.toFixed(1)},${y0.toFixed(1)}L${startX.toFixed(1)},${y0.toFixed(1)}Z`
      }
    }

    return { H, min, max, yTicks, xTickIdx, x, y, paths, areaPath, n }
  }, [series, height, area])

  if (!model) {
    return <div className='chart-empty'>暂无数据</div>
  }

  const fmt = yFormat || niceNum

  return (
    <svg
      className='line-chart'
      viewBox={`0 0 ${W} ${model.H}`}
      preserveAspectRatio='none'
      role='img'
    >
      {/* 网格线 + Y 刻度 */}
      {model.yTicks.map((t, i) => (
        <g key={i}>
          <line
            x1={PAD_L}
            x2={W - PAD_R}
            y1={model.y(t)}
            y2={model.y(t)}
            className='chart-grid'
          />
          <text x={PAD_L - 8} y={model.y(t) + 4} className='chart-tick-y' textAnchor='end'>
            {fmt(t)}
          </text>
        </g>
      ))}
      {/* 零线 */}
      {model.min < 0 && model.max > 0 && (
        <line
          x1={PAD_L}
          x2={W - PAD_R}
          y1={model.y(0)}
          y2={model.y(0)}
          className='chart-zero'
        />
      )}
      {/* X 刻度 */}
      {model.xTickIdx.map((idx, i) => (
        <text
          key={i}
          x={model.x(idx)}
          y={model.H - 8}
          className='chart-tick-x'
          textAnchor='middle'
        >
          {xLabels?.[idx] ?? `#${idx}`}
        </text>
      ))}
      {/* 区域 */}
      {model.areaPath && <path d={model.areaPath} className='chart-area' fill={series[0].color} />}
      {/* 折线 */}
      {series.map((s, i) => (
        <path
          key={s.name}
          d={model.paths[i]}
          fill='none'
          stroke={s.color}
          strokeWidth={2.2}
          strokeLinejoin='round'
          strokeLinecap='round'
          vectorEffect='non-scaling-stroke'
        />
      ))}
    </svg>
  )
}
