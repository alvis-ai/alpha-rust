// format.ts — 展示格式化工具

/** 0.1234 → "+12.34%"；负值自带负号 */
export function pct(x: number, digits = 2): string {
  return `${x >= 0 ? '+' : ''}${(x * 100).toFixed(digits)}%`
}

/** 符号着色类名：正 → 涨（绿），负 → 跌（红） */
export function signClass(x: number): string {
  if (x > 0) return 'pos'
  if (x < 0) return 'neg'
  return 'flat'
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`
}

/** unix 秒 → "MM-DD HH:mm"（本地时区） */
export function fmtTime(unixSecs: number): string {
  if (!unixSecs) return '—'
  const d = new Date(unixSecs * 1000)
  return `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`
}

/** unix 秒 → "YYYY-MM-DD HH:mm:ss" */
export function fmtTimeFull(unixSecs: number): string {
  if (!unixSecs) return '—'
  const d = new Date(unixSecs * 1000)
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`
}

/** 把握度文案（对应原版：一点把握 → 把握不大 → 一半把握 → 比较有把握 → 很有把握） */
export function confidenceText(c: number, direction: number): string {
  if (direction === 0 || c < 0.05) return '没把握 / 先观望'
  if (c < 0.2) return '一点把握'
  if (c < 0.4) return '把握不大'
  if (c < 0.6) return '一半把握'
  if (c < 0.8) return '比较有把握'
  return '很有把握'
}
