// Stepper.tsx — 三页一步进导航（01 模型训练 / 02 策略回测 / 03 实时分析）

import { Fragment } from 'react'
import Taro from '@tarojs/taro'
import { View, Text } from '@tarojs/components'

const STEPS = [
  { index: '01', title: '模型训练', sub: '因子挖掘 · 强化学习', page: '/pages/train/index', key: 'train' },
  { index: '02', title: '策略回测', sub: '资金曲线 · 绩效评估', page: '/pages/backtest/index', key: 'backtest' },
  { index: '03', title: '实时分析', sub: '信号雷达 · 多品种并发', page: '/pages/realtime/index', key: 'realtime' }
]

export function Stepper({ active }: { active: string }) {
  return (
    <View className='stepper'>
      {STEPS.map((s, i) => (
        <Fragment key={s.key}>
          {i > 0 && <View className='step-link' />}
          <View
            className={`step ${active === s.key ? 'active' : ''}`}
            onClick={() => {
              if (active !== s.key) {
                Taro.redirectTo({ url: s.page })
              }
            }}
          >
            <Text className='step-index'>{s.index}</Text>
            <View className='step-body'>
              <Text className='step-title'>{s.title}</Text>
              <Text className='step-sub'>{s.sub}</Text>
            </View>
          </View>
        </Fragment>
      ))}
    </View>
  )
}
