// Header.tsx — 品牌头 + 作业状态 pill（复刻原版 header）

import { View, Text } from '@tarojs/components'
import type { JobState } from '../types'

const STATE_TEXT: Record<JobState, string> = {
  idle: '空闲',
  running: '运行中',
  done: '已完成',
  stopped: '已停止',
  error: '出错'
}

export function Header({ state, meta }: { state: JobState; meta: string }) {
  return (
    <View className='header'>
      <View className='brand'>
        <View className='brand-mark'>α</View>
        <View>
          <View className='brand-title'>AlphaRust</View>
          <View className='brand-sub'>基于深度神经网络强化学习的量化因子挖掘中心</View>
        </View>
      </View>
      <View className='header-meta'>
        <View className={`pill pill-${state}`}>
          <Text className='pill-dot' />
          {STATE_TEXT[state] || '空闲'}
        </View>
        <Text className='meta-item'>{meta}</Text>
      </View>
    </View>
  )
}
