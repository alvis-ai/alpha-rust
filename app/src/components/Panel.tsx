// Panel.tsx — HUD 角标面板（复刻原版 .panel + .hud-corner）

import { PropsWithChildren } from 'react'
import { View } from '@tarojs/components'

interface Props extends PropsWithChildren {
  className?: string
}

export function Panel({ className = '', children }: Props) {
  return (
    <View className={`panel ${className}`}>
      <View className='hud-corner tl' />
      <View className='hud-corner tr' />
      <View className='hud-corner bl' />
      <View className='hud-corner br' />
      {children}
    </View>
  )
}
