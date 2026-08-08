import type { UserConfigExport } from '@tarojs/cli'

export default {
  mini: {},
  h5: {
    // 产物由 alpha-server 直接托管：publicPath '/'，/api 同源
  }
} satisfies UserConfigExport<'webpack5'>
