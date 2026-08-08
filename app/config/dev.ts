import type { UserConfigExport } from '@tarojs/cli'

// 开发期：taro dev 走 /api 代理到 alpha-server（见 DESIGN.md 前端节）
export default {
  logger: { quiet: false, stats: true },
  mini: {},
  h5: {
    devServer: {
      port: 10086,
      proxy: {
        '/api': {
          target: 'http://127.0.0.1:8765',
          changeOrigin: true,
          secure: false
        }
      }
    }
  }
} satisfies UserConfigExport<'webpack5'>
