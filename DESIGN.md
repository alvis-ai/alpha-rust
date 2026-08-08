# AlphaRust 设计文档

用 Rust + Taro 复刻 [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster)：
基于深度神经网络强化学习的量化因子挖掘中心（训练 → 回测 → 实时信号）。

## 总体结构

```
AlphaRust/
├── crates/
│   ├── alpha-core/    # 特征(65)、算子(62)、StackVM、回测评分、AlphaGPT 策略网络、RL 训练引擎
│   ├── alpha-data/    # Parquet/CSV K 线加载、{symbol}_{tf} 文件名解析、OKX 实时 K 线
│   ├── alpha-cli/     # 命令行：train / backtest / signal（对应 train_file.py / run_backtest.py）
│   └── alpha-server/  # axum Web API（训练/回测/实时/策略/设置），托管 Taro H5 构建产物
├── app/               # Taro 4 + React + TS 前端（01 训练 / 02 回测 / 03 实时 三页）
└── DESIGN.md
```

## 信号口径（训练/回测/实时一致，与原版相同）

- 原始数据：OHLCV 张量 `[N, T]`（单品种 N=1）；Parquet 列 `time,open,high,low,close,volume`
- `target_ret[t] = ln(open[t+2] / open[t+1])`，末两位为 0
- 因子 = StackVM 执行 token 序列 → `[N, T]`，再做输出标准化（三级降级：截面 zscore→expanding 时序 zscore→原值，clip±3）
- `position = tanh(factor)`，`|pos| < 0.05` 归零；`pnl = position*target_ret - |Δposition|*cost`
- 实时侧只用已收盘 K 线（OKX `confirm==1`）

## 词表（token id 与原版逐一对齐，VOCAB_VERSION 同算法派生）

- 特征 id ∈ [0,64]（65 个，注册顺序）：RET RET5 RET20 MA_DIFF SLOPE20 | ATR RVOL HL_RANGE
  VOL_REGIME | DEV DEV60 RSI14 PRESSURE AC1 | VOL_RATIO VOL_Z PV_CORR | REL_RET5 REL_RET20
  REL_VOL | VWAP_DEV BOLL_POS BOLL_WIDTH MACD_HIST OBV_SLOPE MFI14 | WILLR_14 CCI_14 ROC_12
  TYPICAL_DEV | EMA_RATIO_12_26 TREND_STRENGTH_50 PRICE_POS_50 | TRIX_15 PPO ULT_OSC RET_ACCEL |
  GK_VOL PARKINSON_VOL YANG_ZHANG_VOL RS_VOL | AMIHUD_ILLIQ KYLE_LAMBDA CMF_20 AD_LINE_SLOPE |
  STOCH_K_14 STOCH_D_3 AROON_OSC_25 DMI_ADX_14 DMI_DIFF_14 TRIX_SIGNAL | DONCHIAN_POS_20
  KELTNER_POS_20 ICHIMOKU_KIJUN_DEV ICHIMOKU_TENKAN_DEV SUPERTREND_DIR SAR_DIST |
  ROLL_SKEW_20 ROLL_KURT_20 HURST_50 FRACTAL_DIM_30 AC2 RET_ENTROPY_20 | CS_RANK_RET5 CS_ZSCORE_RET20
- 算子 id ∈ [65,126]（62 个）：ADD SUB MUL DIV NEG ABS SIGN GATE JUMP DECAY DELAY1 MAX3 |
  TS_MEAN_5/10/20 TS_STD_5/10/20 TS_RANK_5/10/20 TS_CORR_10 | MOMENTUM_5 MOMENTUM_10
  TS_MAX_10 TS_MIN_10 WMA DELAY4 | EMA_5 EMA_20 TS_QUANTILE_10 TS_SKEW_10 TS_MIN_20 TS_MAX_20 |
  DELTA TS_ARG_MAX_5 TS_ARG_MIN_5 DECAY_LINEAR_5 SCALE COVARIANCE_10 PRODUCT_5 SIGNED_POWER_2
  TS_DECAY_EXP_5 DELTA_5 | CS_RANK CS_SCALE CS_NEUTRALIZE | TS_SUM_5/10/20 MIN MAX POWER
  SIGNED_LOG SQRT | TS_ZSCORE_10 TS_ZSCORE_20 WINSORIZE CLIP SIGMOID TANH_SQUASH IF_GT
- `VOCAB_VERSION = "v" + sha256("\n".join(token_names)).hex()[:12]`；策略/检查点带版本，不匹配拒载
- 公式 = 后缀（逆波兰）token 序列，长度 ≤ 8；StackVM 栈机执行，非法 → None

## 训练引擎（对应 engine.py）

- AlphaGPT 策略网络（candle 实现）：token_emb(127×96) + pos_emb(20) → 3×LoopedTransformerLayer
  （每层循环 3 次：QKNorm 因果多头注意力 h=4 + RMSNorm + SwiGLU FFN(192)，dropout 0.1）
  → RMSNorm → MTPHead（3 任务头 + router softmax 加权）→ logits；head_critic → value
- 每步：采样 144 条新公式 + 48 条精英回放（温度 0.5 softmax + 半衰 300 步衰减加权）
- 约束采样：栈深度可行性掩码 + 恒正算子感染链掩码（链≥2 禁传播算子，≥3 禁传播+恒正）
- 评分：walk-forward 5 折（gap=20），训练段多目标分经 IC 门控（>0.01 ×1.15，<-0.01 ×0.75）
- 多目标分（REWARD_MODE=ftmo，N=1）：0.80*年化收益 + 0.05*Sortino + 0.10*Calmar
  + 0.03*IC稳定性 + 0.02*换手质量 + 在场惩罚 + beta中性惩罚 + 前后一致性奖惩；val 分乘 OOS Sortino 门控
- REINFORCE：EMA(0.95) baseline（前 10 步用 batch mean），adv=(r-b)/std，精英项 ×1.2；
  熵系数 1.0/(1+H)；H<1.0 时加 5.0*(1.0-H) 下限惩罚；AdamW lr=1e-3，grad clip 1.0；
  每步后 LoRD（Newton-Schulz 低秩衰减，attention/qk_norm 参数，rate 1e-3，5 次迭代）
- 新最优门控：过拟合跳过（train>0.5 且 val<0.5*train）、稀疏跳过（exposure<5%）；
  重复 token 惩罚 0.3/次；与因子池 Top25 相关 >0.85 → ×0.8
- 熵坍塌重启：H < 0.15*ln(127) 连续 20 步 → 重启（每 3 次或 H<0.3 全随机重置，否则从最优
  快照恢复+部分层加噪 0.15~0.60 自适应）；>55 次后改强扰动继续；总步数 9000
- 检查点：safetensors 权重 + JSON 状态（步数/最优/精英池/历史/重启计数），版本校验

## 策略文件（与原版同 schema，可互换）

`strategies/best_{symbol}.json`：
`{vocab_version, symbol, timeframe, data_file, mode, formula:[int], formula_decoded, best_score, train_steps}`

## Web API（alpha-server，对应 web/app.py 主流程）

- `GET /api/health` `GET /api/overview` `GET /api/config`
- `GET/PUT /api/settings`（data_dir、feishu webhook 等）
- `GET /api/data-files`（扫描 data_dir 下 parquet/csv）
- `POST /api/training/start {data_file, from_scratch}` / `POST /api/training/stop` /
  `GET /api/training/status`（state、step、best、曲线、日志尾）
- `GET /api/strategies` `GET /api/strategies/{symbol}` `GET /api/strategies/{symbol}/export`
- `POST /api/backtest/start {strategy_file, data_file?, commission_pct, slippage_pct}` /
  `GET /api/backtest/status` `GET /api/backtest/report` `GET /api/backtest/equity`
- `GET /api/realtime/sources`（okx）`GET /api/realtime/strategies`
  `POST /api/realtime/watch {symbol, source}` / `POST /api/realtime/unwatch`
  `GET /api/realtime/status`（各监控卡片：方向/把握/最新收盘时间）
  `GET/PUT /api/realtime/feishu` `POST /api/realtime/feishu/test`
- 训练/回测在进程内线程运行（取消标志），不再起子进程；日志内存环形缓冲
- 回测绩效：总收益、年化、夏普、索提诺、盈亏比、最大回撤、资金曲线（含滚动夏普）

## 前端（app/，Taro 4 + React + TS）

- 三页一步进导航：01 模型训练 / 02 策略回测 / 03 实时分析（复刻原版布局与文案）
- 训练页：选数据文件、开始/重新训练/停止、导出策略、最优分数+验证分数+熵+IC 曲线、日志
- 回测页：选策略、手续费/滑点、绩效卡片、资金曲线
- 实时页：选数据源+策略监控、信号卡片（看涨/看跌/观望 + 把握度）、飞书设置
- 图表：自绘 SVG 折线组件（跨端，无重型图表依赖）
- 构建产物（H5）可由 alpha-server 直接托管；开发期 Taro dev 走 /api 代理

## 数值说明

- 张量 f32，ndarray 实现；所有 rolling 算子严格因果（左 zero-pad），与原版一致
- 检查点恢复时 optimizer 重建（原版崩溃重启亦重建 AdamW），其余状态完整恢复
- MT5/TradingView/通达信等 Python 生态数据源不移植；实时源仅 OKX（REST，公开接口）
