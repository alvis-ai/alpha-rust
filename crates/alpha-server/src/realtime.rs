//! realtime.rs — 实时监控：数据源抽象 + 后台轮询任务 + 信号卡片
//!
//! 信号口径与训练/回测/CLI 一致（DESIGN.md「信号口径」）：
//! 仅用已收盘 K 线（OKX confirm==1，见 alpha-data okx.rs），
//! position = tanh(factor)，|pos| < 0.05 → 观望。

use std::path::Path;
use std::sync::Arc;

use alpha_core::features::{compute_features, RawData};
use alpha_core::signal::{target_to_direction, MIN_TRADE_EXPOSURE};
use alpha_core::strategy::StrategyFile;
use alpha_core::vm::StackVM;
use alpha_core::vocab::vocab;
use serde::Serialize;

use crate::state::AppState;

// ── 数据源抽象（测试可注入 fake）─────────────────────────────────────────

pub trait RealtimeSource: Send + Sync {
    fn id(&self) -> &str;
    fn name(&self) -> &str;
    /// 拉取已收盘 K 线（实时侧只用 confirm==1，由各源保证）
    fn fetch_closed(&self, symbol: &str, timeframe: &str, n: usize) -> Result<RawData, String>;
}

pub struct OkxSource;

impl RealtimeSource for OkxSource {
    fn id(&self) -> &str {
        "okx"
    }
    fn name(&self) -> &str {
        "OKX"
    }
    fn fetch_closed(&self, symbol: &str, timeframe: &str, n: usize) -> Result<RawData, String> {
        alpha_data::okx::fetch_raw(symbol, timeframe, n).map_err(|e| e.to_string())
    }
}

// ── 信号卡片 ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct SignalCard {
    pub symbol: String,
    pub source: String,
    pub timeframe: String,
    /// +1 看涨 / -1 看跌 / 0 观望
    pub direction: i32,
    pub direction_text: String,
    /// 把握度 = |position| ∈ [0,1]
    pub confidence: f32,
    pub position: f32,
    pub factor_value: f32,
    /// 最新已收盘 bar 收盘时间（unix 秒）
    pub close_time: i64,
    /// 卡片计算时间（unix 秒）
    pub updated_at: i64,
}

pub struct WatchEntry {
    pub symbol: String,
    pub source: String,
    pub timeframe: String,
    pub card: Option<SignalCard>,
    pub last_error: Option<String>,
    pub abort: tokio::task::AbortHandle,
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// 由已收盘 K 线计算信号卡片（词表版本不匹配 → Err）
pub fn compute_card(
    symbol: &str,
    source_id: &str,
    strategy: &StrategyFile,
    raw: &RawData,
) -> Result<SignalCard, String> {
    strategy.verify().map_err(|e| e.to_string())?;
    let formula = strategy
        .formula
        .clone()
        .filter(|f| !f.is_empty())
        .ok_or_else(|| "策略文件缺少 formula".to_string())?;

    let features = compute_features(raw);
    let vm = StackVM::new(vocab());
    let factor = vm
        .execute(&formula, &features)
        .ok_or_else(|| "公式执行失败（非法公式）".to_string())?;
    let t = factor.t;
    if t == 0 {
        return Err("数据为空，无法计算信号".to_string());
    }
    let factor_value = factor.get(0, t - 1);
    let raw_pos = factor_value.tanh();
    let position = if raw_pos.abs() >= MIN_TRADE_EXPOSURE { raw_pos } else { 0.0 };
    let direction = target_to_direction(position, MIN_TRADE_EXPOSURE);
    let direction_text = match direction {
        1 => "看涨",
        -1 => "看跌",
        _ => "观望",
    }
    .to_string();

    Ok(SignalCard {
        symbol: symbol.to_string(),
        source: source_id.to_string(),
        timeframe: strategy.timeframe.clone().unwrap_or_else(|| "H1".to_string()),
        direction,
        direction_text,
        confidence: position.abs(),
        position,
        factor_value,
        close_time: raw.time.last().copied().unwrap_or(0),
        updated_at: unix_now(),
    })
}

/// 启动某品种的轮询任务：立即拉一次，之后每 poll_secs 秒一轮。
/// 任务内更新 watches 表；条目被移除（unwatch）时任务自行退出。
pub fn spawn_watch(
    st: Arc<AppState>,
    symbol: String,
    source: Arc<dyn RealtimeSource>,
    strategy_path: &Path,
    poll_secs: u64,
    n_bars: usize,
) -> tokio::task::AbortHandle {
    let strategy_path = strategy_path.to_path_buf();
    let handle = tokio::spawn(async move {
        loop {
            let sym = symbol.clone();
            let src = source.clone();
            let sp = strategy_path.clone();
            let result = tokio::task::spawn_blocking(move || {
                let strategy = StrategyFile::load(&sp)
                    .map_err(|e| format!("读取策略文件失败: {e}"))?;
                let tf = strategy.timeframe.clone().unwrap_or_else(|| "H1".to_string());
                let raw = src.fetch_closed(&sym, &tf, n_bars)?;
                compute_card(&sym, src.id(), &strategy, &raw)
            })
            .await;

            let update = match result {
                Ok(r) => r,
                Err(e) => Err(format!("轮询任务失败: {e}")),
            };

            {
                let mut watches = st.watches.write().unwrap();
                match watches.get_mut(&symbol) {
                    None => return, // 已 unwatch
                    Some(w) => match update {
                        Ok(card) => {
                            w.card = Some(card);
                            w.last_error = None;
                        }
                        Err(e) => {
                            w.last_error = Some(e);
                        }
                    },
                }
            }

            tokio::time::sleep(std::time::Duration::from_secs(poll_secs.max(1))).await;
        }
    });
    handle.abort_handle()
}
