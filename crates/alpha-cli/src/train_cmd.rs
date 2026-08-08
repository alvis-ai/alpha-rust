//! train_cmd.rs — `alpha train`（对应 train_file.py）
//!
//! 加载 K 线数据 → alpha-core RL 训练引擎 → 检查点断点续训 →
//! 策略文件 strategies/best_{symbol}.json（schema 见 DESIGN.md「策略文件」）。

use std::path::{Path, PathBuf};

use alpha_core::checkpoint::{clear_checkpoints, latest_checkpoint, load_checkpoint};
use alpha_core::config::ModelConfig;
use alpha_core::engine::AlphaEngine;
use alpha_core::strategy::{decode_formula, strategy_path_for_symbol, StrategyFile};
use alpha_data::load_engine_data;

use crate::error::{candle_err, CliError};

/// 训练结果概要
#[derive(Debug, Clone)]
pub struct TrainOutcome {
    pub symbol: String,
    pub timeframe: String,
    pub start_step: usize,
    pub end_step: usize,
    /// 是否从检查点恢复
    pub resumed: bool,
    pub best_score: Option<f32>,
    pub best_formula_decoded: Option<String>,
    /// 最终策略文件路径（训练未产生有效最优时可能为 None）
    pub strategy_path: Option<PathBuf>,
}

/// 运行训练。
///
/// - 默认从 `checkpoints/` 下该品种最新检查点恢复（词表版本不匹配拒载）；
///   `--from-scratch` 时清除检查点从头训练。
/// - 引擎在训练中实时把最优策略写入 `strategies/best_{symbol}.json`
///   （保留磁盘上更优结果）；训练结束后 CLI 将 train_steps 修正为实际目标步数，
///   并把策略文件输出到 `out_dir`（默认即 strategies/；不同目录时为复制，
///   保留 strategies/ 下的权威副本以维持跨次训练的“更优保留”语义）。
pub fn run_train(
    data_path: &Path,
    from_scratch: bool,
    steps: Option<usize>,
    out_dir: &Path,
    seed: u64,
) -> Result<TrainOutcome, CliError> {
    let data = load_engine_data(data_path)?;
    let symbol = data.symbol.clone();
    let timeframe = data.timeframe.clone();
    let end_step = steps.unwrap_or(ModelConfig::TRAIN_STEPS);

    let mut engine = AlphaEngine::new(Some(symbol.clone()), seed).map_err(candle_err)?;
    engine.timeframe = Some(timeframe.clone());
    engine.data_file = Some(data.data_file.clone());

    let mut start_step = 0usize;
    let mut resumed = false;
    if from_scratch {
        let removed = clear_checkpoints(&symbol);
        if removed > 0 {
            println!("[train] 已清除 {symbol} 的 {removed} 个检查点文件（--from-scratch）");
        }
    } else if let Some((_step, weights, _)) = latest_checkpoint(&symbol) {
        // 词表版本不匹配 → Err（拒载，见 DESIGN.md）
        start_step = load_checkpoint(&mut engine, &weights).map_err(candle_err)?;
        resumed = true;
        println!(
            "[train] 从检查点恢复: {}（已完成 {start_step} 步）",
            weights.display()
        );
    }

    engine.train(&data, start_step, Some(end_step)).map_err(candle_err)?;

    // 策略文件后处理：修正 train_steps 为实际目标步数，输出到 out_dir
    let canonical = strategy_path_for_symbol(&symbol);
    let mut strategy_path = None;
    if canonical.exists() {
        let mut sf = StrategyFile::load(&canonical)?;
        sf.train_steps = Some(end_step);
        sf.save(&canonical)?; // 权威副本（strategies/）
        let final_path = if out_dir == Path::new("strategies") {
            canonical.clone()
        } else {
            let p = out_dir.join(format!("best_{symbol}.json"));
            sf.save(&p)?; // 副本
            p
        };
        strategy_path = Some(final_path);
    }

    let best_score = if engine.best_score.is_finite() { Some(engine.best_score) } else { None };
    let best_formula_decoded = engine.best_formula.as_deref().map(decode_formula);

    Ok(TrainOutcome {
        symbol,
        timeframe,
        start_step,
        end_step,
        resumed,
        best_score,
        best_formula_decoded,
        strategy_path,
    })
}
