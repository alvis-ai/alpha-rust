//! checkpoint.rs — 检查点 IO（对应 engine.py save/load_checkpoint）
//!
//! 文件：`checkpoints/ckpt_{symbol}_step_{step:04}.safetensors`（模型权重）
//!      + `.json`（引擎状态）。词表版本不匹配拒载。
//! 与原版差异：不保存 optimizer 状态（恢复时重建 AdamW，原版重启时亦重建）。

use std::path::{Path, PathBuf};

use candle_core::Result as CResult;
use serde::{Deserialize, Serialize};

use crate::engine::AlphaEngine;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineState {
    pub step: usize,
    pub vocab_version: String,
    pub best_score: f32,
    pub best_formula: Option<Vec<usize>>,
    pub restart_count: usize,
    /// (score, tokens, birth_step)
    pub elite_pool: Vec<(f32, Vec<usize>, usize)>,
    pub elite_counter: usize,
    /// (score, flat_data, n, t)
    pub factor_pool: Vec<(f32, Vec<f32>, usize, usize)>,
    pub factor_pool_counter: usize,
    pub reward_ema: Option<f32>,
    pub reward_ema_step: usize,
    pub best_update_step: usize,
    pub history: serde_json::Value,
}

pub fn checkpoint_dir() -> PathBuf {
    PathBuf::from("checkpoints")
}

/// 某品种最新检查点的（步数, 权重路径, 状态路径）
pub fn latest_checkpoint(symbol: &str) -> Option<(usize, PathBuf, PathBuf)> {
    let dir = checkpoint_dir();
    let prefix = format!("ckpt_{symbol}_step_");
    let mut best: Option<(usize, PathBuf, PathBuf)> = None;
    let entries = std::fs::read_dir(&dir).ok()?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.starts_with(&prefix) || !name.ends_with(".safetensors") {
            continue;
        }
        let step_str = &name[prefix.len()..name.len() - ".safetensors".len()];
        let Ok(step) = step_str.parse::<usize>() else { continue };
        let json_path = e.path().with_extension("json");
        if !json_path.exists() {
            continue;
        }
        if best.as_ref().map(|(s, _, _)| step > *s).unwrap_or(true) {
            best = Some((step, e.path(), json_path));
        }
    }
    best
}

/// 保存检查点（权重 safetensors + 状态 json）
pub fn save_checkpoint(engine: &AlphaEngine, step: usize) -> CResult<PathBuf> {
    let dir = checkpoint_dir();
    std::fs::create_dir_all(&dir)
        .map_err(|e| candle_core::Error::Msg(format!("创建检查点目录失败: {e}")))?;
    let sym = engine.target_symbol.clone().unwrap_or_else(|| "default".into());
    let weights_path = dir.join(format!("ckpt_{sym}_step_{step:04}.safetensors"));
    let json_path = weights_path.with_extension("json");

    engine
        .varmap
        .save(&weights_path)
        .map_err(|e| candle_core::Error::Msg(format!("保存权重失败: {e}")))?;

    let state = engine.export_state(step);
    let text = serde_json::to_string_pretty(&state)
        .map_err(|e| candle_core::Error::Msg(format!("序列化状态失败: {e}")))?;
    std::fs::write(&json_path, text)
        .map_err(|e| candle_core::Error::Msg(format!("写入状态失败: {e}")))?;
    Ok(weights_path)
}

/// 加载检查点：恢复权重与引擎状态，返回已完成步数。
/// 版本不匹配或文件损坏 → Err。
pub fn load_checkpoint(engine: &mut AlphaEngine, weights_path: &Path) -> CResult<usize> {
    let json_path = weights_path.with_extension("json");
    let text = std::fs::read_to_string(&json_path)
        .map_err(|e| candle_core::Error::Msg(format!("读取检查点状态失败: {e}")))?;
    let state: EngineState = serde_json::from_str(&text)
        .map_err(|e| candle_core::Error::Msg(format!("解析检查点状态失败: {e}")))?;

    // 词表版本校验（不匹配拒载）
    crate::vocab::vocab()
        .verify(&state.vocab_version)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;

    engine
        .varmap
        .load(weights_path)
        .map_err(|e| candle_core::Error::Msg(format!("加载权重失败: {e}")))?;
    engine.import_state(&state);
    Ok(state.step)
}

/// 清除某品种全部检查点（重新训练用），返回删除数量
pub fn clear_checkpoints(symbol: &str) -> usize {
    let dir = checkpoint_dir();
    let prefix = format!("ckpt_{symbol}_step_");
    let mut removed = 0;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with(&prefix) {
                if std::fs::remove_file(e.path()).is_ok() {
                    removed += 1;
                }
            }
        }
    }
    removed
}
