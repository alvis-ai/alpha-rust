//! signal.rs — 信号口径（对应 strategy_manager/signal.py）
//!
//! position = tanh(factor)，|pos| < MIN_TRADE_EXPOSURE(0.05) 归零。
//! 训练 / 回测 / 实时共用同一逻辑。

use crate::tensor::Tensor2;

pub const ENTRY_THRESHOLD: f32 = 0.3;
pub const EXIT_THRESHOLD: f32 = 0.1;
pub const MIN_TRADE_EXPOSURE: f32 = 0.05;

/// 因子 → 连续仓位 [-1, +1]
pub fn compute_target_positions(factors: &Tensor2, min_abs: f32) -> Tensor2 {
    factors.tanh().map(|p| if p.abs() >= min_abs { p } else { 0.0 })
}

/// 无状态版本（默认 0.05 阈值）
pub fn compute_target_positions_stateless(factors: &Tensor2) -> Tensor2 {
    compute_target_positions(factors, MIN_TRADE_EXPOSURE)
}

/// 连续仓位 → 方向（+1 多 / -1 空 / 0 观望）
pub fn target_to_direction(target: f32, min_abs: f32) -> i32 {
    if target >= min_abs {
        1
    } else if target <= -min_abs {
        -1
    } else {
        0
    }
}

/// 动作常量
pub const HOLD: &str = "HOLD";
pub const OPEN_LONG: &str = "OPEN_LONG";
pub const OPEN_SHORT: &str = "OPEN_SHORT";
pub const CLOSE: &str = "CLOSE";
pub const REVERSE_TO_LONG: &str = "REVERSE_TO_LONG";
pub const REVERSE_TO_SHORT: &str = "REVERSE_TO_SHORT";

/// 当前方向 → 目标方向 的调和动作
pub fn reconcile_action(current: i32, target: i32) -> &'static str {
    if current == target {
        HOLD
    } else if current == 0 {
        if target == 1 { OPEN_LONG } else { OPEN_SHORT }
    } else if target == 0 {
        CLOSE
    } else if target == 1 {
        REVERSE_TO_LONG
    } else {
        REVERSE_TO_SHORT
    }
}
