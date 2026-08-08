//! signal_cmd.rs — `alpha signal`（对应原版实时信号流）
//!
//! 信号口径与训练/回测一致（见 DESIGN.md「信号口径」）：
//! 因子 = StackVM 执行 + 输出标准化；position = tanh(factor)，
//! |pos| < 0.05 → 观望。文件数据全部为已收盘 K 线（实时 OKX 侧才需 confirm==1 过滤）。

use std::path::Path;

use alpha_core::signal::{target_to_direction, MIN_TRADE_EXPOSURE};
use alpha_data::load_engine_data;
use alpha_core::vm::StackVM;
use alpha_core::vocab::vocab;

use crate::backtest_cmd::load_strategy_checked;
use crate::error::CliError;

/// 实时信号报告
#[derive(Debug, Clone)]
pub struct SignalReport {
    pub symbol: String,
    pub timeframe: String,
    /// 最新已收盘 bar 的 unix 秒时间戳
    pub bar_time: i64,
    pub formula_decoded: String,
    /// 最新 bar 的因子值（标准化后）
    pub factor_value: f32,
    /// tanh(factor)，|pos| < 0.05 已归零
    pub position: f32,
    /// +1 看涨 / -1 看跌 / 0 观望
    pub direction: i32,
    /// 把握度 = |position| ∈ [0, 1]
    pub confidence: f32,
}

impl SignalReport {
    pub fn direction_text(&self) -> &'static str {
        match self.direction {
            1 => "看涨",
            -1 => "看跌",
            _ => "观望",
        }
    }
}

/// 由最新已收盘 bar 计算信号
pub fn run_signal(strategy_path: &Path, data_path: &Path) -> Result<SignalReport, CliError> {
    let sf = load_strategy_checked(strategy_path)?;
    let formula = sf.formula.clone().expect("已校验非空");
    let formula_decoded = sf.formula_decoded.clone().unwrap_or_default();

    let data = load_engine_data(data_path)?;
    let vm = StackVM::new(vocab());
    let factor = vm.execute(&formula, &data.features).ok_or_else(|| {
        CliError::msg(format!("公式执行失败（非法公式）: {formula_decoded}"))
    })?;

    let t = factor.t;
    if t == 0 {
        return Err(CliError::msg("数据为空，无法计算信号"));
    }
    let factor_value = factor.get(0, t - 1);
    // 与 signal.rs 口径一致：tanh + 0.05 死区
    let raw_pos = factor_value.tanh();
    let position = if raw_pos.abs() >= MIN_TRADE_EXPOSURE { raw_pos } else { 0.0 };
    let direction = target_to_direction(position, MIN_TRADE_EXPOSURE);

    Ok(SignalReport {
        symbol: data.symbol.clone(),
        timeframe: data.timeframe.clone(),
        bar_time: data.times.last().copied().unwrap_or(0),
        formula_decoded,
        factor_value,
        position,
        direction,
        confidence: position.abs(),
    })
}

/// unix 秒 → "YYYY-MM-DD HH:MM:SS UTC"（Howard Hinnant civil_from_days，无额外依赖）
pub fn format_unix_utc(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{m:02}:{s:02} UTC")
}
