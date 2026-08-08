//! backtest_cmd.rs — `alpha backtest`（对应 run_backtest.py）
//!
//! 加载策略文件（词表版本不匹配拒载）→ StackVM 执行公式 →
//! alpha-core 回测口径计算仓位/PnL → 输出绩效指标。

use std::path::{Path, PathBuf};

use alpha_core::backtest::{estimate_periods_per_year, MT5Backtest};
use alpha_core::strategy::StrategyFile;
use alpha_core::tensor::{slice_std, Tensor2};
use alpha_core::vm::StackVM;
use alpha_core::vocab::vocab;
use alpha_data::load_engine_data;

use crate::error::CliError;

/// 回测绩效报告（打印层友好）
#[derive(Debug, Clone)]
pub struct BacktestReport {
    pub symbol: String,
    pub timeframe: String,
    pub data_file: String,
    pub formula_decoded: String,
    pub bars: usize,
    pub periods_per_year: usize,
    pub cost_rate: f32,
    /// 总收益（exp(Σpnl)-1，pnl 为对数收益口径）
    pub total_return: f64,
    /// 年化收益
    pub annualized: f64,
    pub sharpe: f64,
    pub sortino: f64,
    /// 盈亏比 = 总盈利 / |总亏损|（无亏损时为 inf）
    pub profit_factor: f64,
    /// 最大回撤（资金曲线口径，0~1）
    pub max_drawdown: f64,
    /// alpha-core 多目标评分（参考）
    pub score: f32,
}

/// 加载并校验策略文件：词表版本不匹配 / 缺 formula → Err
pub fn load_strategy_checked(path: &Path) -> Result<StrategyFile, CliError> {
    let sf = StrategyFile::load(path)?;
    sf.verify()?; // 词表版本校验（不匹配拒载，见 DESIGN.md）
    match &sf.formula {
        Some(f) if !f.is_empty() => Ok(sf),
        _ => Err(CliError::msg(format!(
            "策略文件缺少 formula: {}",
            path.display()
        ))),
    }
}

/// 由公式 + 数据文件计算因子（供 backtest / signal 共用）
pub fn compute_factor(
    formula: &[usize],
    formula_decoded: &str,
    data_path: &Path,
) -> Result<(alpha_core::engine::EngineData, Tensor2), CliError> {
    let data = load_engine_data(data_path)?;
    let vm = StackVM::new(vocab());
    let factor = vm.execute(formula, &data.features).ok_or_else(|| {
        CliError::msg(format!("公式执行失败（非法公式）: {formula_decoded}"))
    })?;
    Ok((data, factor))
}

/// 运行回测。`data_path` 为 None 时回退到策略文件记录的 data_file。
pub fn run_backtest(
    strategy_path: &Path,
    data_path: Option<&Path>,
    commission_pct: f64,
    slippage_pct: f64,
) -> Result<BacktestReport, CliError> {
    let sf = load_strategy_checked(strategy_path)?;
    let formula = sf.formula.clone().expect("已校验非空");
    let formula_decoded = sf.formula_decoded.clone().unwrap_or_default();

    let data_path: PathBuf = match data_path {
        Some(p) => p.to_path_buf(),
        None => sf
            .data_file
            .clone()
            .map(PathBuf::from)
            .ok_or_else(|| CliError::msg("策略文件未记录 data_file，请用 --data 指定数据文件"))?,
    };

    let (data, factor) = compute_factor(&formula, &formula_decoded, &data_path)?;

    // 手续费 + 滑点（百分数 → 单边成本率），默认 0.01% 与引擎一致
    let cost_rate = ((commission_pct + slippage_pct) / 100.0) as f32;
    let bt = MT5Backtest {
        cost_rate,
        periods_per_year: estimate_periods_per_year(&data.times),
    };

    let (_position, _turnover, pnl) = bt.pnl_of(&factor, &data.target_ret);
    let (score, _) = bt.evaluate(&factor, &data.target_ret);

    Ok(build_report(&pnl, &bt, score, &data, &formula_decoded))
}

fn build_report(
    pnl: &Tensor2,
    bt: &MT5Backtest,
    score: f32,
    data: &alpha_core::engine::EngineData,
    formula_decoded: &str,
) -> BacktestReport {
    let flat: Vec<f64> = pnl.data.iter().map(|&x| x as f64).collect();
    let n = flat.len().max(1) as f64;
    let ppy = bt.periods_per_year as f64;

    // pnl 为对数收益口径：总收益 = exp(Σ)-1；年化 = exp(mean*ppy)-1
    let sum: f64 = flat.iter().sum();
    let total_return = sum.exp() - 1.0;
    let mean = sum / n;
    let annualized = (mean * ppy).exp() - 1.0;

    let flat32: Vec<f32> = pnl.data.clone();
    let std = slice_std(&flat32).max(1e-12) as f64;
    let sharpe = mean / std * ppy.sqrt();
    let sortino = bt.sortino(&flat32) as f64;

    let gross_pos: f64 = flat.iter().filter(|&&x| x > 0.0).sum();
    let gross_neg: f64 = flat.iter().filter(|&&x| x < 0.0).sum::<f64>().abs();
    let profit_factor = if gross_neg > 0.0 {
        gross_pos / gross_neg
    } else if gross_pos > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    // 资金曲线（exp 复利）最大回撤
    let mut equity = 1.0f64;
    let mut peak = 1.0f64;
    let mut max_dd = 0.0f64;
    for &p in &flat {
        equity *= p.exp();
        peak = peak.max(equity);
        max_dd = max_dd.max((peak - equity) / peak);
    }

    BacktestReport {
        symbol: data.symbol.clone(),
        timeframe: data.timeframe.clone(),
        data_file: data.data_file.clone(),
        formula_decoded: formula_decoded.to_string(),
        bars: data.target_ret.t,
        periods_per_year: bt.periods_per_year,
        cost_rate: bt.cost_rate,
        total_return,
        annualized,
        sharpe,
        sortino,
        profit_factor,
        max_drawdown: max_dd,
        score,
    }
}
