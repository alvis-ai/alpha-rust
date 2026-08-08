//! metrics.rs — 回测绩效与资金曲线（对应 run_backtest.py 绩效输出）
//!
//! 绩效：总收益、年化、夏普、索提诺、盈亏比、最大回撤（见 DESIGN.md Web API 节）。
//! 资金曲线：exp 复利净值 + 滚动夏普（窗口 100 bar，前 window 根为 null）。
//! pnl 为对数收益口径（target_ret = ln(open[t+2]/open[t+1])）。

use alpha_core::backtest::MT5Backtest;
use alpha_core::engine::EngineData;
use alpha_core::tensor::{slice_std, Tensor2};
use serde::Serialize;

/// 滚动夏普窗口（bar 数）
pub const ROLLING_SHARPE_WINDOW: usize = 100;
/// 资金曲线最大输出点数（超出按步长抽稀）
pub const EQUITY_MAX_POINTS: usize = 2000;

#[derive(Debug, Clone, Serialize)]
pub struct BacktestReport {
    pub symbol: String,
    pub timeframe: String,
    pub data_file: String,
    pub formula_decoded: String,
    pub bars: usize,
    pub periods_per_year: usize,
    pub cost_rate: f32,
    /// 总收益 = exp(Σpnl) - 1
    pub total_return: f64,
    /// 年化 = exp(mean*ppy) - 1
    pub annualized: f64,
    pub sharpe: f64,
    pub sortino: f64,
    /// 盈亏比；None 表示 ∞（无亏损 bar）
    pub profit_factor: Option<f64>,
    /// 最大回撤（0~1，正数）
    pub max_drawdown: f64,
    /// alpha-core 多目标评分（参考）
    pub score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct EquityCurve {
    pub time: Vec<i64>,
    pub equity: Vec<f64>,
    /// 滚动夏普（前 window 根为 null）
    pub rolling_sharpe: Vec<Option<f64>>,
    pub window: usize,
}

pub fn compute_report(
    pnl: &Tensor2,
    bt: &MT5Backtest,
    score: f32,
    data: &EngineData,
    formula_decoded: &str,
) -> BacktestReport {
    let flat: Vec<f64> = pnl.data.iter().map(|&x| x as f64).collect();
    let n = flat.len().max(1) as f64;
    let ppy = bt.periods_per_year as f64;

    let sum: f64 = flat.iter().sum();
    let total_return = sum.exp() - 1.0;
    let mean = sum / n;
    let annualized = (mean * ppy).exp() - 1.0;

    let std = slice_std(&pnl.data).max(1e-12) as f64;
    let sharpe = mean / std * ppy.sqrt();
    let sortino = bt.sortino(&pnl.data) as f64;

    let gross_pos: f64 = flat.iter().filter(|&&x| x > 0.0).sum();
    let gross_neg: f64 = flat.iter().filter(|&&x| x < 0.0).sum::<f64>().abs();
    let profit_factor = if gross_neg > 0.0 {
        Some(gross_pos / gross_neg)
    } else if gross_pos > 0.0 {
        None // ∞（无亏损）
    } else {
        Some(0.0)
    };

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

/// 资金曲线（exp 复利）+ 滚动夏普；超过 EQUITY_MAX_POINTS 按步长抽稀
pub fn compute_equity(pnl: &Tensor2, times: &[i64], periods_per_year: usize) -> EquityCurve {
    let flat = &pnl.data;
    let len = flat.len();
    let window = ROLLING_SHARPE_WINDOW.min(len.max(1));
    let ppy = (periods_per_year as f64).sqrt();

    let mut equity = Vec::with_capacity(len);
    let mut eq = 1.0f64;
    for &p in flat {
        eq *= (p as f64).exp();
        equity.push(eq);
    }

    let mut rolling: Vec<Option<f64>> = Vec::with_capacity(len);
    for i in 0..len {
        if i + 1 < window {
            rolling.push(None);
            continue;
        }
        let w = &flat[i + 1 - window..=i];
        let mean = w.iter().map(|&x| x as f64).sum::<f64>() / window as f64;
        let var = w
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / window as f64;
        let sd = var.sqrt();
        rolling.push(if sd > 1e-12 { Some(mean / sd * ppy) } else { None });
    }

    // 抽稀
    let stride = (len / EQUITY_MAX_POINTS).max(1);
    let pick = |v: Vec<Option<f64>>| -> Vec<Option<f64>> {
        v.into_iter().step_by(stride).collect()
    };
    let equity_o: Vec<Option<f64>> = equity.into_iter().map(Some).collect();
    let time: Vec<i64> = times.iter().copied().step_by(stride).collect();
    let equity: Vec<f64> = pick(equity_o).into_iter().flatten().collect();
    let rolling_sharpe = pick(rolling);

    EquityCurve { time, equity, rolling_sharpe, window }
}
