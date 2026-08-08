//! backtest.rs — 组合级回测评分（对应 model_core/backtest.py 的 MT5Backtest）
//!
//! 多目标评分：年化收益为主，Sortino/Calmar/IC稳定性/换手质量等为辅；
//! walk-forward 折评估 + OOS Sortino 门控。

use crate::config::ModelConfig;
use crate::signal::compute_target_positions_stateless;
use crate::tensor::{pearson, slice_mean, slice_std, Tensor2};

pub const H1_PERIODS_PER_YEAR: usize = 6240;
const SORTINO_CLIP: f32 = 20.0;
const SECONDS_PER_YEAR: f64 = 365.25 * 86400.0;

/// 从时间戳序列估计每年 bar 数（年化因子）
pub fn estimate_periods_per_year(times: &[i64]) -> usize {
    if times.len() < 2 {
        return H1_PERIODS_PER_YEAR;
    }
    let span = (times[times.len() - 1] - times[0]) as f64;
    if span <= 0.0 {
        return H1_PERIODS_PER_YEAR;
    }
    let years = span / SECONDS_PER_YEAR;
    if years <= 0.0 {
        return H1_PERIODS_PER_YEAR;
    }
    let ppy = times.len() as f64 / years;
    (ppy.round() as usize).clamp(10, 600000)
}

pub struct MT5Backtest {
    pub cost_rate: f32,
    pub periods_per_year: usize,
}

impl Default for MT5Backtest {
    fn default() -> Self {
        MT5Backtest { cost_rate: 0.0001, periods_per_year: H1_PERIODS_PER_YEAR }
    }
}

impl MT5Backtest {
    /// Sortino（截断 ±20；下行标准差地板 = 全序列 std 的 20%）
    pub fn sortino(&self, pnl_flat: &[f32]) -> f32 {
        if pnl_flat.is_empty() {
            return 0.0;
        }
        let mean = slice_mean(pnl_flat);
        let downside: Vec<f32> = pnl_flat.iter().copied().filter(|&x| x < 0.0).collect();
        let raw_std = if downside.is_empty() { 0.0 } else { slice_std(&downside) };
        let full_std = slice_std(pnl_flat).max(1e-8);
        let floor = (full_std * 0.2).max(1e-8);
        let downside_std = raw_std.max(floor);
        let s = mean / downside_std * (self.periods_per_year as f32).sqrt();
        s.clamp(-SORTINO_CLIP, SORTINO_CLIP)
    }

    pub fn sortino_t(&self, pnl: &Tensor2) -> f32 {
        self.sortino(&pnl.data)
    }

    /// Calmar = 年化收益 / 最大回撤（截断 ±10）
    pub fn calmar(&self, pnl: &Tensor2) -> f32 {
        let flat = &pnl.data;
        if flat.is_empty() {
            return 0.0;
        }
        let ann_ret = slice_mean(flat) * self.periods_per_year as f32;
        let mut cum = 0.0f32;
        let mut peak = f32::NEG_INFINITY;
        let mut max_dd = 0.0f32;
        for &p in flat {
            cum += p;
            peak = peak.max(cum);
            max_dd = max_dd.max(peak - cum);
        }
        let c = ann_ret / max_dd.max(1e-8);
        c.clamp(-10.0, 10.0)
    }

    /// 时序 IC 稳定性：每品种 factor[t] vs ret[t+1] 相关，mean/std（截断 ±3）
    pub fn ts_ic_stability(&self, factors: &Tensor2, target_ret: &Tensor2) -> f32 {
        let t = factors.t;
        if t < 10 {
            return 0.0;
        }
        let mut ics = Vec::new();
        for n in 0..factors.n {
            let x = &factors.row(n)[..t - 1];
            let y = &target_ret.row(n)[1..];
            if let Some(ic) = pearson(x, y) {
                ics.push(ic);
            }
        }
        if ics.is_empty() {
            return 0.0;
        }
        let m = slice_mean(&ics);
        let sd = slice_std(&ics);
        (m / (sd + 1e-6)).clamp(-3.0, 3.0)
    }

    /// 品种一致性奖惩
    fn symbol_consistency(
        &self,
        per_symbol_sortino: &[f32],
        per_symbol_trade_count: Option<&[usize]>,
        eval_bars: usize,
    ) -> f32 {
        let n = per_symbol_sortino.len();
        if n == 0 {
            return 0.0;
        }
        let min_trades = if eval_bars > 0 { (eval_bars / 100).max(5) } else { 5 };

        if let Some(counts) = per_symbol_trade_count {
            let n_inactive = counts.iter().filter(|&&c| c < min_trades).count();
            if n_inactive as f32 / n as f32 > 0.4 {
                return -3.0;
            }
        }

        if per_symbol_sortino.iter().any(|&s| s < -2.0) {
            return -2.0;
        }

        let active: Vec<f32> = match per_symbol_trade_count {
            Some(counts) => per_symbol_sortino
                .iter()
                .zip(counts.iter())
                .filter(|(_, &c)| c >= min_trades)
                .map(|(&s, _)| s)
                .collect(),
            None => per_symbol_sortino.to_vec(),
        };
        if active.is_empty() {
            return -3.0;
        }
        let n_positive = active.iter().filter(|&&s| s > 0.0).count();
        let ratio = n_positive as f32 / active.len() as f32;
        let mut score = if ratio < 0.6 {
            (ratio - 0.6) / 0.6
        } else {
            (ratio - 0.6) / 0.4
        };
        if ratio == 1.0 {
            score += 0.5;
        }
        score
    }

    /// 成本压力测试：2 倍成本下的 Sortino（截断 ±5）
    fn cost_stress(&self, position: &Tensor2, target_ret: &Tensor2) -> f32 {
        let prev = position.ts_delay(1);
        let turnover = position.sub(&prev).abs();
        let stressed = position
            .mul(target_ret)
            .sub(&turnover.scalar_mul(self.cost_rate * 2.0));
        self.sortino(&stressed.data).clamp(-5.0, 5.0)
    }

    /// 换手频率质量（连续仓位下 int(p) 截断恒为 0 → 实际恒 -2.0，与原版行为一致）
    fn turnover_quality(&self, position: &Tensor2) -> f32 {
        let mut all_runs: Vec<usize> = Vec::new();
        let mut total_trades = 0usize;
        for n in 0..position.n {
            let mut runs: Vec<usize> = Vec::new();
            let mut cur_len = 0usize;
            let mut cur_dir = 0i32;
            for &p in position.row(n) {
                let pi = p as i32; // 连续仓位 (-1,1) 截断后恒为 0（原版行为）
                if pi != 0 {
                    if pi == cur_dir {
                        cur_len += 1;
                    } else {
                        if cur_len > 0 {
                            runs.push(cur_len);
                        }
                        cur_dir = pi;
                        cur_len = 1;
                    }
                } else if cur_len > 0 {
                    runs.push(cur_len);
                    cur_dir = 0;
                    cur_len = 0;
                }
            }
            if cur_len > 0 {
                runs.push(cur_len);
            }
            total_trades += runs.len();
            all_runs.extend(runs);
        }
        let total_bars = position.n * position.t;
        let target_trades = total_bars as f32 / 12.0;
        let actual_ratio = total_trades as f32 / target_trades.max(1.0);
        let freq_score = if actual_ratio <= 0.0 {
            -2.0
        } else if actual_ratio < 0.05 {
            -2.0 + actual_ratio / 0.05
        } else if actual_ratio < 0.5 {
            -1.0 + (actual_ratio - 0.05) / 0.45
        } else if actual_ratio <= 2.0 {
            let log_r = actual_ratio.ln() / 2.0f32.ln();
            (-0.5 * log_r * log_r).exp()
        } else if actual_ratio <= 8.0 {
            0.5 - (actual_ratio - 2.0) / 6.0 * 1.5
        } else {
            -2.0
        };
        let hold_bonus = if all_runs.is_empty() {
            0.0
        } else {
            let avg_hold = all_runs.iter().sum::<usize>() as f32 / all_runs.len() as f32;
            ((avg_hold.max(1.0)).ln() / 30.0f32.ln() * 0.3).min(0.3)
        };
        freq_score + hold_bonus
    }

    /// Beta 中性惩罚：多空比例严重失衡扣分
    fn beta_neutral_penalty(&self, position: &Tensor2) -> f32 {
        let flat = &position.data;
        if flat.is_empty() {
            return 0.0;
        }
        let long_ratio =
            flat.iter().filter(|&&x| x > 0.05).count() as f32 / flat.len() as f32;
        let short_ratio =
            flat.iter().filter(|&&x| x < -0.05).count() as f32 / flat.len() as f32;
        let max_ratio = long_ratio.max(short_ratio);
        if max_ratio > 0.85 {
            -2.0 * (max_ratio - 0.85) / 0.15
        } else if max_ratio > 0.70 {
            -0.5 * (max_ratio - 0.70) / 0.15
        } else {
            0.0
        }
    }

    /// 前后一致性奖惩
    fn half_consistency_bonus(&self, pnl: &Tensor2) -> f32 {
        if pnl.t < 20 {
            return 0.0;
        }
        let half = pnl.t / 2;
        let s1 = self.sortino_t(&pnl.slice_t(0, half));
        let s2 = self.sortino_t(&pnl.slice_t(half, pnl.t));
        if s1 > 0.0 && s2 > 0.0 {
            0.5
        } else if s1 * s2 < 0.0 {
            -1.0
        } else {
            0.0
        }
    }

    /// 在场时间惩罚（仅下限）：平均持仓 < 10% 线性惩罚 [-2, 0)
    pub fn exposure_penalty(&self, position: &Tensor2) -> f32 {
        let flat = &position.data;
        if flat.is_empty() {
            return 0.0;
        }
        let exposure = flat.iter().map(|x| x.abs()).sum::<f32>() / flat.len() as f32;
        if exposure < 0.10 {
            (exposure / 0.10 - 1.0) * 2.0
        } else {
            0.0
        }
    }

    /// 梯度式换手率惩罚
    fn turnover_penalty(&self, turnover: &Tensor2) -> f32 {
        let mean_to = turnover.mean_all();
        -((mean_to - 0.2) * 3.0).clamp(0.0, 3.0)
    }

    /// 反转奖励（forex 模式）：低/负自相关加分
    fn reversal_bonus(&self, factors: &Tensor2) -> f32 {
        let mut scores = Vec::new();
        for n in 0..factors.n {
            let row = factors.row(n);
            if row.len() < 2 {
                continue;
            }
            let x = &row[..row.len() - 1];
            let y = &row[1..];
            let ac1 = pearson(x, y).unwrap_or(0.0);
            let mut bonus = 1.0 - ac1.abs();
            if ac1 < 0.0 {
                bonus += 0.5;
            }
            scores.push(bonus.clamp(-1.0, 2.0));
        }
        slice_mean(&scores)
    }

    /// 多空对称检查（forex 模式）
    fn symmetry_check(&self, position: &Tensor2) -> f32 {
        let flat = &position.data;
        if flat.is_empty() {
            return 0.0;
        }
        let long_ratio = flat.iter().filter(|&&x| x > 0.0).count() as f32 / flat.len() as f32;
        let short_ratio = flat.iter().filter(|&&x| x < 0.0).count() as f32 / flat.len() as f32;
        let deviation = (long_ratio - 0.5).abs() + (short_ratio - 0.5).abs();
        (1.0 - 2.0 * deviation).clamp(-1.0, 1.0)
    }

    /// 仓位与 PnL 公共计算
    pub fn pnl_of(&self, factors: &Tensor2, target_ret: &Tensor2) -> (Tensor2, Tensor2, Tensor2) {
        let position = compute_target_positions_stateless(factors);
        let prev = position.ts_delay(1);
        let turnover = position.sub(&prev).abs();
        let pnl = position
            .mul(target_ret)
            .sub(&turnover.scalar_mul(self.cost_rate));
        (position, turnover, pnl)
    }

    /// walk-forward 单折评估：(train_score, val_score)
    pub fn evaluate_fold(
        &self,
        factors: &Tensor2,
        target_ret: &Tensor2,
        train_start: usize,
        train_end: usize,
        val_start: usize,
        val_end: usize,
    ) -> (f32, f32) {
        let (position, turnover, pnl) = self.pnl_of(factors, target_ret);

        let pnl_train = pnl.slice_t(train_start, train_end);
        let pnl_val = pnl.slice_t(val_start, val_end);

        let train_bars = train_end - train_start;
        let train_score = self.multi_objective(
            &factors.slice_t(train_start, train_end),
            &target_ret.slice_t(train_start, train_end),
            &pnl_train,
            &position.slice_t(train_start, train_end),
            train_bars,
        ) + self.turnover_penalty(&turnover.slice_t(train_start, train_end));

        let val_bars = val_end - val_start;
        let base_val = self.multi_objective(
            &factors.slice_t(val_start, val_end),
            &target_ret.slice_t(val_start, val_end),
            &pnl_val,
            &position.slice_t(val_start, val_end),
            val_bars,
        );
        let oos_sor = self.sortino_t(&pnl_val);
        let mult = if oos_sor <= 0.0 {
            (0.5 + oos_sor * 0.4).max(0.1)
        } else {
            (1.0 + oos_sor * 0.1).min(1.2)
        };
        (train_score, base_val * mult)
    }

    /// 多目标评分（REWARD_MODE 分支与原版一致）
    pub fn multi_objective(
        &self,
        factors: &Tensor2,
        target_ret: &Tensor2,
        pnl: &Tensor2,
        position: &Tensor2,
        eval_bars: usize,
    ) -> f32 {
        let n = pnl.n;
        let ann_ret = pnl.mean_all() * self.periods_per_year as f32;
        let port_sortino = self.sortino_t(pnl);
        let port_calmar = self.calmar(pnl);
        let ts_ic = self.ts_ic_stability(factors, target_ret);
        let tq = self.turnover_quality(position);
        let exp_pen = self.exposure_penalty(position);
        let mode = ModelConfig::REWARD_MODE;

        if n == 1 {
            let beta_pen = self.beta_neutral_penalty(position);
            let consist = self.half_consistency_bonus(pnl);
            if mode == "forex" {
                let rev_bonus = self.reversal_bonus(factors);
                let sym_bonus = self.symmetry_check(position);
                return 0.25 * ann_ret
                    + 0.05 * port_sortino
                    + 0.05 * port_calmar
                    + 0.25 * ts_ic
                    + 0.20 * rev_bonus
                    + 0.15 * sym_bonus
                    + 0.05 * tq
                    + exp_pen
                    + beta_pen
                    + consist;
            }
            if mode == "ftmo" {
                return 0.80 * ann_ret
                    + 0.05 * port_sortino
                    + 0.10 * port_calmar
                    + 0.03 * ts_ic
                    + 0.02 * tq
                    + exp_pen
                    + beta_pen
                    + consist;
            }
            return 0.60 * ann_ret
                + 0.15 * port_sortino
                + 0.10 * port_calmar
                + 0.10 * ts_ic
                + 0.05 * tq
                + exp_pen
                + beta_pen
                + consist;
        }

        // 多品种模式
        let mut per_sym_sortino = Vec::new();
        let mut per_sym_trade_count = Vec::new();
        for i in 0..n {
            per_sym_sortino.push(self.sortino_t(&pnl.row_tensor(i)));
            let pos_n = position.row(i);
            let mut trades = 0usize;
            for j in 1..position.t {
                if (pos_n[j].abs() - pos_n[j - 1].abs()).abs() > 0.1 {
                    trades += 1;
                }
            }
            per_sym_trade_count.push(trades);
        }
        let sym_cons =
            self.symbol_consistency(&per_sym_sortino, Some(&per_sym_trade_count), eval_bars);
        let cost_s = self.cost_stress(position, target_ret);
        let beta_pen = self.beta_neutral_penalty(position);
        let consist = self.half_consistency_bonus(pnl);

        if mode == "ftmo" {
            return 0.75 * ann_ret
                + 0.05 * port_sortino
                + 0.10 * port_calmar
                + 0.02 * ts_ic
                + 0.03 * sym_cons
                + 0.02 * cost_s
                + 0.03 * tq
                + exp_pen
                + beta_pen
                + consist;
        }
        0.60 * ann_ret
            + 0.10 * port_sortino
            + 0.05 * port_calmar
            + 0.10 * ts_ic
            + 0.05 * sym_cons
            + 0.05 * cost_s
            + 0.05 * tq
            + exp_pen
            + beta_pen
            + consist
    }

    /// 非 walk-forward 评估（80/20 OOS 门控）：(score, mean_oos)
    pub fn evaluate(&self, factors: &Tensor2, target_ret: &Tensor2) -> (f32, f32) {
        let (position, turnover, pnl) = self.pnl_of(factors, target_ret);
        let t = factors.t;
        let split = (t as f32 * 0.8).floor() as usize;

        let mut score = self.multi_objective(
            &factors.slice_t(0, split),
            &target_ret.slice_t(0, split),
            &pnl.slice_t(0, split),
            &position.slice_t(0, split),
            split,
        ) + self.turnover_penalty(&turnover.slice_t(0, split));

        let pnl_oos = pnl.slice_t(split, t);
        let oos_sor = self.sortino_t(&pnl_oos);
        if oos_sor <= 0.0 {
            score *= (0.5 + oos_sor * 0.4).max(0.1);
        } else {
            score *= (1.0 + oos_sor * 0.1).min(1.2);
        }
        (score, pnl_oos.mean_all())
    }
}
