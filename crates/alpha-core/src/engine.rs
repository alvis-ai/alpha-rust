//! engine.rs — RL 训练引擎（对应 model_core/engine.py 的 AlphaEngine）
//!
//! 每步：采样 144 条新公式（约束采样）+ 48 条精英回放 → VM 执行 →
//! walk-forward 多目标评分 → REINFORCE（EMA baseline）→ 熵坍塌重启。
//! 支持取消标志、进度回调、检查点断点续训。

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use candle_core::{DType, Device, Result as CResult, Tensor, D};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::backtest::{estimate_periods_per_year, MT5Backtest};
use crate::checkpoint::{self, EngineState};
use crate::config::ModelConfig;
use crate::model::{AlphaGpt, NewtonSchulzLord};
use crate::ops::OP_SPECS;
use crate::signal::compute_target_positions_stateless;
use crate::strategy::{decode_formula, strategy_path_for_symbol, StrategyFile};
use crate::tensor::{pearson, slice_mean, slice_std, Tensor2};
use crate::vm::{StackVM, INFECTED_PROPAGATING_OPS, POSITIVE_ONLY_OPS, SIGN_RESTORE_OPS};
use crate::vocab::{vocab, Vocab};

// ── Walk-Forward 折叠 ────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Fold {
    pub train_start: usize,
    pub train_end: usize,
    pub val_start: usize,
    pub val_end: usize,
    pub gap: usize,
}

pub fn build_walk_forward_folds(t: usize, n_folds: usize, gap: usize) -> Vec<Fold> {
    let fold_size = t / n_folds;
    if fold_size < 2 {
        return vec![Fold { train_start: 0, train_end: t, val_start: 0, val_end: t, gap: 0 }];
    }
    let mut gap = gap;
    if fold_size * n_folds + gap * (n_folds - 1) > t {
        gap = (t.saturating_sub(fold_size * n_folds)) / n_folds;
    }
    let mut folds = Vec::new();
    for k in 1..n_folds {
        let train_end = fold_size * k;
        let val_start = train_end + gap;
        let val_end = if k < n_folds - 1 { val_start + fold_size } else { t };
        if val_start >= t || val_end > t {
            break;
        }
        folds.push(Fold { train_start: 0, train_end, val_start, val_end, gap });
    }
    if folds.is_empty() {
        return vec![Fold { train_start: 0, train_end: t, val_start: 0, val_end: t, gap: 0 }];
    }
    folds
}

/// 相邻重复 token 惩罚（0.3/次）
fn repetition_penalty(formula: &[usize]) -> f32 {
    if formula.is_empty() {
        return 0.0;
    }
    let mut penalty = 0.0;
    let mut count = 1;
    for i in 1..formula.len() {
        if formula[i] == formula[i - 1] {
            count += 1;
            if count >= 2 {
                penalty += 0.3;
            }
        } else {
            count = 1;
        }
    }
    penalty
}

// ── ConstrainedSampler ───────────────────────────────────────────────────

pub struct ConstrainedSampler {
    pub vocab_size: usize,
    pub feat_offset: usize,
    pub delta: Vec<i32>,
    pub positive_only_ids: std::collections::HashSet<usize>,
    pub infected_propagating_ids: std::collections::HashSet<usize>,
    pub sign_restore_ids: std::collections::HashSet<usize>,
}

impl ConstrainedSampler {
    pub fn new(v: &Vocab) -> Self {
        let off = v.operator_offset();
        let mut delta = Vec::with_capacity(v.size());
        for tid in 0..v.size() {
            if tid < off {
                delta.push(1);
            } else {
                let arity = OP_SPECS[tid - off].arity;
                delta.push(1 - arity as i32);
            }
        }
        let id_set = |names: &[&str]| -> std::collections::HashSet<usize> {
            OP_SPECS
                .iter()
                .enumerate()
                .filter(|(_, s)| names.contains(&s.name))
                .map(|(i, _)| i + off)
                .collect()
        };
        ConstrainedSampler {
            vocab_size: v.size(),
            feat_offset: off,
            delta,
            positive_only_ids: id_set(POSITIVE_ONLY_OPS),
            infected_propagating_ids: id_set(INFECTED_PROPAGATING_OPS),
            sign_restore_ids: id_set(SIGN_RESTORE_OPS),
        }
    }

    /// 合法 token 掩码（栈深度可行性 + 感染链约束）
    pub fn valid_mask(&self, stack_depth: i32, step_idx: usize, total_steps: usize, infected_chain_len: u32) -> Vec<bool> {
        let remaining = (total_steps - step_idx) as i32;
        let mut mask = vec![true; self.vocab_size];
        for tid in 0..self.vocab_size {
            let d = self.delta[tid];
            let new_depth = stack_depth + d;
            let mut valid = true;
            if new_depth < 1 {
                valid = false;
            } else {
                let min_future = new_depth + (remaining - 1) * (-2);
                let max_future = new_depth + (remaining - 1) * 1;
                if 1 < min_future || 1 > max_future {
                    valid = false;
                }
            }
            if valid && infected_chain_len >= 2 && self.infected_propagating_ids.contains(&tid) {
                valid = false;
            }
            if valid
                && infected_chain_len >= 3
                && (self.infected_propagating_ids.contains(&tid)
                    || self.positive_only_ids.contains(&tid))
            {
                valid = false;
            }
            mask[tid] = valid;
        }
        if !mask.iter().any(|&m| m) {
            for tid in 0..self.vocab_size {
                mask[tid] = stack_depth + self.delta[tid] >= 1;
            }
        }
        mask
    }

    pub fn update_infection(&self, token: usize, chain: u32) -> u32 {
        if self.positive_only_ids.contains(&token) {
            chain + 1
        } else if self.sign_restore_ids.contains(&token) {
            0
        } else if self.infected_propagating_ids.contains(&token) {
            if chain > 0 {
                chain + 1
            } else {
                0
            }
        } else {
            chain
        }
    }
}

// ── 训练数据 ─────────────────────────────────────────────────────────────

pub struct EngineData {
    /// 特征张量列表（索引 = 特征 token id），每个 [N, T]
    pub features: Vec<Tensor2>,
    /// target_ret [N, T]
    pub target_ret: Tensor2,
    /// unix 秒时间戳 [T]
    pub times: Vec<i64>,
    pub symbol: String,
    pub timeframe: String,
    pub data_file: String,
}

/// 由 open 价格计算 target_ret[t] = ln(open[t+2] / open[t+1])，末两位 0
pub fn compute_target_ret(open: &Tensor2) -> Tensor2 {
    let mut out = Tensor2::zeros(open.n, open.t);
    if open.t >= 3 {
        for i in 0..open.n {
            let s = open.row(i);
            let d = out.row_mut(i);
            for j in 0..open.t - 2 {
                let denom = if s[j + 1] == 0.0 { 1.0 } else { s[j + 1] };
                d[j] = (s[j + 2] / denom).ln();
            }
        }
    }
    out
}

// ── 进度与日志回调 ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct StepInfo {
    pub step: usize,
    pub end_step: usize,
    pub ok_cnt: usize,
    pub none_cnt: usize,
    pub const_cnt: usize,
    pub avg_reward: f32,
    pub avg_val: f32,
    pub ic_mean: f32,
    pub entropy: f32,
    pub ent_coeff: f32,
    pub best_score: f32,
    pub stagnation: usize,
    pub elite_pool_size: usize,
    pub restart_count: usize,
    pub init_entropy: f32,
    pub message: String,
}

pub type ProgressCb = Arc<dyn Fn(StepInfo) + Send + Sync>;
pub type LogCb = Arc<dyn Fn(&str) + Send + Sync>;

// ── AlphaEngine ──────────────────────────────────────────────────────────

pub struct AlphaEngine {
    pub varmap: VarMap,
    pub model: AlphaGpt,
    pub opt: AdamW,
    pub vm: StackVM<'static>,
    pub bt: MT5Backtest,
    pub sampler: ConstrainedSampler,
    pub lord: Option<NewtonSchulzLord>,

    pub best_score: f32,
    pub best_formula: Option<Vec<usize>>,
    best_snapshot: Option<Vec<(String, Tensor)>>,

    pub history: serde_json::Map<String, serde_json::Value>,
    pub restart_count: usize,
    factor_pool: Vec<(f32, usize, Tensor2)>,
    factor_pool_counter: usize,
    elite_pool: Vec<(f32, usize, Vec<usize>, usize)>, // (score, counter, tokens, birth)
    elite_counter: usize,
    reward_ema: Option<f32>,
    reward_ema_step: usize,
    best_update_step: usize,

    pub n_folds: usize,
    pub target_symbol: Option<String>,
    pub timeframe: Option<String>,
    pub data_file: Option<String>,

    device: Device,
    rng: StdRng,
    pub cancel: Arc<AtomicBool>,
    pub on_progress: Option<ProgressCb>,
    pub on_log: Option<LogCb>,
}

impl AlphaEngine {
    pub fn new(target_symbol: Option<String>, seed: u64) -> CResult<Self> {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let v = vocab();
        let model = AlphaGpt::new(vb, v.size())?;
        let opt = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01 },
        )?;
        Ok(AlphaEngine {
            varmap,
            model,
            opt,
            vm: StackVM::new(v),
            bt: MT5Backtest::default(),
            sampler: ConstrainedSampler::new(v),
            lord: Some(NewtonSchulzLord::default()),
            best_score: f32::NEG_INFINITY,
            best_formula: None,
            best_snapshot: None,
            history: serde_json::Map::new(),
            restart_count: 0,
            factor_pool: Vec::new(),
            factor_pool_counter: 0,
            elite_pool: Vec::new(),
            elite_counter: 0,
            reward_ema: None,
            reward_ema_step: 0,
            best_update_step: 0,
            n_folds: 5,
            target_symbol,
            timeframe: None,
            data_file: None,
            device,
            rng: StdRng::seed_from_u64(seed),
            cancel: Arc::new(AtomicBool::new(false)),
            on_progress: None,
            on_log: None,
        })
    }

    fn log(&self, msg: impl Into<String>) {
        let m = msg.into();
        if let Some(cb) = &self.on_log {
            cb(&m);
        } else {
            println!("{m}");
        }
    }

    /// 时序 IC：每品种 factor[t] vs ret[t+1] 相关的均值与稳定性
    fn compute_ic(factor: &Tensor2, target_ret: &Tensor2) -> (f32, f32) {
        let t = factor.t;
        if t < 2 {
            return (0.0, 0.0);
        }
        let mut ics = Vec::new();
        for n in 0..factor.n {
            let x = &factor.row(n)[..t - 1];
            let y = &target_ret.row(n)[1..];
            if let Some(ic) = pearson(x, y) {
                ics.push(ic);
            }
        }
        if ics.is_empty() {
            return (0.0, 0.0);
        }
        let mean = slice_mean(&ics);
        let stab = if ics.len() >= 2 { mean / (slice_std(&ics) + 1e-6) } else { 0.0 };
        (mean, stab)
    }

    /// IC 门控
    fn apply_ic_gate(reward: f32, ic_mean: f32) -> f32 {
        let t = ModelConfig::IC_GATE_THRESH;
        if ic_mean > t {
            reward * ModelConfig::IC_GATE_MULT
        } else if ic_mean < -t {
            reward * ModelConfig::IC_NEG_MULT
        } else {
            reward
        }
    }

    fn update_elite_pool(&mut self, val_score: f32, formula: &[usize], step: usize) {
        let k = ModelConfig::ELITE_POOL_SIZE;
        // 同公式仅保留更高分
        for idx in 0..self.elite_pool.len() {
            if self.elite_pool[idx].2 == formula {
                if val_score <= self.elite_pool[idx].0 {
                    return;
                }
                self.elite_pool.remove(idx);
                break;
            }
        }
        let entry = (val_score, self.elite_counter, formula.to_vec(), step);
        self.elite_counter += 1;
        if self.elite_pool.len() < k {
            self.elite_pool.push(entry);
        } else if let Some((min_idx, min_score)) = self
            .elite_pool
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.0))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            if val_score > min_score {
                self.elite_pool[min_idx] = entry;
            }
        }
    }

    fn update_factor_pool(&mut self, val_score: f32, factor: Tensor2) {
        let k = ModelConfig::FACTOR_TOP_K;
        let entry = (val_score, self.factor_pool_counter, factor);
        self.factor_pool_counter += 1;
        if self.factor_pool.len() < k {
            self.factor_pool.push(entry);
        } else if let Some((min_idx, min_score)) = self
            .factor_pool
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.0))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            if val_score > min_score {
                self.factor_pool[min_idx] = entry;
            }
        }
    }

    fn apply_corr_penalty(&self, reward: f32, factor: &Tensor2) -> f32 {
        if self.factor_pool.is_empty() {
            return reward;
        }
        let f_flat = &factor.data;
        let f_std = slice_std(f_flat);
        if f_std < 1e-4 {
            return reward;
        }
        let f_mean = slice_mean(f_flat);
        let f_c: Vec<f32> = f_flat.iter().map(|&x| x - f_mean).collect();
        let f_norm: f32 = f_c.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-8;
        for (_, _, pf) in &self.factor_pool {
            let p_mean = slice_mean(&pf.data);
            let p_c: Vec<f32> = pf.data.iter().map(|&x| x - p_mean).collect();
            let p_norm: f32 = p_c.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-8;
            let cov: f32 = f_c.iter().zip(p_c.iter()).map(|(&a, &b)| a * b).sum();
            let corr = (cov / (f_norm * p_norm)).abs();
            if corr > ModelConfig::CORR_THRESHOLD {
                return reward * ModelConfig::CORR_PENALTY;
            }
        }
        reward
    }

    /// 初始位置 token 分布统计（用于日志）
    fn distribution_stats(&self) -> CResult<(f32, f32, f32)> {
        let inp = Tensor::zeros((1, 1), DType::U32, &self.device)?;
        let (logits, _, _) = self.model.forward(&inp)?;
        let mask = self.sampler.valid_mask(0, 0, ModelConfig::MAX_FORMULA_LEN, 0);
        let bias = mask_bias_row(&mask, &self.device)?;
        let masked = logits.broadcast_add(&bias)?;
        let probs = candle_nn::ops::softmax(&masked, D::Minus1)?.squeeze(0)?;
        let pv: Vec<f32> = probs.to_vec1()?;
        let mut ent = 0.0f32;
        for &p in &pv {
            if p > 0.0 {
                ent -= p * (p + 1e-12).ln();
            }
        }
        let kl_uniform = (self.sampler.vocab_size as f32).ln() - ent;
        let top1 = pv.iter().fold(0.0f32, |a, &b| a.max(b));
        Ok((ent, kl_uniform, top1))
    }

    /// 从 VarMap 深拷贝当前权重（快照）
    fn snapshot_weights(&self) -> Vec<(String, Tensor)> {
        self.varmap
            .data()
            .lock()
            .unwrap()
            .iter()
            .map(|(n, v)| (n.clone(), deep_copy(v.as_tensor())))
            .collect()
    }

    fn restore_weights(&mut self, snap: &[(String, Tensor)]) -> CResult<()> {
        let data = self.varmap.data().lock().unwrap().clone();
        for (n, t) in snap {
            if let Some(var) = data.get(n) {
                var.set(t)?;
            }
        }
        Ok(())
    }

    /// 熵坍塌重启：全随机重置 / 从快照恢复+部分层加噪 / 强扰动
    fn restart(&mut self, step: usize, ent_val: f32) -> CResult<()> {
        let stagnation = step.saturating_sub(self.best_update_step);
        let stagnation_ratio = stagnation as f32 / ModelConfig::STAGNATION_WINDOW.max(1) as f32;
        let base_noise = ModelConfig::RESTART_NOISE;
        let noise = if ModelConfig::ADAPTIVE_NOISE {
            let raw = base_noise
                + ModelConfig::NOISE_BOOST_FACTOR * 0.1 * stagnation_ratio.min(3.0);
            raw.clamp(ModelConfig::NOISE_MIN, ModelConfig::NOISE_MAX)
        } else {
            base_noise
        };

        let max_r = ModelConfig::MAX_RESTARTS;
        if self.restart_count < max_r {
            self.restart_count += 1;
            let do_full_reset =
                self.restart_count % ModelConfig::FULL_RESET_EVERY == 0 || ent_val < 0.3;
            if do_full_reset {
                self.random_reset()?;
                self.log(format!(
                    "[重启 {}/{} @ 第{}步] 模式=完全重置 停滞={} 熵={:.3}",
                    self.restart_count, max_r, step, stagnation, ent_val
                ));
            } else if let Some(snap) = self.best_snapshot.clone() {
                self.restore_weights(&snap)?;
                self.add_noise_to_layers(ModelConfig::PARTIAL_RESET_LAYERS, noise)?;
                self.log(format!(
                    "[重启 {}/{} @ 第{}步] 模式=部分层 噪声={:.4} 停滞={} 熵={:.3}",
                    self.restart_count, max_r, step, noise, stagnation, ent_val
                ));
            } else {
                self.add_noise_to_layers(&[], noise)?;
                self.log(format!(
                    "[重启 {}/{} @ 第{}步] 模式=全参数 噪声={:.4} 熵={:.3} | 无最优快照",
                    self.restart_count, max_r, step, noise, ent_val
                ));
            }
        } else {
            let hard_noise = ModelConfig::NOISE_MAX.min(noise * 2.0);
            if let Some(snap) = self.best_snapshot.clone() {
                self.restore_weights(&snap)?;
            }
            self.add_noise_to_layers(&[], hard_noise)?;
            self.log(format!(
                "[强重启 @ 第{}步] 已达最大重启次数={} 熵={:.3} 强噪声={:.4} 继续训练",
                step, max_r, ent_val, hard_noise
            ));
        }
        // 重建 optimizer（对应原版）
        self.opt = AdamW::new(
            self.varmap.all_vars(),
            ParamsAdamW { lr: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01 },
        )?;
        Ok(())
    }

    /// 全随机重新初始化（对应 reset_parameters 的近似）
    fn random_reset(&mut self) -> CResult<()> {
        let vars: Vec<(String, candle_core::Var)> =
            self.varmap.data().lock().unwrap().iter().map(|(n, v)| (n.clone(), v.clone())).collect();
        for (name, var) in vars {
            let w = var.as_tensor();
            let dims = w.dims();
            let new_w: Tensor = if name.contains("pos_emb") {
                Tensor::zeros(dims, DType::F32, &self.device)?
            } else if dims.len() == 2 {
                let fan_in = dims[1];
                // 注意：candle 的 Tensor::rand 按标量类型推导 dtype，
                // 必须用 f32 标量，否则产生 F64 张量并在 var.set 处报
                // "dtype mismatch in copy_strided"（DESIGN：全部张量 f32）
                let k = 1.0f32 / (fan_in as f32).sqrt();
                Tensor::rand(-k, k, dims, &self.device)?
            } else if dims.len() == 1 {
                if name.ends_with("weight") && name.contains("norm") {
                    Tensor::ones(dims, DType::F32, &self.device)?
                } else if name.ends_with("scale") {
                    Tensor::ones(dims, DType::F32, &self.device)?
                        .affine((HEAD_DIM_INIT as f64).powf(-0.5), 0.0)?
                } else {
                    Tensor::zeros(dims, DType::F32, &self.device)?
                }
            } else {
                continue;
            };
            var.set(&new_w)?;
        }
        Ok(())
    }

    /// 对匹配关键字的层加噪；keywords 为空则对所有参数加噪
    fn add_noise_to_layers(&mut self, keywords: &[&str], noise: f32) -> CResult<()> {
        let vars: Vec<(String, candle_core::Var)> =
            self.varmap.data().lock().unwrap().iter().map(|(n, v)| (n.clone(), v.clone())).collect();
        for (name, var) in vars {
            if !keywords.is_empty() && !keywords.iter().any(|k| name.contains(k)) {
                continue;
            }
            let w = var.as_tensor();
            let n = Tensor::randn(0.0f32, noise, w.dims(), &self.device)?;
            var.set(&(w + n)?)?;
        }
        Ok(())
    }

    /// 实时保存最优策略（best 更新时调用）
    fn save_strategy_live(&self) {
        let Some(formula) = &self.best_formula else { return };
        let Some(symbol) = &self.target_symbol else { return };
        let path = strategy_path_for_symbol(symbol);
        // 保留磁盘上更优结果
        if let Ok(existing) = StrategyFile::load(&path) {
            if let Some(old_score) = existing.best_score {
                if old_score > self.best_score {
                    return;
                }
            }
        }
        let sf = StrategyFile {
            vocab_version: vocab().version.clone(),
            symbol: Some(symbol.clone()),
            timeframe: self.timeframe.clone(),
            data_file: self.data_file.clone(),
            mode: self.data_file.as_ref().map(|_| "parquet_file".to_string()),
            formula: Some(formula.clone()),
            formula_decoded: Some(decode_formula(formula)),
            best_score: Some(self.best_score),
            train_steps: Some(ModelConfig::TRAIN_STEPS),
        };
        let _ = sf.save(&path);
    }

    fn save_history_live(&self) {
        let Some(symbol) = &self.target_symbol else { return };
        let path = format!("training_history_{symbol}.json");
        if let Ok(text) = serde_json::to_string(&serde_json::Value::Object(self.history.clone())) {
            let _ = std::fs::write(path, text);
        }
    }

    /// 当前状态导出（检查点保存用）
    pub fn export_state(&self, step: usize) -> EngineState {
        EngineState {
            step,
            vocab_version: vocab().version.clone(),
            best_score: self.best_score,
            best_formula: self.best_formula.clone(),
            restart_count: self.restart_count,
            elite_pool: self
                .elite_pool
                .iter()
                .map(|(s, _, toks, birth)| (*s, toks.clone(), *birth))
                .collect(),
            elite_counter: self.elite_counter,
            factor_pool: self
                .factor_pool
                .iter()
                .map(|(s, _, f)| (*s, f.data.clone(), f.n, f.t))
                .collect(),
            factor_pool_counter: self.factor_pool_counter,
            reward_ema: self.reward_ema,
            reward_ema_step: self.reward_ema_step,
            best_update_step: self.best_update_step,
            history: serde_json::Value::Object(self.history.clone()),
        }
    }

    /// 从检查点状态恢复（不含权重——权重由 checkpoint 模块另行加载）
    pub fn import_state(&mut self, state: &EngineState) {
        self.best_score = state.best_score;
        self.best_formula = state.best_formula.clone();
        self.restart_count = state.restart_count;
        self.elite_pool = state
            .elite_pool
            .iter()
            .enumerate()
            .map(|(i, (s, toks, birth))| (*s, i, toks.clone(), *birth))
            .collect();
        self.elite_counter = state.elite_counter;
        self.factor_pool = state
            .factor_pool
            .iter()
            .enumerate()
            .map(|(i, (s, data, n, t))| (*s, i, Tensor2::from_vec(*n, *t, data.clone())))
            .collect();
        self.factor_pool_counter = state.factor_pool_counter;
        self.reward_ema = state.reward_ema;
        self.reward_ema_step = state.reward_ema_step;
        self.best_update_step = state.best_update_step;
        if let serde_json::Value::Object(m) = &state.history {
            self.history = m.clone();
        }
    }

    fn snapshot_best(&mut self) {
        self.best_snapshot = Some(self.snapshot_weights());
    }

    /// 主训练循环
    pub fn train(
        &mut self,
        data: &EngineData,
        start_step: usize,
        end_step: Option<usize>,
    ) -> CResult<()> {
        let end_step = end_step.unwrap_or(ModelConfig::TRAIN_STEPS);
        let t_len = data.target_ret.t;
        let folds = build_walk_forward_folds(t_len, self.n_folds, ModelConfig::WF_GAP);
        let use_wf = !(folds.len() == 1
            && folds[0].train_start == 0
            && folds[0].train_end == t_len);

        if !data.times.is_empty() {
            self.bt.periods_per_year = estimate_periods_per_year(&data.times);
        }

        self.log(format!(
            "开始 Alpha 因子挖掘训练（Rust）... 词表={} 折数={} 年化={} bar/年",
            self.sampler.vocab_size,
            if use_wf { folds.len() } else { 1 },
            self.bt.periods_per_year
        ));

        let bs = ModelConfig::BATCH_SIZE;
        let n_elite = ((bs as f32 * ModelConfig::ELITE_REPLAY_FRAC) as usize).max(1);
        let n_new = bs - n_elite;
        let mut low_entropy_streak = 0usize;

        if start_step >= end_step {
            self.log(format!("[训练] 起始步 {start_step} 已达目标步 {end_step}，无需继续训练。"));
            return Ok(());
        }

        for step in start_step..end_step {
            if self.cancel.load(Ordering::Relaxed) {
                self.log(format!("[训练] 用户停止 @ 第{}步，保存检查点", step));
                checkpoint::save_checkpoint(self, step)?;
                self.save_history_live();
                return Ok(());
            }

            // ── Part A: 采样 n_new 条新公式 ───────────────────────────
            let mut inp: Vec<Vec<u32>> = vec![vec![0]; n_new];
            let mut lp_new: Vec<Tensor> = Vec::new();
            let mut ent_new: Vec<Tensor> = Vec::new();
            let mut seqs_new: Vec<Vec<usize>> = vec![Vec::new(); n_new];
            let mut sd = vec![0i32; n_new];
            let mut icl = vec![0u32; n_new];

            for si in 0..ModelConfig::MAX_FORMULA_LEN {
                let idx = batch_tensor(&inp, &self.device)?;
                let (logits, _, _) = self.model.forward(&idx)?;
                let masked = self.apply_masks(&logits, &sd, si, &icl)?;
                let probs = candle_nn::ops::softmax(&masked, D::Minus1)?;
                let logp = candle_nn::ops::log_softmax(&masked, D::Minus1)?;
                let probs_v: Vec<Vec<f32>> = probs.to_vec2()?;

                let mut actions = Vec::with_capacity(n_new);
                for b in 0..n_new {
                    let a = sample_from_probs(&mut self.rng, &probs_v[b]);
                    actions.push(a as u32);
                }
                let act_t = Tensor::from_vec(actions.clone(), (n_new, 1), &self.device)?;
                let lp = logp.gather(&act_t, 1)?.squeeze(1)?;
                lp_new.push(lp);
                let ent = (probs.clone() * logp.clone())?.sum(D::Minus1)?.neg()?;
                ent_new.push(ent);

                for b in 0..n_new {
                    let a = actions[b] as usize;
                    seqs_new[b].push(a);
                    inp[b].push(a as u32);
                    sd[b] += self.sampler.delta[a];
                    icl[b] = self.sampler.update_infection(a, icl[b]);
                }
            }

            // ── Part B: 精英回放 ──────────────────────────────────────
            let elite_formulas = self.sample_elites(n_elite, step, &seqs_new);
            let mut lp_elite: Vec<Tensor> = Vec::new();
            let mut ent_elite: Vec<Tensor> = Vec::new();
            if !elite_formulas.is_empty() {
                let ne = elite_formulas.len();
                let mut inp_e: Vec<Vec<u32>> = vec![vec![0]; ne];
                let mut sd_e = vec![0i32; ne];
                let mut icl_e = vec![0u32; ne];
                for si in 0..ModelConfig::MAX_FORMULA_LEN {
                    let idx = batch_tensor(&inp_e, &self.device)?;
                    let (logits, _, _) = self.model.forward(&idx)?;
                    let masked = self.apply_masks(&logits, &sd_e, si, &icl_e)?;
                    let probs = candle_nn::ops::softmax(&masked, D::Minus1)?;
                    let logp = candle_nn::ops::log_softmax(&masked, D::Minus1)?;
                    let actions: Vec<u32> =
                        elite_formulas.iter().map(|f| f[si] as u32).collect();
                    let act_t = Tensor::from_vec(actions, (ne, 1), &self.device)?;
                    lp_elite.push(logp.gather(&act_t, 1)?.squeeze(1)?);
                    let ent = (probs.clone() * logp.clone())?.sum(D::Minus1)?.neg()?;
                    ent_elite.push(ent);
                    for b in 0..ne {
                        let a = elite_formulas[b][si];
                        inp_e[b].push(a as u32);
                        sd_e[b] += self.sampler.delta[a];
                        icl_e[b] = self.sampler.update_infection(a, icl_e[b]);
                    }
                }
            }

            // ── Part C: 评估全部公式 ──────────────────────────────────
            let mut all_fmls: Vec<Vec<usize>> = seqs_new.clone();
            all_fmls.extend(elite_formulas.iter().cloned());
            let tot = all_fmls.len();
            let mut rewards = vec![0.0f32; tot];
            let mut val_scores = vec![0.0f32; tot];

            let mut ok_cnt = 0usize;
            let mut none_cnt = 0usize;
            let mut const_cnt = 0usize;
            let mut step_max_val = f32::NEG_INFINITY;
            let mut bic = Vec::new();
            let mut bsor = Vec::new();

            for (i, fml) in all_fmls.iter().enumerate() {
                let res = self.vm.execute(fml, &data.features);
                let Some(res) = res else {
                    rewards[i] = -5.0;
                    val_scores[i] = -5.0;
                    none_cnt += 1;
                    continue;
                };
                if res.std_all() < 1e-4 {
                    rewards[i] = -2.0;
                    val_scores[i] = -2.0;
                    const_cnt += 1;
                    continue;
                }
                ok_cnt += 1;

                let (train_score, val_score, ic_i) = if use_wf {
                    let mut trs = Vec::new();
                    let mut vls = Vec::new();
                    let mut ics = Vec::new();
                    for fold in &folds {
                        let (tr_sc, vl_sc) = self.bt.evaluate_fold(
                            &res,
                            &data.target_ret,
                            fold.train_start,
                            fold.train_end,
                            fold.val_start,
                            fold.val_end,
                        );
                        let (ic_m, _) = Self::compute_ic(
                            &res.slice_t(fold.train_start, fold.train_end),
                            &data.target_ret.slice_t(fold.train_start, fold.train_end),
                        );
                        let tr_adj = Self::apply_ic_gate(tr_sc, ic_m);
                        trs.push(ModelConfig::REWARD_ALPHA * tr_adj);
                        vls.push(vl_sc);
                        ics.push(ic_m);
                    }
                    (slice_mean(&trs), slice_mean(&vls), slice_mean(&ics))
                } else {
                    let (tr_sc, _) = self.bt.evaluate(&res, &data.target_ret);
                    let (ic_m, _) = Self::compute_ic(&res, &data.target_ret);
                    let tr_adj = Self::apply_ic_gate(ModelConfig::REWARD_ALPHA * tr_sc, ic_m);
                    (tr_adj, tr_adj, ic_m)
                };
                let (ic_full, _ic_stab) = Self::compute_ic(&res, &data.target_ret);

                rewards[i] = train_score;
                val_scores[i] = val_score;
                bic.push(ic_full);
                bsor.push(val_score);

                let rp = repetition_penalty(fml);
                if rp > 0.0 {
                    rewards[i] -= rp;
                    val_scores[i] -= rp;
                }
                rewards[i] = self.apply_corr_penalty(rewards[i], &res);
                val_scores[i] = self.apply_corr_penalty(val_scores[i], &res);

                let final_val = val_scores[i];
                if final_val > step_max_val {
                    step_max_val = final_val;
                }

                if final_val > self.best_score {
                    let train_val = rewards[i];
                    if train_val > 0.5 && final_val < train_val * 0.5 {
                        self.log(format!(
                            "[过拟合跳过 @ 第{step}步] 验证={final_val:.3} 训练={train_val:.3}"
                        ));
                    } else {
                        let pos = compute_target_positions_stateless(&res);
                        let exposure =
                            pos.data.iter().map(|x| x.abs()).sum::<f32>() / pos.data.len() as f32;
                        if exposure < 0.05 {
                            self.log(format!(
                                "[稀疏跳过 @ 第{step}步] 验证={final_val:.3} 暴露度={:.1}%",
                                exposure * 100.0
                            ));
                        } else {
                            let old_best = self.best_score;
                            self.best_score = final_val;
                            self.best_formula = Some(fml.clone());
                            self.snapshot_best();
                            self.best_update_step = step;
                            self.update_factor_pool(final_val, res.clone());
                            self.save_strategy_live();
                            self.log(format!(
                                "[!] 新最优 @ 第{step}步: 验证={final_val:.3} (原 {old_best:.3}) IC={ic_i:.4} 暴露度={:.1}% | {}",
                                exposure * 100.0,
                                decode_formula(fml)
                            ));
                        }
                    }
                }
                self.update_elite_pool(final_val, fml, step);
            }

            // ── Part D: REINFORCE 更新 ────────────────────────────────
            let batch_mean = slice_mean(&rewards);
            let batch_std = slice_std(&rewards).max(0.1);
            let use_ema = ModelConfig::REWARD_EMA_BASELINE
                && self.reward_ema_step >= ModelConfig::REWARD_EMA_WARMUP;
            let baseline = if use_ema { self.reward_ema.unwrap_or(batch_mean) } else { batch_mean };
            let adv: Vec<f32> =
                rewards.iter().map(|&r| (r - baseline) / (batch_std + 1e-5)).collect();
            self.reward_ema = Some(match self.reward_ema {
                None => batch_mean,
                Some(ema) => {
                    ModelConfig::REWARD_EMA_DECAY * ema
                        + (1.0 - ModelConfig::REWARD_EMA_DECAY) * batch_mean
                }
            });
            self.reward_ema_step += 1;

            let adv_new = Tensor::from_vec(adv[..n_new].to_vec(), n_new, &self.device)?;
            let adv_elite =
                Tensor::from_vec(adv[n_new..].to_vec(), tot - n_new, &self.device)?;

            let mut policy_loss = Tensor::zeros((), DType::F32, &self.device)?;
            for lp in &lp_new {
                let l = (lp.neg()? * &adv_new)?.mean_all()?;
                policy_loss = (policy_loss + l)?;
            }
            if !lp_elite.is_empty() && tot > n_new {
                for lp in &lp_elite {
                    let l = (lp.neg()? * &adv_elite)?
                        .affine(ModelConfig::ELITE_REWARD_SCALE as f64, 0.0)?
                        .mean_all()?;
                    policy_loss = (policy_loss + l)?;
                }
            }

            let mean_ent_new = Tensor::stack(&ent_new, 0)?.mean_all()?;
            let mean_ent = if !ent_elite.is_empty() {
                let mean_ent_elite = Tensor::stack(&ent_elite, 0)?.mean_all()?;
                ((mean_ent_new * (n_new as f64))? + (mean_ent_elite * ((tot - n_new) as f64))?)?
                    .affine(1.0 / tot as f64, 0.0)?
            } else {
                mean_ent_new
            };
            let ent_val = mean_ent.to_scalar::<f32>()?;
            let ent_coeff = ModelConfig::ENTROPY_COEFF_MAX
                / (1.0 + ent_val).powf(ModelConfig::ENTROPY_COEFF_POWER);
            let loss = (policy_loss - mean_ent.affine(ent_coeff as f64, 0.0)?)?;
            let loss = if ModelConfig::ENTROPY_FLOOR && ent_val < ModelConfig::ENTROPY_FLOOR_THRESH
            {
                let gap = ModelConfig::ENTROPY_FLOOR_THRESH - ent_val;
                (loss + Tensor::new(gap * ModelConfig::ENTROPY_FLOOR_LAMBDA, &self.device)?)?
            } else {
                loss
            };

            let mut grads = loss.backward()?;
            clip_grad_norm(&self.varmap, &mut grads, 1.0)?;
            self.opt.step(&grads)?;
            if let Some(lord) = &self.lord {
                let named: Vec<(String, candle_core::Var)> = self
                    .varmap
                    .data()
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(n, v)| (n.clone(), v.clone()))
                    .collect();
                lord.step(&named)?;
            }

            // ── Part E: 日志/历史/检查点 ──────────────────────────────
            let (init_ent, kl_uniform, _top1) = self.distribution_stats().unwrap_or((0.0, 0.0, 0.0));
            let avg_rew = batch_mean;
            let avg_val = slice_mean(&val_scores);
            let bim = slice_mean(&bic);
            let bsor_m = slice_mean(&bsor);
            let stagnation = step.saturating_sub(self.best_update_step);

            self.push_history(step, avg_rew, avg_val, bim, bsor_m, ent_val, init_ent, kl_uniform);

            let msg = format!(
                "[{}/{}] 新公式={} 精英={} | 有效={} 无效={} 常数={} | 奖励={:.3} 验证={:.3} | IC={:.4} | 熵={:.3}(系数={:.3}) | 最优={:.3} 停滞={} 精英池={} 重启={}",
                step + 1, end_step, n_new, elite_formulas.len(), ok_cnt, none_cnt, const_cnt,
                avg_rew, avg_val, bim, ent_val, ent_coeff, self.best_score, stagnation,
                self.elite_pool.len(), self.restart_count
            );
            if (step + 1) % 10 == 0 || step + 1 == end_step {
                self.log(msg.clone());
            }
            if let Some(cb) = &self.on_progress {
                cb(StepInfo {
                    step: step + 1,
                    end_step,
                    ok_cnt,
                    none_cnt,
                    const_cnt,
                    avg_reward: avg_rew,
                    avg_val,
                    ic_mean: bim,
                    entropy: ent_val,
                    ent_coeff,
                    best_score: self.best_score,
                    stagnation,
                    elite_pool_size: self.elite_pool.len(),
                    restart_count: self.restart_count,
                    init_entropy: init_ent,
                    message: msg,
                });
            }

            self.save_history_live();

            if (step + 1) % 20 == 0 || (step + 1) == end_step {
                checkpoint::save_checkpoint(self, step + 1)?;
            }

            // ── Part G: 熵坍塌检测与重启 ──────────────────────────────
            let collapse_thresh = ModelConfig::entropy_collapse_thresh(self.sampler.vocab_size);
            if ent_val < collapse_thresh {
                low_entropy_streak += 1;
            } else {
                low_entropy_streak = 0;
            }
            if low_entropy_streak >= ModelConfig::ENTROPY_COLLAPSE_STEPS {
                low_entropy_streak = 0;
                self.restart(step, ent_val)?;
            }
        }

        // 训练结束：保存最终策略与历史
        self.save_strategy_live();
        self.save_history_live();
        self.log(format!(
            "[完成] 训练结束！最优验证分数={:.4} 最优公式={} 重启={}次",
            self.best_score,
            self.best_formula.as_deref().map(decode_formula).unwrap_or_else(|| "无".into()),
            self.restart_count
        ));
        Ok(())
    }

    fn sample_elites(
        &mut self,
        n_elite: usize,
        step: usize,
        seqs_new: &[Vec<usize>],
    ) -> Vec<Vec<usize>> {
        if self.elite_pool.is_empty() || n_elite == 0 {
            return seqs_new.iter().take(n_elite).cloned().collect();
        }
        let mut weights = Vec::new();
        let mut scores = Vec::new();
        for (sc, _, _, birth) in &self.elite_pool {
            let age = step.saturating_sub(*birth);
            let decay = if ModelConfig::ELITE_DECAY {
                0.5f32.powf(age as f32 / ModelConfig::ELITE_DECAY_HALF_LIFE.max(1) as f32)
            } else {
                1.0
            };
            weights.push(decay);
            scores.push(*sc);
        }
        let ps_min = scores.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        let ps_max = scores.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let normalized: Vec<f32> = if ps_max > ps_min {
            scores.iter().map(|&s| (s - ps_min) / (ps_max - ps_min + 1e-8)).collect()
        } else {
            vec![1.0; scores.len()]
        };
        let temp = 0.5f32;
        let exp_s: Vec<f32> = weights
            .iter()
            .zip(normalized.iter())
            .map(|(&w, &s)| w * 2.0f32.powf(s / temp))
            .collect();
        let exp_sum: f32 = exp_s.iter().sum();
        let probs: Vec<f32> = exp_s.iter().map(|&e| e / exp_sum).collect();

        let mut out = Vec::with_capacity(n_elite);
        for _ in 0..n_elite {
            let idx = sample_from_probs(&mut self.rng, &probs);
            out.push(self.elite_pool[idx].2.clone());
        }
        out
    }

    fn apply_masks(
        &self,
        logits: &Tensor,
        sd: &[i32],
        step_idx: usize,
        icl: &[u32],
    ) -> CResult<Tensor> {
        let b = sd.len();
        let mut bias_rows = Vec::with_capacity(b);
        for i in 0..b {
            let mask = self.sampler.valid_mask(
                sd[i],
                step_idx,
                ModelConfig::MAX_FORMULA_LEN,
                icl[i],
            );
            bias_rows.push(mask_bias_row(&mask, &self.device)?);
        }
        let bias = Tensor::cat(&bias_rows, 0)?;
        logits.broadcast_add(&bias)
    }

    fn push_history(
        &mut self,
        step: usize,
        avg_reward: f32,
        avg_val: f32,
        ic_mean: f32,
        val_mean: f32,
        entropy: f32,
        init_entropy: f32,
        kl_uniform: f32,
    ) {
        let push = |h: &mut serde_json::Map<String, serde_json::Value>, key: &str, v: f64| {
            let entry = h
                .entry(key.to_string())
                .or_insert_with(|| serde_json::Value::Array(Vec::new()));
            if let serde_json::Value::Array(arr) = entry {
                arr.push(serde_json::Value::from(v));
            }
        };
        push(&mut self.history, "step", step as f64);
        push(&mut self.history, "avg_reward", avg_reward as f64);
        push(&mut self.history, "val_score", avg_val as f64);
        push(&mut self.history, "best_score", self.best_score as f64);
        push(&mut self.history, "ic_mean", ic_mean as f64);
        push(&mut self.history, "sortino", val_mean as f64);
        push(&mut self.history, "entropy", entropy as f64);
        push(&mut self.history, "init_entropy", init_entropy as f64);
        push(&mut self.history, "kl_uniform", kl_uniform as f64);
        push(&mut self.history, "elite_pool_size", self.elite_pool.len() as f64);
        push(&mut self.history, "restart_count", self.restart_count as f64);
    }
}

const HEAD_DIM_INIT: usize = crate::model::HEAD_DIM;

#[allow(dead_code)]
fn candle_err<E: std::fmt::Display>(e: E) -> candle_core::Error {
    candle_core::Error::Msg(e.to_string())
}

fn deep_copy(t: &Tensor) -> Tensor {
    // broadcast_add(0) 强制分配新存储（clone 只共享 Arc）
    t.broadcast_add(&Tensor::new(0.0f32, t.device()).expect("device")).expect("deep copy")
}

/// mask: true=合法 → 0，false → -1e9；返回 [1, vocab]
fn mask_bias_row(mask: &[bool], device: &Device) -> CResult<Tensor> {
    let data: Vec<f32> = mask.iter().map(|&m| if m { 0.0 } else { -1e9 }).collect();
    Tensor::from_vec(data, (1, mask.len()), device)
}

/// Vec<Vec<u32>> → [B, T] u32 张量
fn batch_tensor(inp: &[Vec<u32>], device: &Device) -> CResult<Tensor> {
    let b = inp.len();
    let t = inp[0].len();
    let flat: Vec<u32> = inp.iter().flatten().copied().collect();
    Tensor::from_vec(flat, (b, t), device)
}

fn sample_from_probs(rng: &mut StdRng, probs: &[f32]) -> usize {
    let r: f32 = rng.random();
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return i;
        }
    }
    probs.len() - 1
}

/// 梯度全局范数裁剪
fn clip_grad_norm(varmap: &VarMap, grads: &mut candle_core::backprop::GradStore, max_norm: f64) -> CResult<()> {
    let mut total_sq = 0.0f64;
    for var in varmap.all_vars() {
        if let Some(g) = grads.get(&var) {
            total_sq += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
    }
    let norm = total_sq.sqrt();
    if norm > max_norm {
        let scale = max_norm / norm;
        for var in varmap.all_vars() {
            if let Some(g) = grads.get(&var) {
                let clipped = g.affine(scale, 0.0)?;
                grads.insert(&var, clipped);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 回归：第 3 次熵坍塌重启（restart_count % FULL_RESET_EVERY == 0）走
    /// random_reset 完全重置路径。此前 `Tensor::rand(-k, k, ..)` 的 k 为 f64，
    /// candle 按标量类型推导 dtype → F64 张量，`Var::set` → copy_strided 报
    /// "dtype mismatch in copy_strided, lhs: F64, rhs: F32"（实盘 ~第 696 步崩溃）。
    #[test]
    fn restart_full_reset_stays_f32() {
        let mut engine = AlphaEngine::new(None, 42).unwrap();
        engine.snapshot_best();
        engine.restart_count = 2; // 模拟已完成 2 次重启（与实盘日志 重启=2 一致）
        // 第 3 次重启 → 3 % FULL_RESET_EVERY(3) == 0 → random_reset
        engine.restart(696, 0.66).unwrap();
        assert_eq!(engine.restart_count, 3);
        // DESIGN：全部张量 f32 —— 重置后所有参数必须仍为 F32
        for (name, var) in engine.varmap.data().lock().unwrap().iter() {
            assert_eq!(var.as_tensor().dtype(), DType::F32, "参数 {name} dtype 应为 F32");
        }
    }

    /// 第 1/2 次重启走"快照恢复 + 部分层加噪"路径（Tensor::randn f32），
    /// 同样不允许混入非 F32 dtype。
    #[test]
    fn restart_partial_reset_stays_f32() {
        let mut engine = AlphaEngine::new(None, 7).unwrap();
        engine.snapshot_best();
        engine.restart(100, 0.66).unwrap();
        assert_eq!(engine.restart_count, 1);
        for (name, var) in engine.varmap.data().lock().unwrap().iter() {
            assert_eq!(var.as_tensor().dtype(), DType::F32, "参数 {name} dtype 应为 F32");
        }
    }
}

