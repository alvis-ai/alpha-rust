//! vm.rs — StackVM（对应 model_core/vm.py）
//!
//! 后缀（逆波兰）token 序列 → 因子 [N, T]。
//! 特征 token 压栈特征序列；算子 token 弹 arity 个操作数计算后压栈。
//! 任何非法（栈深度不足/形状错误/未知 token）→ None。
//! 最终输出经三级标准化（截面 zscore → expanding 时序 zscore → 原值）。

use crate::ops::OP_SPECS;
use crate::tensor::Tensor2;
use crate::vocab::Vocab;

/// 恒正算子集（输出值域非负，连续使用退化因子为 beta）
pub const POSITIVE_ONLY_OPS: &[&str] = &["TS_RANK_5", "TS_RANK_10", "TS_RANK_20", "ABS"];

/// 感染传播算子：在恒正值域上使用时输出仍恒正
pub const INFECTED_PROPAGATING_OPS: &[&str] = &[
    "TS_RANK_5", "TS_RANK_10", "TS_RANK_20", "ABS", "TS_SUM_5", "TS_SUM_10", "TS_SUM_20",
    "TS_MEAN_5", "TS_MEAN_10", "TS_MEAN_20", "TS_MAX_10", "TS_MAX_20", "CLIP", "SQRT", "POWER",
    "SIGNED_LOG", "SIGMOID", "TANH_SQUASH", "WINSORIZE", "WMA", "EMA_5", "EMA_20", "DECAY",
    "DECAY_LINEAR_5", "TS_DECAY_EXP_5",
];

/// 恢复算子：能把恒正值域变回有正有负
pub const SIGN_RESTORE_OPS: &[&str] = &[
    "SUB", "DIV", "NEG", "GATE", "IF_GT", "TS_ZSCORE_10", "TS_ZSCORE_20", "CS_NEUTRALIZE",
    "CS_RANK", "CS_SCALE", "TS_STD_5", "TS_STD_10", "TS_STD_20", "TS_CORR_10", "TS_SKEW_10",
    "TS_QUANTILE_10", "DELTA", "DELTA_5", "MOMENTUM_5", "MOMENTUM_10",
];

pub struct StackVM<'v> {
    vocab: &'v Vocab,
    /// 恒正算子 token id 集合
    pub positive_only_ids: std::collections::HashSet<usize>,
}

impl<'v> StackVM<'v> {
    pub fn new(vocab: &'v Vocab) -> Self {
        let off = vocab.operator_offset();
        let positive_only_ids = OP_SPECS
            .iter()
            .enumerate()
            .filter(|(_, s)| POSITIVE_ONLY_OPS.contains(&s.name))
            .map(|(i, _)| i + off)
            .collect();
        StackVM { vocab, positive_only_ids }
    }

    pub fn op_name_set(ids: &[&str]) -> std::collections::HashSet<usize> {
        let off = crate::vocab::vocab().operator_offset();
        OP_SPECS
            .iter()
            .enumerate()
            .filter(|(_, s)| ids.contains(&s.name))
            .map(|(i, _)| i + off)
            .collect()
    }

    pub fn arity_of(&self, token: usize) -> Option<usize> {
        if token < self.vocab.operator_offset() {
            Some(0)
        } else {
            OP_SPECS.get(token - self.vocab.operator_offset()).map(|s| s.arity)
        }
    }

    /// 输出标准化（三级降级，对应 _normalize_output）
    fn normalize_output(x: Tensor2) -> Tensor2 {
        // 全局常数检测
        if x.std_all() < 1e-6 {
            return x;
        }

        // 1) 截面标准化（N>1）
        if x.n > 1 {
            let m = x.cs_mean();
            let sd = x.cs_std();
            let mut z = Tensor2::zeros(x.n, x.t);
            for i in 0..x.n {
                for j in 0..x.t {
                    z.set(i, j, (x.get(i, j) - m[j]) / sd[j].max(1e-8));
                }
            }
            if z.std_all() >= 0.3 {
                return z.clamp(-3.0, 3.0);
            }
        }

        // 2) expanding 时序标准化（因果）
        let mut z = Tensor2::zeros(x.n, x.t);
        for i in 0..x.n {
            let s = x.row(i);
            let d = z.row_mut(i);
            let mut sum = 0.0f32;
            let mut sumsq = 0.0f32;
            for j in 0..x.t {
                sum += s[j];
                sumsq += s[j] * s[j];
                let cnt = (j + 1) as f32;
                let mean = sum / cnt;
                let var = (sumsq / cnt - mean * mean).max(1e-8);
                d[j] = (s[j] - mean) / var.sqrt();
            }
        }
        if z.std_all() >= 0.1 {
            return z.clamp(-3.0, 3.0);
        }

        // 3) 两级均失败：返回原值（由 engine 常数过滤拦截）
        x
    }

    /// 执行公式。`features` 索引 = 特征 token id；返回 None 表示非法公式。
    pub fn execute(&self, formula: &[usize], features: &[Tensor2]) -> Option<Tensor2> {
        let off = self.vocab.operator_offset();
        let mut stack: Vec<Tensor2> = Vec::with_capacity(8);
        for &token in formula {
            if token < off {
                let feat = features.get(token)?.clone();
                stack.push(feat);
            } else {
                let spec = OP_SPECS.get(token - off)?;
                if stack.len() < spec.arity {
                    return None;
                }
                let mut args: Vec<Tensor2> = Vec::with_capacity(spec.arity);
                for _ in 0..spec.arity {
                    // 安全：上面已检查深度
                    args.push(stack.pop().unwrap());
                }
                args.reverse();
                // 形状校验（对应 _with_shape_check / ShapeError → 非法）
                if spec.arity >= 2 {
                    let shape0 = (args[0].n, args[0].t);
                    if args.iter().any(|a| (a.n, a.t) != shape0) {
                        return None;
                    }
                }
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    (spec.f)(&args)
                }))
                .ok()?;
                stack.push(res.nan_to_num(0.0, 1.0, -1.0));
            }
        }
        if stack.len() == 1 {
            Some(Self::normalize_output(stack.pop().unwrap()))
        } else {
            None
        }
    }
}

/// 公式结构校验（感染模型，对应 validate_formula_structure）。返回违规原因列表。
pub fn validate_formula_structure(formula: &[usize], vocab: &Vocab) -> Vec<String> {
    let off = vocab.operator_offset();
    let mut violations = Vec::new();
    let mut infected = false;
    let mut chain_len = 0usize;
    let mut last_positive = "";

    for (i, &token) in formula.iter().enumerate() {
        if token < off {
            continue;
        }
        let name = vocab.token_name(token).unwrap_or("?");
        if POSITIVE_ONLY_OPS.contains(&name) {
            if !infected {
                infected = true;
                last_positive = name;
            }
            chain_len += 1;
        } else if infected && SIGN_RESTORE_OPS.contains(&name) {
            infected = false;
            chain_len = 0;
            last_positive = "";
        } else if infected && INFECTED_PROPAGATING_OPS.contains(&name) {
            chain_len += 1;
            if chain_len >= 3 {
                violations.push(format!(
                    "步骤{i}: 恒正感染链过长（从 {last_positive} 起 {chain_len} 个传播算子）"
                ));
            }
        }
    }
    if infected && chain_len >= 2 {
        violations.push(format!("公式末尾处于恒正感染状态（链长 {chain_len}）"));
    }
    violations
}
