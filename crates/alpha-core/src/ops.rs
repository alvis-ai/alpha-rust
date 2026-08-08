//! ops.rs — 62 个算子（对应 model_core/ops.py，注册顺序即算子 token 偏移）
//!
//! 统一契约：输入 [N, T]、输出 [N, T]，严格因果（左 zero-pad），NaN-safe。
//! EMA 统一使用精确递推（见 features.rs 说明）。

use crate::features::ema;
use crate::tensor::Tensor2;

pub type OpFn = fn(&[Tensor2]) -> Tensor2;

pub struct OpSpec {
    pub name: &'static str,
    pub arity: usize,
    pub f: OpFn,
}

// ── 基础算子 ─────────────────────────────────────────────────────────────

fn op_add(a: &[Tensor2]) -> Tensor2 { a[0].add(&a[1]) }
fn op_sub(a: &[Tensor2]) -> Tensor2 { a[0].sub(&a[1]) }
fn op_mul(a: &[Tensor2]) -> Tensor2 { a[0].mul(&a[1]) }
fn op_div(a: &[Tensor2]) -> Tensor2 { a[0].binop(&a[1], |x, y| x / (y + 1e-6)) }
fn op_neg(a: &[Tensor2]) -> Tensor2 { a[0].neg() }
fn op_abs(a: &[Tensor2]) -> Tensor2 { a[0].abs() }
fn op_sign(a: &[Tensor2]) -> Tensor2 { a[0].sign() }

fn op_gate(a: &[Tensor2]) -> Tensor2 {
    a[0].binop_with(&a[1], &a[2], |c, x, y| if c > 0.0 { x } else { y })
}

fn op_jump(a: &[Tensor2]) -> Tensor2 {
    let x = &a[0];
    let mut out = Tensor2::zeros(x.n, x.t);
    for i in 0..x.n {
        let s = x.row(i);
        let d = out.row_mut(i);
        let mut sum = 0.0f32;
        let mut sumsq = 0.0f32;
        for j in 0..x.t {
            sum += s[j];
            sumsq += s[j] * s[j];
            let cnt = (j + 1) as f32;
            let mean = sum / cnt;
            let var = sumsq / cnt - mean * mean;
            let std = var.max(1e-12).sqrt() + 1e-6;
            d[j] = ((s[j] - mean) / std - 1.5).tanh();
        }
    }
    out
}

fn op_decay(a: &[Tensor2]) -> Tensor2 {
    let x = &a[0];
    x.add(&x.ts_delay(1).scalar_mul(0.8)).add(&x.ts_delay(2).scalar_mul(0.6))
}

fn op_delay1(a: &[Tensor2]) -> Tensor2 { a[0].ts_delay(1) }

fn op_max3(a: &[Tensor2]) -> Tensor2 {
    let x = &a[0];
    x.binop(&x.ts_delay(1), f32::max).binop(&x.ts_delay(2), f32::max)
}

// ── 时序算子 ─────────────────────────────────────────────────────────────

fn ts_mean_d(x: &Tensor2, d: usize) -> Tensor2 { x.rolling_mean(d) }
fn ts_std_d(x: &Tensor2, d: usize) -> Tensor2 { x.rolling_std(d).nan_to_num(0.0, 0.0, 0.0) }

fn ts_rank_d(x: &Tensor2, d: usize) -> Tensor2 {
    x.rolling_apply(d, |w| {
        let cur = w[w.len() - 1];
        let cnt = w.iter().filter(|&&v| v < cur).count();
        cnt as f32 / w.len() as f32
    })
    .nan_to_num(0.0, 0.0, 0.0)
}

fn ts_corr_10(x: &Tensor2, y: &Tensor2) -> Tensor2 {
    let d = 10;
    let inv = 1.0 / d as f32;
    let mut out = Tensor2::zeros(x.n, x.t);
    let mut bx = vec![0.0f32; d];
    let mut by = vec![0.0f32; d];
    for i in 0..x.n {
        let rx = x.row(i);
        let ry = y.row(i);
        let dst = out.row_mut(i);
        for j in 0..x.t {
            for k in 0..d {
                let idx = j as isize - (d as isize - 1) + k as isize;
                let (vx, vy) = if idx < 0 { (0.0, 0.0) } else { (rx[idx as usize], ry[idx as usize]) };
                bx[k] = vx;
                by[k] = vy;
            }
            let mx = bx.iter().sum::<f32>() * inv;
            let my = by.iter().sum::<f32>() * inv;
            let mut cov = 0.0;
            let mut vx = 0.0;
            let mut vy = 0.0;
            for k in 0..d {
                cov += (bx[k] - mx) * (by[k] - my);
                vx += (bx[k] - mx) * (bx[k] - mx);
                vy += (by[k] - my) * (by[k] - my);
            }
            let (sx, sy) = (vx.sqrt(), vy.sqrt());
            let mut v = cov / (sx * sy + 1e-8);
            if sx < 1e-6 || sy < 1e-6 {
                v = 0.0;
            }
            dst[j] = if v.is_finite() { v } else { 0.0 };
        }
    }
    out
}

fn op_ts_corr_10(a: &[Tensor2]) -> Tensor2 { ts_corr_10(&a[0], &a[1]) }

fn momentum(x: &Tensor2, short: usize) -> Tensor2 {
    ts_mean_d(x, short).sub(&ts_mean_d(x, 20))
}

fn op_momentum_5(a: &[Tensor2]) -> Tensor2 { momentum(&a[0], 5) }
fn op_momentum_10(a: &[Tensor2]) -> Tensor2 { momentum(&a[0], 10) }
fn op_ts_max_10(a: &[Tensor2]) -> Tensor2 { a[0].rolling_max(10) }
fn op_ts_min_10(a: &[Tensor2]) -> Tensor2 { a[0].rolling_min(10) }

fn op_wma(a: &[Tensor2]) -> Tensor2 {
    let x = &a[0];
    x.scalar_mul(3.0)
        .add(&x.ts_delay(1).scalar_mul(2.0))
        .add(&x.ts_delay(2))
        .scalar_div(6.0)
}

fn op_delay4(a: &[Tensor2]) -> Tensor2 { a[0].ts_delay(4) }

fn op_ema_5(a: &[Tensor2]) -> Tensor2 { ema(&a[0], 5) }
fn op_ema_20(a: &[Tensor2]) -> Tensor2 { ema(&a[0], 20) }

fn ts_quantile_d(x: &Tensor2, d: usize) -> Tensor2 {
    x.rolling_apply(d, |w| {
        let cur = w[w.len() - 1];
        let cnt = w.iter().filter(|&&v| v <= cur).count();
        cnt as f32 / w.len() as f32
    })
    .nan_to_num(0.5, 0.5, 0.5)
}

fn op_ts_quantile_10(a: &[Tensor2]) -> Tensor2 { ts_quantile_d(&a[0], 10) }

fn ts_skew_d(x: &Tensor2, d: usize) -> Tensor2 {
    let inv = 1.0 / d as f32;
    x.rolling_apply(d, |w| {
        let m = w.iter().sum::<f32>() * inv;
        let mut v2 = 0.0;
        let mut v3 = 0.0;
        for &val in w {
            v2 += (val - m) * (val - m);
            v3 += (val - m) * (val - m) * (val - m);
        }
        let s = (v2 * inv).sqrt() + 1e-6;
        (v3 * inv) / s.powi(3)
    })
    .nan_to_num(0.0, 0.0, 0.0)
}

fn op_ts_skew_10(a: &[Tensor2]) -> Tensor2 { ts_skew_d(&a[0], 10) }
fn op_ts_min_20(a: &[Tensor2]) -> Tensor2 { a[0].rolling_min(20) }
fn op_ts_max_20(a: &[Tensor2]) -> Tensor2 { a[0].rolling_max(20) }

fn delta_d(x: &Tensor2, d: usize) -> Tensor2 {
    x.sub(&x.ts_delay(d))
}

fn op_delta(a: &[Tensor2]) -> Tensor2 { delta_d(&a[0], 1) }
fn op_delta_5(a: &[Tensor2]) -> Tensor2 { delta_d(&a[0], 5) }

fn ts_arg_max_d(x: &Tensor2, d: usize) -> Tensor2 {
    x.rolling_apply(d, |w| {
        let mut mi = 0;
        let mut mv = f32::NEG_INFINITY;
        for (k, &v) in w.iter().enumerate() {
            if v > mv {
                mv = v;
                mi = k;
            }
        }
        mi as f32 / (d - 1).max(1) as f32
    })
}

fn ts_arg_min_d(x: &Tensor2, d: usize) -> Tensor2 {
    x.rolling_apply(d, |w| {
        let mut mi = 0;
        let mut mv = f32::INFINITY;
        for (k, &v) in w.iter().enumerate() {
            if v < mv {
                mv = v;
                mi = k;
            }
        }
        mi as f32 / (d - 1).max(1) as f32
    })
}

fn op_ts_arg_max_5(a: &[Tensor2]) -> Tensor2 { ts_arg_max_d(&a[0], 5) }
fn op_ts_arg_min_5(a: &[Tensor2]) -> Tensor2 { ts_arg_min_d(&a[0], 5) }

fn decay_linear(x: &Tensor2, d: usize) -> Tensor2 {
    let wsum: f32 = (1..=d).sum::<usize>() as f32;
    x.rolling_apply(d, |w| {
        w.iter()
            .enumerate()
            .map(|(k, &v)| v * (k + 1) as f32)
            .sum::<f32>()
            / wsum
    })
}

fn op_decay_linear_5(a: &[Tensor2]) -> Tensor2 { decay_linear(&a[0], 5) }

fn op_scale(a: &[Tensor2]) -> Tensor2 {
    let x = &a[0];
    let cumsum = x.abs().cumsum().scalar_add(1e-6);
    x.binop(&cumsum, |v, c| v / c)
}

fn ts_covariance(x: &Tensor2, y: &Tensor2, d: usize) -> Tensor2 {
    let inv = 1.0 / d as f32;
    let mut out = Tensor2::zeros(x.n, x.t);
    let mut bx = vec![0.0f32; d];
    let mut by = vec![0.0f32; d];
    for i in 0..x.n {
        let rx = x.row(i);
        let ry = y.row(i);
        let dst = out.row_mut(i);
        for j in 0..x.t {
            for k in 0..d {
                let idx = j as isize - (d as isize - 1) + k as isize;
                let (vx, vy) = if idx < 0 { (0.0, 0.0) } else { (rx[idx as usize], ry[idx as usize]) };
                bx[k] = vx;
                by[k] = vy;
            }
            let mx = bx.iter().sum::<f32>() * inv;
            let my = by.iter().sum::<f32>() * inv;
            let mut cov = 0.0;
            for k in 0..d {
                cov += (bx[k] - mx) * (by[k] - my);
            }
            dst[j] = cov * inv;
        }
    }
    out.nan_to_num(0.0, 0.0, 0.0)
}

fn op_covariance_10(a: &[Tensor2]) -> Tensor2 { ts_covariance(&a[0], &a[1], 10) }

fn ts_product(x: &Tensor2, d: usize) -> Tensor2 {
    let log_x = x.clamp_min(-0.999).log1p();
    log_x
        .rolling_sum(d)
        .map(|v| v.clamp(-10.0, 10.0).exp_m1())
        .nan_to_num(0.0, 0.0, 0.0)
}

fn op_product_5(a: &[Tensor2]) -> Tensor2 { ts_product(&a[0], 5) }

fn signed_power(x: &Tensor2, p: f32) -> Tensor2 {
    x.map(|v| v.signum() * v.abs().powf(p))
        .clamp(-1e9, 1e9)
        .nan_to_num(0.0, 0.0, 0.0)
}

fn op_signed_power_2(a: &[Tensor2]) -> Tensor2 { signed_power(&a[0], 2.0) }
fn op_power(a: &[Tensor2]) -> Tensor2 { signed_power(&a[0], 2.0) }

fn decay_exp(x: &Tensor2, d: usize, alpha: f32) -> Tensor2 {
    let weights: Vec<f32> = (0..d).map(|i| alpha * (1.0 - alpha).powi(i as i32)).collect();
    let wsum: f32 = weights.iter().sum();
    x.rolling_apply(d, |w| {
        w.iter()
            .rev()
            .zip(weights.iter())
            .map(|(&v, &wt)| v * wt)
            .sum::<f32>()
            / wsum
    })
}

fn op_ts_decay_exp_5(a: &[Tensor2]) -> Tensor2 { decay_exp(&a[0], 5, 0.5) }

// ── 截面算子 ─────────────────────────────────────────────────────────────

fn op_cs_rank(a: &[Tensor2]) -> Tensor2 { a[0].cs_rank() }
fn op_cs_scale(a: &[Tensor2]) -> Tensor2 { a[0].cs_scale() }
fn op_cs_neutralize(a: &[Tensor2]) -> Tensor2 { a[0].cs_neutralize() }

// ── Task3.3：时序求和/极值/幅度 ───────────────────────────────────────────

fn ts_sum_d(x: &Tensor2, d: usize) -> Tensor2 { x.rolling_sum(d).nan_to_num(0.0, 0.0, 0.0) }
fn op_ts_sum_5(a: &[Tensor2]) -> Tensor2 { ts_sum_d(&a[0], 5) }
fn op_ts_sum_10(a: &[Tensor2]) -> Tensor2 { ts_sum_d(&a[0], 10) }
fn op_ts_sum_20(a: &[Tensor2]) -> Tensor2 { ts_sum_d(&a[0], 20) }

fn op_min(a: &[Tensor2]) -> Tensor2 { a[0].binop(&a[1], f32::min).nan_to_num(0.0, 0.0, 0.0) }
fn op_max(a: &[Tensor2]) -> Tensor2 { a[0].binop(&a[1], f32::max).nan_to_num(0.0, 0.0, 0.0) }

fn op_signed_log(a: &[Tensor2]) -> Tensor2 {
    a[0].map(|x| x.signum() * x.abs().ln_1p()).nan_to_num(0.0, 0.0, 0.0)
}

fn op_sqrt(a: &[Tensor2]) -> Tensor2 { a[0].sqrt_abs().nan_to_num(0.0, 0.0, 0.0) }

// ── Task3.4：归一化与条件 ────────────────────────────────────────────────

fn ts_zscore_d(x: &Tensor2, w: usize) -> Tensor2 {
    let inv = 1.0 / w as f32;
    x.rolling_apply(w, |win| {
        let m = win.iter().sum::<f32>() * inv;
        let mut v = 0.0;
        for &val in win {
            v += (val - m) * (val - m);
        }
        let s = (v * inv).sqrt() + 1e-9;
        let cur = win[win.len() - 1];
        if s < 1e-9 + 1e-9 {
            0.0
        } else {
            (cur - m) / s
        }
    })
    .nan_to_num(0.0, 0.0, 0.0)
}

fn op_ts_zscore_10(a: &[Tensor2]) -> Tensor2 { ts_zscore_d(&a[0], 10) }
fn op_ts_zscore_20(a: &[Tensor2]) -> Tensor2 { ts_zscore_d(&a[0], 20) }

fn op_winsorize(a: &[Tensor2]) -> Tensor2 {
    let x = &a[0];
    let lo = x.rolling_quantile(20, 0.05);
    let hi = x.rolling_quantile(20, 0.95);
    x.binop_with(&lo, &hi, |v, l, h| {
        if (h - l) < 1e-9 {
            v
        } else {
            v.clamp(l, h)
        }
    })
    .nan_to_num(0.0, 0.0, 0.0)
}

fn op_clip(a: &[Tensor2]) -> Tensor2 { a[0].clamp(-3.0, 3.0) }

fn op_sigmoid(a: &[Tensor2]) -> Tensor2 {
    a[0]
        .map(|x| 2.0 / (1.0 + (-x).exp()) - 1.0)
        .nan_to_num(0.0, 1.0, -1.0)
}

fn op_tanh_squash(a: &[Tensor2]) -> Tensor2 { a[0].tanh().nan_to_num(0.0, 1.0, -1.0) }

fn op_if_gt(a: &[Tensor2]) -> Tensor2 {
    a[0].binop_with(&a[1], &a[2], |c, y, z| if c > 0.0 { y } else { z })
        .nan_to_num(0.0, 0.0, 0.0)
}

// ── 算子注册表（顺序 = token id - feat_offset）───────────────────────────

pub const OP_SPECS: &[OpSpec] = &[
    OpSpec { name: "ADD", arity: 2, f: op_add },
    OpSpec { name: "SUB", arity: 2, f: op_sub },
    OpSpec { name: "MUL", arity: 2, f: op_mul },
    OpSpec { name: "DIV", arity: 2, f: op_div },
    OpSpec { name: "NEG", arity: 1, f: op_neg },
    OpSpec { name: "ABS", arity: 1, f: op_abs },
    OpSpec { name: "SIGN", arity: 1, f: op_sign },
    OpSpec { name: "GATE", arity: 3, f: op_gate },
    OpSpec { name: "JUMP", arity: 1, f: op_jump },
    OpSpec { name: "DECAY", arity: 1, f: op_decay },
    OpSpec { name: "DELAY1", arity: 1, f: op_delay1 },
    OpSpec { name: "MAX3", arity: 1, f: op_max3 },
    OpSpec { name: "TS_MEAN_5", arity: 1, f: |a| ts_mean_d(&a[0], 5) },
    OpSpec { name: "TS_MEAN_10", arity: 1, f: |a| ts_mean_d(&a[0], 10) },
    OpSpec { name: "TS_MEAN_20", arity: 1, f: |a| ts_mean_d(&a[0], 20) },
    OpSpec { name: "TS_STD_5", arity: 1, f: |a| ts_std_d(&a[0], 5) },
    OpSpec { name: "TS_STD_10", arity: 1, f: |a| ts_std_d(&a[0], 10) },
    OpSpec { name: "TS_STD_20", arity: 1, f: |a| ts_std_d(&a[0], 20) },
    OpSpec { name: "TS_RANK_5", arity: 1, f: |a| ts_rank_d(&a[0], 5) },
    OpSpec { name: "TS_RANK_10", arity: 1, f: |a| ts_rank_d(&a[0], 10) },
    OpSpec { name: "TS_RANK_20", arity: 1, f: |a| ts_rank_d(&a[0], 20) },
    OpSpec { name: "TS_CORR_10", arity: 2, f: op_ts_corr_10 },
    OpSpec { name: "MOMENTUM_5", arity: 1, f: op_momentum_5 },
    OpSpec { name: "MOMENTUM_10", arity: 1, f: op_momentum_10 },
    OpSpec { name: "TS_MAX_10", arity: 1, f: op_ts_max_10 },
    OpSpec { name: "TS_MIN_10", arity: 1, f: op_ts_min_10 },
    OpSpec { name: "WMA", arity: 1, f: op_wma },
    OpSpec { name: "DELAY4", arity: 1, f: op_delay4 },
    OpSpec { name: "EMA_5", arity: 1, f: op_ema_5 },
    OpSpec { name: "EMA_20", arity: 1, f: op_ema_20 },
    OpSpec { name: "TS_QUANTILE_10", arity: 1, f: op_ts_quantile_10 },
    OpSpec { name: "TS_SKEW_10", arity: 1, f: op_ts_skew_10 },
    OpSpec { name: "TS_MIN_20", arity: 1, f: op_ts_min_20 },
    OpSpec { name: "TS_MAX_20", arity: 1, f: op_ts_max_20 },
    OpSpec { name: "DELTA", arity: 1, f: op_delta },
    OpSpec { name: "TS_ARG_MAX_5", arity: 1, f: op_ts_arg_max_5 },
    OpSpec { name: "TS_ARG_MIN_5", arity: 1, f: op_ts_arg_min_5 },
    OpSpec { name: "DECAY_LINEAR_5", arity: 1, f: op_decay_linear_5 },
    OpSpec { name: "SCALE", arity: 1, f: op_scale },
    OpSpec { name: "COVARIANCE_10", arity: 2, f: op_covariance_10 },
    OpSpec { name: "PRODUCT_5", arity: 1, f: op_product_5 },
    OpSpec { name: "SIGNED_POWER_2", arity: 1, f: op_signed_power_2 },
    OpSpec { name: "TS_DECAY_EXP_5", arity: 1, f: op_ts_decay_exp_5 },
    OpSpec { name: "DELTA_5", arity: 1, f: op_delta_5 },
    OpSpec { name: "CS_RANK", arity: 1, f: op_cs_rank },
    OpSpec { name: "CS_SCALE", arity: 1, f: op_cs_scale },
    OpSpec { name: "CS_NEUTRALIZE", arity: 1, f: op_cs_neutralize },
    OpSpec { name: "TS_SUM_5", arity: 1, f: op_ts_sum_5 },
    OpSpec { name: "TS_SUM_10", arity: 1, f: op_ts_sum_10 },
    OpSpec { name: "TS_SUM_20", arity: 1, f: op_ts_sum_20 },
    OpSpec { name: "MIN", arity: 2, f: op_min },
    OpSpec { name: "MAX", arity: 2, f: op_max },
    OpSpec { name: "POWER", arity: 1, f: op_power },
    OpSpec { name: "SIGNED_LOG", arity: 1, f: op_signed_log },
    OpSpec { name: "SQRT", arity: 1, f: op_sqrt },
    OpSpec { name: "TS_ZSCORE_10", arity: 1, f: op_ts_zscore_10 },
    OpSpec { name: "TS_ZSCORE_20", arity: 1, f: op_ts_zscore_20 },
    OpSpec { name: "WINSORIZE", arity: 1, f: op_winsorize },
    OpSpec { name: "CLIP", arity: 1, f: op_clip },
    OpSpec { name: "SIGMOID", arity: 1, f: op_sigmoid },
    OpSpec { name: "TANH_SQUASH", arity: 1, f: op_tanh_squash },
    OpSpec { name: "IF_GT", arity: 3, f: op_if_gt },
];
