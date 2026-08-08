//! features.rs — 65 个特征（对应 model_core/features.py，注册顺序即特征 id）
//!
//! 数值约定与原版一致：EPS=1e-9，rolling 严格因果（左 zero-pad），
//! robust_norm 窗口 200、clip ±5。
//! 已知偏差：EMA 统一使用精确递推（原版在 T≥2*w_full 时用卷积近似，max|Δ|<1e-4）。

use crate::tensor::{slice_mean, Tensor2};

pub const EPS: f32 = 1e-9;
pub const NORM_WINDOW: usize = 200;
pub const CLIP_BOUND: f32 = 5.0;

/// 原始 OHLCV 输入（[N, T]）
pub struct RawData {
    pub open: Tensor2,
    pub high: Tensor2,
    pub low: Tensor2,
    pub close: Tensor2,
    pub volume: Tensor2,
    /// unix 秒时间戳 [T]（用于年化因子估计）
    pub time: Vec<i64>,
}

// ── 基础 rolling 帮助函数 ────────────────────────────────────────────────

fn rolling_std_1e9(x: &Tensor2, w: usize) -> Tensor2 {
    let inv = 1.0 / w.max(1) as f32;
    x.rolling_apply(w, |win| {
        let m = win.iter().sum::<f32>() * inv;
        let var = win.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() * inv;
        var.sqrt() + 1e-9
    })
}

fn prev(x: &Tensor2) -> Tensor2 {
    // cat([x[:, :1], x[:, :-1]])：首步用当前值填充
    let mut out = Tensor2::zeros(x.n, x.t);
    for i in 0..x.n {
        let s = x.row(i);
        let d = out.row_mut(i);
        if x.t == 0 {
            continue;
        }
        d[0] = s[0];
        d[1..].copy_from_slice(&s[..x.t - 1]);
    }
    out
}

/// log 收益：ret[t] = ln(close[t] / (close[t-1] + eps))，首位 0
fn log_ret(close: &Tensor2) -> Tensor2 {
    let mut out = Tensor2::zeros(close.n, close.t);
    for i in 0..close.n {
        let s = close.row(i);
        let d = out.row_mut(i);
        for j in 1..close.t {
            d[j] = (s[j] / (s[j - 1] + EPS)).ln();
        }
    }
    out
}

/// k 期 log 动量，前 k 位 0
fn log_mom(close: &Tensor2, k: usize) -> Tensor2 {
    let mut out = Tensor2::zeros(close.n, close.t);
    for i in 0..close.n {
        let s = close.row(i);
        let d = out.row_mut(i);
        for j in k..close.t {
            d[j] = (s[j] / (s[j - k] + EPS)).ln();
        }
    }
    out
}

fn atr(close: &Tensor2, high: &Tensor2, low: &Tensor2, w: usize) -> Tensor2 {
    let pc = prev(close);
    let tr = high
        .sub(low)
        .binop(&high.sub(&pc).abs().binop(&low.sub(&pc).abs(), f32::max), f32::max);
    tr.rolling_mean(w)
}

fn rvol(close: &Tensor2, w: usize) -> Tensor2 {
    rolling_std_1e9(&log_ret(close), w)
}

fn ac_lag(close: &Tensor2, w: usize, lag: usize) -> Tensor2 {
    // lag 阶自相关：窗口 w+lag，x=前 w 个，y=后 w 个
    let ret = log_ret(close);
    ret.rolling_apply(w + lag, |win| {
        let x = &win[..w];
        let y = &win[lag..];
        let mx = slice_mean(x);
        let my = slice_mean(y);
        let mut cov = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        for k in 0..w {
            cov += (x[k] - mx) * (y[k] - my);
            vx += (x[k] - mx) * (x[k] - mx);
            vy += (y[k] - my) * (y[k] - my);
        }
        let v = cov / (vx.sqrt() * vy.sqrt() + 1e-8);
        if v.is_finite() {
            v
        } else {
            0.0
        }
    })
}

fn linear_slope(x: &Tensor2, w: usize) -> Tensor2 {
    // tc = arange(w) - mean；tvar 常量
    let w_f = w as f32;
    let t_mean = (w_f - 1.0) / 2.0;
    let tc: Vec<f32> = (0..w).map(|i| i as f32 - t_mean).collect();
    let tvar: f32 = tc.iter().map(|v| v * v).sum();
    x.rolling_apply(w, |win| {
        let xm = slice_mean(win);
        let slope: f32 = win
            .iter()
            .zip(tc.iter())
            .map(|(&v, &c)| (v - xm) * c)
            .sum::<f32>()
            / (tvar + EPS);
        let s = slope / (xm + EPS);
        if s.is_finite() {
            s
        } else {
            0.0
        }
    })
}

fn rsi(close: &Tensor2, w: usize) -> Tensor2 {
    let pc = prev(close);
    let diff = close.sub(&pc);
    let gains = diff.clamp_min(0.0);
    let losses = diff.map(|x| (-x).max(0.0));
    let avg_g = gains.rolling_mean(w);
    let avg_l = losses.rolling_mean(w);
    avg_g.binop(&avg_l, |g, l| {
        let rs = (g + 1e-9) / (l + 1e-9);
        let rsi = 100.0 - 100.0 / (1.0 + rs);
        (rsi - 50.0) / 50.0
    })
}

fn ts_corr(x: &Tensor2, y: &Tensor2, w: usize) -> Tensor2 {
    let mut out = Tensor2::zeros(x.n, x.t);
    let inv = 1.0 / w as f32;
    for i in 0..x.n {
        let sx = x.row(i);
        let sy = y.row(i);
        let d = out.row_mut(i);
        let mut bx = vec![0.0f32; w];
        let mut by = vec![0.0f32; w];
        for j in 0..x.t {
            for k in 0..w {
                let idx = j as isize - (w as isize - 1) + k as isize;
                let (a, b) = if idx < 0 {
                    (0.0, 0.0)
                } else {
                    (sx[idx as usize], sy[idx as usize])
                };
                bx[k] = a;
                by[k] = b;
            }
            let mx = bx.iter().sum::<f32>() * inv;
            let my = by.iter().sum::<f32>() * inv;
            let mut cov = 0.0;
            let mut vx = 0.0;
            let mut vy = 0.0;
            for k in 0..w {
                cov += (bx[k] - mx) * (by[k] - my);
                vx += (bx[k] - mx) * (bx[k] - mx);
                vy += (by[k] - my) * (by[k] - my);
            }
            let (sx_, sy_) = (vx.sqrt(), vy.sqrt());
            let mut v = cov / (sx_ * sy_ + 1e-8);
            if sx_ < 1e-6 || sy_ < 1e-6 {
                v = 0.0;
            }
            d[j] = if v.is_finite() { v } else { 0.0 };
        }
    }
    out
}

/// 因果滚动 robust 归一化：median/MAD，clip ±5
fn robust_norm(x: &Tensor2, w: usize) -> Tensor2 {
    let med = x.rolling_median(w);
    let dev = x.sub(&med).abs();
    let mad = dev.rolling_median(w).scalar_add(1e-6);
    x.sub(&med)
        .binop(&mad, |a, b| (a / b).clamp(-CLIP_BOUND, CLIP_BOUND))
        .nan_to_num(0.0, 0.0, 0.0)
}

fn clean(x: Tensor2) -> Tensor2 {
    x.nan_to_num(0.0, 0.0, 0.0)
}

fn norm(x: Tensor2) -> Tensor2 {
    clean(robust_norm(&clean(x), NORM_WINDOW))
}

/// EMA（精确递推；原版 T≥2*w_full 时用卷积近似，偏差 <1e-4）
pub fn ema(x: &Tensor2, span: usize) -> Tensor2 {
    let alpha = 2.0 / (span as f32 + 1.0);
    let mut out = Tensor2::zeros(x.n, x.t);
    for i in 0..x.n {
        let s = x.row(i);
        let d = out.row_mut(i);
        if x.t == 0 {
            continue;
        }
        d[0] = s[0];
        for j in 1..x.t {
            d[j] = alpha * s[j] + (1.0 - alpha) * d[j - 1];
        }
    }
    out.nan_to_num(0.0, 0.0, 0.0)
}

fn trix(close: &Tensor2, span: usize) -> Tensor2 {
    let e3 = ema(&ema(&ema(close, span), span), span);
    let p = prev(&e3);
    e3.sub(&p).binop(&p, |a, b| a / (b.abs() + EPS))
}

fn vwap_dev(close: &Tensor2, high: &Tensor2, low: &Tensor2, volume: &Tensor2, w: usize) -> Tensor2 {
    let typical = high.add(low).add(close).scalar_div(3.0);
    let tpv = typical.mul(volume);
    let vwap = tpv
        .rolling_sum(w)
        .binop(&volume.rolling_sum(w), |a, b| a / (b + EPS));
    close.sub(&vwap).binop(&vwap, |a, b| a / (b + EPS))
}

fn boll_pos(close: &Tensor2, w: usize) -> (Tensor2, Tensor2) {
    let ma = close.rolling_mean(w);
    let std = rolling_std_1e9(close, w);
    let upper = ma.add(&std.scalar_mul(2.0));
    let lower = ma.sub(&std.scalar_mul(2.0));
    let pos = close
        .sub(&lower)
        .binop(&upper.sub(&lower), |a, b| (a / (b + EPS)).clamp(0.0, 1.0));
    let width = upper.sub(&lower).binop(&ma, |a, b| a / (b + EPS));
    (pos, width)
}

fn macd_hist(close: &Tensor2) -> Tensor2 {
    let macd = ema(close, 12).sub(&ema(close, 26));
    let signal = ema(&macd, 9);
    macd.sub(&signal)
}

fn obv_slope(close: &Tensor2, volume: &Tensor2, w: usize) -> Tensor2 {
    let pc = prev(close);
    let sign = close.sub(&pc).sign();
    let obv = sign.mul(volume).cumsum();
    linear_slope(&obv, w)
}

fn mfi(close: &Tensor2, high: &Tensor2, low: &Tensor2, volume: &Tensor2, w: usize) -> Tensor2 {
    let typical = high.add(low).add(close).scalar_div(3.0);
    let mf = typical.mul(volume);
    let pc = prev(&typical);
    let pos_mf = mf.binop(&typical.binop(&pc, |t, p| if t > p { 1.0 } else { 0.0 }), |a, b| a * b);
    let neg_mf = mf.binop(&typical.binop(&pc, |t, p| if t < p { 1.0 } else { 0.0 }), |a, b| a * b);
    let pos_sum = pos_mf.rolling_mean(w).scalar_mul(w as f32);
    let neg_sum = neg_mf.rolling_mean(w).scalar_mul(w as f32);
    pos_sum.binop(&neg_sum, |p, n| {
        let mfr = p / (n + EPS);
        let mfi = 100.0 - 100.0 / (1.0 + mfr);
        (mfi - 50.0) / 50.0
    })
}

fn willr(close: &Tensor2, high: &Tensor2, low: &Tensor2, w: usize) -> Tensor2 {
    let hw = high.rolling_max(w);
    let lw = low.rolling_min(w);
    hw.binop(&lw, |h, l| h - l).binop_with(close, &hw, |hl, h, c| {
        ((h - c) / (hl + EPS)).clamp(-1.0, 0.0)
    })
}

fn cci(close: &Tensor2, high: &Tensor2, low: &Tensor2, w: usize) -> Tensor2 {
    let typical = high.add(low).add(close).scalar_div(3.0);
    let ma = typical.rolling_mean(w);
    let inv = 1.0 / w as f32;
    let mad = typical.rolling_apply(w, |win| {
        let m = win.iter().sum::<f32>() * inv;
        win.iter().map(|&v| (v - m).abs()).sum::<f32>() * inv
    });
    typical.sub(&ma).binop(&mad, |a, b| {
        let cci = a / (0.015 * b + EPS);
        (cci / 200.0).clamp(-1.0, 1.0)
    })
}

fn roc(close: &Tensor2, w: usize) -> Tensor2 {
    let mut out = Tensor2::zeros(close.n, close.t);
    for i in 0..close.n {
        let s = close.row(i);
        let d = out.row_mut(i);
        for j in w..close.t {
            d[j] = s[j] / (s[j - w] + EPS) - 1.0;
        }
    }
    out
}

fn trend_strength(x: &Tensor2, w: usize) -> Tensor2 {
    let w_f = w as f32;
    let t_mean = (w_f - 1.0) / 2.0;
    let tc: Vec<f32> = (0..w).map(|i| i as f32 - t_mean).collect();
    let tvar: f32 = tc.iter().map(|v| v * v).sum();
    x.rolling_apply(w, |win| {
        let xm = slice_mean(win);
        let slope: f32 = win
            .iter()
            .zip(tc.iter())
            .map(|(&v, &c)| (v - xm) * c)
            .sum::<f32>()
            / (tvar + EPS);
        let mut ss_res = 0.0;
        let mut ss_tot = 0.0;
        for (k, &v) in win.iter().enumerate() {
            let pred = xm + slope * tc[k];
            ss_res += (v - pred) * (v - pred);
            ss_tot += (v - xm) * (v - xm);
        }
        let r2 = (1.0 - ss_res / (ss_tot + EPS)).clamp(0.0, 1.0);
        let out = slope / (xm + EPS) * r2;
        if out.is_finite() {
            out
        } else {
            0.0
        }
    })
}

fn ult_osc(close: &Tensor2, high: &Tensor2, low: &Tensor2) -> Tensor2 {
    let pc = prev(close);
    let tl = low.binop(&pc, |a, b| a.min(b));
    let th = high.binop(&pc, |a, b| a.max(b));
    let bp = close.sub(&tl);
    let tr = th.sub(&tl);
    let avg = |w: usize| bp.rolling_sum(w).binop(&tr.rolling_sum(w), |a, b| a / (b + EPS));
    let uo = avg(7)
        .scalar_mul(4.0)
        .add(&avg(14).scalar_mul(2.0))
        .add(&avg(28))
        .scalar_div(7.0);
    uo.map(|x| (x * 2.0 - 1.0).clamp(-1.0, 1.0))
}

// ── 特征计算函数（签名统一为 &RawData -> Tensor2）─────────────────────────

fn c_ret(r: &RawData) -> Tensor2 { norm(log_ret(&r.close)) }
fn c_ret5(r: &RawData) -> Tensor2 { norm(log_mom(&r.close, 5)) }
fn c_ret20(r: &RawData) -> Tensor2 { norm(log_mom(&r.close, 20)) }

fn c_ma_diff(r: &RawData) -> Tensor2 {
    let ma10 = r.close.rolling_mean(10);
    let ma30 = r.close.rolling_mean(30);
    norm(ma10.binop(&ma30, |a, b| a / (b + EPS) - 1.0))
}

fn c_slope20(r: &RawData) -> Tensor2 { norm(linear_slope(&r.close, 20)) }

fn c_atr(r: &RawData) -> Tensor2 {
    let a = atr(&r.close, &r.high, &r.low, 14);
    norm(clean(a.clamp_min(0.0)).log1p())
}

fn c_rvol(r: &RawData) -> Tensor2 {
    let v = rvol(&r.close, 20);
    norm(clean(v.clamp_min(0.0)).log1p())
}

fn c_hl_range(r: &RawData) -> Tensor2 {
    norm(r.high.sub(&r.low).binop(&r.close, |a, c| a / (c + EPS)))
}

fn c_vol_regime(r: &RawData) -> Tensor2 {
    let a = atr(&r.close, &r.high, &r.low, 14);
    let ma = a.rolling_mean(20);
    norm(a.binop(&ma, |x, m| x / (m + EPS) - 1.0))
}

fn c_dev(r: &RawData) -> Tensor2 {
    let ma = r.close.rolling_mean(20);
    norm(r.close.sub(&ma).binop(&ma, |a, b| a / (b + EPS)))
}

fn c_dev60(r: &RawData) -> Tensor2 {
    let ma = r.close.rolling_mean(60);
    norm(r.close.sub(&ma).binop(&ma, |a, b| a / (b + EPS)))
}

fn c_rsi14(r: &RawData) -> Tensor2 { clean(rsi(&r.close, 14).clamp(-1.0, 1.0)) }

fn c_pressure(r: &RawData) -> Tensor2 {
    clean(r.close.sub(&r.open).binop(&r.high.sub(&r.low), |a, b| {
        (a / (b + EPS)).clamp(-1.0, 1.0)
    }))
}

fn c_ac1(r: &RawData) -> Tensor2 { clean(ac_lag(&r.close, 20, 1).clamp(-1.0, 1.0)) }

fn c_vol_ratio(r: &RawData) -> Tensor2 {
    let ma = r.volume.rolling_mean(20);
    norm(r.volume.binop(&ma, |a, b| a / (b + EPS)))
}

fn c_vol_z(r: &RawData) -> Tensor2 {
    let ma = r.volume.rolling_mean(20);
    let sd = rolling_std_1e9(&r.volume, 20);
    clean(r.volume.sub(&ma).binop(&sd, |a, b| ((a) / (b + EPS)).clamp(-5.0, 5.0)))
}

fn c_pv_corr(r: &RawData) -> Tensor2 {
    let ret = c_ret(r);
    let vr = c_vol_ratio(r);
    let log_vr = clean(vr.clamp_min(-0.99)).log1p();
    clean(ts_corr(&ret, &log_vr, 10).clamp(-1.0, 1.0))
}

fn c_rel_ret5(r: &RawData) -> Tensor2 {
    let x = c_ret5(r);
    let m = x.cs_mean();
    norm(x.binop_broadcast_row(&m, |a, b| a - b))
}

fn c_rel_ret20(r: &RawData) -> Tensor2 {
    let x = c_ret20(r);
    let m = x.cs_mean();
    norm(x.binop_broadcast_row(&m, |a, b| a - b))
}

fn c_rel_vol(r: &RawData) -> Tensor2 {
    let x = c_rvol(r);
    let m = x.cs_mean();
    norm(x.binop_broadcast_row(&m, |a, b| a - b))
}

fn c_vwap_dev(r: &RawData) -> Tensor2 {
    norm(vwap_dev(&r.close, &r.high, &r.low, &r.volume, 20))
}

fn c_boll_pos(r: &RawData) -> Tensor2 { clean(boll_pos(&r.close, 20).0) }
fn c_boll_width(r: &RawData) -> Tensor2 { norm(boll_pos(&r.close, 20).1) }
fn c_macd_hist(r: &RawData) -> Tensor2 { norm(macd_hist(&r.close)) }
fn c_obv_slope(r: &RawData) -> Tensor2 { norm(obv_slope(&r.close, &r.volume, 20)) }

fn c_mfi14(r: &RawData) -> Tensor2 {
    clean(mfi(&r.close, &r.high, &r.low, &r.volume, 14).clamp(-1.0, 1.0))
}

fn c_willr14(r: &RawData) -> Tensor2 { clean(willr(&r.close, &r.high, &r.low, 14)) }
fn c_cci14(r: &RawData) -> Tensor2 { clean(cci(&r.close, &r.high, &r.low, 14)) }
fn c_roc12(r: &RawData) -> Tensor2 { norm(roc(&r.close, 12)) }

fn c_typical_dev(r: &RawData) -> Tensor2 {
    let typical = r.high.add(&r.low).add(&r.close).scalar_div(3.0);
    let ma = typical.rolling_mean(20);
    norm(typical.sub(&ma).binop(&ma, |a, b| a / (b + EPS)))
}

fn c_ema_ratio_12_26(r: &RawData) -> Tensor2 {
    let e12 = ema(&r.close, 12);
    let e26 = ema(&r.close, 26);
    norm(e12.binop(&e26, |a, b| a / (b + EPS) - 1.0))
}

fn c_trend_strength_50(r: &RawData) -> Tensor2 { norm(trend_strength(&r.close, 50)) }

fn c_price_pos_50(r: &RawData) -> Tensor2 {
    let mx = r.high.rolling_max(50);
    let mn = r.low.rolling_min(50);
    clean(r.close.sub(&mn).binop(&mx.sub(&mn), |a, b| (a / (b + EPS)).clamp(0.0, 1.0)))
}

fn c_trix_15(r: &RawData) -> Tensor2 { norm(trix(&r.close, 15)) }

fn c_ppo(r: &RawData) -> Tensor2 {
    let e12 = ema(&r.close, 12);
    let e26 = ema(&r.close, 26);
    norm(e12.sub(&e26).binop(&e26, |a, b| a / (b.abs() + EPS)))
}

fn c_ult_osc(r: &RawData) -> Tensor2 { clean(ult_osc(&r.close, &r.high, &r.low)) }

fn c_ret_accel(r: &RawData) -> Tensor2 {
    let ret5 = log_mom(&r.close, 5);
    norm(ret5.sub(&ret5.ts_delay(5)))
}

fn c_gk_vol(r: &RawData) -> Tensor2 {
    let ln2 = 2.0f32.ln();
    let bar = r
        .high
        .binop(&r.low, |h, l| 0.5 * ((h + EPS) / (l + EPS)).ln().powi(2))
        .sub(&r.close.binop(&r.open, |c, o| {
            (2.0 * ln2 - 1.0) * ((c + EPS) / (o + EPS)).ln().powi(2)
        }))
        .clamp_min(0.0);
    norm(clean(bar.rolling_mean(20).map(|x| x.sqrt())).log1p())
}

fn c_parkinson_vol(r: &RawData) -> Tensor2 {
    let ln2 = 2.0f32.ln();
    let bar = r
        .high
        .binop(&r.low, |h, l| (1.0 / (4.0 * ln2)) * ((h + EPS) / (l + EPS)).ln().powi(2))
        .clamp_min(0.0);
    norm(clean(bar.rolling_mean(20).map(|x| x.sqrt())).log1p())
}

fn c_yang_zhang_vol(r: &RawData) -> Tensor2 {
    let pc = prev(&r.close);
    let overnight = r.open.binop(&pc, |o, c| ((o + EPS) / (c + EPS)).ln().powi(2));
    let open_bar = r.open.binop(&r.close, |o, c| ((o + EPS) / (c + EPS)).ln().powi(2));
    let rs_bar = r
        .high
        .binop(&r.close, |h, c| ((h + EPS) / (c + EPS)).ln())
        .mul(&r.high.binop(&r.open, |h, o| ((h + EPS) / (o + EPS)).ln()))
        .add(
            &r.low
                .binop(&r.close, |l, c| ((l + EPS) / (c + EPS)).ln())
                .mul(&r.low.binop(&r.open, |l, o| ((l + EPS) / (o + EPS)).ln())),
        )
        .clamp_min(0.0);
    let yz = overnight.add(&open_bar).add(&rs_bar).scalar_div(3.0);
    norm(clean(yz.rolling_mean(20).clamp_min(0.0).map(|x| x.sqrt())).log1p())
}

fn c_rs_vol(r: &RawData) -> Tensor2 {
    let bar = r
        .high
        .binop(&r.close, |h, c| ((h + EPS) / (c + EPS)).ln())
        .mul(&r.high.binop(&r.open, |h, o| ((h + EPS) / (o + EPS)).ln()))
        .add(
            &r.low
                .binop(&r.close, |l, c| ((l + EPS) / (c + EPS)).ln())
                .mul(&r.low.binop(&r.open, |l, o| ((l + EPS) / (o + EPS)).ln())),
        );
    norm(clean(bar.rolling_mean(20).clamp_min(0.0).map(|x| x.sqrt())).log1p())
}

fn c_amihud_illiq(r: &RawData) -> Tensor2 {
    let ret = log_ret(&r.close);
    let illiq = ret.abs().binop(&r.volume, |a, v| a / (v + EPS));
    let m = illiq.rolling_mean(20);
    norm(clean(m.clamp_min(0.0)).log1p())
}

fn c_kyle_lambda(r: &RawData) -> Tensor2 {
    let ret = log_ret(&r.close);
    let abs_ret = ret.abs();
    let signed_vol = ret.sign().mul(&r.volume);
    let w = 20;
    let inv = 1.0 / w as f32;
    let mut out = Tensor2::zeros(ret.n, ret.t);
    let mut ba = vec![0.0f32; w];
    let mut bs = vec![0.0f32; w];
    for i in 0..ret.n {
        let ra = abs_ret.row(i);
        let rs = signed_vol.row(i);
        let d = out.row_mut(i);
        for j in 0..ret.t {
            for k in 0..w {
                let idx = j as isize - (w as isize - 1) + k as isize;
                let (a, b) = if idx < 0 { (0.0, 0.0) } else { (ra[idx as usize], rs[idx as usize]) };
                ba[k] = a;
                bs[k] = b;
            }
            let ma = ba.iter().sum::<f32>() * inv;
            let ms = bs.iter().sum::<f32>() * inv;
            let mut cov = 0.0;
            let mut var_s = 0.0;
            for k in 0..w {
                cov += (ba[k] - ma) * (bs[k] - ms);
                var_s += (bs[k] - ms) * (bs[k] - ms);
            }
            d[j] = cov / (var_s + EPS);
        }
    }
    norm(clean(out))
}

fn c_cmf_20(r: &RawData) -> Tensor2 {
    let mf_mul = r
        .close
        .sub(&r.low)
        .sub(&r.high.sub(&r.close))
        .binop(&r.high.sub(&r.low), |a, b| a / (b + EPS));
    let mfv = mf_mul.mul(&r.volume);
    clean(
        mfv.rolling_sum(20)
            .binop(&r.volume.rolling_sum(20), |a, b| (a / (b + EPS)).clamp(-1.0, 1.0)),
    )
}

fn c_ad_line_slope(r: &RawData) -> Tensor2 {
    let mf_mul = r
        .close
        .sub(&r.low)
        .sub(&r.high.sub(&r.close))
        .binop(&r.high.sub(&r.low), |a, b| a / (b + EPS));
    let ad = mf_mul.mul(&r.volume).cumsum();
    norm(clean(linear_slope(&ad, 20)))
}

fn stoch_k_raw(close: &Tensor2, high: &Tensor2, low: &Tensor2, w: usize) -> Tensor2 {
    let mx = high.rolling_max(w);
    let mn = low.rolling_min(w);
    close.sub(&mn).binop(&mx.sub(&mn), |a, b| a / (b + EPS))
}

fn c_stoch_k_14(r: &RawData) -> Tensor2 {
    clean(stoch_k_raw(&r.close, &r.high, &r.low, 14).map(|x| (x * 2.0 - 1.0).clamp(-1.0, 1.0)))
}

fn c_stoch_d_3(r: &RawData) -> Tensor2 {
    let k = stoch_k_raw(&r.close, &r.high, &r.low, 14);
    clean(k.rolling_mean(3).map(|x| (x * 2.0 - 1.0).clamp(-1.0, 1.0)))
}

fn c_aroon_osc_25(r: &RawData) -> Tensor2 {
    let w = 25;
    let up = r.high.rolling_apply(w, |win| {
        let mut mi = 0;
        let mut mv = f32::NEG_INFINITY;
        for (k, &v) in win.iter().enumerate() {
            if v > mv {
                mv = v;
                mi = k;
            }
        }
        let periods_since = (w - 1 - mi) as f32;
        (w as f32 - periods_since) / w as f32
    });
    let down = r.low.rolling_apply(w, |win| {
        let mut mi = 0;
        let mut mv = f32::INFINITY;
        for (k, &v) in win.iter().enumerate() {
            if v < mv {
                mv = v;
                mi = k;
            }
        }
        let periods_since = (w - 1 - mi) as f32;
        (w as f32 - periods_since) / w as f32
    });
    clean(up.sub(&down).clamp(-1.0, 1.0))
}

fn dmi_parts(close: &Tensor2, high: &Tensor2, low: &Tensor2, w: usize) -> (Tensor2, Tensor2) {
    let ph = prev(high);
    let pl = prev(low);
    let pc = prev(close);
    let dm_pos = high.sub(&ph).clamp_min(0.0);
    let dm_neg = pl.sub(low).clamp_min(0.0);
    let tr = high
        .sub(low)
        .binop(&high.sub(&pc).abs().binop(&low.sub(&pc).abs(), f32::max), f32::max);
    let tr_mean = tr.rolling_mean(w);
    let di_pos = dm_pos.rolling_mean(w).binop(&tr_mean, |a, b| a / (b + EPS));
    let di_neg = dm_neg.rolling_mean(w).binop(&tr_mean, |a, b| a / (b + EPS));
    (di_pos, di_neg)
}

fn c_dmi_adx_14(r: &RawData) -> Tensor2 {
    let (dp, dn) = dmi_parts(&r.close, &r.high, &r.low, 14);
    let dx = dp.sub(&dn).abs().binop(&dp.add(&dn), |a, b| a / (b + EPS));
    clean(dx.rolling_mean(14).clamp(0.0, 1.0))
}

fn c_dmi_diff_14(r: &RawData) -> Tensor2 {
    let (dp, dn) = dmi_parts(&r.close, &r.high, &r.low, 14);
    clean(dp.sub(&dn).clamp(-1.0, 1.0))
}

fn c_trix_signal(r: &RawData) -> Tensor2 {
    let t = trix(&r.close, 15);
    let s = t.rolling_mean(9);
    norm(clean(t.sub(&s)))
}

fn c_donchian_pos_20(r: &RawData) -> Tensor2 {
    let mx = r.high.rolling_max(20);
    let mn = r.low.rolling_min(20);
    clean(r.close.sub(&mn).binop(&mx.sub(&mn), |a, b| (a / (b + EPS)).clamp(0.0, 1.0)))
}

fn c_keltner_pos_20(r: &RawData) -> Tensor2 {
    let mid = ema(&r.close, 20);
    let a = atr(&r.close, &r.high, &r.low, 14);
    let rng = ema(&a, 20);
    let upper = mid.add(&rng.scalar_mul(2.0));
    let lower = mid.sub(&rng.scalar_mul(2.0));
    clean(r.close.sub(&lower).binop(&upper.sub(&lower), |a, b| (a / (b + EPS)).clamp(0.0, 1.0)))
}

fn c_ichimoku_kijun_dev(r: &RawData) -> Tensor2 {
    let kijun = r.high.rolling_max(26).add(&r.low.rolling_min(26)).scalar_div(2.0);
    norm(clean(r.close.sub(&kijun).binop(&kijun, |a, b| a / (b + EPS))))
}

fn c_ichimoku_tenkan_dev(r: &RawData) -> Tensor2 {
    let tenkan = r.high.rolling_max(9).add(&r.low.rolling_min(9)).scalar_div(2.0);
    norm(clean(r.close.sub(&tenkan).binop(&tenkan, |a, b| a / (b + EPS))))
}

fn c_supertrend_dir(r: &RawData) -> Tensor2 {
    let a = atr(&r.close, &r.high, &r.low, 14);
    let mid = r.high.add(&r.low).scalar_div(2.0);
    let upper = mid.add(&a.scalar_mul(1.5));
    let lower = mid.sub(&a.scalar_mul(1.5));
    let mut out = Tensor2::full(r.close.n, r.close.t, 1.0);
    for i in 0..r.close.n {
        let c = r.close.row(i);
        let u = upper.row(i);
        let l = lower.row(i);
        let d = out.row_mut(i);
        let mut prev_u = u.first().copied().unwrap_or(0.0);
        let mut prev_l = l.first().copied().unwrap_or(0.0);
        for j in 1..r.close.t {
            let mut dir = d[j - 1];
            if c[j] > prev_u {
                dir = 1.0;
            } else if c[j] < prev_l {
                dir = -1.0;
            }
            d[j] = dir;
            prev_u = u[j];
            prev_l = l[j];
        }
    }
    clean(out)
}

fn c_sar_dist(r: &RawData) -> Tensor2 {
    let e20 = ema(&r.close, 20);
    let e50 = ema(&r.close, 50);
    norm(clean(e20.sub(&e50)))
}

fn roll_moment_ret(close: &Tensor2, w: usize, moment: u32) -> Tensor2 {
    let ret = log_ret(close);
    let inv = 1.0 / w as f32;
    ret.rolling_apply(w, |win| {
        let m = win.iter().sum::<f32>() * inv;
        let mut v2 = 0.0;
        for &x in win {
            v2 += (x - m) * (x - m);
        }
        let std = (v2 * inv).sqrt();
        let mut vm = 0.0;
        for &x in win {
            vm += (x - m).powi(moment as i32);
        }
        vm * inv / (std.powi(moment as i32) + EPS)
    })
}

fn c_roll_skew_20(r: &RawData) -> Tensor2 { norm(clean(roll_moment_ret(&r.close, 20, 3))) }

fn c_roll_kurt_20(r: &RawData) -> Tensor2 {
    norm(clean(roll_moment_ret(&r.close, 20, 4).scalar_add(-3.0)))
}

fn c_hurst_50(r: &RawData) -> Tensor2 {
    let w = 50;
    let ret = log_ret(&r.close);
    let inv = 1.0 / w as f32;
    let ln_w = (w as f32).ln();
    clean(ret.rolling_apply(w, |win| {
        let m = win.iter().sum::<f32>() * inv;
        let mut acc = 0.0;
        let mut rmax = f32::NEG_INFINITY;
        let mut rmin = f32::INFINITY;
        let mut v2 = 0.0;
        for &x in win {
            let d = x - m;
            acc += d;
            rmax = rmax.max(acc);
            rmin = rmin.min(acc);
            v2 += d * d;
        }
        let range = rmax - rmin;
        let s = (v2 * inv).sqrt();
        let h = ((range / (s + EPS) + EPS).ln() / ln_w).clamp(0.0, 1.0);
        h * 2.0 - 1.0
    }))
}

fn c_fractal_dim_30(r: &RawData) -> Tensor2 {
    let w = 30;
    let close = &r.close;
    let diff = close.sub(&prev(close)).abs();
    let mad = diff.rolling_mean(w);
    let rng = close.rolling_max(w).sub(&close.rolling_min(w));
    let sqrt_w = (w as f32).sqrt();
    clean(rng.binop(&mad, |a, b| {
        let frac = (a / (b * sqrt_w + EPS)).clamp(0.0, 3.0);
        frac / 3.0 * 2.0 - 1.0
    }))
}

fn c_ac2(r: &RawData) -> Tensor2 { clean(ac_lag(&r.close, 20, 2).clamp(-1.0, 1.0)) }

fn c_ret_entropy_20(r: &RawData) -> Tensor2 {
    let w = 20;
    let ret = log_ret(&r.close);
    let inv = 1.0 / w as f32;
    let ln3 = 3.0f32.ln();
    clean(ret.rolling_apply(w, |win| {
        let mut p_pos = 0.0;
        let mut p_neg = 0.0;
        let mut p_zero = 0.0;
        for &x in win {
            if x > 0.0 {
                p_pos += inv;
            } else if x < 0.0 {
                p_neg += inv;
            } else {
                p_zero += inv;
            }
        }
        let h = |p: f32| -p * (p + EPS).ln();
        ((h(p_pos) + h(p_neg) + h(p_zero)) / ln3).clamp(0.0, 1.0)
    }))
}

fn c_cs_rank_ret5(r: &RawData) -> Tensor2 {
    let ret5 = log_mom(&r.close, 5);
    clean(ret5.cs_rank().clamp(0.0, 1.0))
}

fn c_cs_zscore_ret20(r: &RawData) -> Tensor2 {
    let ret20 = log_mom(&r.close, 20);
    if ret20.n == 1 {
        return clean(Tensor2::zeros(ret20.n, ret20.t));
    }
    let m = ret20.cs_mean();
    let sd = ret20.cs_std();
    let mut out = Tensor2::zeros(ret20.n, ret20.t);
    for i in 0..ret20.n {
        for j in 0..ret20.t {
            out.set(i, j, (ret20.get(i, j) - m[j]) / (sd[j] + EPS));
        }
    }
    norm(clean(out))
}

// ── 特征注册表（顺序 = token id）─────────────────────────────────────────

pub type FeatureFn = fn(&RawData) -> Tensor2;

pub struct FeatureSpec {
    pub name: &'static str,
    pub category: &'static str,
    pub compute: FeatureFn,
}

/// 全部 65 个特征（与原版 _FEATURE_DEFS 同序）
pub const FEATURE_DEFS: &[FeatureSpec] = &[
    FeatureSpec { name: "RET", category: "trend", compute: c_ret },
    FeatureSpec { name: "RET5", category: "trend", compute: c_ret5 },
    FeatureSpec { name: "RET20", category: "trend", compute: c_ret20 },
    FeatureSpec { name: "MA_DIFF", category: "trend", compute: c_ma_diff },
    FeatureSpec { name: "SLOPE20", category: "trend", compute: c_slope20 },
    FeatureSpec { name: "ATR", category: "volatility", compute: c_atr },
    FeatureSpec { name: "RVOL", category: "volatility", compute: c_rvol },
    FeatureSpec { name: "HL_RANGE", category: "volatility", compute: c_hl_range },
    FeatureSpec { name: "VOL_REGIME", category: "volatility", compute: c_vol_regime },
    FeatureSpec { name: "DEV", category: "reversal", compute: c_dev },
    FeatureSpec { name: "DEV60", category: "reversal", compute: c_dev60 },
    FeatureSpec { name: "RSI14", category: "reversal", compute: c_rsi14 },
    FeatureSpec { name: "PRESSURE", category: "reversal", compute: c_pressure },
    FeatureSpec { name: "AC1", category: "reversal", compute: c_ac1 },
    FeatureSpec { name: "VOL_RATIO", category: "volume", compute: c_vol_ratio },
    FeatureSpec { name: "VOL_Z", category: "volume", compute: c_vol_z },
    FeatureSpec { name: "PV_CORR", category: "volume", compute: c_pv_corr },
    FeatureSpec { name: "REL_RET5", category: "cross_sectional", compute: c_rel_ret5 },
    FeatureSpec { name: "REL_RET20", category: "cross_sectional", compute: c_rel_ret20 },
    FeatureSpec { name: "REL_VOL", category: "cross_sectional", compute: c_rel_vol },
    FeatureSpec { name: "VWAP_DEV", category: "volume", compute: c_vwap_dev },
    FeatureSpec { name: "BOLL_POS", category: "channel", compute: c_boll_pos },
    FeatureSpec { name: "BOLL_WIDTH", category: "volatility", compute: c_boll_width },
    FeatureSpec { name: "MACD_HIST", category: "momentum", compute: c_macd_hist },
    FeatureSpec { name: "OBV_SLOPE", category: "volume", compute: c_obv_slope },
    FeatureSpec { name: "MFI14", category: "volume", compute: c_mfi14 },
    FeatureSpec { name: "WILLR_14", category: "reversal", compute: c_willr14 },
    FeatureSpec { name: "CCI_14", category: "reversal", compute: c_cci14 },
    FeatureSpec { name: "ROC_12", category: "momentum", compute: c_roc12 },
    FeatureSpec { name: "TYPICAL_DEV", category: "reversal", compute: c_typical_dev },
    FeatureSpec { name: "EMA_RATIO_12_26", category: "trend", compute: c_ema_ratio_12_26 },
    FeatureSpec { name: "TREND_STRENGTH_50", category: "trend", compute: c_trend_strength_50 },
    FeatureSpec { name: "PRICE_POS_50", category: "trend", compute: c_price_pos_50 },
    FeatureSpec { name: "TRIX_15", category: "momentum", compute: c_trix_15 },
    FeatureSpec { name: "PPO", category: "momentum", compute: c_ppo },
    FeatureSpec { name: "ULT_OSC", category: "momentum", compute: c_ult_osc },
    FeatureSpec { name: "RET_ACCEL", category: "momentum", compute: c_ret_accel },
    FeatureSpec { name: "GK_VOL", category: "volatility", compute: c_gk_vol },
    FeatureSpec { name: "PARKINSON_VOL", category: "volatility", compute: c_parkinson_vol },
    FeatureSpec { name: "YANG_ZHANG_VOL", category: "volatility", compute: c_yang_zhang_vol },
    FeatureSpec { name: "RS_VOL", category: "volatility", compute: c_rs_vol },
    FeatureSpec { name: "AMIHUD_ILLIQ", category: "volume", compute: c_amihud_illiq },
    FeatureSpec { name: "KYLE_LAMBDA", category: "volume", compute: c_kyle_lambda },
    FeatureSpec { name: "CMF_20", category: "volume", compute: c_cmf_20 },
    FeatureSpec { name: "AD_LINE_SLOPE", category: "volume", compute: c_ad_line_slope },
    FeatureSpec { name: "STOCH_K_14", category: "reversal", compute: c_stoch_k_14 },
    FeatureSpec { name: "STOCH_D_3", category: "reversal", compute: c_stoch_d_3 },
    FeatureSpec { name: "AROON_OSC_25", category: "reversal", compute: c_aroon_osc_25 },
    FeatureSpec { name: "DMI_ADX_14", category: "trend", compute: c_dmi_adx_14 },
    FeatureSpec { name: "DMI_DIFF_14", category: "trend", compute: c_dmi_diff_14 },
    FeatureSpec { name: "TRIX_SIGNAL", category: "momentum", compute: c_trix_signal },
    FeatureSpec { name: "DONCHIAN_POS_20", category: "channel", compute: c_donchian_pos_20 },
    FeatureSpec { name: "KELTNER_POS_20", category: "channel", compute: c_keltner_pos_20 },
    FeatureSpec { name: "ICHIMOKU_KIJUN_DEV", category: "channel", compute: c_ichimoku_kijun_dev },
    FeatureSpec { name: "ICHIMOKU_TENKAN_DEV", category: "channel", compute: c_ichimoku_tenkan_dev },
    FeatureSpec { name: "SUPERTREND_DIR", category: "channel", compute: c_supertrend_dir },
    FeatureSpec { name: "SAR_DIST", category: "channel", compute: c_sar_dist },
    FeatureSpec { name: "ROLL_SKEW_20", category: "statistical", compute: c_roll_skew_20 },
    FeatureSpec { name: "ROLL_KURT_20", category: "statistical", compute: c_roll_kurt_20 },
    FeatureSpec { name: "HURST_50", category: "statistical", compute: c_hurst_50 },
    FeatureSpec { name: "FRACTAL_DIM_30", category: "statistical", compute: c_fractal_dim_30 },
    FeatureSpec { name: "AC2", category: "statistical", compute: c_ac2 },
    FeatureSpec { name: "RET_ENTROPY_20", category: "statistical", compute: c_ret_entropy_20 },
    FeatureSpec { name: "CS_RANK_RET5", category: "cross_sectional", compute: c_cs_rank_ret5 },
    FeatureSpec { name: "CS_ZSCORE_RET20", category: "cross_sectional", compute: c_cs_zscore_ret20 },
];

/// 激活特征白名单（对应原版 active_features.json 机制）：
/// 工作目录下存在 active_features.json 时只保留名单内特征，否则全部 65 个。
pub fn active_feature_indices() -> Vec<usize> {
    let path = std::path::Path::new("active_features.json");
    if !path.exists() {
        return (0..FEATURE_DEFS.len()).collect();
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return (0..FEATURE_DEFS.len()).collect();
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (0..FEATURE_DEFS.len()).collect();
    };
    let names: Vec<String> = match &json {
        serde_json::Value::Object(map) => map
            .get("active_features")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default(),
        serde_json::Value::Array(a) => {
            a.iter().filter_map(|x| x.as_str().map(String::from)).collect()
        }
        _ => Vec::new(),
    };
    if names.is_empty() {
        return (0..FEATURE_DEFS.len()).collect();
    }
    FEATURE_DEFS
        .iter()
        .enumerate()
        .filter(|(_, s)| names.iter().any(|n| n == s.name))
        .map(|(i, _)| i)
        .collect()
}

/// 计算全部激活特征，返回 Vec<Tensor2>（索引 = 特征 token id）
pub fn compute_features(raw: &RawData) -> Vec<Tensor2> {
    active_feature_indices()
        .into_iter()
        .map(|i| (FEATURE_DEFS[i].compute)(raw).nan_to_num(0.0, 0.0, 0.0))
        .collect()
}
