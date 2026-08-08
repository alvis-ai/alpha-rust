//! tensor.rs — 轻量 [N, T] f32 张量与因果 rolling 算子基座
//!
//! 对应原版 PyTorch 张量操作：行主序 row-major，`data[i * t + j]`。
//! 所有 rolling/unfold 语义与原版一致：左侧 zero-pad 到窗口宽 d，
//! 即 warm-up 期窗口内含 0（严格因果，无未来信息）。

#[derive(Clone, Debug)]
pub struct Tensor2 {
    pub n: usize,
    pub t: usize,
    pub data: Vec<f32>,
}

impl Tensor2 {
    pub fn zeros(n: usize, t: usize) -> Self {
        Tensor2 { n, t, data: vec![0.0; n * t] }
    }

    pub fn full(n: usize, t: usize, v: f32) -> Self {
        Tensor2 { n, t, data: vec![v; n * t] }
    }

    pub fn from_vec(n: usize, t: usize, data: Vec<f32>) -> Self {
        assert_eq!(n * t, data.len());
        Tensor2 { n, t, data }
    }

    /// 从每行切片构建
    pub fn from_rows(rows: &[&[f32]]) -> Self {
        let n = rows.len();
        let t = rows.first().map(|r| r.len()).unwrap_or(0);
        let mut data = Vec::with_capacity(n * t);
        for r in rows {
            assert_eq!(r.len(), t);
            data.extend_from_slice(r);
        }
        Tensor2 { n, t, data }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.t..(i + 1) * self.t]
    }

    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.t..(i + 1) * self.t]
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.t + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f32) {
        self.data[i * self.t + j] = v;
    }

    /// 逐元素一元映射
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor2 {
        Tensor2 {
            n: self.n,
            t: self.t,
            data: self.data.iter().map(|&x| f(x)).collect(),
        }
    }

    /// 逐元素二元运算（形状必须一致，否则 panic —— 对应原版 ShapeError）
    pub fn binop(&self, other: &Tensor2, f: impl Fn(f32, f32) -> f32) -> Tensor2 {
        assert_eq!((self.n, self.t), (other.n, other.t), "操作数形状不一致");
        Tensor2 {
            n: self.n,
            t: self.t,
            data: self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(&a, &b)| f(a, b))
                .collect(),
        }
    }

    pub fn add(&self, o: &Tensor2) -> Tensor2 { self.binop(o, |a, b| a + b) }
    pub fn sub(&self, o: &Tensor2) -> Tensor2 { self.binop(o, |a, b| a - b) }
    pub fn mul(&self, o: &Tensor2) -> Tensor2 { self.binop(o, |a, b| a * b) }

    pub fn scalar_add(&self, s: f32) -> Tensor2 { self.map(|x| x + s) }
    pub fn scalar_mul(&self, s: f32) -> Tensor2 { self.map(|x| x * s) }
    pub fn scalar_div(&self, s: f32) -> Tensor2 { self.map(|x| x / s) }

    pub fn neg(&self) -> Tensor2 { self.map(|x| -x) }
    pub fn abs(&self) -> Tensor2 { self.map(f32::abs) }
    pub fn sign(&self) -> Tensor2 {
        self.map(|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 })
    }
    pub fn tanh(&self) -> Tensor2 { self.map(f32::tanh) }
    pub fn sqrt_abs(&self) -> Tensor2 { self.map(|x| x.signum() * x.abs().sqrt()) }
    pub fn clamp(&self, lo: f32, hi: f32) -> Tensor2 { self.map(|x| x.clamp(lo, hi)) }
    pub fn clamp_min(&self, lo: f32) -> Tensor2 { self.map(|x| x.max(lo)) }
    pub fn ln(&self) -> Tensor2 { self.map(f32::ln) }
    pub fn log1p(&self) -> Tensor2 { self.map(f32::ln_1p) }

    /// torch.nan_to_num
    pub fn nan_to_num(&self, nan: f32, posinf: f32, neginf: f32) -> Tensor2 {
        self.map(|x| {
            if x.is_nan() {
                nan
            } else if x == f32::INFINITY {
                posinf
            } else if x == f32::NEG_INFINITY {
                neginf
            } else {
                x
            }
        })
    }

    /// 三张量逐元素运算（形状必须一致）
    pub fn binop_with(&self, b: &Tensor2, c: &Tensor2, f: impl Fn(f32, f32, f32) -> f32) -> Tensor2 {
        assert_eq!((self.n, self.t), (b.n, b.t), "操作数形状不一致");
        assert_eq!((self.n, self.t), (c.n, c.t), "操作数形状不一致");
        Tensor2 {
            n: self.n,
            t: self.t,
            data: self
                .data
                .iter()
                .zip(b.data.iter())
                .zip(c.data.iter())
                .map(|((&x, &y), &z)| f(x, y, z))
                .collect(),
        }
    }

    /// 与长度为 T 的行向量广播运算（每行同一 vec）
    pub fn binop_broadcast_row(&self, v: &[f32], f: impl Fn(f32, f32) -> f32) -> Tensor2 {
        assert_eq!(v.len(), self.t);
        let mut out = Tensor2::zeros(self.n, self.t);
        for i in 0..self.n {
            let s = self.row(i);
            let d = out.row_mut(i);
            for j in 0..self.t {
                d[j] = f(s[j], v[j]);
            }
        }
        out
    }

    /// 全局均值
    pub fn mean_all(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().sum::<f32>() / self.data.len() as f32
    }

    /// 全局标准差（ddof=0，与 torch.std(unbiased=False) 一致）
    pub fn std_all(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        let m = self.mean_all();
        let var = self.data.iter().map(|&x| (x - m) * (x - m)).sum::<f32>()
            / self.data.len() as f32;
        var.sqrt()
    }

    /// 时间维延迟 d（左补 0）
    pub fn ts_delay(&self, d: usize) -> Tensor2 {
        if d == 0 {
            return self.clone();
        }
        let mut out = Tensor2::zeros(self.n, self.t);
        for i in 0..self.n {
            let src = self.row(i);
            let dst = out.row_mut(i);
            let k = self.t.saturating_sub(d);
            dst[d..d + k].copy_from_slice(&src[..k]);
        }
        out
    }

    /// 通用因果滚动窗口：`f(window)` 作用于宽度 d 的窗口（左侧 zero-pad）。
    /// window[0..d] 中超出左边界的位置填 0，与原版 unfold 语义一致。
    pub fn rolling_apply(&self, d: usize, mut f: impl FnMut(&[f32]) -> f32) -> Tensor2 {
        let d = d.max(1);
        let mut out = Tensor2::zeros(self.n, self.t);
        let mut buf = vec![0.0f32; d];
        for i in 0..self.n {
            let src = self.row(i);
            let dst = out.row_mut(i);
            for j in 0..self.t {
                for k in 0..d {
                    let idx = j as isize - (d as isize - 1) + k as isize;
                    buf[k] = if idx < 0 { 0.0 } else { src[idx as usize] };
                }
                dst[j] = f(&buf);
            }
        }
        out
    }

    pub fn rolling_mean(&self, d: usize) -> Tensor2 {
        let inv = 1.0 / d.max(1) as f32;
        self.rolling_apply(d, |w| w.iter().sum::<f32>() * inv)
    }

    pub fn rolling_sum(&self, d: usize) -> Tensor2 {
        self.rolling_apply(d, |w| w.iter().sum())
    }

    /// 因果滚动标准差（ddof=0），下界 1e-6（对应 _ts_std）
    pub fn rolling_std(&self, d: usize) -> Tensor2 {
        let inv = 1.0 / d.max(1) as f32;
        self.rolling_apply(d, |w| {
            let m = w.iter().sum::<f32>() * inv;
            let var = w.iter().map(|&x| (x - m) * (x - m)).sum::<f32>() * inv;
            var.sqrt() + 1e-6
        })
    }

    pub fn rolling_max(&self, d: usize) -> Tensor2 {
        self.rolling_apply(d, |w| w.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)))
    }

    pub fn rolling_min(&self, d: usize) -> Tensor2 {
        self.rolling_apply(d, |w| w.iter().fold(f32::INFINITY, |a, &b| a.min(b)))
    }

    /// 因果滚动中位数（排序取中值；偶数窗口取下中值，与 torch.median 一致）
    pub fn rolling_median(&self, d: usize) -> Tensor2 {
        self.rolling_apply(d, |w| {
            let mut v: Vec<f32> = w.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            v[(v.len() - 1) / 2]
        })
    }

    /// 因果滚动分位数（线性插值，与 torch.quantile 的 'linear' 一致）
    pub fn rolling_quantile(&self, d: usize, q: f32) -> Tensor2 {
        self.rolling_apply(d, |w| {
            let mut v: Vec<f32> = w.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            quantile_sorted(&v, q)
        })
    }

    /// 沿时间维 cumsum
    pub fn cumsum(&self) -> Tensor2 {
        let mut out = Tensor2::zeros(self.n, self.t);
        for i in 0..self.n {
            let src = self.row(i);
            let dst = out.row_mut(i);
            let mut acc = 0.0;
            for j in 0..self.t {
                acc += src[j];
                dst[j] = acc;
            }
        }
        out
    }

    /// 截取时间片 [start, end)
    pub fn slice_t(&self, start: usize, end: usize) -> Tensor2 {
        let start = start.min(self.t);
        let end = end.min(self.t).max(start);
        let w = end - start;
        let mut out = Tensor2::zeros(self.n, w);
        for i in 0..self.n {
            out.row_mut(i).copy_from_slice(&self.row(i)[start..end]);
        }
        out
    }

    /// 取某一行
    pub fn row_tensor(&self, i: usize) -> Tensor2 {
        Tensor2::from_vec(1, self.t, self.row(i).to_vec())
    }

    // ── 截面（沿 N 维，每时间步）──────────────────────────────────────────

    fn col(&self, j: usize) -> Vec<f32> {
        (0..self.n).map(|i| self.get(i, j)).collect()
    }

    /// 每时间步跨品种百分位排名 [0,1]；N=1 → 0.5
    pub fn cs_rank(&self) -> Tensor2 {
        if self.n == 1 {
            return Tensor2::full(self.n, self.t, 0.5);
        }
        let mut out = Tensor2::zeros(self.n, self.t);
        for j in 0..self.t {
            let c = self.col(j);
            let mut idx: Vec<usize> = (0..self.n).collect();
            idx.sort_by(|&a, &b| c[a].partial_cmp(&c[b]).unwrap_or(std::cmp::Ordering::Equal));
            for (r, &i) in idx.iter().enumerate() {
                out.set(i, j, r as f32 / (self.n - 1) as f32);
            }
        }
        out.nan_to_num(0.5, 0.5, 0.5)
    }

    /// 每时间步跨品种缩放到 [0,1]；零跨度/N=1 → 0.5
    pub fn cs_scale(&self) -> Tensor2 {
        if self.n == 1 {
            return Tensor2::full(self.n, self.t, 0.5);
        }
        let mut out = Tensor2::zeros(self.n, self.t);
        for j in 0..self.t {
            let c = self.col(j);
            let mn = c.iter().fold(f32::INFINITY, |a, &b| a.min(b));
            let mx = c.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let span = mx - mn;
            for i in 0..self.n {
                let v = if span.abs() < 1e-9 { 0.5 } else { (c[i] - mn) / span };
                out.set(i, j, v);
            }
        }
        out.nan_to_num(0.5, 0.5, 0.5)
    }

    /// 每时间步减跨品种均值；N=1 → 0
    pub fn cs_neutralize(&self) -> Tensor2 {
        if self.n == 1 {
            return Tensor2::zeros(self.n, self.t);
        }
        let mut out = Tensor2::zeros(self.n, self.t);
        for j in 0..self.t {
            let c = self.col(j);
            let m = c.iter().sum::<f32>() / self.n as f32;
            for i in 0..self.n {
                out.set(i, j, c[i] - m);
            }
        }
        out.nan_to_num(0.0, 0.0, 0.0)
    }

    /// 每时间步跨品种均值（[1, T] 广播语义 → 返回 Vec）
    pub fn cs_mean(&self) -> Vec<f32> {
        (0..self.t)
            .map(|j| self.col(j).iter().sum::<f32>() / self.n as f32)
            .collect()
    }

    /// 每时间步跨品种标准差（ddof=1，与 torch.std(dim=0) 默认一致）
    pub fn cs_std(&self) -> Vec<f32> {
        (0..self.t)
            .map(|j| {
                let c = self.col(j);
                let m = c.iter().sum::<f32>() / self.n as f32;
                let var = c.iter().map(|&x| (x - m) * (x - m)).sum::<f32>()
                    / (self.n.saturating_sub(1)).max(1) as f32;
                var.sqrt()
            })
            .collect()
    }
}

/// 已排序数组的分位数（线性插值，torch.quantile 'linear'）
pub fn quantile_sorted(v: &[f32], q: f32) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    if v.len() == 1 {
        return v[0];
    }
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    let frac = pos - lo as f32;
    v[lo] * (1.0 - frac) + v[hi] * frac
}

/// 切片的均值
pub fn slice_mean(s: &[f32]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    s.iter().sum::<f32>() / s.len() as f32
}

/// 切片标准差（ddof=0）
pub fn slice_std(s: &[f32]) -> f32 {
    if s.len() < 2 {
        return 0.0;
    }
    let m = slice_mean(s);
    (s.iter().map(|&x| (x - m) * (x - m)).sum::<f32>() / s.len() as f32).sqrt()
}

/// 两切片 Pearson 相关；长度不一致时截断对齐；退化 → None
pub fn pearson(a: &[f32], b: &[f32]) -> Option<f32> {
    let n = a.len().min(b.len());
    if n < 2 {
        return None;
    }
    let (a, b) = (&a[..n], &b[..n]);
    let ma = slice_mean(a);
    let mb = slice_mean(b);
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va < 1e-12 || vb < 1e-12 {
        return None;
    }
    Some(cov / (va.sqrt() * vb.sqrt() + 1e-8))
}
