//! model.rs — AlphaGPT 策略网络（对应 model_core/alphagpt.py，candle 实现）
//!
//! 结构：token_emb + pos_emb → 3 × LoopedTransformerLayer（每层 3 次循环：
//! QKNorm 因果多头注意力 + RMSNorm + SwiGLU FFN，dropout 0.1）
//! → RMSNorm → MTPHead（3 任务头 + router）→ logits；head_critic → value。
//!
//! 与原版一致：始终处于 train 模式（dropout 恒开，原版 engine 从不调 eval()）。

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{embedding, linear, Embedding, Linear, Module, VarBuilder};

pub const D_MODEL: usize = 96;
pub const N_HEAD: usize = 4;
pub const HEAD_DIM: usize = D_MODEL / N_HEAD; // 24
pub const N_LAYERS: usize = 3;
pub const N_LOOPS: usize = 3;
pub const FFN_DIM: usize = 192;
pub const MAX_SEQ: usize = 20;
pub const DROPOUT_P: f32 = 0.1;
pub const MTP_TASKS: usize = 3;

/// RMSNorm
#[derive(Debug)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f32,
}

impl RmsNorm {
    pub fn new(vb: VarBuilder, d_model: usize) -> Result<Self> {
        let weight = vb.get_with_hints(d_model, "weight", candle_nn::Init::Const(1.0))?;
        Ok(RmsNorm { weight, eps: 1e-6 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let d = x.dim(D::Minus1)?;
        let mean_sq = x.sqr()?.sum_keepdim(D::Minus1)?.affine(1.0 / d as f64, self.eps as f64)?;
        let rms = mean_sq.sqrt()?;
        x.broadcast_div(&rms)?.broadcast_mul(&self.weight)
    }
}

/// QKNorm：q/k 各自 L2 归一化后乘可学 scale（init head_dim^-0.5）
#[derive(Debug)]
pub struct QkNorm {
    scale: Tensor,
}

impl QkNorm {
    pub fn new(vb: VarBuilder, head_dim: usize) -> Result<Self> {
        let scale = vb.get_with_hints(
            head_dim,
            "scale",
            candle_nn::Init::Const((head_dim as f64).powf(-0.5)),
        )?;
        Ok(QkNorm { scale })
    }

    /// F.normalize(x, p=2, dim=-1)：x / max(||x||, eps)
    fn l2_normalize(x: &Tensor) -> Result<Tensor> {
        let norm = x.sqr()?.sum_keepdim(D::Minus1)?.affine(1.0, 1e-12)?.sqrt()?;
        x.broadcast_div(&norm)
    }

    pub fn forward(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        let qn = Self::l2_normalize(q)?.broadcast_mul(&self.scale)?;
        let kn = Self::l2_normalize(k)?.broadcast_mul(&self.scale)?;
        Ok((qn, kn))
    }
}

/// 多头注意力（对齐 PyTorch nn.MultiheadAttention batch_first 语义）
#[derive(Debug)]
pub struct MultiheadAttention {
    in_proj_weight: Tensor,
    in_proj_bias: Tensor,
    out_proj: Linear,
    n_head: usize,
    head_dim: usize,
    qk_norm: QkNorm,
    dropout_p: f32,
}

impl MultiheadAttention {
    pub fn new(vb: VarBuilder, d_model: usize, n_head: usize, dropout_p: f32) -> Result<Self> {
        let head_dim = d_model / n_head;
        let attn = vb.pp("attention");
        let in_proj_weight = attn.get((3 * d_model, d_model), "in_proj_weight")?;
        let in_proj_bias = attn.get(3 * d_model, "in_proj_bias")?;
        let out_proj = linear(d_model, d_model, attn.pp("out_proj"))?;
        let qk_norm = QkNorm::new(vb.pp("qk_norm"), head_dim)?;
        Ok(MultiheadAttention { in_proj_weight, in_proj_bias, out_proj, n_head, head_dim, qk_norm, dropout_p })
    }

    /// x: [B, T, C]，因果注意力
    pub fn forward_causal(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, c) = x.dims3()?;
        let proj = x
            .broadcast_matmul(&self.in_proj_weight.t()?)?
            .broadcast_add(&self.in_proj_bias)?;
        let q = proj.narrow(D::Minus1, 0, c)?;
        let k = proj.narrow(D::Minus1, c, c)?;
        let v = proj.narrow(D::Minus1, 2 * c, c)?;

        // [B, T, C] → [B, H, T, D]
        let split_heads = |y: &Tensor| -> Result<Tensor> {
            y.reshape((b, t, self.n_head, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = split_heads(&q)?;
        let k = split_heads(&k)?;
        let v = split_heads(&v)?;

        // QKNorm 后再做 PyTorch MHA 内置的 1/sqrt(head_dim) 缩放
        let (q, k) = self.qk_norm.forward(&q, &k)?;
        let q = q.affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)?;

        let attn = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
        let attn = attn.broadcast_add(&causal_mask(t, attn.device())?)?;
        let attn = candle_nn::ops::softmax(&attn, D::Minus1)?;
        let attn = candle_nn::ops::dropout(&attn, self.dropout_p)?;

        let out = attn.matmul(&v)?; // [B, H, T, D]
        let out = out.transpose(1, 2)?.reshape((b, t, c))?;
        self.out_proj.forward(&out)
    }
}

/// SwiGLU FFN
#[derive(Debug)]
pub struct SwiGlu {
    w: Linear,
    fc: Linear,
}

impl SwiGlu {
    pub fn new(vb: VarBuilder, d_in: usize, d_ff: usize) -> Result<Self> {
        let w = linear(d_in, d_ff * 2, vb.pp("w"))?;
        let fc = linear(d_ff, d_in, vb.pp("fc"))?;
        Ok(SwiGlu { w, fc })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.w.forward(x)?;
        let d = h.dim(D::Minus1)? / 2;
        let x1 = h.narrow(D::Minus1, 0, d)?;
        let gate = h.narrow(D::Minus1, d, d)?;
        let gated = (x1 * candle_nn::ops::silu(&gate)?)?;
        self.fc.forward(&gated)
    }
}

/// Looped Transformer 层：同一组权重循环 num_loops 次
#[derive(Debug)]
pub struct LoopedLayer {
    attention: MultiheadAttention,
    norm1: RmsNorm,
    norm2: RmsNorm,
    ffn: SwiGlu,
    num_loops: usize,
    dropout_p: f32,
}

impl LoopedLayer {
    pub fn new(vb: VarBuilder, d_model: usize, n_head: usize, d_ff: usize, num_loops: usize, dropout_p: f32) -> Result<Self> {
        Ok(LoopedLayer {
            attention: MultiheadAttention::new(vb.clone(), d_model, n_head, dropout_p)?,
            norm1: RmsNorm::new(vb.pp("norm1"), d_model)?,
            norm2: RmsNorm::new(vb.pp("norm2"), d_model)?,
            ffn: SwiGlu::new(vb.pp("ffn"), d_model, d_ff)?,
            num_loops,
            dropout_p,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for _ in 0..self.num_loops {
            let attn_out = self.attention.forward_causal(&self.norm1.forward(&x)?)?;
            x = (x + candle_nn::ops::dropout(&attn_out, self.dropout_p)?)?;
            let ffn_out = self.ffn.forward(&self.norm2.forward(&x)?)?;
            x = (x + candle_nn::ops::dropout(&ffn_out, self.dropout_p)?)?;
        }
        Ok(x)
    }
}

/// MTPHead：3 任务头 + router 加权
#[derive(Debug)]
pub struct MtpHead {
    task_heads: Vec<Linear>,
    router1: Linear,
    router2: Linear,
}

impl MtpHead {
    pub fn new(vb: VarBuilder, d_model: usize, vocab_size: usize, num_tasks: usize) -> Result<Self> {
        let mut task_heads = Vec::new();
        for k in 0..num_tasks {
            task_heads.push(linear(d_model, vocab_size, vb.pp(&format!("task_heads.{k}")))?);
        }
        // task_weights 仅作存档兼容（原版 forward 未使用），仍注册
        let _task_weights = vb.get(num_tasks, "task_weights")?;
        let router1 = linear(d_model, d_model / 2, vb.pp("task_router.0"))?;
        let router2 = linear(d_model / 2, num_tasks, vb.pp("task_router.2"))?;
        Ok(MtpHead { task_heads, router1, router2 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let r = self.router1.forward(x)?.relu()?;
        let probs = candle_nn::ops::softmax(&self.router2.forward(&r)?, D::Minus1)?; // [B, T]
        let mut outs = Vec::new();
        for h in &self.task_heads {
            outs.push(h.forward(x)?);
        }
        let stacked = Tensor::stack(&outs, 1)?; // [B, n_tasks, vocab]
        let weighted = stacked
            .broadcast_mul(&probs.unsqueeze(D::Minus1)?)?
            .sum(1)?;
        Ok((weighted, probs))
    }
}

/// AlphaGPT 主模型
#[derive(Debug)]
pub struct AlphaGpt {
    token_emb: Embedding,
    pos_emb: Tensor,
    layers: Vec<LoopedLayer>,
    ln_f: RmsNorm,
    mtp_head: MtpHead,
    head_critic: Linear,
    pub vocab_size: usize,
    pub max_seq: usize,
}

impl AlphaGpt {
    pub fn new(vb: VarBuilder, vocab_size: usize) -> Result<Self> {
        let token_emb = embedding(vocab_size, D_MODEL, vb.pp("token_emb"))?;
        let pos_emb = vb.get((1, MAX_SEQ, D_MODEL), "pos_emb")?;
        let blocks = vb.pp("blocks");
        let mut layers = Vec::new();
        for i in 0..N_LAYERS {
            layers.push(LoopedLayer::new(
                blocks.pp(&format!("layers.{i}")),
                D_MODEL,
                N_HEAD,
                FFN_DIM,
                N_LOOPS,
                DROPOUT_P,
            )?);
        }
        let ln_f = RmsNorm::new(vb.pp("ln_f"), D_MODEL)?;
        let mtp_head = MtpHead::new(vb.pp("mtp_head"), D_MODEL, vocab_size, MTP_TASKS)?;
        let head_critic = linear(D_MODEL, 1, vb.pp("head_critic"))?;
        Ok(AlphaGpt {
            token_emb,
            pos_emb,
            layers,
            ln_f,
            mtp_head,
            head_critic,
            vocab_size,
            max_seq: MAX_SEQ,
        })
    }

    /// idx: [B, T]（u32 token id）→ (logits [B, vocab], value [B, 1], task_probs [B, n_tasks])
    pub fn forward(&self, idx: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (_, t) = idx.dims2()?;
        if t > self.max_seq {
            candle_core::bail!("输入序列长度 {t} 超过 max_seq {}", self.max_seq);
        }
        let mut x = self
            .token_emb
            .forward(idx)?
            .broadcast_add(&self.pos_emb.narrow(1, 0, t)?)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        x = self.ln_f.forward(&x)?;
        let last = x.narrow(1, t - 1, 1)?.squeeze(1)?;
        let (logits, task_probs) = self.mtp_head.forward(&last)?;
        let value = self.head_critic.forward(&last)?;
        Ok((logits, value, task_probs))
    }
}

/// 因果掩码 [T, T]（上三角 -inf）
pub fn causal_mask(t: usize, device: &Device) -> Result<Tensor> {
    let mut data = vec![0.0f32; t * t];
    for i in 0..t {
        for j in 0..t {
            if j > i {
                data[i * t + j] = f32::NEG_INFINITY;
            }
        }
    }
    Tensor::from_vec(data, (t, t), device)
}

/// Newton-Schulz 低秩衰减（LoRD，对应 alphagpt.py NewtonSchulzLowRankDecay）
pub struct NewtonSchulzLord {
    pub decay_rate: f64,
    pub num_iterations: usize,
    pub target_keywords: Vec<String>,
}

impl Default for NewtonSchulzLord {
    fn default() -> Self {
        NewtonSchulzLord {
            decay_rate: 1e-3,
            num_iterations: 5,
            target_keywords: vec!["attention".to_string(), "qk_norm".to_string()],
        }
    }
}

impl NewtonSchulzLord {
    /// 对匹配的 2D 参数施加一步低秩衰减。`named` 为 (名称, Var) 迭代。
    pub fn step(&self, named: &[(String, candle_core::Var)]) -> Result<()> {
        for (name, var) in named {
            let w = var.as_tensor();
            if w.dims().len() != 2 {
                continue;
            }
            if !self.target_keywords.iter().any(|k| name.contains(k)) {
                continue;
            }
            let (r, c) = w.dims2()?;
            let transposed = r > c;
            let x = if transposed { w.t()? } else { w.clone() };
            let norm = x.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()? + 1e-8;
            let mut y = x.affine(1.0 / norm as f64, 0.0)?;
            let n = y.dims2()?.1;
            let eye = Tensor::eye(n, DType::F32, y.device())?;
            for _ in 0..self.num_iterations {
                let a = y.t()?.matmul(&y)?;
                let rhs = eye.affine(3.0, 0.0)?.sub(&a)?;
                y = y.matmul(&rhs)?.affine(0.5, 0.0)?;
            }
            let y = if transposed { y.t()? } else { y };
            let new_w = (w - y.affine(self.decay_rate, 0.0)?)?;
            var.set(&new_w)?;
        }
        Ok(())
    }
}
