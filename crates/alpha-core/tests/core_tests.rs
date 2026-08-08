//! alpha-core 集成测试：tensor / vm / signal / backtest / features
//! 断言口径均对应原版 AlphaMaster 的 Python 实现。

use alpha_core::backtest::MT5Backtest;
use alpha_core::features::{compute_features, RawData, FEATURE_DEFS};
use alpha_core::signal::{
    compute_target_positions_stateless, reconcile_action, CLOSE, HOLD, OPEN_LONG, OPEN_SHORT,
    REVERSE_TO_LONG, REVERSE_TO_SHORT,
};
use alpha_core::tensor::{pearson, Tensor2};
use alpha_core::vm::StackVM;
use alpha_core::vocab::vocab;

// ── vocab ────────────────────────────────────────────────────────────────

#[test]
fn vocab_has_65_features_62_ops() {
    let v = vocab();
    assert_eq!(v.feature_count(), 65);
    assert_eq!(v.operator_offset(), 65);
    assert_eq!(v.size(), 127);
    assert_eq!(v.token_name(0), Some("RET"));
    assert_eq!(v.token_name(64), Some("CS_ZSCORE_RET20"));
    assert_eq!(v.token_name(65), Some("ADD"));
    assert_eq!(v.token_name(126), Some("IF_GT"));
}

// ── tensor ───────────────────────────────────────────────────────────────

#[test]
fn ts_delay_pads_left_with_zero() {
    let x = Tensor2::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(x.ts_delay(1).data, vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(x.ts_delay(2).data, vec![0.0, 0.0, 1.0, 2.0]);
    assert_eq!(x.ts_delay(0).data, x.data);
}

#[test]
fn rolling_mean_uses_left_zero_pad_window() {
    let x = Tensor2::from_vec(1, 4, vec![1.0, 2.0, 3.0, 4.0]);
    let m = x.rolling_mean(3);
    let expect = [1.0 / 3.0, 1.0, 2.0, 3.0];
    for (a, b) in m.data.iter().zip(expect.iter()) {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
}

#[test]
fn pearson_perfect_corr() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0];
    let b = [2.0, 4.0, 6.0, 8.0, 10.0];
    let r = pearson(&a, &b).unwrap();
    assert!((r - 1.0).abs() < 1e-6);
    let c = [5.0, 4.0, 3.0, 2.0, 1.0];
    assert!((pearson(&a, &c).unwrap() + 1.0).abs() < 1e-6);
    // 常数序列无方差 → None
    assert!(pearson(&[1.0, 1.0, 1.0], &a).is_none());
}

#[test]
fn cs_rank_uniform_in_01() {
    let x = Tensor2::from_vec(3, 2, vec![3.0, 30.0, 1.0, 10.0, 2.0, 20.0]);
    let r = x.cs_rank();
    for j in 0..2 {
        let mut col: Vec<f32> = (0..3).map(|i| r.get(i, j)).collect();
        col.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // 三品种排名按 rank/(N-1) 均匀覆盖 [0,1]
        assert!((col[0] - 0.0).abs() < 1e-6, "col={col:?}");
        assert!((col[1] - 0.5).abs() < 1e-6);
        assert!((col[2] - 1.0).abs() < 1e-6);
    }
    // N=1 退化为 0.5
    let single = Tensor2::from_vec(1, 3, vec![1.0, 2.0, 3.0]);
    assert!(single.cs_rank().data.iter().all(|&x| (x - 0.5).abs() < 1e-6));
}

// ── vm ───────────────────────────────────────────────────────────────────

fn dummy_features(t: usize) -> Vec<Tensor2> {
    // 特征 0：常数 1.0；特征 1：常数 2.0；其余同形零张量
    (0..FEATURE_DEFS.len())
        .map(|i| {
            if i == 0 {
                Tensor2::full(1, t, 1.0)
            } else if i == 1 {
                Tensor2::full(1, t, 2.0)
            } else {
                Tensor2::zeros(1, t)
            }
        })
        .collect()
}

#[test]
fn vm_rejects_stack_underflow() {
    let v = vocab();
    let vm = StackVM::new(v);
    let feats = dummy_features(8);
    // [RET, ADD]：ADD 需要两个操作数
    assert!(vm.execute(&[0, 65], &feats).is_none());
}

#[test]
fn vm_rejects_leftover_stack() {
    let v = vocab();
    let vm = StackVM::new(v);
    let feats = dummy_features(8);
    // 两个特征无算子 → 栈剩 2 项
    assert!(vm.execute(&[0, 1], &feats).is_none());
}

#[test]
fn vm_constant_factor_passthrough() {
    let v = vocab();
    let vm = StackVM::new(v);
    let feats = dummy_features(8);
    // 单特征常数序列：两级标准化都不触发 → 返回原值
    let out = vm.execute(&[0], &feats).expect("constant feature");
    assert_eq!(out.n, 1);
    assert_eq!(out.t, 8);
    assert!(out.data.iter().all(|&x| (x - 1.0).abs() < 1e-6));
}

#[test]
fn vm_add_then_shape() {
    let v = vocab();
    let vm = StackVM::new(v);
    let feats = dummy_features(64);
    // RET + RET5 → 常数 3.0
    let out = vm.execute(&[0, 1, 65], &feats).expect("ADD");
    assert!(out.data.iter().all(|&x| (x - 3.0).abs() < 1e-5));
}

// ── signal ───────────────────────────────────────────────────────────────

#[test]
fn tanh_position_threshold() {
    let f = Tensor2::from_vec(1, 4, vec![0.01, 0.1, -3.0, 3.0]);
    let p = compute_target_positions_stateless(&f);
    assert_eq!(p.data[0], 0.0, "|tanh(0.01)| < 0.05 应归零");
    assert!((p.data[1] - 0.1f32.tanh()).abs() < 1e-6);
    assert!((p.data[2] + 3.0f32.tanh()).abs() < 1e-6);
    assert!((p.data[3] - 3.0f32.tanh()).abs() < 1e-6);
}

#[test]
fn reconcile_actions() {
    assert_eq!(reconcile_action(0, 1), OPEN_LONG);
    assert_eq!(reconcile_action(0, -1), OPEN_SHORT);
    assert_eq!(reconcile_action(1, 0), CLOSE);
    assert_eq!(reconcile_action(-1, 1), REVERSE_TO_LONG);
    assert_eq!(reconcile_action(1, -1), REVERSE_TO_SHORT);
    assert_eq!(reconcile_action(1, 1), HOLD);
    assert_eq!(reconcile_action(0, 0), HOLD);
}

// ── backtest ─────────────────────────────────────────────────────────────

#[test]
fn sortino_all_positive_clips_to_20() {
    let bt = MT5Backtest::default();
    let pnl = vec![0.001f32; 16];
    assert_eq!(bt.sortino(&pnl), 20.0);
}

#[test]
fn sortino_zero_mean_is_zero() {
    let bt = MT5Backtest::default();
    let pnl: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 0.01 } else { -0.01 }).collect();
    assert!(bt.sortino(&pnl).abs() < 1e-4);
}

#[test]
fn calmar_basic() {
    let bt = MT5Backtest { cost_rate: 0.0001, periods_per_year: 10 };
    // cum: 1,2,1,2 → max_dd = 1；ann = 0.5*10 = 5 → 5/1
    let pnl = Tensor2::from_vec(1, 4, vec![1.0, 1.0, -1.0, 1.0]);
    let c = bt.calmar(&pnl);
    assert!((c - 5.0).abs() < 1e-4, "calmar={c}");
}

#[test]
fn pnl_of_charges_entry_cost_once() {
    let bt = MT5Backtest::default();
    let t = 8;
    let factors = Tensor2::full(1, t, 3.0); // position 恒 tanh(3)
    let target = Tensor2::zeros(1, t);
    let (_pos, turnover, pnl) = bt.pnl_of(&factors, &target);
    let entry = 3.0f32.tanh();
    assert!((turnover.data[0] - entry).abs() < 1e-6, "首根从 0 建仓");
    assert!(turnover.data[1..].iter().all(|&x| x == 0.0), "之后不再换手");
    assert!((pnl.data[0] + entry * bt.cost_rate).abs() < 1e-6);
    assert!(pnl.data[1..].iter().all(|&x| x == 0.0));
}

#[test]
fn exposure_penalty_low_position() {
    let bt = MT5Backtest::default();
    let pos = Tensor2::zeros(1, 16);
    assert!((bt.exposure_penalty(&pos) + 2.0).abs() < 1e-6, "空仓应得 -2");
}

// ── features ─────────────────────────────────────────────────────────────

fn synthetic_raw(t: usize) -> RawData {
    // 确定性伪随机游走
    let mut close = vec![0.0f32; t];
    let mut px = 100.0f32;
    let mut seed = 0x9e3779b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) - 0.5
    };
    for c in close.iter_mut() {
        px *= 1.0 + next() * 0.02;
        *c = px;
    }
    let open: Vec<f32> =
        close.iter().enumerate().map(|(i, &c)| if i == 0 { c } else { close[i - 1] }).collect();
    let high: Vec<f32> = open.iter().zip(&close).map(|(&o, &c)| o.max(c) * 1.001).collect();
    let low: Vec<f32> = open.iter().zip(&close).map(|(&o, &c)| o.min(c) * 0.999).collect();
    let volume: Vec<f32> = (0..t).map(|i| 1000.0 + (i % 50) as f32).collect();
    RawData {
        open: Tensor2::from_vec(1, t, open),
        high: Tensor2::from_vec(1, t, high),
        low: Tensor2::from_vec(1, t, low),
        close: Tensor2::from_vec(1, t, close),
        volume: Tensor2::from_vec(1, t, volume),
        time: (0..t as i64).map(|i| 1_700_000_000 + i * 3600).collect(),
    }
}

#[test]
fn compute_features_shapes_and_finite() {
    let t = 300;
    let raw = synthetic_raw(t);
    let feats = compute_features(&raw);
    assert_eq!(feats.len(), 65);
    for (i, f) in feats.iter().enumerate() {
        assert_eq!((f.n, f.t), (1, t), "特征 {} 形状错误", FEATURE_DEFS[i].name);
        assert!(
            f.data.iter().all(|x| x.is_finite()),
            "特征 {} 含非有限值",
            FEATURE_DEFS[i].name
        );
    }
}

// ── model ────────────────────────────────────────────────────────────────

#[test]
fn alphagpt_forward_shapes() {
    use alpha_core::model::AlphaGpt;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    let device = Device::Cpu;
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = AlphaGpt::new(vb, 127).expect("构建模型");

    // T=1（首步）与 T=8（完整序列）均应可前向（回归：in_proj broadcast_matmul）
    for t in [1usize, 8] {
        let idx = Tensor::zeros((2, t), DType::U32, &device).unwrap();
        let (logits, value, task_probs) = model.forward(&idx).expect("前向失败");
        assert_eq!(logits.dims(), &[2, 127], "logits 形状（T={t}）");
        assert_eq!(value.dims(), &[2, 1], "value 形状（T={t}）");
        assert_eq!(task_probs.dims(), &[2, 3], "task_probs 形状（T={t}）");
        let l: Vec<f32> = logits.flatten_all().unwrap().to_vec1().unwrap();
        assert!(l.iter().all(|x| x.is_finite()), "logits 含非有限值（T={t}）");
    }
}
