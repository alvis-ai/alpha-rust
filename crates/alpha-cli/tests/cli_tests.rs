//! alpha-cli 集成测试：策略文件 round-trip / 词表版本拒载 / 合成数据回测与信号

use std::path::{Path, PathBuf};

use alpha_cli::{run_backtest, run_signal, CliError};
use alpha_core::strategy::{decode_formula, StrategyFile};
use alpha_core::vocab::vocab;

// ── 工具 ─────────────────────────────────────────────────────────────────

/// 写确定性合成 K 线 CSV（{symbol}_{tf}.csv，3100 bars > MIN_BARS）
fn write_synthetic_csv(dir: &Path, symbol: &str, tf: &str, bars: usize) -> PathBuf {
    let path = dir.join(format!("{symbol}_{tf}.csv"));
    let mut out = String::from("time,open,high,low,close,volume\n");
    let mut price = 100.0f64;
    let mut t = 1_600_000_000i64;
    // 简单 LCG + 正弦，保证可复现且非恒定
    let mut state: u64 = 0x9E3779B9;
    for _ in 0..bars {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) % 1000) as f64 / 1000.0 - 0.5; // [-0.5, 0.5)
        let i_frac = (t - 1_600_000_000) as f64 / 3600.0;
        let ret = 0.0015 * (i_frac * 0.05).sin() + 0.0008 * u;
        let open = price;
        let close = price * (1.0 + ret);
        let high = open.max(close) * 1.0005;
        let low = open.min(close) * 0.9995;
        out.push_str(&format!(
            "{t},{open:.6},{high:.6},{low:.6},{close:.6},1000\n"
        ));
        price = close;
        t += 3600;
    }
    std::fs::write(&path, out).unwrap();
    path
}

fn make_strategy(dir: &Path, symbol: &str, formula: Vec<usize>) -> PathBuf {
    let sf = StrategyFile {
        vocab_version: vocab().version.clone(),
        symbol: Some(symbol.to_string()),
        timeframe: Some("H1".to_string()),
        data_file: None,
        mode: Some("parquet_file".to_string()),
        formula_decoded: Some(decode_formula(&formula)),
        formula: Some(formula),
        best_score: Some(0.5),
        train_steps: Some(100),
    };
    let path = dir.join(format!("best_{symbol}.json"));
    sf.save(&path).unwrap();
    path
}

// ── 1) 策略文件 round-trip ────────────────────────────────────────────────

#[test]
fn strategy_file_round_trip_schema() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("best_BTCUSDT.json");
    let sf = StrategyFile {
        vocab_version: vocab().version.clone(),
        symbol: Some("BTCUSDT".to_string()),
        timeframe: Some("H1".to_string()),
        data_file: Some("data/BTCUSDT_H1.parquet".to_string()),
        mode: Some("parquet_file".to_string()),
        formula: Some(vec![0, 1, 65]), // RET RET5 ADD
        formula_decoded: Some("RET -> RET5 -> ADD".to_string()),
        best_score: Some(1.25),
        train_steps: Some(9000),
    };
    sf.save(&path).unwrap();

    let loaded = StrategyFile::load(&path).unwrap();
    assert_eq!(loaded.vocab_version, sf.vocab_version);
    assert_eq!(loaded.symbol.as_deref(), Some("BTCUSDT"));
    assert_eq!(loaded.timeframe.as_deref(), Some("H1"));
    assert_eq!(loaded.data_file.as_deref(), Some("data/BTCUSDT_H1.parquet"));
    assert_eq!(loaded.mode.as_deref(), Some("parquet_file"));
    assert_eq!(loaded.formula, Some(vec![0, 1, 65]));
    assert_eq!(loaded.formula_decoded.as_deref(), Some("RET -> RET5 -> ADD"));
    assert_eq!(loaded.best_score, Some(1.25));
    assert_eq!(loaded.train_steps, Some(9000));
    // 版本校验通过
    loaded.verify().unwrap();
    // formula_decoded 与 decode_formula 一致
    assert_eq!(decode_formula(&[0, 1, 65]), "RET -> RET5 -> ADD");
}

// ── 2) 词表版本不匹配拒载 ────────────────────────────────────────────────

#[test]
fn vocab_version_mismatch_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("best_FAKE.json");
    let sf = StrategyFile {
        vocab_version: "v000000000000".to_string(), // 必然不匹配
        symbol: Some("FAKE".to_string()),
        timeframe: None,
        data_file: None,
        mode: None,
        formula: Some(vec![0]),
        formula_decoded: Some("RET".to_string()),
        best_score: Some(0.1),
        train_steps: Some(10),
    };
    sf.save(&path).unwrap();

    // StrategyFile::verify 直接拒载
    let loaded = StrategyFile::load(&path).unwrap();
    assert!(loaded.verify().is_err());

    // CLI 回测入口同样拒载（无需数据文件，版本校验在先）
    let err = run_backtest(&path, None, 0.01, 0.0).unwrap_err();
    assert!(
        matches!(err, CliError::Vocab(_)),
        "期望词表版本错误，实际: {err}"
    );

    // CLI 信号入口同样拒载
    let data = write_synthetic_csv(dir.path(), "FAKE", "H1", 3100);
    let err = run_signal(&path, &data).unwrap_err();
    assert!(matches!(err, CliError::Vocab(_)), "期望词表版本错误，实际: {err}");
}

// ── 3) 合成数据回测：指标合理 ────────────────────────────────────────────

#[test]
fn backtest_on_synthetic_data_sane_metrics() {
    let dir = tempfile::tempdir().unwrap();
    let data = write_synthetic_csv(dir.path(), "SYNTH", "H1", 3100);
    let strategy = make_strategy(dir.path(), "SYNTH", vec![0]); // 公式 = RET

    let r = run_backtest(&strategy, Some(&data), 0.01, 0.0).unwrap();
    assert_eq!(r.symbol, "SYNTH");
    assert_eq!(r.timeframe, "H1");
    assert_eq!(r.bars, 3100);
    assert!(r.periods_per_year > 0);
    assert!(r.total_return.is_finite(), "总收益须有限: {}", r.total_return);
    assert!(r.annualized.is_finite(), "年化须有限: {}", r.annualized);
    assert!(r.sharpe.is_finite(), "夏普须有限: {}", r.sharpe);
    assert!(r.sortino.is_finite(), "索提诺须有限: {}", r.sortino);
    assert!(r.profit_factor >= 0.0, "盈亏比非负: {}", r.profit_factor);
    assert!(
        (0.0..=1.0).contains(&r.max_drawdown),
        "最大回撤应在 [0,1]: {}",
        r.max_drawdown
    );
    // 有成本时净收益 ≤ 零成本净收益（同一公式同一数据）
    let r_free = run_backtest(&strategy, Some(&data), 0.0, 0.0).unwrap();
    assert!(
        r.total_return <= r_free.total_return + 1e-9,
        "加成本不应提升收益: {} vs {}",
        r.total_return,
        r_free.total_return
    );
}

// ── 4) 信号口径 ──────────────────────────────────────────────────────────

#[test]
fn signal_on_synthetic_data() {
    let dir = tempfile::tempdir().unwrap();
    let data = write_synthetic_csv(dir.path(), "SIG", "H1", 3100);
    let strategy = make_strategy(dir.path(), "SIG", vec![0]); // RET

    let r = run_signal(&strategy, &data).unwrap();
    assert_eq!(r.symbol, "SIG");
    assert!(matches!(r.direction, -1 | 0 | 1));
    assert!((0.0..=1.0).contains(&r.confidence));
    // 口径：position = tanh(factor)，|pos| < 0.05 归零
    let raw = r.factor_value.tanh();
    if raw.abs() < 0.05 {
        assert_eq!(r.position, 0.0);
        assert_eq!(r.direction, 0);
        assert_eq!(r.direction_text(), "观望");
    } else {
        assert!((r.position - raw).abs() < 1e-6);
        assert_eq!(r.direction, if raw > 0.0 { 1 } else { -1 });
    }
    assert_eq!(r.confidence, r.position.abs());
    assert_eq!(r.bar_time, 1_600_000_000 + 3099 * 3600);
}

// ── 5) UTC 时间格式化 ────────────────────────────────────────────────────

#[test]
fn format_unix_utc_known_values() {
    use alpha_cli::signal_cmd::format_unix_utc;
    assert_eq!(format_unix_utc(0), "1970-01-01 00:00:00 UTC");
    assert_eq!(format_unix_utc(1_600_000_000), "2020-09-13 12:26:40 UTC");
    assert_eq!(format_unix_utc(1_700_000_000), "2023-11-14 22:13:20 UTC");
}

// ── 6) 训练冒烟（慢，手动 --ignored 运行；单线程） ───────────────────────

#[test]
#[ignore = "真实跑 2 步训练：cargo test -p alpha-cli -- --ignored --test-threads=1"]
fn train_smoke_two_steps() {
    let dir = tempfile::tempdir().unwrap();
    let data = write_synthetic_csv(dir.path(), "SMK", "H1", 3100);
    // 检查点与 strategies/ 为 cwd 相对路径 → 切到临时目录
    std::env::set_current_dir(dir.path()).unwrap();

    let out = alpha_cli::run_train(&data, true, Some(2), Path::new("strategies"), 42).unwrap();
    assert_eq!(out.symbol, "SMK");
    assert_eq!(out.start_step, 0);
    assert_eq!(out.end_step, 2);
    assert!(!out.resumed);

    // 第二次运行应能从检查点恢复（每步末保存检查点）
    let out2 = alpha_cli::run_train(&data, false, Some(3), Path::new("strategies"), 42).unwrap();
    assert!(out2.resumed, "应从检查点恢复");
    assert!(out2.start_step >= 1, "恢复步数应 >= 1，实际 {}", out2.start_step);
}
