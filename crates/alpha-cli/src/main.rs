//! alpha — AlphaRust 命令行（train / backtest / signal）

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

use alpha_cli::error::CliError;
use alpha_cli::signal_cmd::format_unix_utc;
use alpha_cli::{run_backtest, run_signal, run_train, BacktestReport, SignalReport, TrainOutcome};

#[derive(Parser)]
#[command(
    name = "alpha",
    version,
    about = "AlphaRust：深度强化学习量化因子挖掘（训练 → 回测 → 实时信号）"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// 训练因子挖掘模型（对应 train_file.py）
    Train {
        /// K 线数据文件：{品种}_{周期}.parquet|.csv（如 BTCUSDT_H1.parquet）
        #[arg(long)]
        data: PathBuf,
        /// 从头训练（清除该品种检查点，不恢复）
        #[arg(long)]
        from_scratch: bool,
        /// 训练步数（默认 9000，见 ModelConfig::TRAIN_STEPS）
        #[arg(long)]
        steps: Option<usize>,
        /// 策略文件输出目录（默认 strategies/；权威副本始终写入 strategies/）
        #[arg(long, default_value = "strategies")]
        out: PathBuf,
        /// 随机种子
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// 策略回测（对应 run_backtest.py）
    Backtest {
        /// 策略文件（strategies/best_{symbol}.json）
        #[arg(long)]
        strategy: PathBuf,
        /// 数据文件（缺省用策略文件记录的 data_file）
        #[arg(long)]
        data: Option<PathBuf>,
        /// 手续费（百分数，单边；默认 0.01 = 0.01%）
        #[arg(long, default_value_t = 0.01)]
        commission_pct: f64,
        /// 滑点（百分数，单边；默认 0）
        #[arg(long, default_value_t = 0.0)]
        slippage_pct: f64,
    },
    /// 实时信号（最新已收盘 bar；文件数据全部为已收盘 K 线）
    Signal {
        /// 策略文件
        #[arg(long)]
        strategy: PathBuf,
        /// 数据文件
        #[arg(long)]
        data: PathBuf,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result: Result<(), CliError> = match cli.cmd {
        Command::Train { data, from_scratch, steps, out, seed } => {
            run_train(&data, from_scratch, steps, &out, seed).map(|o| print_train(&o))
        }
        Command::Backtest { strategy, data, commission_pct, slippage_pct } => {
            run_backtest(&strategy, data.as_deref(), commission_pct, slippage_pct)
                .map(|r| print_backtest(&r))
        }
        Command::Signal { strategy, data } => {
            run_signal(&strategy, &data).map(|r| print_signal(&r))
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("错误: {e}");
            ExitCode::FAILURE
        }
    }
}

fn pct(x: f64) -> String {
    format!("{:+.2}%", x * 100.0)
}

fn print_train(o: &TrainOutcome) {
    println!();
    println!("══ 训练完成 ══════════════════════════════");
    println!("品种/周期: {} {}", o.symbol, o.timeframe);
    println!(
        "步数:      {} → {}（{}）",
        o.start_step,
        o.end_step,
        if o.resumed { "检查点续训" } else { "从头训练" }
    );
    match (o.best_score, &o.best_formula_decoded) {
        (Some(s), Some(f)) => {
            println!("最优分数:  {s:.4}");
            println!("最优公式:  {f}");
        }
        _ => println!("最优分数:  无（未产生通过门控的公式）"),
    }
    match &o.strategy_path {
        Some(p) => println!("策略文件:  {}", p.display()),
        None => println!("策略文件:  未生成"),
    }
}

fn print_backtest(r: &BacktestReport) {
    println!();
    println!("══ 回测结果 ══════════════════════════════");
    println!("品种/周期: {} {}", r.symbol, r.timeframe);
    println!("数据文件:  {}", r.data_file);
    println!("公式:      {}", r.formula_decoded);
    println!(
        "区间:      {} bars（约 {} bar/年），单边成本 {:.4}%",
        r.bars,
        r.periods_per_year,
        r.cost_rate * 100.0
    );
    println!("──────────────────────────────────────────");
    println!("总收益:    {}", pct(r.total_return));
    println!("年化收益:  {}", pct(r.annualized));
    println!("夏普比率:  {:.3}", r.sharpe);
    println!("索提诺:    {:.3}", r.sortino);
    if r.profit_factor.is_infinite() {
        println!("盈亏比:    ∞（无亏损交易）");
    } else {
        println!("盈亏比:    {:.3}", r.profit_factor);
    }
    println!("最大回撤:  {}", pct(-r.max_drawdown));
    println!("──────────────────────────────────────────");
    println!("多目标评分: {:.4}（alpha-core 口径，仅供参考）", r.score);
}

fn print_signal(r: &SignalReport) {
    println!();
    println!("══ 实时信号 ══════════════════════════════");
    println!("品种/周期: {} {}", r.symbol, r.timeframe);
    println!("最新收盘:  {}", format_unix_utc(r.bar_time));
    println!("公式:      {}", r.formula_decoded);
    println!("──────────────────────────────────────────");
    println!("方向:      {}", r.direction_text());
    println!("把握度:    {:.1}%", r.confidence * 100.0);
    println!("仓位:      {:+.4}", r.position);
    println!("因子值:    {:+.4}", r.factor_value);
}
