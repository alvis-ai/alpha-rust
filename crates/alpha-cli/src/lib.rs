//! alpha-cli — 命令行入口库（train / backtest / signal）
//!
//! 三个子命令分别对应原版 train_file.py / run_backtest.py / 实时信号流，
//! 逻辑全部复用 alpha-core / alpha-data 的公开 API，不重复实现。

pub mod backtest_cmd;
pub mod error;
pub mod signal_cmd;
pub mod train_cmd;

pub use backtest_cmd::{load_strategy_checked, run_backtest, BacktestReport};
pub use error::CliError;
pub use signal_cmd::{run_signal, SignalReport};
pub use train_cmd::{run_train, TrainOutcome};
