//! alpha-core — AlphaMaster 核心复刻
//!
//! 模块：tensor（张量基座）、features（65 特征）、ops（62 算子）、
//! vocab（词表+版本）、vm（StackVM）、signal（信号口径）、
//! backtest（多目标评分）、model（AlphaGPT 策略网络）、engine（RL 训练引擎）、
//! strategy（策略文件 IO）、checkpoint（检查点 IO）。

pub mod backtest;
pub mod checkpoint;
pub mod config;
pub mod engine;
pub mod features;
pub mod model;
pub mod ops;
pub mod signal;
pub mod strategy;
pub mod tensor;
pub mod vm;
pub mod vocab;

pub use features::RawData;
pub use tensor::Tensor2;
