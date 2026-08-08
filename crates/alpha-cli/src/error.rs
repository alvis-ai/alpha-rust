//! error.rs — CLI 统一错误类型

#[derive(Debug, thiserror::Error)]
pub enum CliError {
    #[error(transparent)]
    Data(#[from] alpha_data::kline::DataError),
    #[error("IO 错误: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Vocab(#[from] alpha_core::vocab::VocabMismatch),
    #[error("{0}")]
    Msg(String),
}

impl CliError {
    pub fn msg(s: impl Into<String>) -> Self {
        CliError::Msg(s.into())
    }
}

/// candle 错误 → CliError（泛型 Display，避免 alpha-cli 直接依赖 candle-core）
pub fn candle_err(e: impl std::fmt::Display) -> CliError {
    CliError::Msg(format!("模型/训练错误: {e}"))
}
