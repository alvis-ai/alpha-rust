//! strategy.rs — 策略文件 IO（strategies/best_{symbol}.json，与原版同 schema）

use serde::{Deserialize, Serialize};

use crate::vocab::vocab;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyFile {
    pub vocab_version: String,
    #[serde(default)]
    pub symbol: Option<String>,
    #[serde(default)]
    pub timeframe: Option<String>,
    #[serde(default)]
    pub data_file: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub formula: Option<Vec<usize>>,
    #[serde(default)]
    pub formula_decoded: Option<String>,
    #[serde(default)]
    pub best_score: Option<f32>,
    #[serde(default)]
    pub train_steps: Option<usize>,
}

impl StrategyFile {
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let s: StrategyFile = serde_json::from_str(&text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(s)
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, text)
    }

    /// 版本校验（词表不匹配 → Err）
    pub fn verify(&self) -> Result<(), crate::vocab::VocabMismatch> {
        vocab().verify(&self.vocab_version)
    }
}

/// 公式 token → 可读字符串（" -> " 连接）
pub fn decode_formula(tokens: &[usize]) -> String {
    let v = vocab();
    tokens
        .iter()
        .map(|&t| v.token_name(t).map(|s| s.to_string()).unwrap_or_else(|| format!("?{t}")))
        .collect::<Vec<_>>()
        .join(" -> ")
}

/// 品种策略文件路径
pub fn strategy_path_for_symbol(symbol: &str) -> std::path::PathBuf {
    std::path::Path::new("strategies").join(format!("best_{symbol}.json"))
}
