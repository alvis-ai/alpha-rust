//! vocab.rs — 公式词表（对应 model_core/vocab.py）
//!
//! token id 分段：feature id ∈ [0, F-1]，operator id ∈ [F, F+O-1]。
//! VOCAB_VERSION 由有序 token 名称确定性派生：
//!   "v" + sha256("\n".join(token_names)).hexdigest()[:12]

use sha2::{Digest, Sha256};

use crate::features::{active_feature_indices, FEATURE_DEFS};
use crate::ops::OP_SPECS;

pub struct Vocab {
    pub feature_names: Vec<&'static str>,
    pub operator_names: Vec<&'static str>,
    pub token_names: Vec<&'static str>,
    pub version: String,
}

impl Vocab {
    pub fn build() -> Self {
        let idx = active_feature_indices();
        let feature_names: Vec<&'static str> =
            idx.iter().map(|&i| FEATURE_DEFS[i].name).collect();
        let operator_names: Vec<&'static str> = OP_SPECS.iter().map(|s| s.name).collect();

        // 完整性校验：全局唯一
        {
            let mut all = std::collections::HashSet::new();
            for n in feature_names.iter().chain(operator_names.iter()) {
                assert!(all.insert(n), "token 名称重复: {n}");
            }
        }

        let token_names: Vec<&'static str> = feature_names
            .iter()
            .chain(operator_names.iter())
            .copied()
            .collect();
        let joined = token_names.join("\n");
        let digest = Sha256::digest(joined.as_bytes());
        let version = format!("v{}", hex_encode(&digest)[..12].to_string());

        Vocab {
            feature_names,
            operator_names,
            token_names,
            version,
        }
    }

    pub fn feature_count(&self) -> usize {
        self.feature_names.len()
    }

    /// operator token id 起点（= feature 数）
    pub fn operator_offset(&self) -> usize {
        self.feature_count()
    }

    pub fn size(&self) -> usize {
        self.token_names.len()
    }

    /// 版本校验：不匹配返回 Err
    pub fn verify(&self, artifact_version: &str) -> Result<(), VocabMismatch> {
        if artifact_version != self.version {
            return Err(VocabMismatch {
                artifact: artifact_version.to_string(),
                current: self.version.clone(),
            });
        }
        Ok(())
    }

    pub fn token_name(&self, id: usize) -> Option<&'static str> {
        self.token_names.get(id).copied()
    }
}

#[derive(Debug, thiserror::Error)]
#[error("词表版本不匹配：产物版本 {artifact:?} != 当前版本 {current:?}")]
pub struct VocabMismatch {
    pub artifact: String,
    pub current: String,
}

fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// 全局单例
pub fn vocab() -> &'static Vocab {
    static V: std::sync::OnceLock<Vocab> = std::sync::OnceLock::new();
    V.get_or_init(Vocab::build)
}
