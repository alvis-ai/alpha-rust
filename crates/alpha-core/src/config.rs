//! config.rs — 模型层配置（对应 model_core/config.py 的 ModelConfig）

pub struct ModelConfig;

impl ModelConfig {
    pub const BATCH_SIZE: usize = 192;
    pub const TRAIN_STEPS: usize = 9000;
    pub const MAX_FORMULA_LEN: usize = 8;

    pub const REWARD_ALPHA: f32 = 1.0;
    pub const IC_GATE_THRESH: f32 = 0.01;
    pub const IC_GATE_MULT: f32 = 1.15;
    pub const IC_NEG_MULT: f32 = 0.75;

    /// 奖励模式："standard" | "ftmo" | "forex"
    pub const REWARD_MODE: &'static str = "ftmo";

    pub const ENTROPY_COEFF_MAX: f32 = 1.0;
    pub const ENTROPY_COEFF_POWER: f32 = 1.0;
    pub const ENTROPY_COLLAPSE_STEPS: usize = 20;

    pub const ENTROPY_FLOOR: bool = true;
    pub const ENTROPY_FLOOR_THRESH: f32 = 1.0;
    pub const ENTROPY_FLOOR_LAMBDA: f32 = 5.0;

    pub const ELITE_REPLAY_FRAC: f32 = 0.25;
    pub const ELITE_POOL_SIZE: usize = 60;
    pub const ELITE_REWARD_SCALE: f32 = 1.2;

    pub const MAX_RESTARTS: usize = 55;
    pub const RESTART_NOISE: f32 = 0.25;

    pub const ADAPTIVE_NOISE: bool = true;
    pub const STAGNATION_WINDOW: usize = 500;
    pub const NOISE_MIN: f32 = 0.15;
    pub const NOISE_MAX: f32 = 0.60;
    pub const NOISE_BOOST_FACTOR: f32 = 2.0;

    pub const FULL_RESET_EVERY: usize = 3;

    pub const REWARD_EMA_BASELINE: bool = true;
    pub const REWARD_EMA_DECAY: f32 = 0.95;
    pub const REWARD_EMA_WARMUP: usize = 10;

    pub const PARTIAL_RESET: bool = true;
    pub const PARTIAL_RESET_LAYERS: &[&str] =
        &["ln_f", "mtp_head", "head_critic", "blocks", "token_emb"];

    pub const ELITE_DECAY: bool = true;
    pub const ELITE_DECAY_HALF_LIFE: usize = 300;

    pub const FACTOR_TOP_K: usize = 25;
    pub const CORR_THRESHOLD: f32 = 0.85;
    pub const CORR_PENALTY: f32 = 0.8;

    pub const WF_GAP: usize = 20;

    /// 熵坍塌阈值：0.15 * ln(vocab_size)
    pub fn entropy_collapse_thresh(vocab_size: usize) -> f32 {
        0.15 * (vocab_size as f32).ln()
    }
}
