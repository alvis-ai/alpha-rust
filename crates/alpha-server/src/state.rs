//! state.rs — 全局状态：设置、训练/回测作业状态（日志内存环形缓冲）、实时监控表

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};

use serde::{Deserialize, Serialize};

use crate::metrics::{BacktestReport, EquityCurve};
use crate::realtime::{OkxSource, RealtimeSource, WatchEntry};

/// 日志环形缓冲容量（内存内，见 DESIGN.md「日志内存环形缓冲」）
pub const LOG_RING_CAP: usize = 500;
/// status 接口返回的日志尾行数
pub const LOG_TAIL: usize = 100;

pub fn push_log(logs: &mut VecDeque<String>, msg: &str) {
    if logs.len() >= LOG_RING_CAP {
        logs.pop_front();
    }
    logs.push_back(msg.to_string());
}

pub fn log_tail(logs: &VecDeque<String>) -> Vec<String> {
    logs.iter().rev().take(LOG_TAIL).rev().cloned().collect()
}

// ── 设置 ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub data_dir: String,
    pub strategies_dir: String,
    pub feishu_webhook: String,
    pub feishu_enabled: bool,
    /// 实时轮询间隔（秒）
    pub realtime_poll_secs: u64,
    /// 实时信号使用的已收盘 K 线数
    pub realtime_bars: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            data_dir: "data".to_string(),
            strategies_dir: "strategies".to_string(),
            feishu_webhook: String::new(),
            feishu_enabled: false,
            realtime_poll_secs: 60,
            realtime_bars: 300,
        }
    }
}

impl Settings {
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            std::fs::create_dir_all(p)?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        std::fs::write(path, text)
    }
}

/// PUT /api/settings 部分更新
#[derive(Debug, Deserialize)]
pub struct SettingsPatch {
    pub data_dir: Option<String>,
    pub strategies_dir: Option<String>,
    pub feishu_webhook: Option<String>,
    pub feishu_enabled: Option<bool>,
    pub realtime_poll_secs: Option<u64>,
    pub realtime_bars: Option<usize>,
}

impl Settings {
    pub fn apply_patch(&mut self, p: &SettingsPatch) {
        if let Some(v) = &p.data_dir {
            self.data_dir = v.clone();
        }
        if let Some(v) = &p.strategies_dir {
            self.strategies_dir = v.clone();
        }
        if let Some(v) = &p.feishu_webhook {
            self.feishu_webhook = v.clone();
        }
        if let Some(v) = p.feishu_enabled {
            self.feishu_enabled = v;
        }
        if let Some(v) = p.realtime_poll_secs {
            self.realtime_poll_secs = v;
        }
        if let Some(v) = p.realtime_bars {
            self.realtime_bars = v;
        }
    }
}

// ── 作业状态 ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum JobStatus {
    Idle,
    Running,
    Done,
    Stopped,
    Error,
}

impl Default for JobStatus {
    fn default() -> Self {
        JobStatus::Idle
    }
}

/// 训练曲线采样点（对应引擎 StepInfo 的展示子集）
#[derive(Debug, Clone, Serialize)]
pub struct StepPoint {
    pub step: usize,
    pub best_score: f32,
    pub avg_reward: f32,
    pub avg_val: f32,
    pub ic_mean: f32,
    pub entropy: f32,
}

#[derive(Default)]
pub struct TrainingState {
    pub status: JobStatus,
    pub cancel: Option<Arc<AtomicBool>>,
    pub step: usize,
    pub end_step: usize,
    pub best_score: Option<f32>,
    pub data_file: Option<String>,
    pub from_scratch: bool,
    pub resumed_from: Option<usize>,
    pub steps: Vec<StepPoint>,
    pub logs: VecDeque<String>,
    pub error: Option<String>,
}

impl TrainingState {
    pub fn reset_for_run(&mut self, data_file: &str, from_scratch: bool, end_step: usize) {
        *self = TrainingState {
            status: JobStatus::Running,
            step: 0,
            end_step,
            data_file: Some(data_file.to_string()),
            from_scratch,
            ..TrainingState::default()
        };
    }
}

#[derive(Default)]
pub struct BacktestState {
    pub status: JobStatus,
    pub strategy_file: Option<String>,
    pub data_file: Option<String>,
    pub report: Option<BacktestReport>,
    pub equity: Option<EquityCurve>,
    pub logs: VecDeque<String>,
    pub error: Option<String>,
}

// ── 全局状态 ─────────────────────────────────────────────────────────────

pub struct AppState {
    pub settings: RwLock<Settings>,
    pub settings_path: PathBuf,
    pub training: Mutex<TrainingState>,
    pub backtest: Mutex<BacktestState>,
    pub watches: RwLock<HashMap<String, WatchEntry>>,
    pub sources: RwLock<HashMap<String, Arc<dyn RealtimeSource>>>,
    /// Taro H5 构建产物目录（不存在时静态托管退化为 404，不崩溃）
    pub dist_dir: PathBuf,
}

impl AppState {
    pub fn new(settings_path: PathBuf, dist_dir: PathBuf) -> Arc<Self> {
        let settings = Settings::load(&settings_path);
        Arc::new(Self::with_settings(settings, settings_path, dist_dir))
    }

    pub fn with_settings(settings: Settings, settings_path: PathBuf, dist_dir: PathBuf) -> Self {
        let mut sources: HashMap<String, Arc<dyn RealtimeSource>> = HashMap::new();
        sources.insert("okx".to_string(), Arc::new(OkxSource));
        AppState {
            settings: RwLock::new(settings),
            settings_path,
            training: Mutex::new(TrainingState::default()),
            backtest: Mutex::new(BacktestState::default()),
            watches: RwLock::new(HashMap::new()),
            sources: RwLock::new(sources),
            dist_dir,
        }
    }

    /// 注册额外数据源（测试注入 fake 用）
    pub fn add_source(&self, src: Arc<dyn RealtimeSource>) {
        self.sources.write().unwrap().insert(src.id().to_string(), src);
    }

    pub fn settings_snapshot(&self) -> Settings {
        self.settings.read().unwrap().clone()
    }

    pub fn data_dir(&self) -> PathBuf {
        PathBuf::from(self.settings.read().unwrap().data_dir.clone())
    }

    pub fn strategies_dir(&self) -> PathBuf {
        PathBuf::from(self.settings.read().unwrap().strategies_dir.clone())
    }

    /// 相对路径 → 基于 data_dir 解析；绝对路径原样
    pub fn resolve_data_file(&self, name: &str) -> PathBuf {
        let p = PathBuf::from(name);
        if p.is_absolute() {
            p
        } else {
            self.data_dir().join(p)
        }
    }

    pub fn resolve_strategy_file(&self, name: &str) -> PathBuf {
        let p = PathBuf::from(name);
        if p.is_absolute() {
            p
        } else {
            self.strategies_dir().join(p)
        }
    }
}
