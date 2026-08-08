//! routes_jobs.rs — 训练与回测作业（进程内线程运行 + 取消标志 + 日志环形缓冲）

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::extract::State;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use alpha_core::backtest::{estimate_periods_per_year, MT5Backtest};
use alpha_core::checkpoint::{clear_checkpoints, latest_checkpoint, load_checkpoint};
use alpha_core::engine::{AlphaEngine, StepInfo};
use alpha_core::strategy::StrategyFile;
use alpha_core::vm::StackVM;
use alpha_core::vocab::vocab;
use alpha_data::load_engine_data;

use crate::error::{ApiError, ApiResult};
use crate::metrics::{compute_equity, compute_report};
use crate::state::{log_tail, push_log, AppState, JobStatus, StepPoint};

// ── 训练 ─────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct TrainingStartReq {
    pub data_file: String,
    #[serde(default)]
    pub from_scratch: bool,
    /// 调试用：限制训练步数（缺省 = ModelConfig::TRAIN_STEPS 全量）
    #[serde(default)]
    pub steps: Option<usize>,
}

pub async fn training_start(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TrainingStartReq>,
) -> ApiResult<Json<Value>> {
    let data_path = st.resolve_data_file(&req.data_file);
    if !data_path.exists() {
        return Err(ApiError::bad_request(format!(
            "数据文件不存在: {}（解析自 {}）",
            data_path.display(),
            req.data_file
        )));
    }
    let end_step = req.steps.unwrap_or(alpha_core::config::ModelConfig::TRAIN_STEPS);

    {
        let mut tr = st.training.lock().unwrap();
        if tr.status == JobStatus::Running {
            return Err(ApiError::conflict("训练已在运行中"));
        }
        tr.reset_for_run(&req.data_file, req.from_scratch, end_step);
        tr.cancel = Some(Arc::new(AtomicBool::new(false)));
    }

    let st2 = st.clone();
    std::thread::spawn(move || run_training(st2, data_path));
    Ok(Json(json!({ "ok": true, "state": "running", "end_step": end_step })))
}

fn run_training(st: Arc<AppState>, data_path: PathBuf) {
    let (from_scratch, end_step, cancel) = {
        let tr = st.training.lock().unwrap();
        (
            tr.from_scratch,
            tr.end_step,
            tr.cancel.clone().unwrap_or_else(|| Arc::new(AtomicBool::new(false))),
        )
    };

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        let data = load_engine_data(&data_path).map_err(|e| e.to_string())?;
        let symbol = data.symbol.clone();

        let mut engine = AlphaEngine::new(Some(symbol.clone()), 42).map_err(|e| e.to_string())?;
        engine.timeframe = Some(data.timeframe.clone());
        engine.data_file = Some(data.data_file.clone());
        engine.cancel = cancel.clone();

        // 日志 → 内存环形缓冲（不回退到 stdout）
        let st_log = st.clone();
        engine.on_log = Some(Arc::new(move |msg: &str| {
            let mut tr = st_log.training.lock().unwrap();
            push_log(&mut tr.logs, msg);
        }));
        let st_prog = st.clone();
        engine.on_progress = Some(Arc::new(move |info: StepInfo| {
            let mut tr = st_prog.training.lock().unwrap();
            tr.step = info.step;
            tr.end_step = info.end_step;
            if info.best_score.is_finite() {
                tr.best_score = Some(info.best_score);
            }
            tr.steps.push(StepPoint {
                step: info.step,
                best_score: if info.best_score.is_finite() { info.best_score } else { 0.0 },
                avg_reward: info.avg_reward,
                avg_val: info.avg_val,
                ic_mean: info.ic_mean,
                entropy: info.entropy,
            });
        }));

        let mut start_step = 0usize;
        if from_scratch {
            clear_checkpoints(&symbol);
        } else if let Some((_step, weights, _)) = latest_checkpoint(&symbol) {
            start_step = load_checkpoint(&mut engine, &weights).map_err(|e| e.to_string())?;
            st.training.lock().unwrap().resumed_from = Some(start_step);
        }

        engine.train(&data, start_step, Some(end_step)).map_err(|e| e.to_string())
    }));

    let mut tr = st.training.lock().unwrap();
    match result {
        Ok(Ok(())) => {
            if cancel.load(Ordering::Relaxed) {
                tr.status = JobStatus::Stopped;
                push_log(&mut tr.logs, "[训练] 已停止（用户取消），检查点已保存");
            } else {
                tr.status = JobStatus::Done;
            }
        }
        Ok(Err(e)) => {
            tr.status = JobStatus::Error;
            tr.error = Some(e.clone());
            push_log(&mut tr.logs, &format!("[训练] 错误: {e}"));
        }
        Err(_) => {
            tr.status = JobStatus::Error;
            tr.error = Some("训练线程 panic".to_string());
            push_log(&mut tr.logs, "[训练] 错误: 线程 panic");
        }
    }
}

pub async fn training_stop(State(st): State<Arc<AppState>>) -> ApiResult<Json<Value>> {
    let tr = st.training.lock().unwrap();
    if tr.status != JobStatus::Running {
        return Err(ApiError::conflict("当前没有运行中的训练"));
    }
    if let Some(c) = &tr.cancel {
        c.store(true, Ordering::Relaxed);
    }
    Ok(Json(json!({ "ok": true, "state": "stopping" })))
}

pub async fn training_status(State(st): State<Arc<AppState>>) -> Json<Value> {
    let tr = st.training.lock().unwrap();
    let curves = json!({
        "step": tr.steps.iter().map(|p| p.step).collect::<Vec<_>>(),
        "best_score": tr.steps.iter().map(|p| p.best_score).collect::<Vec<_>>(),
        "avg_reward": tr.steps.iter().map(|p| p.avg_reward).collect::<Vec<_>>(),
        "avg_val": tr.steps.iter().map(|p| p.avg_val).collect::<Vec<_>>(),
        "ic_mean": tr.steps.iter().map(|p| p.ic_mean).collect::<Vec<_>>(),
        "entropy": tr.steps.iter().map(|p| p.entropy).collect::<Vec<_>>(),
    });
    Json(json!({
        "state": tr.status,
        "step": tr.step,
        "end_step": tr.end_step,
        "best_score": tr.best_score,
        "data_file": tr.data_file,
        "from_scratch": tr.from_scratch,
        "resumed_from": tr.resumed_from,
        "error": tr.error,
        "curves": curves,
        "log_tail": log_tail(&tr.logs),
    }))
}

// ── 回测 ─────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct BacktestStartReq {
    pub strategy_file: String,
    #[serde(default)]
    pub data_file: Option<String>,
    #[serde(default = "default_commission")]
    pub commission_pct: f64,
    #[serde(default)]
    pub slippage_pct: f64,
}

fn default_commission() -> f64 {
    0.01
}

pub async fn backtest_start(
    State(st): State<Arc<AppState>>,
    Json(req): Json<BacktestStartReq>,
) -> ApiResult<Json<Value>> {
    let strategy_path = st.resolve_strategy_file(&req.strategy_file);
    if !strategy_path.exists() {
        return Err(ApiError::not_found(format!("策略文件不存在: {}", strategy_path.display())));
    }
    // 同步校验：词表版本不匹配立即拒载（422 vocab_mismatch）
    let sf = StrategyFile::load(&strategy_path)
        .map_err(|e| ApiError::bad_request(format!("读取策略文件失败: {e}")))?;
    if let Err(e) = sf.verify() {
        return Err(ApiError::vocab_mismatch(&e));
    }
    if sf.formula.as_ref().map(|f| f.is_empty()).unwrap_or(true) {
        return Err(ApiError::bad_request("策略文件缺少 formula"));
    }
    let data_path = match &req.data_file {
        Some(name) => st.resolve_data_file(name),
        None => sf
            .data_file
            .clone()
            .map(PathBuf::from)
            .ok_or_else(|| ApiError::bad_request("策略文件未记录 data_file，请指定 data_file"))?,
    };
    if !data_path.exists() {
        return Err(ApiError::bad_request(format!("数据文件不存在: {}", data_path.display())));
    }

    {
        let mut bt = st.backtest.lock().unwrap();
        if bt.status == JobStatus::Running {
            return Err(ApiError::conflict("回测已在运行中"));
        }
        *bt = crate::state::BacktestState {
            status: JobStatus::Running,
            strategy_file: Some(req.strategy_file.clone()),
            data_file: Some(data_path.to_string_lossy().into_owned()),
            ..Default::default()
        };
    }

    let st2 = st.clone();
    std::thread::spawn(move || {
        run_backtest_job(st2, strategy_path, data_path, req.commission_pct, req.slippage_pct)
    });
    Ok(Json(json!({ "ok": true, "state": "running" })))
}

fn run_backtest_job(
    st: Arc<AppState>,
    strategy_path: PathBuf,
    data_path: PathBuf,
    commission_pct: f64,
    slippage_pct: f64,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        let sf = StrategyFile::load(&strategy_path).map_err(|e| e.to_string())?;
        sf.verify().map_err(|e| e.to_string())?;
        let formula = sf.formula.clone().ok_or_else(|| "策略缺少 formula".to_string())?;
        let formula_decoded = sf.formula_decoded.clone().unwrap_or_default();

        let data = load_engine_data(&data_path).map_err(|e| e.to_string())?;
        {
            let mut bt = st.backtest.lock().unwrap();
            push_log(&mut bt.logs, &format!("[回测] 数据加载完成: {} bars", data.target_ret.t));
        }
        let vm = StackVM::new(vocab());
        let factor = vm
            .execute(&formula, &data.features)
            .ok_or_else(|| format!("公式执行失败（非法公式）: {formula_decoded}"))?;

        let cost_rate = ((commission_pct + slippage_pct) / 100.0) as f32;
        let bt_eng = MT5Backtest {
            cost_rate,
            periods_per_year: estimate_periods_per_year(&data.times),
        };
        let (_pos, _to, pnl) = bt_eng.pnl_of(&factor, &data.target_ret);
        let (score, _) = bt_eng.evaluate(&factor, &data.target_ret);
        let report = compute_report(&pnl, &bt_eng, score, &data, &formula_decoded);
        let equity = compute_equity(&pnl, &data.times, bt_eng.periods_per_year);

        let mut bt = st.backtest.lock().unwrap();
        bt.report = Some(report);
        bt.equity = Some(equity);
        push_log(&mut bt.logs, "[回测] 完成");
        Ok(())
    }));

    let mut bt = st.backtest.lock().unwrap();
    match result {
        Ok(Ok(())) => bt.status = JobStatus::Done,
        Ok(Err(e)) => {
            bt.status = JobStatus::Error;
            bt.error = Some(e.clone());
            push_log(&mut bt.logs, &format!("[回测] 错误: {e}"));
        }
        Err(_) => {
            bt.status = JobStatus::Error;
            bt.error = Some("回测线程 panic".to_string());
        }
    }
}

pub async fn backtest_status(State(st): State<Arc<AppState>>) -> Json<Value> {
    let bt = st.backtest.lock().unwrap();
    Json(json!({
        "state": bt.status,
        "strategy_file": bt.strategy_file,
        "data_file": bt.data_file,
        "error": bt.error,
        "has_report": bt.report.is_some(),
        "log_tail": log_tail(&bt.logs),
    }))
}

pub async fn backtest_report(State(st): State<Arc<AppState>>) -> ApiResult<Json<Value>> {
    let bt = st.backtest.lock().unwrap();
    match (&bt.status, &bt.report) {
        (JobStatus::Running, _) => Err(ApiError::conflict("回测运行中，尚无报告")),
        (_, Some(r)) => Ok(Json(serde_json::to_value(r).map_err(|e| ApiError::internal(e.to_string()))?)),
        _ => Err(ApiError::not_found("尚无回测报告")),
    }
}

pub async fn backtest_equity(State(st): State<Arc<AppState>>) -> ApiResult<Json<Value>> {
    let bt = st.backtest.lock().unwrap();
    match (&bt.status, &bt.equity) {
        (JobStatus::Running, _) => Err(ApiError::conflict("回测运行中，尚无资金曲线")),
        (_, Some(e)) => Ok(Json(serde_json::to_value(e).map_err(|e| ApiError::internal(e.to_string()))?)),
        _ => Err(ApiError::not_found("尚无资金曲线")),
    }
}
