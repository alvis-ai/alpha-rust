//! routes_basic.rs — health / overview / config / settings / data-files

use std::sync::Arc;

use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};

use alpha_core::config::ModelConfig;
use alpha_core::vocab::vocab;
use alpha_data::kline::{parse_kline_filename, MIN_BARS};

use crate::error::{ApiError, ApiResult};
use crate::state::{AppState, SettingsPatch};

pub async fn health() -> Json<Value> {
    Json(json!({
        "ok": true,
        "name": "alpha-server",
        "version": env!("CARGO_PKG_VERSION"),
        "vocab_version": vocab().version,
    }))
}

pub async fn overview(State(st): State<Arc<AppState>>) -> Json<Value> {
    let strategies_n = std::fs::read_dir(st.strategies_dir())
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
                .count()
        })
        .unwrap_or(0);
    let data_files_n = scan_data_files(&st).map(|v| v.len()).unwrap_or(0);
    let watches_n = st.watches.read().unwrap().len();
    let training_state = st.training.lock().unwrap().status;
    let backtest_state = st.backtest.lock().unwrap().status;
    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "vocab_version": vocab().version,
        "strategies": strategies_n,
        "data_files": data_files_n,
        "watches": watches_n,
        "training_state": training_state,
        "backtest_state": backtest_state,
    }))
}

pub async fn config() -> Json<Value> {
    let v = vocab();
    Json(json!({
        "vocab_version": v.version,
        "features": v.feature_count(),
        "operators": v.size() - v.operator_offset(),
        "vocab_size": v.size(),
        "batch_size": ModelConfig::BATCH_SIZE,
        "train_steps": ModelConfig::TRAIN_STEPS,
        "max_formula_len": ModelConfig::MAX_FORMULA_LEN,
        "reward_mode": ModelConfig::REWARD_MODE,
        "wf_gap": ModelConfig::WF_GAP,
        "min_bars": MIN_BARS,
        "timeframes": alpha_data::kline::TIMEFRAMES,
        "okx_preset_symbols": alpha_data::okx::PRESET_SYMBOLS,
    }))
}

pub async fn get_settings(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(serde_json::to_value(st.settings_snapshot()).unwrap())
}

pub async fn put_settings(
    State(st): State<Arc<AppState>>,
    Json(patch): Json<SettingsPatch>,
) -> ApiResult<Json<Value>> {
    {
        let mut s = st.settings.write().unwrap();
        s.apply_patch(&patch);
        s.save(&st.settings_path)
            .map_err(|e| ApiError::internal(format!("保存 settings.json 失败: {e}")))?;
    }
    Ok(Json(serde_json::to_value(st.settings_snapshot()).unwrap()))
}

/// 扫描 data_dir 下 parquet/csv（仅按文件名解析，不加载数据）
fn scan_data_files(st: &AppState) -> ApiResult<Vec<Value>> {
    let dir = st.data_dir();
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let rd = std::fs::read_dir(&dir)
        .map_err(|e| ApiError::internal(format!("读取数据目录失败: {e}")))?;
    for e in rd.flatten() {
        let path = e.path();
        let ext = path.extension().map(|x| x.to_string_lossy().to_lowercase());
        if ext.as_deref() != Some("parquet") && ext.as_deref() != Some("csv") {
            continue;
        }
        let filename = e.file_name().to_string_lossy().into_owned();
        let size = e.metadata().map(|m| m.len()).unwrap_or(0);
        match parse_kline_filename(&path) {
            Ok((symbol, timeframe)) => out.push(json!({
                "filename": filename,
                "symbol": symbol,
                "timeframe": timeframe,
                "size": size,
            })),
            Err(_) => out.push(json!({
                "filename": filename,
                "symbol": null,
                "timeframe": null,
                "size": size,
                "warning": "文件名不符合 {品种}_{周期} 格式",
            })),
        }
    }
    out.sort_by_key(|v| v["filename"].as_str().unwrap_or("").to_string());
    Ok(out)
}

pub async fn data_files(State(st): State<Arc<AppState>>) -> ApiResult<Json<Value>> {
    Ok(Json(json!({ "files": scan_data_files(&st)? })))
}
