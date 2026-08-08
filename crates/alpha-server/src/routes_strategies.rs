//! routes_strategies.rs — /api/strategies 列表 / 详情 / 导出

use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::Json;
use serde_json::{json, Value};

use alpha_core::strategy::StrategyFile;

use crate::error::{ApiError, ApiResult};
use crate::state::AppState;

fn list_strategy_files(st: &AppState) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(st.strategies_dir())
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

pub fn strategy_summary(path: &PathBuf) -> Option<Value> {
    let sf = StrategyFile::load(path).ok()?;
    let file = path.file_name().map(|s| s.to_string_lossy().into_owned())?;
    Some(json!({
        "file": file,
        "symbol": sf.symbol,
        "timeframe": sf.timeframe,
        "best_score": sf.best_score,
        "train_steps": sf.train_steps,
        "formula_decoded": sf.formula_decoded,
        "vocab_version": sf.vocab_version,
        "data_file": sf.data_file,
    }))
}

pub async fn strategies_list(State(st): State<Arc<AppState>>) -> Json<Value> {
    let items: Vec<Value> =
        list_strategy_files(&st).iter().filter_map(strategy_summary).collect();
    Json(json!({ "strategies": items }))
}

fn load_by_symbol(st: &AppState, symbol: &str) -> ApiResult<(PathBuf, StrategyFile)> {
    let path = st.strategies_dir().join(format!("best_{symbol}.json"));
    if !path.exists() {
        return Err(ApiError::not_found(format!("策略不存在: best_{symbol}.json")));
    }
    let sf = StrategyFile::load(&path)
        .map_err(|e| ApiError::internal(format!("读取策略失败: {e}")))?;
    Ok((path, sf))
}

pub async fn strategy_detail(
    State(st): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<Json<Value>> {
    let (_, sf) = load_by_symbol(&st, &symbol)?;
    Ok(Json(serde_json::to_value(sf).map_err(|e| ApiError::internal(e.to_string()))?))
}

pub async fn strategy_export(
    State(st): State<Arc<AppState>>,
    Path(symbol): Path<String>,
) -> ApiResult<(HeaderMap, String)> {
    let (path, _) = load_by_symbol(&st, &symbol)?;
    let text =
        std::fs::read_to_string(&path).map_err(|e| ApiError::internal(format!("读取失败: {e}")))?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(
        header::CONTENT_DISPOSITION,
        HeaderValue::from_str(&format!("attachment; filename=best_{symbol}.json"))
            .map_err(|e| ApiError::internal(e.to_string()))?,
    );
    Ok((headers, text))
}
