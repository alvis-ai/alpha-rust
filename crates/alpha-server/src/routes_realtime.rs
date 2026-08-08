//! routes_realtime.rs — 实时监控：sources / strategies / watch / unwatch / status / feishu

use std::sync::Arc;

use axum::extract::State;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use alpha_core::strategy::StrategyFile;

use crate::error::{ApiError, ApiResult};
use crate::realtime::{spawn_watch, WatchEntry};
use crate::state::AppState;

pub async fn sources(State(st): State<Arc<AppState>>) -> Json<Value> {
    let list: Vec<Value> = st
        .sources
        .read()
        .unwrap()
        .values()
        .map(|s| json!({ "id": s.id(), "name": s.name() }))
        .collect();
    Json(json!({ "sources": list }))
}

pub async fn realtime_strategies(State(st): State<Arc<AppState>>) -> Json<Value> {
    let watches = st.watches.read().unwrap();
    let mut items = Vec::new();
    let mut paths: Vec<_> = std::fs::read_dir(st.strategies_dir())
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    for p in paths {
        if let Ok(sf) = StrategyFile::load(&p) {
            let symbol = sf.symbol.clone().unwrap_or_default();
            items.push(json!({
                "symbol": symbol,
                "timeframe": sf.timeframe,
                "best_score": sf.best_score,
                "watching": watches.contains_key(&symbol),
            }));
        }
    }
    Json(json!({ "strategies": items }))
}

#[derive(Debug, Deserialize)]
pub struct WatchReq {
    pub symbol: String,
    pub source: String,
}

pub async fn watch(
    State(st): State<Arc<AppState>>,
    Json(req): Json<WatchReq>,
) -> ApiResult<Json<Value>> {
    let source = {
        let sources = st.sources.read().unwrap();
        sources
            .get(&req.source)
            .cloned()
            .ok_or_else(|| ApiError::bad_request(format!("未知数据源: {}", req.source)))?
    };
    let strategy_path = st.strategies_dir().join(format!("best_{}.json", req.symbol));
    if !strategy_path.exists() {
        return Err(ApiError::not_found(format!(
            "策略不存在: best_{}.json（请先训练或导出策略）",
            req.symbol
        )));
    }
    let timeframe = StrategyFile::load(&strategy_path)
        .ok()
        .and_then(|sf| sf.timeframe.clone())
        .unwrap_or_else(|| "H1".to_string());

    let (poll_secs, n_bars) = {
        let s = st.settings.read().unwrap();
        (s.realtime_poll_secs, s.realtime_bars)
    };

    // 先占位再启动任务（防重复）
    {
        let mut watches = st.watches.write().unwrap();
        if watches.contains_key(&req.symbol) {
            return Err(ApiError::conflict(format!("{} 已在监控中", req.symbol)));
        }
        let abort = spawn_watch(
            st.clone(),
            req.symbol.clone(),
            source,
            &strategy_path,
            poll_secs,
            n_bars,
        );
        watches.insert(
            req.symbol.clone(),
            WatchEntry {
                symbol: req.symbol.clone(),
                source: req.source.clone(),
                timeframe,
                card: None,
                last_error: None,
                abort,
            },
        );
    }
    Ok(Json(json!({ "ok": true, "watching": req.symbol })))
}

#[derive(Debug, Deserialize)]
pub struct UnwatchReq {
    pub symbol: String,
}

pub async fn unwatch(
    State(st): State<Arc<AppState>>,
    Json(req): Json<UnwatchReq>,
) -> ApiResult<Json<Value>> {
    let removed = st.watches.write().unwrap().remove(&req.symbol);
    match removed {
        Some(w) => {
            w.abort.abort();
            Ok(Json(json!({ "ok": true, "unwatched": req.symbol })))
        }
        None => Err(ApiError::not_found(format!("{} 未在监控", req.symbol))),
    }
}

pub async fn realtime_status(State(st): State<Arc<AppState>>) -> Json<Value> {
    let watches = st.watches.read().unwrap();
    let mut cards: Vec<Value> = watches
        .values()
        .map(|w| {
            json!({
                "symbol": w.symbol,
                "source": w.source,
                "timeframe": w.timeframe,
                "card": w.card,
                "last_error": w.last_error,
            })
        })
        .collect();
    cards.sort_by_key(|v| v["symbol"].as_str().unwrap_or("").to_string());
    Json(json!({ "watches": cards }))
}

// ── 飞书 ─────────────────────────────────────────────────────────────────

pub async fn feishu_get(State(st): State<Arc<AppState>>) -> Json<Value> {
    let s = st.settings.read().unwrap();
    Json(json!({
        "webhook": s.feishu_webhook,
        "enabled": s.feishu_enabled,
    }))
}

#[derive(Debug, Deserialize)]
pub struct FeishuPatch {
    pub webhook: Option<String>,
    pub enabled: Option<bool>,
}

pub async fn feishu_put(
    State(st): State<Arc<AppState>>,
    Json(patch): Json<FeishuPatch>,
) -> ApiResult<Json<Value>> {
    {
        let mut s = st.settings.write().unwrap();
        if let Some(w) = &patch.webhook {
            s.feishu_webhook = w.clone();
        }
        if let Some(e) = patch.enabled {
            s.feishu_enabled = e;
        }
        let snap = s.clone();
        drop(s);
        snap.save(&st.settings_path)
            .map_err(|e| ApiError::internal(format!("保存 settings.json 失败: {e}")))?;
    }
    let s = st.settings.read().unwrap();
    Ok(Json(json!({ "webhook": s.feishu_webhook, "enabled": s.feishu_enabled })))
}

pub async fn feishu_test(State(st): State<Arc<AppState>>) -> ApiResult<Json<Value>> {
    let webhook = st.settings.read().unwrap().feishu_webhook.clone();
    if webhook.trim().is_empty() {
        return Err(ApiError::bad_request("未配置飞书 webhook（PUT /api/realtime/feishu）"));
    }
    let resp = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| e.to_string())?;
        let body = json!({
            "msg_type": "text",
            "content": { "text": "AlphaRust 飞书测试消息 ✅" }
        });
        let r = client
            .post(&webhook)
            .json(&body)
            .send()
            .map_err(|e| format!("请求失败: {e}"))?;
        let v: Value = r.json().map_err(|e| format!("响应解析失败: {e}"))?;
        Ok(v)
    })
    .await
    .map_err(|e| ApiError::internal(format!("任务失败: {e}")))?
    .map_err(ApiError::bad_gateway)?;

    // 飞书新版返回 {"code":0}，旧版 {"StatusCode":0}
    let ok = resp.get("code").and_then(|c| c.as_i64()) == Some(0)
        || resp.get("StatusCode").and_then(|c| c.as_i64()) == Some(0);
    if ok {
        Ok(Json(json!({ "ok": true, "response": resp })))
    } else {
        Err(ApiError::bad_gateway(format!("飞书返回错误: {resp}")))
    }
}
