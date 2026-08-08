//! alpha-server — axum Web API（对应 web/app.py 主流程）
//!
//! 路由见 DESIGN.md「Web API」节；训练/回测在进程内线程运行（取消标志），
//! 日志内存环形缓冲；实时监控为每品种一个 tokio 轮询任务。

pub mod error;
pub mod metrics;
pub mod realtime;
pub mod routes_basic;
pub mod routes_jobs;
pub mod routes_realtime;
pub mod routes_strategies;
pub mod state;

use std::sync::Arc;

use axum::routing::{get, post};
use axum::Router;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;

use state::AppState;

pub fn build_app(state: Arc<AppState>) -> Router {
    let api = Router::new()
        .route("/health", get(routes_basic::health))
        .route("/overview", get(routes_basic::overview))
        .route("/config", get(routes_basic::config))
        .route("/settings", get(routes_basic::get_settings).put(routes_basic::put_settings))
        .route("/data-files", get(routes_basic::data_files))
        .route("/training/start", post(routes_jobs::training_start))
        .route("/training/stop", post(routes_jobs::training_stop))
        .route("/training/status", get(routes_jobs::training_status))
        .route("/strategies", get(routes_strategies::strategies_list))
        .route("/strategies/{symbol}", get(routes_strategies::strategy_detail))
        .route("/strategies/{symbol}/export", get(routes_strategies::strategy_export))
        .route("/backtest/start", post(routes_jobs::backtest_start))
        .route("/backtest/status", get(routes_jobs::backtest_status))
        .route("/backtest/report", get(routes_jobs::backtest_report))
        .route("/backtest/equity", get(routes_jobs::backtest_equity))
        .route("/realtime/sources", get(routes_realtime::sources))
        .route("/realtime/strategies", get(routes_realtime::realtime_strategies))
        .route("/realtime/watch", post(routes_realtime::watch))
        .route("/realtime/unwatch", post(routes_realtime::unwatch))
        .route("/realtime/status", get(routes_realtime::realtime_status))
        .route(
            "/realtime/feishu",
            get(routes_realtime::feishu_get).put(routes_realtime::feishu_put),
        )
        .route("/realtime/feishu/test", post(routes_realtime::feishu_test))
        .with_state(state.clone());

    Router::new()
        .nest("/api", api)
        // Taro H5 构建产物托管（目录缺失时静态请求 404，不影响 API）
        .fallback_service(ServeDir::new(&state.dist_dir))
        .layer(CorsLayer::permissive())
}
