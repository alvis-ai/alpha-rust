//! alpha-server 集成测试（tower ServiceExt::oneshot，无真实网络）
//!
//! 覆盖：health / settings round-trip / data-files 扫描 / strategies 列表详情导出 /
//! 回测 start→status→report→equity 生命周期 / 词表不匹配错误形状 /
//! 实时 watch→status→unwatch 状态机（fake 数据源）/ 飞书未配置 4xx。

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use alpha_core::features::RawData;
use alpha_core::strategy::{decode_formula, StrategyFile};
use alpha_core::tensor::Tensor2;
use alpha_core::vocab::vocab;
use alpha_server::realtime::RealtimeSource;
use alpha_server::state::{AppState, Settings};

// ── 测试环境 ─────────────────────────────────────────────────────────────

struct TestEnv {
    _dir: tempfile::TempDir,
    app: axum::Router,
    state: Arc<AppState>,
    data_dir: PathBuf,
    strategies_dir: PathBuf,
    settings_path: PathBuf,
}

fn test_env() -> TestEnv {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    let strategies_dir = dir.path().join("strategies");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&strategies_dir).unwrap();
    let settings_path = dir.path().join("settings.json");

    let settings = Settings {
        data_dir: data_dir.to_string_lossy().into_owned(),
        strategies_dir: strategies_dir.to_string_lossy().into_owned(),
        realtime_poll_secs: 1,
        realtime_bars: 400,
        ..Default::default()
    };
    let state = Arc::new(AppState::with_settings(
        settings,
        settings_path.clone(),
        dir.path().join("dist"), // 不存在：验证静态托管不崩溃
    ));
    state.add_source(Arc::new(FakeSource));
    let app = alpha_server::build_app(state.clone());
    TestEnv {
        _dir: dir,
        app,
        state,
        data_dir,
        strategies_dir,
        settings_path,
    }
}

// ── fake 实时数据源 ───────────────────────────────────────────────────────

struct FakeSource;

impl RealtimeSource for FakeSource {
    fn id(&self) -> &str {
        "fake"
    }
    fn name(&self) -> &str {
        "Fake（测试）"
    }
    fn fetch_closed(&self, _symbol: &str, _tf: &str, n: usize) -> Result<RawData, String> {
        Ok(synthetic_raw(n))
    }
}

/// 与 CSV 生成器同一口径的确定性随机游走
fn synthetic_raw(bars: usize) -> RawData {
    let mut price = 100.0f64;
    let mut state: u64 = 0x9E3779B9;
    let mut t = 1_600_000_000i64;
    let (mut open, mut high, mut low, mut close, mut volume, mut time) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..bars {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) % 1000) as f64 / 1000.0 - 0.5;
        let frac = (t - 1_600_000_000) as f64 / 3600.0;
        let ret = 0.0015 * (frac * 0.05).sin() + 0.0008 * u;
        let o = price;
        let c = price * (1.0 + ret);
        open.push(o as f32);
        high.push((o.max(c) * 1.0005) as f32);
        low.push((o.min(c) * 0.9995) as f32);
        close.push(c as f32);
        volume.push(1000.0);
        time.push(t);
        price = c;
        t += 3600;
    }
    RawData {
        open: Tensor2::from_vec(1, bars, open),
        high: Tensor2::from_vec(1, bars, high),
        low: Tensor2::from_vec(1, bars, low),
        close: Tensor2::from_vec(1, bars, close),
        volume: Tensor2::from_vec(1, bars, volume),
        time,
    }
}

fn write_synthetic_csv(dir: &Path, symbol: &str, tf: &str, bars: usize) -> PathBuf {
    let path = dir.join(format!("{symbol}_{tf}.csv"));
    let raw = synthetic_raw(bars);
    let mut out = String::from("time,open,high,low,close,volume\n");
    for j in 0..bars {
        out.push_str(&format!(
            "{},{:.6},{:.6},{:.6},{:.6},{}\n",
            raw.time[j],
            raw.open.get(0, j) as f64,
            raw.high.get(0, j) as f64,
            raw.low.get(0, j) as f64,
            raw.close.get(0, j) as f64,
            raw.volume.get(0, j) as f64,
        ));
    }
    std::fs::write(&path, out).unwrap();
    path
}

fn write_strategy(dir: &Path, symbol: &str, vocab_version: &str) -> PathBuf {
    let sf = StrategyFile {
        vocab_version: vocab_version.to_string(),
        symbol: Some(symbol.to_string()),
        timeframe: Some("H1".to_string()),
        data_file: None,
        mode: Some("parquet_file".to_string()),
        formula: Some(vec![0]), // RET
        formula_decoded: Some(decode_formula(&[0])),
        best_score: Some(0.5),
        train_steps: Some(100),
    };
    let path = dir.join(format!("best_{symbol}.json"));
    sf.save(&path).unwrap();
    path
}

// ── HTTP 帮助函数 ─────────────────────────────────────────────────────────

async fn call(app: &axum::Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let b = body
        .map(|v| Body::from(serde_json::to_vec(&v).unwrap()))
        .unwrap_or_else(Body::empty);
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(b)
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 50_000_000).await.unwrap();
    let v = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, v)
}

async fn get(app: &axum::Router, uri: &str) -> (StatusCode, Value) {
    call(app, "GET", uri, None).await
}

async fn post(app: &axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    call(app, "POST", uri, Some(body)).await
}

async fn put(app: &axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    call(app, "PUT", uri, Some(body)).await
}

/// 轮询直到条件满足或超时
async fn wait_for(
    app: &axum::Router,
    uri: &str,
    timeout: Duration,
    pred: impl Fn(&Value) -> bool,
) -> Value {
    let start = Instant::now();
    loop {
        let (_, v) = get(app, uri).await;
        if pred(&v) {
            return v;
        }
        assert!(start.elapsed() < timeout, "等待 {uri} 超时，最后响应: {v}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

// ── 1) health / overview / config ─────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn health_ok() {
    let env = test_env();
    let (status, v) = get(&env.app, "/api/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["ok"], true);
    assert_eq!(v["vocab_version"], vocab().version.as_str());
}

#[tokio::test(flavor = "multi_thread")]
async fn overview_and_config() {
    let env = test_env();
    let (status, v) = get(&env.app, "/api/overview").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["training_state"], "idle");
    assert_eq!(v["backtest_state"], "idle");
    assert_eq!(v["watches"], 0);

    let (status, v) = get(&env.app, "/api/config").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["features"], 65);
    assert_eq!(v["operators"], 62);
    assert_eq!(v["vocab_size"], 127);
    assert_eq!(v["reward_mode"], "ftmo");
}

// ── 2) settings round-trip ────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn settings_get_put_round_trip() {
    let env = test_env();
    let (status, v) = get(&env.app, "/api/settings").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["data_dir"], env.data_dir.to_string_lossy().as_ref());
    assert_eq!(v["feishu_enabled"], false);

    let (status, v) = put(
        &env.app,
        "/api/settings",
        json!({ "feishu_webhook": "https://example.com/hook", "feishu_enabled": true }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["feishu_webhook"], "https://example.com/hook");
    assert_eq!(v["feishu_enabled"], true);

    // 持久化到 settings.json
    let text = std::fs::read_to_string(&env.settings_path).unwrap();
    assert!(text.contains("https://example.com/hook"));

    // GET 再次确认
    let (_, v) = get(&env.app, "/api/settings").await;
    assert_eq!(v["feishu_webhook"], "https://example.com/hook");
}

// ── 3) data-files 扫描 ────────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn data_files_scans_temp_dir() {
    let env = test_env();
    std::fs::write(env.data_dir.join("BTCUSDT_H1.csv"), "time,open\n").unwrap();
    std::fs::write(env.data_dir.join("ETHUSDT_60min.parquet"), b"PAR1").unwrap();
    std::fs::write(env.data_dir.join("badname.csv"), "x").unwrap();
    std::fs::write(env.data_dir.join("notes.txt"), "x").unwrap();

    let (status, v) = get(&env.app, "/api/data-files").await;
    assert_eq!(status, StatusCode::OK);
    let files = v["files"].as_array().unwrap();
    assert_eq!(files.len(), 3, "txt 不应入选: {files:?}");
    let btc = files.iter().find(|f| f["filename"] == "BTCUSDT_H1.csv").unwrap();
    assert_eq!(btc["symbol"], "BTCUSDT");
    assert_eq!(btc["timeframe"], "H1");
    let eth = files.iter().find(|f| f["filename"] == "ETHUSDT_60min.parquet").unwrap();
    assert_eq!(eth["timeframe"], "H1", "60min 别名应规范化为 H1");
    let bad = files.iter().find(|f| f["filename"] == "badname.csv").unwrap();
    assert_eq!(bad["symbol"], Value::Null);
    assert!(bad["warning"].is_string());
}

// ── 4) strategies 列表 / 详情 / 导出 ──────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn strategies_list_detail_export() {
    let env = test_env();
    write_strategy(&env.strategies_dir, "TEST", &vocab().version);

    let (status, v) = get(&env.app, "/api/strategies").await;
    assert_eq!(status, StatusCode::OK);
    let items = v["strategies"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["symbol"], "TEST");
    assert_eq!(items[0]["best_score"], 0.5);

    let (status, v) = get(&env.app, "/api/strategies/TEST").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["vocab_version"], vocab().version.as_str());
    assert_eq!(v["formula"], json!([0]));

    // 导出（attachment）
    let req = Request::builder()
        .uri("/api/strategies/TEST/export")
        .body(Body::empty())
        .unwrap();
    let resp = env.app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let cd = resp.headers()["content-disposition"].to_str().unwrap().to_string();
    assert!(cd.contains("attachment") && cd.contains("best_TEST.json"), "{cd}");

    let (status, v) = get(&env.app, "/api/strategies/NOPE").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(v["kind"], "not_found");
}

// ── 5) 回测生命周期 + 词表不匹配错误形状 ──────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn backtest_lifecycle_on_synthetic_data() {
    let env = test_env();
    write_synthetic_csv(&env.data_dir, "SYNTH", "H1", 3100);
    write_strategy(&env.strategies_dir, "SYNTH", &vocab().version);

    let (status, v) = post(
        &env.app,
        "/api/backtest/start",
        json!({ "strategy_file": "best_SYNTH.json", "data_file": "SYNTH_H1.csv" }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");

    let st = wait_for(&env.app, "/api/backtest/status", Duration::from_secs(30), |v| {
        v["state"] == "done" || v["state"] == "error"
    })
    .await;
    assert_eq!(st["state"], "done", "回测失败: {}", st["error"]);
    assert_eq!(st["has_report"], true);

    let (status, r) = get(&env.app, "/api/backtest/report").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(r["symbol"], "SYNTH");
    assert_eq!(r["bars"], 3100);
    assert!(r["total_return"].as_f64().unwrap().is_finite());
    assert!(r["annualized"].as_f64().unwrap().is_finite());
    assert!(r["sharpe"].as_f64().unwrap().is_finite());
    assert!(r["sortino"].as_f64().unwrap().is_finite());
    let dd = r["max_drawdown"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&dd), "最大回撤: {dd}");
    // 盈亏比：数字或 null（∞）
    assert!(r["profit_factor"].is_number() || r["profit_factor"].is_null());

    let (status, e) = get(&env.app, "/api/backtest/equity").await;
    assert_eq!(status, StatusCode::OK);
    let equity = e["equity"].as_array().unwrap();
    let rolling = e["rolling_sharpe"].as_array().unwrap();
    let time = e["time"].as_array().unwrap();
    assert_eq!(equity.len(), rolling.len());
    assert_eq!(equity.len(), time.len());
    assert_eq!(equity.len(), 3100, "3100 < 抽稀阈值应全量返回");
    assert!(equity[0].as_f64().unwrap() > 0.0);
    // 前 window 根滚动夏普为 null，之后为数值或 null
    assert_eq!(e["window"], 100);
    assert!(rolling[0].is_null());
    assert!(rolling[200].is_number() || rolling[200].is_null());
}

#[tokio::test(flavor = "multi_thread")]
async fn backtest_rejects_vocab_mismatch() {
    let env = test_env();
    write_synthetic_csv(&env.data_dir, "BAD", "H1", 3100);
    write_strategy(&env.strategies_dir, "BAD", "v000000000000");

    let (status, v) = post(
        &env.app,
        "/api/backtest/start",
        json!({ "strategy_file": "best_BAD.json", "data_file": "BAD_H1.csv" }),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(v["kind"], "vocab_mismatch");
    assert!(v["error"].as_str().unwrap().contains("词表版本不匹配"));
}

// ── 6) 实时 watch / status / unwatch ──────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn realtime_watch_unwatch_lifecycle() {
    let env = test_env();
    write_strategy(&env.strategies_dir, "SYNTH", &vocab().version);

    // 数据源列表含 okx 与 fake
    let (status, v) = get(&env.app, "/api/realtime/sources").await;
    assert_eq!(status, StatusCode::OK);
    let ids: Vec<&str> = v["sources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|s| s["id"].as_str())
        .collect();
    assert!(ids.contains(&"okx") && ids.contains(&"fake"), "{ids:?}");

    // realtime/strategies 含 SYNTH 且未监控
    let (_, v) = get(&env.app, "/api/realtime/strategies").await;
    let synth = v["strategies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["symbol"] == "SYNTH")
        .cloned()
        .unwrap();
    assert_eq!(synth["watching"], false);

    // watch
    let (status, v) =
        post(&env.app, "/api/realtime/watch", json!({ "symbol": "SYNTH", "source": "fake" })).await;
    assert_eq!(status, StatusCode::OK, "{v}");

    // 等首张信号卡片
    let st = wait_for(&env.app, "/api/realtime/status", Duration::from_secs(10), |v| {
        v["watches"]
            .as_array()
            .map(|ws| ws.iter().any(|w| w["symbol"] == "SYNTH" && w["card"].is_object()))
            .unwrap_or(false)
    })
    .await;
    let card = st["watches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["symbol"] == "SYNTH")
        .unwrap()["card"]
        .clone();
    let dir = card["direction"].as_i64().unwrap();
    assert!((-1..=1).contains(&dir));
    let conf = card["confidence"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&conf));
    assert!(card["close_time"].as_i64().unwrap() > 0);
    let text = card["direction_text"].as_str().unwrap();
    assert!(["看涨", "看跌", "观望"].contains(&text), "{text}");

    // 重复 watch → 409
    let (status, _) =
        post(&env.app, "/api/realtime/watch", json!({ "symbol": "SYNTH", "source": "fake" })).await;
    assert_eq!(status, StatusCode::CONFLICT);

    // 未知数据源 → 400；无策略 → 404
    let (status, _) =
        post(&env.app, "/api/realtime/watch", json!({ "symbol": "SYNTH", "source": "nope" })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) =
        post(&env.app, "/api/realtime/watch", json!({ "symbol": "GHOST", "source": "fake" })).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // unwatch
    let (status, _) = post(&env.app, "/api/realtime/unwatch", json!({ "symbol": "SYNTH" })).await;
    assert_eq!(status, StatusCode::OK);
    let (_, v) = get(&env.app, "/api/realtime/status").await;
    assert!(v["watches"].as_array().unwrap().is_empty());
    // 再 unwatch → 404
    let (status, _) = post(&env.app, "/api/realtime/unwatch", json!({ "symbol": "SYNTH" })).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

// ── 7) 飞书未配置 → 4xx ───────────────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn feishu_test_without_webhook_is_4xx() {
    let env = test_env();
    let (status, v) = post(&env.app, "/api/realtime/feishu/test", json!({})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("webhook"));

    // PUT 后 GET 可见（不真实发送）
    let (status, _) = put(
        &env.app,
        "/api/realtime/feishu",
        json!({ "webhook": "https://example.com/hook", "enabled": true }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (_, v) = get(&env.app, "/api/realtime/feishu").await;
    assert_eq!(v["webhook"], "https://example.com/hook");
    assert_eq!(v["enabled"], true);
}

// ── 8) 训练状态默认值与参数校验 ───────────────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
async fn training_status_idle_and_bad_start() {
    let env = test_env();
    let (status, v) = get(&env.app, "/api/training/status").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["state"], "idle");
    assert_eq!(v["step"], 0);

    // 数据文件不存在 → 400
    let (status, v) = post(
        &env.app,
        "/api/training/start",
        json!({ "data_file": "MISSING_H1.csv", "from_scratch": true }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(v["error"].as_str().unwrap().contains("不存在"));

    // 停止空闲训练 → 409
    let (status, _) = post(&env.app, "/api/training/stop", json!({})).await;
    assert_eq!(status, StatusCode::CONFLICT);
}

// ── 9) 真实 1 步训练（慢，手动 --ignored） ────────────────────────────────

#[tokio::test(flavor = "multi_thread")]
#[ignore = "真实跑 1 步训练：cargo test -p alpha-server -- --ignored --test-threads=1"]
async fn training_lifecycle_one_step() {
    let dir = tempfile::tempdir().unwrap();
    // 检查点/strategies 为 cwd 相对 → 切到临时目录
    std::env::set_current_dir(dir.path()).unwrap();
    std::fs::create_dir_all("strategies").unwrap();

    let env = test_env();
    write_synthetic_csv(&env.data_dir, "TRN", "H1", 3100);

    let (status, v) = post(
        &env.app,
        "/api/training/start",
        json!({ "data_file": "TRN_H1.csv", "from_scratch": true, "steps": 1 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{v}");

    let st = wait_for(&env.app, "/api/training/status", Duration::from_secs(600), |v| {
        v["state"] == "done" || v["state"] == "error"
    })
    .await;
    assert_eq!(st["state"], "done", "训练失败: {}", st["error"]);
    assert_eq!(st["step"], 1);
    assert!(st["curves"]["entropy"].as_array().unwrap().len() == 1);
    assert!(!st["log_tail"].as_array().unwrap().is_empty());
}
