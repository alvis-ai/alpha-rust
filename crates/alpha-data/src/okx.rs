//! okx.rs — OKX 公开 REST 数据源（对应 web/data_sources/okx_source.py）
//!
//! GET https://www.okx.com/api/v5/market/candles?instId=BTC-USDT-SWAP&bar=1H&limit=300
//! 仅使用 confirm=="1" 的已收盘 K 线（最新一根未收盘剔除）。

use alpha_core::features::RawData;
use alpha_core::tensor::Tensor2;

use crate::kline::DataError;

pub const OKX_BASE: &str = "https://www.okx.com";
pub const PRESET_SYMBOLS: [&str; 8] =
    ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT", "LINKUSDT"];

/// 项目周期 → OKX bar
pub fn okx_bar(timeframe: &str) -> Option<&'static str> {
    Some(match timeframe.to_uppercase().as_str() {
        "M1" | "1MIN" => "1m",
        "M5" => "5m",
        "M15" => "15m",
        "M30" => "30m",
        "H1" => "1H",
        "H4" => "4H",
        "D1" => "1D",
        "W1" => "1W",
        "MN1" => "1M",
        _ => return None,
    })
}

/// BTCUSDT / BTC-USDT / BTC-USDT-SWAP → BTC-USDT-SWAP（优先永续）
pub fn normalize_inst_id(symbol: &str) -> Result<String, DataError> {
    let s = symbol.trim().to_uppercase().replace(['/', '_'], "-");
    if s.is_empty() {
        return Err(DataError::Msg("请填写品种".into()));
    }
    if s.ends_with("-SWAP") {
        return Ok(s);
    }
    if s.contains('-') {
        let parts: Vec<&str> = s.split('-').collect();
        if parts.len() >= 2 && ["USDT", "USD", "USDC"].contains(&parts[1]) {
            return Ok(format!("{}-{}-SWAP", parts[0], parts[1]));
        }
        return Ok(s);
    }
    for quote in ["USDT", "USDC", "USD"] {
        if s.ends_with(quote) && s.len() > quote.len() {
            let base = &s[..s.len() - quote.len()];
            return Ok(format!("{base}-{quote}-SWAP"));
        }
    }
    Err(DataError::Msg(format!(
        "无法识别 OKX 品种：{symbol}（示例 BTCUSDT）"
    )))
}

#[derive(Debug, Clone, Copy)]
pub struct Bar {
    pub ts: i64,
    pub open: f32,
    pub high: f32,
    pub low: f32,
    pub close: f32,
    pub volume: f32,
}

/// 拉取 K 线（升序，已剔除未收盘最新一根）。drop_forming=false 时保留形成中的 bar。
pub fn fetch_bars(
    symbol: &str,
    timeframe: &str,
    n: usize,
    drop_forming: bool,
) -> Result<Vec<Bar>, DataError> {
    let bar = okx_bar(timeframe)
        .ok_or_else(|| DataError::Msg(format!("OKX 不支持周期 {timeframe}")))?;
    let inst_id = normalize_inst_id(symbol)?;
    let want = (n + 2).clamp(20, 300);

    let mut raw = okx_get_candles(&inst_id, bar, want).unwrap_or_default();
    if raw.is_empty() && inst_id.ends_with("-SWAP") {
        let spot = inst_id.trim_end_matches("-SWAP");
        raw = okx_get_candles(spot, bar, want)?;
    }
    if raw.is_empty() {
        return Err(DataError::Msg(format!("OKX 无数据：{symbol}")));
    }

    // data 项: [ts_ms, o, h, l, c, vol, volCcy, volCcyQuote, confirm]，API 返回降序
    let mut bars: Vec<Bar> = raw
        .iter()
        .map(|it| Bar {
            ts: it.ts_ms / 1000,
            open: it.open,
            high: it.high,
            low: it.low,
            close: it.close,
            volume: it.volume,
        })
        .collect();
    bars.sort_by_key(|b| b.ts);
    if drop_forming && bars.len() > 1 {
        let newest = &raw[0]; // 降序第一根 = 最新
        if newest.confirm.as_deref() != Some("1") {
            bars.pop();
        }
    }
    Ok(bars.into_iter().rev().take(n).rev().collect())
}

/// 拉取并转为 RawData（N=1）
pub fn fetch_raw(symbol: &str, timeframe: &str, n: usize) -> Result<RawData, DataError> {
    let bars = fetch_bars(symbol, timeframe, n, true)?;
    let t = bars.len();
    Ok(RawData {
        open: Tensor2::from_vec(1, t, bars.iter().map(|b| b.open).collect()),
        high: Tensor2::from_vec(1, t, bars.iter().map(|b| b.high).collect()),
        low: Tensor2::from_vec(1, t, bars.iter().map(|b| b.low).collect()),
        close: Tensor2::from_vec(1, t, bars.iter().map(|b| b.close).collect()),
        volume: Tensor2::from_vec(1, t, bars.iter().map(|b| b.volume).collect()),
        time: bars.iter().map(|b| b.ts).collect(),
    })
}

struct RawCandle {
    ts_ms: i64,
    open: f32,
    high: f32,
    low: f32,
    close: f32,
    volume: f32,
    confirm: Option<String>,
}

fn okx_get_candles(inst_id: &str, bar: &str, limit: usize) -> Result<Vec<RawCandle>, DataError> {
    let url = format!(
        "{OKX_BASE}/api/v5/market/candles?instId={inst_id}&bar={bar}&limit={limit}"
    );
    let mut last_err = String::new();
    for attempt in 0..3 {
        match okx_get_once(&url) {
            Ok(v) => return Ok(v),
            Err(e) => {
                last_err = e.to_string();
                if attempt < 2 {
                    std::thread::sleep(std::time::Duration::from_secs(1 << attempt));
                }
            }
        }
    }
    Err(DataError::Msg(format!("OKX 请求失败: {last_err}")))
}

fn okx_get_once(url: &str) -> Result<Vec<RawCandle>, DataError> {
    let resp = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .user_agent("AlphaRust/1.0")
        .build()
        .map_err(|e| DataError::Msg(e.to_string()))?
        .get(url)
        .send()
        .map_err(|e| DataError::Msg(e.to_string()))?;
    let body: serde_json::Value =
        resp.json().map_err(|e| DataError::Msg(e.to_string()))?;
    if body.get("code").and_then(|c| c.as_str()) != Some("0") {
        return Err(DataError::Msg(format!(
            "OKX API {}: {}",
            body.get("code").and_then(|c| c.as_str()).unwrap_or("?"),
            body.get("msg").and_then(|m| m.as_str()).unwrap_or("")
        )));
    }
    let data = body.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
    let mut out = Vec::with_capacity(data.len());
    for item in data {
        let a = match item.as_array() {
            Some(a) if a.len() >= 6 => a,
            _ => continue,
        };
        let s = |i: usize| a.get(i).and_then(|v| v.as_str()).unwrap_or("");
        out.push(RawCandle {
            ts_ms: s(0).parse().unwrap_or(0),
            open: s(1).parse().unwrap_or(f32::NAN),
            high: s(2).parse().unwrap_or(f32::NAN),
            low: s(3).parse().unwrap_or(f32::NAN),
            close: s(4).parse().unwrap_or(f32::NAN),
            volume: s(5).parse().unwrap_or(0.0),
            confirm: a.get(8).and_then(|v| v.as_str()).map(|s| s.to_string()),
        });
    }
    Ok(out)
}
