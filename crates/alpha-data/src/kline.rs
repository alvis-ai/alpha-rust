//! kline.rs — K 线文件加载（对应 data_pipeline/parquet_manager.py）
//!
//! 文件名格式 `{品种}_{周期}.parquet`（如 BTCUSDT_H1.parquet，支持 60min/1h 等别名）。
//! 列：time(int64 Unix 秒), open, high, low, close, tick_volume（或 volume）。
//! 兼容修复：time 最大值 < 1e7 视为被误存为秒/1000，乘 1000 恢复。

use std::path::{Path, PathBuf};

use alpha_core::engine::{compute_target_ret, EngineData};
use alpha_core::features::{compute_features, RawData};
use alpha_core::tensor::Tensor2;

/// 低于此 bar 数拒绝训练（对应 config.py MIN_BARS）
pub const MIN_BARS: usize = 3000;

#[derive(Debug, thiserror::Error)]
pub enum DataError {
    #[error("IO 错误: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parquet 错误: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("Arrow 错误: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("CSV 错误: {0}")]
    Csv(#[from] csv::Error),
    #[error("{0}")]
    Msg(String),
}

fn msg_err(s: impl Into<String>) -> DataError {
    DataError::Msg(s.into())
}

// ── 周期别名（对应 _TF_ALIASES）──────────────────────────────────────────

pub const TIMEFRAMES: [&str; 9] = ["M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"];

/// 文件名周期 token → 规范周期（M1/M5/.../MN1）
pub fn normalize_timeframe_token(token: &str) -> Option<String> {
    let raw = token.trim();
    if raw.is_empty() {
        return None;
    }
    let key = raw.to_lowercase().replace(['-', '_'], "");
    let canon = match key.as_str() {
        "m1" | "1m" | "1min" | "min1" => "M1",
        "m5" | "5m" | "5min" | "min5" => "M5",
        "m15" | "15m" | "15min" | "min15" => "M15",
        "m30" | "30m" | "30min" | "min30" => "M30",
        "h1" | "1h" | "60m" | "60min" | "min60" | "60" => "H1",
        "h4" | "4h" | "240m" | "240min" | "min240" | "240" => "H4",
        "d1" | "1d" | "day" | "daily" | "1440m" | "1440min" => "D1",
        "w1" | "1w" | "week" | "weekly" => "W1",
        "mn1" | "1mo" | "1mon" | "month" | "monthly" => "MN1",
        _ => {
            let upper = raw.to_uppercase();
            if TIMEFRAMES.contains(&upper.as_str()) {
                return Some(upper);
            }
            return None;
        }
    };
    Some(canon.to_string())
}

/// 解析 `{品种}_{周期}.parquet|.csv`
pub fn parse_kline_filename(path: &Path) -> Result<(String, String), DataError> {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    if ext.as_deref() != Some("parquet") && ext.as_deref() != Some("csv") {
        return Err(msg_err(format!("请选择 .parquet / .csv 文件；当前: {name}")));
    }
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let Some(pos) = stem.rfind('_') else {
        return Err(msg_err(format!(
            "文件名须为 {{品种}}_{{周期}}.parquet，例如 AAPL_H1.parquet / 002008_60min.parquet；当前: {name}"
        )));
    };
    let symbol = stem[..pos].trim().to_string();
    let tf = normalize_timeframe_token(&stem[pos + 1..]);
    match tf {
        Some(tf) if !symbol.is_empty() => Ok((symbol, tf)),
        _ => Err(msg_err(format!(
            "文件名须为 {{品种}}_{{周期}}.parquet（支持别名 H1/60min/1h, M5/5min, D1/1d …）；当前: {name}"
        ))),
    }
}

// ── 加载结果 ─────────────────────────────────────────────────────────────

pub struct KlineFile {
    pub raw: RawData,
    pub symbol: String,
    pub timeframe: String,
    pub path: PathBuf,
}

pub struct KlineInfo {
    pub symbol: String,
    pub timeframe: String,
    pub bars: usize,
    pub filename: String,
}

/// 读取 + 校验 + 修复 + 排序去重，返回 RawData（N=1）
pub fn load_kline_file(path: impl AsRef<Path>) -> Result<KlineFile, DataError> {
    let path = path.as_ref();
    if !path.exists() {
        return Err(msg_err(format!("文件不存在: {}", path.display())));
    }
    let (symbol, timeframe) = parse_kline_filename(path)?;
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    let (mut time, mut open, mut high, mut low, mut close, mut volume) =
        match ext.as_deref() {
            Some("parquet") => read_parquet(path)?,
            Some("csv") => read_csv(path)?,
            _ => unreachable!("扩展名已在 parse_kline_filename 校验"),
        };
    if time.len() < MIN_BARS {
        return Err(msg_err(format!(
            "数据不足: {} bars（至少需要 {MIN_BARS}）",
            time.len()
        )));
    }

    // 时间戳修复：max < 1e7 视为秒/1000（1970-04-27 之前），乘回
    if let Some(&mx) = time.iter().max() {
        if mx < 10_000_000 {
            for t in time.iter_mut() {
                *t *= 1000;
            }
        }
    }

    // 按 time 升序排序，重复 time 保留最后一条（对应 sort_values + duplicated keep="last"）
    let mut idx: Vec<usize> = (0..time.len()).collect();
    // 稳定排序保证相同 time 时原始先后顺序保留，便于 keep="last"
    idx.sort_by_key(|&i| time[i]);
    let mut keep: Vec<usize> = Vec::with_capacity(idx.len());
    for w in 0..idx.len() {
        if w + 1 < idx.len() && time[idx[w + 1]] == time[idx[w]] {
            continue; // 非最后一条重复项，丢弃
        }
        keep.push(idx[w]);
    }
    let gather = |v: &[f32]| -> Vec<f32> { keep.iter().map(|&i| v[i]).collect() };
    let time_s: Vec<i64> = keep.iter().map(|&i| time[i]).collect();
    let open = gather(&open);
    let high = gather(&high);
    let low = gather(&low);
    let close = gather(&close);
    let volume = gather(&volume);
    let t = time_s.len();

    let raw = RawData {
        open: Tensor2::from_vec(1, t, open),
        high: Tensor2::from_vec(1, t, high),
        low: Tensor2::from_vec(1, t, low),
        close: Tensor2::from_vec(1, t, close),
        volume: Tensor2::from_vec(1, t, volume),
        time: time_s,
    };
    Ok(KlineFile { raw, symbol, timeframe, path: path.to_path_buf() })
}

/// 文件概要（对应 inspect_parquet_file）
pub fn inspect_kline_file(path: impl AsRef<Path>) -> Result<KlineInfo, DataError> {
    let k = load_kline_file(path)?;
    Ok(KlineInfo {
        symbol: k.symbol,
        timeframe: k.timeframe,
        bars: k.raw.open.t,
        filename: k
            .path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
    })
}

/// 加载并组装训练数据（特征 + target_ret）
pub fn load_engine_data(path: impl AsRef<Path>) -> Result<EngineData, DataError> {
    let k = load_kline_file(path.as_ref())?;
    let features = compute_features(&k.raw);
    let target_ret = compute_target_ret(&k.raw.open);
    Ok(EngineData {
        features,
        target_ret,
        times: k.raw.time.clone(),
        symbol: k.symbol,
        timeframe: k.timeframe,
        data_file: k.path.to_string_lossy().into_owned(),
    })
}

// ── Parquet 读取 ─────────────────────────────────────────────────────────

type Ohlcv = (Vec<i64>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn read_parquet(path: &Path) -> Result<Ohlcv, DataError> {
    use arrow::array::*;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let file = std::fs::File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let has_tick = builder.schema().column_with_name("tick_volume").is_some();
    let volume_col = if has_tick { "tick_volume" } else { "volume" };
    for col in ["time", "open", "high", "low", "close", volume_col] {
        if builder.schema().column_with_name(col).is_none() {
            return Err(msg_err(format!("Parquet 缺少列: {col}（文件 {}）", path.display())));
        }
    }
    let reader = builder.build()?;

    let (mut time, mut open, mut high, mut low, mut close, mut volume) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for batch in reader {
        let batch = batch?;
        let col = |name: &str| {
            batch
                .column(batch.schema().index_of(name).unwrap())
                .clone()
        };
        time.extend(array_to_i64(col("time").as_ref(), path)?);
        open.extend(array_to_f32(col("open").as_ref(), path)?);
        high.extend(array_to_f32(col("high").as_ref(), path)?);
        low.extend(array_to_f32(col("low").as_ref(), path)?);
        close.extend(array_to_f32(col("close").as_ref(), path)?);
        volume.extend(array_to_f32(col(volume_col).as_ref(), path)?);
    }
    Ok((time, open, high, low, close, volume))
}

fn array_to_f32(arr: &dyn arrow::array::Array, path: &Path) -> Result<Vec<f32>, DataError> {
    use arrow::array::*;
    use arrow::datatypes::DataType;
    let out: Vec<f32> = match arr.data_type() {
        DataType::Float32 => arr
            .as_any()
            .downcast_ref::<Float32Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap_or(f32::NAN))
            .collect(),
        DataType::Float64 => arr
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN) as f32)
            .collect(),
        DataType::Int64 => arr
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap_or(0) as f32)
            .collect(),
        DataType::Int32 => arr
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap_or(0) as f32)
            .collect(),
        dt => {
            return Err(msg_err(format!(
                "不支持的列类型 {dt:?}（文件 {}）",
                path.display()
            )))
        }
    };
    Ok(out)
}

fn array_to_i64(arr: &dyn arrow::array::Array, path: &Path) -> Result<Vec<i64>, DataError> {
    use arrow::array::*;
    use arrow::datatypes::{DataType, TimeUnit};
    let out: Vec<i64> = match arr.data_type() {
        DataType::Int64 => arr
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap_or(0))
            .collect(),
        DataType::Float64 => arr
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .map(|v| v.unwrap_or(0.0) as i64)
            .collect(),
        DataType::Timestamp(unit, _) => {
            let div = match unit {
                TimeUnit::Second => 1,
                TimeUnit::Millisecond => 1_000,
                TimeUnit::Microsecond => 1_000_000,
                TimeUnit::Nanosecond => 1_000_000_000,
            };
            arr.as_any()
                .downcast_ref::<Int64Array>()
                .map(|a| a.iter().map(|v| v.unwrap_or(0) / div).collect())
                .unwrap_or_else(|| match unit {
                    TimeUnit::Second => arr
                        .as_any()
                        .downcast_ref::<TimestampSecondArray>()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or(0))
                        .collect(),
                    TimeUnit::Millisecond => arr
                        .as_any()
                        .downcast_ref::<TimestampMillisecondArray>()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or(0) / 1_000)
                        .collect(),
                    TimeUnit::Microsecond => arr
                        .as_any()
                        .downcast_ref::<TimestampMicrosecondArray>()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or(0) / 1_000_000)
                        .collect(),
                    TimeUnit::Nanosecond => arr
                        .as_any()
                        .downcast_ref::<TimestampNanosecondArray>()
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or(0) / 1_000_000_000)
                        .collect(),
                })
        }
        dt => {
            return Err(msg_err(format!(
                "不支持的 time 列类型 {dt:?}（文件 {}）",
                path.display()
            )))
        }
    };
    Ok(out)
}

// ── CSV 读取 ─────────────────────────────────────────────────────────────

fn read_csv(path: &Path) -> Result<Ohlcv, DataError> {
    let mut rdr = csv::Reader::from_path(path)?;
    let headers = rdr.headers()?.clone();
    let idx_of = |names: &[&str]| -> Option<usize> {
        headers.iter().position(|h| names.iter().any(|n| h.trim().eq_ignore_ascii_case(n)))
    };
    let i_time = idx_of(&["time"]).ok_or_else(|| msg_err("CSV 缺少列: time"))?;
    let i_open = idx_of(&["open"]).ok_or_else(|| msg_err("CSV 缺少列: open"))?;
    let i_high = idx_of(&["high"]).ok_or_else(|| msg_err("CSV 缺少列: high"))?;
    let i_low = idx_of(&["low"]).ok_or_else(|| msg_err("CSV 缺少列: low"))?;
    let i_close = idx_of(&["close"]).ok_or_else(|| msg_err("CSV 缺少列: close"))?;
    let i_vol = idx_of(&["tick_volume", "volume"])
        .ok_or_else(|| msg_err("CSV 缺少列: tick_volume/volume"))?;

    let (mut time, mut open, mut high, mut low, mut close, mut volume) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for rec in rdr.records() {
        let rec = rec?;
        time.push(rec.get(i_time).and_then(|s| s.parse::<i64>().ok()).unwrap_or(0));
        open.push(rec.get(i_open).and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN));
        high.push(rec.get(i_high).and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN));
        low.push(rec.get(i_low).and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN));
        close.push(rec.get(i_close).and_then(|s| s.parse::<f32>().ok()).unwrap_or(f32::NAN));
        volume.push(rec.get(i_vol).and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0));
    }
    Ok((time, open, high, low, close, volume))
}
