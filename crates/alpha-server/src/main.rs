//! alpha-server — AlphaRust Web API 二进制入口

use std::path::PathBuf;

use clap::Parser;

#[derive(Parser)]
#[command(name = "alpha-server", version, about = "AlphaRust Web API（训练/回测/实时/策略/设置）")]
struct Cli {
    /// 监听端口
    #[arg(long, env = "PORT", default_value_t = 8765)]
    port: u16,
    /// 设置文件路径
    #[arg(long, env = "SETTINGS_FILE", default_value = "settings.json")]
    settings: PathBuf,
    /// Taro H5 构建产物目录（缺失时静态托管退化为 404）
    #[arg(long, env = "DIST_DIR", default_value = "app/dist")]
    dist: PathBuf,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let state = alpha_server::state::AppState::new(cli.settings, cli.dist.clone());
    let app = alpha_server::build_app(state);

    let addr = format!("0.0.0.0:{}", cli.port);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| panic!("绑定 {addr} 失败: {e}"));
    println!("alpha-server 已启动: http://{addr}（静态目录: {}）", cli.dist.display());
    axum::serve(listener, app).await.unwrap();
}
