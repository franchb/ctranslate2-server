use clap::Parser;
use ctranslate2_server::{
    app,
    config::Args,
    model::ModelManager,
    state::AppState,
    translator::TranslationPipeline,
};
use std::net::SocketAddr;
use std::sync::Arc;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
async fn main() {
    let args = Args::parse();

    // Initialize tracing
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "ctranslate2_server=debug".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    tracing::info!(
        "Starting with model_path={}, compute_type={}, beam_size={}, threads={}",
        args.model_path.display(),
        args.compute_type,
        args.beam_size,
        args.num_threads,
    );

    // Initialize translation pipeline (loads model, compiles regexes, builds glossary)
    let pipeline = TranslationPipeline::from_args(&args).expect("Failed to initialize pipeline");

    // ModelManager with default config for OpenAI endpoint backward compat
    let model_manager = Arc::new(ModelManager::new(Default::default()));

    let state = AppState {
        model_manager,
        pipeline: Some(Arc::new(pipeline)),
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .expect("Invalid address");

    tracing::info!("Listening on {}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app(state)).await.unwrap();
}
