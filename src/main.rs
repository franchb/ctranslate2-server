use clap::Parser;
use ctranslate2_server::{
    app,
    config::Args,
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
        "Starting with backend={}, model_path={}, compute_type={}, beam_size={}, threads={}, target_lang={}",
        args.backend,
        args.model_path.display(),
        args.compute_type,
        args.beam_size,
        args.num_threads,
        args.target_lang,
    );

    // Initialize translation pipeline (loads model, compiles regexes, builds glossary)
    let pipeline = TranslationPipeline::from_args(&args).expect("Failed to initialize pipeline");

    let state = AppState {
        #[cfg(feature = "ct2")]
        model_manager: Arc::new(
            ctranslate2_server::model::ModelManager::new(Default::default()),
        ),
        pipeline: Some(Arc::new(pipeline)),
    };

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .expect("Invalid address");

    tracing::info!("Listening on {}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app(state)).await.unwrap();
}
