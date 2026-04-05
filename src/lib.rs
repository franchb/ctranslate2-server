pub mod api;
pub mod backend;
pub mod chunker;
pub mod config;
pub mod dnt;
pub mod glossary;
#[cfg(feature = "ct2")]
pub mod model;
pub mod state;
pub mod translator;

use axum::{Router, routing::get, routing::post};
use state::AppState;

pub fn app(state: AppState) -> Router {
    let router = Router::new()
        .route("/health", get(api::translate::health_handler))
        .route("/", post(api::translate::translate_handler))
        .route("/translate", post(api::translate::translate_handler));

    #[cfg(feature = "ct2")]
    let router = router.route(
        "/v1/chat/completions",
        post(api::openai::chat_completions),
    );

    router.with_state(state)
}
