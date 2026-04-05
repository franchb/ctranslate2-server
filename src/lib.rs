pub mod api;
pub mod config;
pub mod dnt;
pub mod glossary;
pub mod model;
pub mod state;
pub mod translator;

use axum::{Router, routing::get, routing::post};
use state::AppState;

pub fn app(state: AppState) -> Router {
    Router::new()
        .route("/health", get(api::translate::health_handler))
        .route("/", post(api::translate::translate_handler))
        .route("/translate", post(api::translate::translate_handler))
        .route("/v1/chat/completions", post(api::openai::chat_completions))
        .with_state(state)
}
