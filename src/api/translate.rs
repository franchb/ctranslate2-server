use crate::state::AppState;
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct TranslateRequest {
    pub text: String,
    #[serde(rename = "from")]
    pub source_lang: String,
    pub to: String,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct TranslateResponse {
    pub result: String,
}

pub async fn translate_handler(
    State(state): State<AppState>,
    Json(request): Json<TranslateRequest>,
) -> Result<impl IntoResponse, Response> {
    if request.text.is_empty() {
        return Ok(Json(TranslateResponse {
            result: String::new(),
        }));
    }

    let pipeline = state.pipeline.as_ref().ok_or_else(|| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "Translation pipeline not initialized"})),
        )
            .into_response()
    })?;

    let result = pipeline
        .translate(&request.text)
        .await
        .map_err(|e| {
            tracing::error!("Translation failed: {}", e);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": format!("Translation failed: {}", e)})),
            )
                .into_response()
        })?;

    Ok(Json(TranslateResponse { result }))
}

pub async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let model = if state.pipeline.is_some() {
        "opus-mt-en-ru"
    } else {
        "none"
    };
    Json(json!({"status": "ok", "model": model}))
}
