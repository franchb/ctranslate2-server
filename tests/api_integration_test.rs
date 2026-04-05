use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use ctranslate2_server::{app, model::ModelManager, state::AppState};
use serde_json::json;
use std::sync::Arc;
use tower::ServiceExt;

#[tokio::test]
async fn chat_completions_returns_400_if_model_not_loaded() {
    let model_manager = Arc::new(ModelManager::new(Default::default()));
    let state = AppState {
        model_manager,
        pipeline: None,
    };
    let app = app(state);

    let request_body = json!({
        "model": "t5",
        "messages": [
            {"role": "user", "content": "Hello"}
        ]
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_vec(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);

    let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    let error_msg = body["error"].as_str().unwrap();
    assert!(
        error_msg.contains("Model configuration not found")
            || error_msg.contains("Model not found")
    );
}

#[tokio::test]
async fn translate_returns_503_when_pipeline_not_initialized() {
    let model_manager = Arc::new(ModelManager::new(Default::default()));
    let state = AppState {
        model_manager,
        pipeline: None,
    };
    let app = app(state);

    let request_body = json!({
        "text": "Hello",
        "from": "en",
        "to": "ru"
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/translate")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_vec(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn translate_empty_text_returns_empty_result() {
    use ctranslate2_server::{dnt::DntEngine, glossary::Glossary, translator::TranslationPipeline};

    let pipeline = TranslationPipeline::without_model(DntEngine::new(None), Glossary::new(None));

    let model_manager = Arc::new(ModelManager::new(Default::default()));
    let state = AppState {
        model_manager,
        pipeline: Some(Arc::new(pipeline)),
    };
    let app = app(state);

    let request_body = json!({
        "text": "",
        "from": "en",
        "to": "ru"
    });

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_vec(&request_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["result"], "");
}
