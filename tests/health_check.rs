use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use ctranslate2_server::{app, model::ModelManager, state::AppState};
use std::sync::Arc;
use tower::ServiceExt;

#[tokio::test]
async fn health_check_works() {
    let model_manager = Arc::new(ModelManager::new(Default::default()));
    let state = AppState {
        model_manager,
        pipeline: None,
    };
    let app = app(state);

    let response = app
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(body["status"], "ok");
}
