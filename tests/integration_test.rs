use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use ctranslate2_server::{app, model::ModelManager, state::AppState, translator::TranslationPipeline};
use serde_json::json;
use std::sync::Arc;
use tower::ServiceExt;

const MODEL_PATH: &str = "/home/iru/p/junk/ctr2/models/opus-mt-en-ru-ct2";

fn make_pipeline() -> TranslationPipeline {
    use ctranslate2_server::config::Args;
    use std::path::PathBuf;

    let args = Args {
        model_path: PathBuf::from(MODEL_PATH),
        compute_type: "int8".to_string(),
        beam_size: 4,
        num_threads: 4,
        port: 0,
        host: "127.0.0.1".to_string(),
        dnt_patterns_path: None,
        glossary_path: None,
        model_type: "opus".to_string(),
        backend: "ct2".to_string(),
        target_lang: "rus_Cyrl".to_string(),
        source_lang: "eng_Latn".to_string(),
        gguf_model_path: None,
        max_chunk_tokens: 450,
    };
    TranslationPipeline::from_args(&args).expect("Failed to load model")
}

fn make_app() -> axum::Router {
    let pipeline = make_pipeline();
    let state = AppState {
        model_manager: Arc::new(ModelManager::new(Default::default())),
        pipeline: Some(Arc::new(pipeline)),
    };
    app(state)
}

/// Test the Bergamot-compatible API contract
#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn bergamot_api_contract() {
    let app = make_app();

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "text": "Hello world",
                        "from": "en",
                        "to": "ru"
                    }))
                    .unwrap(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);

    let body_bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert!(body["result"].is_string());
    assert!(!body["result"].as_str().unwrap().is_empty());
}

/// Test empty text returns empty result
#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn empty_text_returns_empty_result() {
    let app = make_app();

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/")
                .header("Content-Type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "text": "",
                        "from": "en",
                        "to": "ru"
                    }))
                    .unwrap(),
                ))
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

/// Test health endpoint returns JSON
#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn health_endpoint() {
    let app = make_app();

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
    assert_eq!(body["model"], "opus-mt-en-ru");
}

/// Test DNT preservation: CVE IDs, versions, URLs survive translation
#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn dnt_preserves_cve_ids() {
    let pipeline = make_pipeline();

    let result = pipeline
        .translate(
            "A use-after-free vulnerability in OpenSSL 3.1.4 allows a remote \
             attacker to execute arbitrary code via a specially crafted TLS \
             handshake (CVE-2024-99999).",
        )
        .await
        .unwrap();

    assert!(
        result.contains("CVE-2024-99999"),
        "CVE ID must survive translation, got: {}",
        result
    );
    assert!(
        result.contains("3.1.4"),
        "Version must survive translation, got: {}",
        result
    );
}

#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn dnt_preserves_cwe_ids() {
    let pipeline = make_pipeline();

    let result = pipeline
        .translate(
            "Apache HTTP Server 2.4.58 through 2.4.62 has an out-of-bounds \
             read vulnerability in mod_proxy_http (CWE-125) that allows \
             information disclosure.",
        )
        .await
        .unwrap();

    assert!(
        result.contains("CWE-125"),
        "CWE ID must survive translation, got: {}",
        result
    );
}

#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn dnt_preserves_urls() {
    let pipeline = make_pipeline();

    let result = pipeline
        .translate("See https://nvd.nist.gov/vuln/detail/CVE-2024-12345 for details.")
        .await
        .unwrap();

    assert!(
        result.contains("https://nvd.nist.gov/vuln/detail/CVE-2024-12345"),
        "URL must survive translation, got: {}",
        result
    );
}

/// Test concurrent requests
#[tokio::test]
#[ignore = "requires OPUS-MT model at MODEL_PATH"]
async fn concurrent_requests() {
    let pipeline = Arc::new(make_pipeline());

    let texts = vec![
        "Buffer overflow vulnerability found.",
        "SQL injection in login form.",
        "Cross-site scripting attack detected.",
        "Privilege escalation via kernel exploit.",
        "Denial of service through malformed packets.",
    ];

    let handles: Vec<_> = texts
        .into_iter()
        .map(|text| {
            let pipeline = pipeline.clone();
            let text = text.to_string();
            tokio::spawn(async move { pipeline.translate(&text).await })
        })
        .collect();

    for handle in handles {
        let result = handle.await.unwrap();
        assert!(result.is_ok(), "Concurrent translation failed: {:?}", result);
        assert!(!result.unwrap().is_empty());
    }
}
