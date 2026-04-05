use ctranslate2_server::api::translate::{TranslateRequest, TranslateResponse};
use serde_json::json;

#[test]
fn deserialize_translate_request_with_from_keyword() {
    let json = json!({
        "text": "hello world",
        "from": "en",
        "to": "ru"
    });

    let request: TranslateRequest = serde_json::from_value(json).unwrap();
    assert_eq!(request.text, "hello world");
    assert_eq!(request.source_lang, "en");
    assert_eq!(request.to, "ru");
}

#[test]
fn serialize_translate_response() {
    let response = TranslateResponse {
        result: "привет мир".to_string(),
    };

    let json = serde_json::to_value(&response).unwrap();
    assert_eq!(json["result"], "привет мир");
}

#[test]
fn roundtrip_translate_request() {
    let original = json!({
        "text": "CVE-2024-12345 is critical",
        "from": "en",
        "to": "ru"
    });

    let request: TranslateRequest = serde_json::from_value(original.clone()).unwrap();
    let serialized = serde_json::to_value(&request).unwrap();

    assert_eq!(serialized["text"], "CVE-2024-12345 is critical");
    assert_eq!(serialized["from"], "en");
    assert_eq!(serialized["to"], "ru");
}
