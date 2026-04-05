use ctranslate2_server::config::Args;

#[test]
fn args_have_correct_defaults() {
    // Simulate CLI with only required arg
    let args = Args::parse_from(["test", "--model-path", "/tmp/model"]);
    assert_eq!(args.port, 8080);
    assert_eq!(args.host, "0.0.0.0");
    assert_eq!(args.compute_type, "int8");
    assert_eq!(args.beam_size, 4);
    let expected_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    assert_eq!(args.num_threads, expected_threads);
    assert!(args.dnt_patterns_path.is_none());
    assert!(args.glossary_path.is_none());
    assert_eq!(args.model_type, "opus");
}

#[test]
fn args_parse_all_options() {
    let args = Args::parse_from([
        "test",
        "--model-path",
        "/models/opus-mt",
        "--compute-type",
        "float32",
        "--beam-size",
        "8",
        "--num-threads",
        "2",
        "--port",
        "9090",
        "--host",
        "127.0.0.1",
        "--dnt-patterns-path",
        "/config/dnt.json",
        "--glossary-path",
        "/config/glossary.json",
        "--model-type",
        "nllb",
    ]);
    assert_eq!(args.model_path.to_str().unwrap(), "/models/opus-mt");
    assert_eq!(args.compute_type, "float32");
    assert_eq!(args.beam_size, 8);
    assert_eq!(args.num_threads, 2);
    assert_eq!(args.port, 9090);
    assert_eq!(args.host, "127.0.0.1");
    assert_eq!(
        args.dnt_patterns_path.unwrap().to_str().unwrap(),
        "/config/dnt.json"
    );
    assert_eq!(
        args.glossary_path.unwrap().to_str().unwrap(),
        "/config/glossary.json"
    );
    assert_eq!(args.model_type, "nllb");
}

use clap::Parser;
