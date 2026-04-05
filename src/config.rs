use clap::Parser;
use std::path::PathBuf;

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

#[derive(Parser, Debug, Clone)]
#[command(author, version, about = "CTranslate2 translation server")]
pub struct Args {
    /// Path to the CTranslate2 model directory
    #[arg(long, env = "CT2_MODEL_PATH")]
    pub model_path: PathBuf,

    /// Compute type for inference (ct2 backend only)
    #[arg(long, env = "CT2_COMPUTE_TYPE", default_value = "int8")]
    pub compute_type: String,

    /// Beam size for beam search
    #[arg(long, env = "CT2_BEAM_SIZE", default_value = "4")]
    pub beam_size: usize,

    /// Number of threads for translation (defaults to available CPU count)
    #[arg(long, env = "CT2_NUM_THREADS", default_value_t = default_threads())]
    pub num_threads: usize,

    /// Port to listen on
    #[arg(long, env = "CT2_PORT", default_value = "8080")]
    pub port: u16,

    /// Host to listen on
    #[arg(long, env = "CT2_HOST", default_value = "0.0.0.0")]
    pub host: String,

    /// Path to custom DNT patterns JSON file
    #[arg(long, env = "CT2_DNT_PATTERNS_PATH")]
    pub dnt_patterns_path: Option<PathBuf>,

    /// Path to custom glossary JSON file
    #[arg(long, env = "CT2_GLOSSARY_PATH")]
    pub glossary_path: Option<PathBuf>,

    /// Model type: "opus" for Helsinki-NLP/opus-mt, "nllb" for facebook/nllb
    #[arg(long, env = "CT2_MODEL_TYPE", default_value = "opus")]
    pub model_type: String,

    /// Translation backend: "ct2" for CTranslate2, "llamacpp" for llama.cpp
    #[arg(long, env = "CT2_BACKEND", default_value = "ct2")]
    pub backend: String,

    /// Target language code (e.g. "rus_Cyrl" for NLLB, ignored for Opus)
    #[arg(long, env = "CT2_TARGET_LANG", default_value = "rus_Cyrl")]
    pub target_lang: String,

    /// Source language code (e.g. "eng_Latn" for NLLB, ignored for Opus)
    #[arg(long, env = "CT2_SOURCE_LANG", default_value = "eng_Latn")]
    pub source_lang: String,

    /// Path to GGUF model file (llamacpp backend only)
    #[arg(long, env = "LLAMA_MODEL_PATH")]
    pub gguf_model_path: Option<PathBuf>,

    /// Maximum tokens per chunk for text splitting
    #[arg(long, env = "CT2_MAX_CHUNK_TOKENS", default_value = "450")]
    pub max_chunk_tokens: usize,
}
