#[cfg(feature = "ct2")]
pub mod ct2;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;

/// Options passed to the translation backend for each call.
pub struct TranslateOptions {
    pub beam_size: usize,
    pub max_decoding_length: usize,
    pub repetition_penalty: f32,
    pub target_lang: String,
}

/// Backend-agnostic translation interface.
///
/// Implementations are called from `spawn_blocking` — all methods are synchronous.
pub trait TranslationBackend: Send + Sync {
    /// Translate `text` according to the given options. Blocking.
    fn translate(&self, text: &str, options: &TranslateOptions) -> anyhow::Result<String>;

    /// Human-readable backend name (for logging / benchmarks).
    fn name(&self) -> &str;

    /// Maximum number of input tokens the model can handle per chunk.
    fn max_input_tokens(&self) -> usize;
}
