use std::sync::Arc;

use anyhow::{Result, bail};

use crate::backend::{TranslateOptions, TranslationBackend};
use crate::chunker;
use crate::config::Args;
use crate::dnt::DntEngine;
use crate::glossary::Glossary;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelType {
    Opus,
    Nllb,
}

pub struct TranslationPipeline {
    backend: Option<Arc<dyn TranslationBackend>>,
    dnt: DntEngine,
    glossary: Glossary,
    beam_size: usize,
    target_lang: String,
    source_lang: String,
    max_chunk_tokens: usize,
}

fn available_backends() -> String {
    let mut backends = Vec::new();
    #[cfg(feature = "ct2")]
    backends.push("ct2");
    #[cfg(feature = "llamacpp")]
    backends.push("llamacpp");
    if backends.is_empty() {
        "none (enable 'ct2' or 'llamacpp' feature)".to_string()
    } else {
        backends.join(", ")
    }
}

pub fn parse_model_type(s: &str) -> Result<ModelType> {
    match s.to_lowercase().as_str() {
        "opus" => Ok(ModelType::Opus),
        "nllb" => Ok(ModelType::Nllb),
        other => bail!("Unknown model type '{}', expected 'opus' or 'nllb'", other),
    }
}

impl TranslationPipeline {
    pub fn from_args(args: &Args) -> Result<Self> {
        let model_type = parse_model_type(&args.model_type)?;
        let dnt = DntEngine::new(args.dnt_patterns_path.as_deref());
        let glossary = Glossary::new(args.glossary_path.as_deref());

        let backend: Arc<dyn TranslationBackend> = match args.backend.as_str() {
            #[cfg(feature = "ct2")]
            "ct2" => Arc::new(crate::backend::ct2::Ct2Backend::new(
                &args.model_path,
                model_type,
                &args.compute_type,
                args.num_threads,
            )?),
            #[cfg(feature = "llamacpp")]
            "llamacpp" => Arc::new(crate::backend::llamacpp::LlamaCppBackend::new(
                args.gguf_model_path
                    .as_deref()
                    .unwrap_or(&args.model_path),
                &args.source_lang,
                &args.target_lang,
                args.num_threads,
            )?),
            other => bail!(
                "Unknown backend '{}'. Available: {}",
                other,
                available_backends(),
            ),
        };

        Ok(Self {
            backend: Some(backend),
            dnt,
            glossary,
            beam_size: args.beam_size,
            target_lang: args.target_lang.clone(),
            source_lang: args.source_lang.clone(),
            max_chunk_tokens: args.max_chunk_tokens,
        })
    }

    /// Create a pipeline without a real model — for testing DNT/glossary only.
    /// translate() will pass text through DNT protect/restore without actual translation.
    pub fn without_model(dnt: DntEngine, glossary: Glossary) -> Self {
        Self {
            backend: None,
            dnt,
            glossary,
            beam_size: 4,
            target_lang: "rus_Cyrl".to_string(),
            source_lang: "eng_Latn".to_string(),
            max_chunk_tokens: 450,
        }
    }

    pub async fn translate(&self, text: &str) -> Result<String> {
        if text.is_empty() {
            return Ok(String::new());
        }

        // Step 1: DNT protect
        let (masked, stash) = {
            let _span = tracing::info_span!("dnt_protect").entered();
            let result = self.dnt.protect(text);
            tracing::debug!("DNT protected {} tokens", result.1.len());
            result
        };

        // Step 2: Chunk text at sentence boundaries
        let chunks = {
            let _span = tracing::info_span!("chunk").entered();
            let c = chunker::chunk_text(&masked, &self.source_lang, self.max_chunk_tokens);
            tracing::debug!("Split into {} chunk(s)", c.len());
            c
        };

        // Step 3: Translate each chunk via backend (or passthrough if no model)
        let translated = if let Some(ref backend) = self.backend {
            let backend = backend.clone();
            let beam_size = self.beam_size;
            let target_lang = self.target_lang.clone();

            tokio::task::spawn_blocking(move || {
                let _span = tracing::info_span!("inference").entered();
                let options = TranslateOptions {
                    beam_size,
                    repetition_penalty: 1.2,
                    max_decoding_length: 512,
                    target_lang,
                };

                let start = std::time::Instant::now();
                let mut translated_chunks = Vec::with_capacity(chunks.len());
                for chunk in &chunks {
                    translated_chunks.push(backend.translate(chunk, &options)?);
                }
                let duration = start.elapsed();

                let output = chunker::join_translations(&translated_chunks);

                tracing::info!(
                    "translated ({}, {} chunk(s)) in {:.1}ms ({} chars → {} chars)",
                    backend.name(),
                    translated_chunks.len(),
                    duration.as_secs_f64() * 1000.0,
                    chunks.iter().map(|c| c.len()).sum::<usize>(),
                    output.len(),
                );

                Ok::<String, anyhow::Error>(output)
            })
            .await??
        } else {
            // No model loaded — passthrough (for testing)
            masked
        };

        // Step 4: DNT restore
        let restored = {
            let _span = tracing::info_span!("dnt_restore").entered();
            self.dnt.restore(&translated, &stash)
        };

        // Step 5: Glossary check (log-only)
        {
            let _span = tracing::info_span!("glossary_check").entered();
            let misses = self.glossary.check(text, &restored);
            for miss in &misses {
                tracing::warn!(
                    "glossary miss: source has {:?}, expected RU: {:?}",
                    miss.source_term,
                    miss.expected_translation,
                );
            }
        }

        Ok(restored)
    }
}
