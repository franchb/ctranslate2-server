use std::sync::Arc;

use anyhow::Result;
use ct2rs::sys::ComputeType;
use ct2rs::tokenizers::auto::Tokenizer as AutoTokenizer;
use ct2rs::{Config as Ct2Config, TranslationOptions, Translator};

use crate::config::Args;
use crate::dnt::DntEngine;
use crate::glossary::Glossary;

pub struct TranslationPipeline {
    translator: Option<Arc<Translator<AutoTokenizer>>>,
    dnt: DntEngine,
    glossary: Glossary,
    beam_size: usize,
}

fn parse_compute_type(s: &str) -> ComputeType {
    match s.to_lowercase().as_str() {
        "int8" => ComputeType::INT8,
        "int8_float32" => ComputeType::INT8_FLOAT32,
        "int8_float16" => ComputeType::INT8_FLOAT16,
        "int16" => ComputeType::INT16,
        "float16" => ComputeType::FLOAT16,
        "float32" => ComputeType::FLOAT32,
        "auto" => ComputeType::AUTO,
        other => {
            tracing::warn!("Unknown compute type '{}', using default", other);
            ComputeType::DEFAULT
        }
    }
}

impl TranslationPipeline {
    pub fn from_args(args: &Args) -> Result<Self> {
        let dnt = DntEngine::new(args.dnt_patterns_path.as_deref());
        let glossary = Glossary::new(args.glossary_path.as_deref());

        let ct2_config = Ct2Config {
            compute_type: parse_compute_type(&args.compute_type),
            num_threads_per_replica: args.num_threads,
            ..Default::default()
        };

        tracing::info!(
            "Loading model from {} (compute_type={}, threads={})",
            args.model_path.display(),
            args.compute_type,
            args.num_threads,
        );

        let translator = Translator::new(&args.model_path, &ct2_config)?;

        tracing::info!("Model loaded successfully");

        Ok(Self {
            translator: Some(Arc::new(translator)),
            dnt,
            glossary,
            beam_size: args.beam_size,
        })
    }

    /// Create a pipeline without a real model — for testing DNT/glossary only.
    /// translate() will pass text through DNT protect/restore without actual translation.
    pub fn without_model(dnt: DntEngine, glossary: Glossary) -> Self {
        Self {
            translator: None,
            dnt,
            glossary,
            beam_size: 4,
        }
    }

    pub async fn translate(&self, text: &str) -> Result<String> {
        if text.is_empty() {
            return Ok(String::new());
        }

        // Step 1: DNT protect
        let (masked, stash) = self.dnt.protect(text);
        tracing::debug!("DNT protected {} tokens", stash.len());

        // Step 2: Translate via CTranslate2 (or passthrough if no model)
        let translated = if let Some(ref translator) = self.translator {
            let translator = translator.clone();
            let beam_size = self.beam_size;
            let masked_clone = masked.clone();

            tokio::task::spawn_blocking(move || {
                let options = TranslationOptions {
                    beam_size,
                    repetition_penalty: 1.2,
                    no_repeat_ngram_size: 0,
                    ..Default::default()
                };

                let start = std::time::Instant::now();
                let results =
                    translator.translate_batch(&[masked_clone.as_str()], &options, None)?;
                let duration = start.elapsed();

                let output = results
                    .into_iter()
                    .next()
                    .map(|(s, _)| s)
                    .unwrap_or_default();

                tracing::info!(
                    "translated in {:.1}ms ({} chars → {} chars)",
                    duration.as_secs_f64() * 1000.0,
                    masked_clone.len(),
                    output.len(),
                );

                Ok::<String, anyhow::Error>(output)
            })
            .await??
        } else {
            // No model loaded — passthrough (for testing)
            masked
        };

        // Step 3: DNT restore
        let restored = self.dnt.restore(&translated, &stash);

        // Step 4: Glossary check (log-only)
        let misses = self.glossary.check(text, &restored);
        for miss in &misses {
            tracing::warn!(
                "glossary miss: source has {:?}, expected RU: {:?}",
                miss.source_term,
                miss.expected_translation,
            );
        }

        Ok(restored)
    }
}
