use std::sync::Arc;

use anyhow::{Result, bail};
use ct2rs::sys::ComputeType;
use ct2rs::tokenizers::auto::Tokenizer as AutoTokenizer;
use ct2rs::{Config as Ct2Config, TranslationOptions, Translator};

use crate::config::Args;
use crate::dnt::DntEngine;
use crate::glossary::Glossary;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelType {
    Opus,
    Nllb,
}

const NLLB_TARGET_LANG: &str = "rus_Cyrl";

pub struct TranslationPipeline {
    translator: Option<Arc<Translator<AutoTokenizer>>>,
    dnt: DntEngine,
    glossary: Glossary,
    beam_size: usize,
    model_type: ModelType,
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

        let ct2_config = Ct2Config {
            compute_type: parse_compute_type(&args.compute_type),
            num_threads_per_replica: args.num_threads,
            ..Default::default()
        };

        tracing::info!(
            "Loading {:?} model from {} (compute_type={}, threads={})",
            model_type,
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
            model_type,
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
            model_type: ModelType::Opus,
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

        // Step 2: Translate via CTranslate2 (or passthrough if no model)
        let translated = if let Some(ref translator) = self.translator {
            let translator = translator.clone();
            let beam_size = self.beam_size;
            let masked_clone = masked.clone();
            let model_type = self.model_type;

            tokio::task::spawn_blocking(move || {
                let _span = tracing::info_span!("ct2_inference").entered();
                let options = TranslationOptions {
                    beam_size,
                    repetition_penalty: 1.2,
                    no_repeat_ngram_size: 0,
                    max_decoding_length: 512,
                    ..Default::default()
                };

                let start = std::time::Instant::now();
                let results = match model_type {
                    ModelType::Opus => {
                        translator.translate_batch(&[masked_clone.as_str()], &options, None)?
                    }
                    ModelType::Nllb => {
                        let target_prefixes = vec![vec![NLLB_TARGET_LANG]];
                        translator.translate_batch_with_target_prefix(
                            &[masked_clone.as_str()],
                            &target_prefixes,
                            &options,
                            None,
                        )?
                    }
                };
                let duration = start.elapsed();

                let output = results
                    .into_iter()
                    .next()
                    .map(|(s, _)| s)
                    .unwrap_or_default();

                tracing::info!(
                    "translated ({:?}) in {:.1}ms ({} chars → {} chars)",
                    model_type,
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
        let restored = {
            let _span = tracing::info_span!("dnt_restore").entered();
            self.dnt.restore(&translated, &stash)
        };

        // Step 4: Glossary check (log-only)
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
