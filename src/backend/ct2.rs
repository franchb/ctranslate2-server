use std::sync::Arc;

use anyhow::Result;
use ct2rs::sys::ComputeType;
use ct2rs::tokenizers::auto::Tokenizer as AutoTokenizer;
use ct2rs::{Config as Ct2Config, TranslationOptions, Translator};

use super::{TranslateOptions, TranslationBackend};
use crate::translator::ModelType;

pub struct Ct2Backend {
    translator: Arc<Translator<AutoTokenizer>>,
    model_type: ModelType,
}

impl Ct2Backend {
    pub fn new(
        model_path: &std::path::Path,
        model_type: ModelType,
        compute_type: &str,
        num_threads: usize,
    ) -> Result<Self> {
        let ct2_config = Ct2Config {
            compute_type: parse_compute_type(compute_type),
            num_threads_per_replica: num_threads,
            ..Default::default()
        };

        tracing::info!(
            "Loading {:?} model from {} (compute_type={}, threads={})",
            model_type,
            model_path.display(),
            compute_type,
            num_threads,
        );

        let translator = Translator::new(model_path, &ct2_config)?;
        tracing::info!("CT2 model loaded successfully");

        Ok(Self {
            translator: Arc::new(translator),
            model_type,
        })
    }
}

impl TranslationBackend for Ct2Backend {
    fn translate(&self, text: &str, options: &TranslateOptions) -> Result<String> {
        let ct2_options = TranslationOptions {
            beam_size: options.beam_size,
            repetition_penalty: options.repetition_penalty,
            no_repeat_ngram_size: 0,
            max_decoding_length: options.max_decoding_length,
            ..Default::default()
        };

        let results = match self.model_type {
            ModelType::Opus => {
                self.translator
                    .translate_batch(&[text], &ct2_options, None)?
            }
            ModelType::Nllb => {
                let target_prefixes = vec![vec![options.target_lang.as_str()]];
                self.translator.translate_batch_with_target_prefix(
                    &[text],
                    &target_prefixes,
                    &ct2_options,
                    None,
                )?
            }
        };

        Ok(results
            .into_iter()
            .next()
            .map(|(s, _)| s)
            .unwrap_or_default())
    }

    fn name(&self) -> &str {
        "ct2"
    }

    fn max_input_tokens(&self) -> usize {
        512
    }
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
