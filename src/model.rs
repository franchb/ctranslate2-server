use ct2rs::tokenizers::auto::Tokenizer as AutoTokenizer;
use ct2rs::{Config as Ct2Config, Device, TranslationOptions, Translator};
use snafu::{Location, prelude::*};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone, Default)]
pub struct GenerationParams {
    pub target_lang: Option<String>,
    pub beam_size: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub no_repeat_ngram_size: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct ModelSpec {
    pub path: String,
    pub model_type: String,
    pub tokenizer_path: Option<String>,
    pub target_lang: Option<String>,
    pub device: Option<String>,
    pub device_indices: Option<Vec<i32>>,
    pub beam_size: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub no_repeat_ngram_size: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ModelManagerConfig {
    pub models: HashMap<String, ModelSpec>,
    pub aliases: HashMap<String, String>,
    pub default_model: String,
    pub target_lang: String,
    pub device: String,
    pub device_indices: Vec<i32>,
    pub beam_size: usize,
    pub repetition_penalty: f32,
    pub no_repeat_ngram_size: usize,
}

impl Default for ModelManagerConfig {
    fn default() -> Self {
        Self {
            models: HashMap::new(),
            aliases: HashMap::new(),
            default_model: "nllb".to_string(),
            target_lang: "eng_Latn".to_string(),
            device: "cpu".to_string(),
            device_indices: vec![0],
            beam_size: 5,
            repetition_penalty: 1.2,
            no_repeat_ngram_size: 0,
        }
    }
}

#[derive(Debug, Snafu)]
pub enum ModelError {
    #[snafu(display("Failed to load model from {} at {}: {}", path.display(), location, source))]
    LoadError {
        path: PathBuf,
        source: anyhow::Error,
        #[snafu(implicit)]
        location: Location,
    },
    #[snafu(display("Model not found: {:?} at {}", model_name, location))]
    NotFound {
        model_name: String,
        #[snafu(implicit)]
        location: Location,
    },
    #[snafu(display("Inference failed at {}: {}", location, source))]
    InferenceError {
        source: anyhow::Error,
        #[snafu(implicit)]
        location: Location,
    },
    #[snafu(display("Model configuration not found for '{}' at {}", model_name, location))]
    ConfigNotFound {
        model_name: String,
        #[snafu(implicit)]
        location: Location,
    },
}

pub struct ModelManager {
    translators: Arc<RwLock<HashMap<String, Arc<Translator<AutoTokenizer>>>>>,
    config: ModelManagerConfig,
}

impl ModelManager {
    pub fn new(config: ModelManagerConfig) -> Self {
        Self {
            translators: Arc::new(RwLock::new(HashMap::new())),
            config,
        }
    }

    fn parse_device(device: &str) -> Device {
        match device.to_lowercase().as_str() {
            "cuda" | "gpu" => Device::CUDA,
            other => {
                if other != "cpu" {
                    tracing::warn!("Unknown device '{}', defaulting to CPU", other);
                }
                Device::CPU
            }
        }
    }

    pub fn resolve_model_name(&self, name: &str) -> String {
        if let Some(real_name) = self.config.aliases.get(name) {
            return real_name.clone();
        }
        if name == "default" || name.is_empty() {
            return self.config.default_model.clone();
        }
        name.to_string()
    }

    pub async fn load_model(&self, name: &str) -> Result<(), ModelError> {
        let resolved_name = self.resolve_model_name(name);

        if self.translators.read().await.contains_key(&resolved_name) {
            return Ok(());
        }

        let spec = self
            .config
            .models
            .get(&resolved_name)
            .context(ConfigNotFoundSnafu {
                model_name: resolved_name.clone(),
            })?;

        let model_path = PathBuf::from(&spec.path);
        let device_str = spec.device.as_ref().unwrap_or(&self.config.device);
        let device = Self::parse_device(device_str);
        let device_indices = spec
            .device_indices
            .as_ref()
            .unwrap_or(&self.config.device_indices);

        tracing::info!(
            "Loading model '{}' on device: {:?}, indices: {:?}",
            resolved_name,
            device,
            device_indices
        );

        let model_path_clone = model_path.clone();
        let ct2_config = Ct2Config {
            device,
            device_indices: device_indices.clone(),
            ..Default::default()
        };

        let tokenizer_path = spec.tokenizer_path.as_ref().unwrap_or(&spec.path);
        let tokenizer = ct2rs::tokenizers::auto::Tokenizer::new(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))
            .context(LoadSnafu {
                path: tokenizer_path,
            })?;

        let translator = tokio::task::spawn_blocking(move || {
            Translator::with_tokenizer(model_path_clone, tokenizer, &ct2_config)
        })
        .await
        .map_err(|e| anyhow::anyhow!("Join error: {}", e))
        .context(LoadSnafu {
            path: model_path.clone(),
        })?
        .map_err(|e| anyhow::anyhow!(e))
        .context(LoadSnafu {
            path: model_path.clone(),
        })?;

        let mut translators = self.translators.write().await;
        translators.insert(resolved_name, Arc::new(translator));
        Ok(())
    }

    pub async fn get_translator(
        &self,
        name: &str,
    ) -> Result<Arc<Translator<AutoTokenizer>>, ModelError> {
        let resolved_name = self.resolve_model_name(name);

        {
            let translators = self.translators.read().await;
            if let Some(translator) = translators.get(&resolved_name) {
                return Ok(translator.clone());
            }
        }

        tracing::info!("Lazy loading model: {}", resolved_name);
        self.load_model(&resolved_name).await?;

        let translators = self.translators.read().await;
        translators
            .get(&resolved_name)
            .cloned()
            .context(NotFoundSnafu {
                model_name: resolved_name,
            })
    }

    pub async fn generate(
        &self,
        name: &str,
        prompts: Vec<String>,
        params: GenerationParams,
    ) -> Result<Vec<String>, ModelError> {
        let resolved_name = self.resolve_model_name(name);
        let translator = self.get_translator(name).await?;

        let model_spec = self.config.models.get(&resolved_name);

        let target_lang = params
            .target_lang
            .or_else(|| model_spec.and_then(|m| m.target_lang.clone()))
            .unwrap_or_else(|| self.config.target_lang.clone());

        let beam_size = params
            .beam_size
            .or_else(|| model_spec.and_then(|m| m.beam_size))
            .unwrap_or(self.config.beam_size);

        let repetition_penalty = params
            .repetition_penalty
            .or_else(|| model_spec.and_then(|m| m.repetition_penalty))
            .unwrap_or(self.config.repetition_penalty);

        let no_repeat_ngram_size = params
            .no_repeat_ngram_size
            .or_else(|| model_spec.and_then(|m| m.no_repeat_ngram_size))
            .unwrap_or(self.config.no_repeat_ngram_size);

        tokio::task::spawn_blocking(move || {
            let options = TranslationOptions {
                beam_size,
                repetition_penalty,
                no_repeat_ngram_size,
                ..Default::default()
            };

            let target_prefixes: Vec<Vec<String>> =
                std::iter::repeat_n(vec![target_lang.clone()], prompts.len()).collect();

            let start = std::time::Instant::now();
            let result = translator
                .translate_batch_with_target_prefix(&prompts, &target_prefixes, &options, None);
            let duration = start.elapsed();

            match result {
                Ok(results) => {
                    let texts: Vec<String> = results.iter().map(|(s, _)| s.clone()).collect();

                    let total_input_chars: usize = prompts.iter().map(|p| p.len()).sum();
                    let total_output_chars: usize = texts.iter().map(|t| t.len()).sum();
                    let chars_per_sec = if duration.as_secs_f64() > 0.0 {
                        total_output_chars as f64 / duration.as_secs_f64()
                    } else {
                        0.0
                    };

                    tracing::info!(
                        "total time = {:.2} ms / {} runs ({} input chars, {} output chars, {:.2} chars/s)",
                        duration.as_secs_f64() * 1000.0,
                        prompts.len(),
                        total_input_chars,
                        total_output_chars,
                        chars_per_sec
                    );

                    Ok(texts)
                }
                Err(e) => Err(e),
            }
        })
        .await
        .map_err(|e| anyhow::anyhow!("Join error: {}", e))
        .context(InferenceSnafu)?
        .context(InferenceSnafu)
    }
}
