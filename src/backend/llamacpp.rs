use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Result, bail};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel, Special};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use super::{TranslateOptions, TranslationBackend};

pub struct LlamaCppBackend {
    backend: Arc<LlamaBackend>,
    model: Arc<LlamaModel>,
    src_lang_token: LlamaToken,
    tgt_lang_token: LlamaToken,
    eos_token: LlamaToken,
    n_threads: u32,
}

impl LlamaCppBackend {
    pub fn new(
        model_path: &Path,
        source_lang: &str,
        target_lang: &str,
        n_threads: usize,
    ) -> Result<Self> {
        tracing::info!("Initializing llama.cpp backend from {}", model_path.display());

        let backend = LlamaBackend::init()?;
        let model_params = LlamaModelParams::default();
        let model = LlamaModel::load_from_file(&backend, model_path, &model_params)?;

        let eos_token = model.token_eos();

        // Find language tokens by scanning vocabulary
        let src_lang_token = find_token_by_text(&model, source_lang)?;
        let tgt_lang_token = find_token_by_text(&model, target_lang)?;

        tracing::info!(
            "llama.cpp model loaded: src_lang={}({:?}), tgt_lang={}({:?}), eos={:?}",
            source_lang, src_lang_token,
            target_lang, tgt_lang_token,
            eos_token,
        );

        Ok(Self {
            backend: Arc::new(backend),
            model: Arc::new(model),
            src_lang_token,
            tgt_lang_token,
            eos_token,
            n_threads: n_threads as u32,
        })
    }

    /// Create a context for a single translation.
    fn make_context(&self) -> Result<LlamaContext> {
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(Some(NonZeroU32::new(1024).unwrap()))
            .with_embeddings(true);

        let ctx = self.model.new_context(&self.backend, ctx_params)?;
        Ok(ctx)
    }

    /// Run encoder on source tokens, then greedy-decode the target.
    fn translate_greedy(
        &self,
        text: &str,
        options: &TranslateOptions,
    ) -> Result<String> {
        let mut ctx = self.make_context()?;

        // Tokenize source text
        let text_tokens = self.model.str_to_token(text, AddBos::Never)?;

        // Build encoder input: [src_lang_token, ...text_tokens, eos]
        let mut enc_tokens = Vec::with_capacity(text_tokens.len() + 2);
        enc_tokens.push(self.src_lang_token);
        enc_tokens.extend_from_slice(&text_tokens);
        enc_tokens.push(self.eos_token);

        // Encode
        {
            let mut batch = LlamaBatch::new(enc_tokens.len(), 1);
            for (i, &token) in enc_tokens.iter().enumerate() {
                batch.add(token, i as i32, &[0], true)?;
            }
            ctx.encode(&mut batch)?;
        }

        // Decode: start with [eos, tgt_lang_token]
        let tgt_lang_token = find_token_by_text(&self.model, &options.target_lang)
            .unwrap_or(self.tgt_lang_token);

        {
            let mut batch = LlamaBatch::new(2, 1);
            batch.add(self.eos_token, 0, &[0], false)?;
            batch.add(tgt_lang_token, 1, &[0], true)?;
            ctx.decode(&mut batch)?;
        }

        // Auto-regressive greedy decoding
        let mut sampler = LlamaSampler::greedy();
        let mut result_tokens = Vec::new();
        let max_len = options.max_decoding_length;
        let mut pos: i32 = 2;

        for _ in 0..max_len {
            let token = sampler.sample(&ctx, -1);

            if self.model.is_eog_token(token) {
                break;
            }

            result_tokens.push(token);

            let mut batch = LlamaBatch::new(1, 1);
            batch.add(token, pos, &[0], true)?;
            ctx.decode(&mut batch)?;
            pos += 1;
        }

        // Detokenize
        let mut output = String::new();
        for token in &result_tokens {
            if let Ok(piece) = self.model.token_to_str(*token, Special::Tokenize) {
                output.push_str(&piece);
            }
        }

        Ok(output.trim().to_string())
    }
}

impl TranslationBackend for LlamaCppBackend {
    fn translate(&self, text: &str, options: &TranslateOptions) -> Result<String> {
        // For now, always use greedy decoding.
        // TODO: implement beam search for beam_size > 1
        if options.beam_size > 1 {
            tracing::warn!(
                "llama.cpp backend: beam_size={} requested but only greedy decoding is implemented, using greedy",
                options.beam_size,
            );
        }
        self.translate_greedy(text, options)
    }

    fn name(&self) -> &str {
        "llamacpp"
    }

    fn max_input_tokens(&self) -> usize {
        1022 // 1024 - 2 (lang token + EOS)
    }
}

/// Find a token by its text representation by scanning the vocabulary.
fn find_token_by_text(model: &LlamaModel, text: &str) -> Result<LlamaToken> {
    let n_vocab = model.n_vocab();
    for i in 0..n_vocab {
        let token = LlamaToken(i);
        if let Ok(piece) = model.token_to_str(token, Special::Tokenize) {
            if piece == text {
                return Ok(token);
            }
        }
    }
    bail!("Token '{}' not found in vocabulary (scanned {} tokens)", text, n_vocab)
}
