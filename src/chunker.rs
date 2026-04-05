/// Semantic-aware text chunking for machine translation.
///
/// Splits text at sentence boundaries (via `sentencex`) and packs sentences into
/// chunks that fit within a token budget. This allows translating texts longer than
/// the model's context window (e.g. NLLB's 1024 tokens).

/// Estimate token count from text length.
/// Conservative: ~4 bytes per BPE token for Latin, ~3 for Cyrillic.
/// Errs on the side of smaller chunks (safer).
fn estimate_tokens(text: &str) -> usize {
    // Use 3.5 bytes/token as a compromise between Latin and Cyrillic
    (text.len() as f64 / 3.5).ceil() as usize
}

/// Split text into chunks that each fit within `max_tokens`.
///
/// Uses `sentencex` for MT-grade sentence boundary detection (100% F1 on Golden Rule Set),
/// then greedily packs sentences into chunks under the token budget.
///
/// For short texts that fit in a single chunk, returns the input unchanged (zero-cost).
pub fn chunk_text(text: &str, lang: &str, max_tokens: usize) -> Vec<String> {
    if text.is_empty() {
        return vec![];
    }

    // Fast path: if the whole text fits, skip sentence splitting
    if estimate_tokens(text) <= max_tokens {
        return vec![text.to_string()];
    }

    let sentences: Vec<&str> = sentencex::segment(lang, text);
    if sentences.is_empty() {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_tokens = 0usize;

    for sentence in sentences {
        let sentence_tokens = estimate_tokens(sentence);

        // If a single sentence exceeds the budget, emit it alone (can't split further)
        if sentence_tokens > max_tokens {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
                current_tokens = 0;
            }
            chunks.push(sentence.to_string());
            continue;
        }

        // Would adding this sentence exceed the budget?
        if current_tokens + sentence_tokens > max_tokens && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            current_tokens = 0;
        }

        if !current.is_empty() && !current.ends_with(' ') {
            current.push(' ');
        }
        current.push_str(sentence);
        current_tokens += sentence_tokens;
    }

    if !current.is_empty() {
        chunks.push(current);
    }

    chunks
}

/// Join translated chunks back into a single text.
pub fn join_translations(chunks: &[String]) -> String {
    chunks.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_single_chunk() {
        let chunks = chunk_text("Hello, how are you?", "en", 450);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0], "Hello, how are you?");
    }

    #[test]
    fn empty_text() {
        let chunks = chunk_text("", "en", 450);
        assert!(chunks.is_empty());
    }

    #[test]
    fn long_text_splits_at_sentences() {
        // Create text that exceeds ~50 tokens (175 bytes at 3.5 bytes/token)
        let text = "This is sentence one. This is sentence two. This is sentence three. \
                    This is a fourth sentence that makes the text longer. \
                    And here is the fifth sentence to push us over the limit.";
        let chunks = chunk_text(text, "en", 10); // very low budget to force splits
        assert!(chunks.len() > 1, "Expected multiple chunks, got {}", chunks.len());
    }

    #[test]
    fn join_preserves_content() {
        let chunks = vec!["Hello.".to_string(), "World.".to_string()];
        let joined = join_translations(&chunks);
        assert_eq!(joined, "Hello. World.");
    }
}
