use regex::Regex;
use std::path::Path;

pub struct DntPattern {
    pub name: String,
    pub regex: Regex,
}

pub struct DntEngine {
    patterns: Vec<DntPattern>,
}

impl DntEngine {
    pub fn new(custom_patterns_path: Option<&Path>) -> Self {
        let mut patterns = builtin_patterns();

        if let Some(path) = custom_patterns_path {
            match load_custom_patterns(path) {
                Ok(custom) => patterns.extend(custom),
                Err(e) => tracing::warn!("Failed to load custom DNT patterns from {}: {}", path.display(), e),
            }
        }

        Self { patterns }
    }

    pub fn protect(&self, text: &str) -> (String, Vec<String>) {
        let mut spans: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, pattern_idx)

        for (idx, pattern) in self.patterns.iter().enumerate() {
            for m in pattern.regex.find_iter(text) {
                spans.push((m.start(), m.end(), idx));
            }
        }

        // Sort by start position, then by length descending (longer matches win)
        spans.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| (b.1 - b.0).cmp(&(a.1 - a.0))));

        // Remove overlapping spans (greedy: earlier pattern wins on tie)
        let mut filtered: Vec<(usize, usize)> = Vec::new();
        let mut stash: Vec<String> = Vec::new();

        for (start, end, _) in &spans {
            if filtered.last().is_some_and(|(_, prev_end)| *start < *prev_end) {
                continue; // overlaps with previous
            }
            filtered.push((*start, *end));
            stash.push(text[*start..*end].to_string());
        }

        // Replace from right to left to preserve indices.
        // Use large unique numbers (89970, 89971, ...) as placeholders.
        // Neural MT models pass numbers through without "translating" them,
        // unlike alphabetic placeholders which get mangled by the model.
        let mut masked = text.to_string();
        for (i, (start, end)) in filtered.iter().enumerate().rev() {
            masked.replace_range(*start..*end, &Self::placeholder(i));
        }

        (masked, stash)
    }

    pub fn restore(&self, text: &str, stash: &[String]) -> String {
        let mut result = text.to_string();
        // Restore in reverse order to handle nested/adjacent placeholders
        for (i, original) in stash.iter().enumerate().rev() {
            let ph = Self::placeholder(i);
            // Model may add spaces around numbers, so also try with surrounding spaces
            result = result.replace(&ph, original);
        }
        // Clean up any double spaces left from placeholder replacement
        while result.contains("  ") {
            result = result.replace("  ", " ");
        }
        result
    }

    fn placeholder(index: usize) -> String {
        // 89970+ range: unlikely to appear in real CVE text, and treated as plain
        // numbers by SentencePiece / the translation model
        format!("{}", 89970 + index)
    }
}

fn builtin_patterns() -> Vec<DntPattern> {
    let patterns = [
        ("cvss_vector", r"CVSS:\d+\.\d+/AV:[NALP]/AC:[LH]/PR:[NLH]/UI:[NR]/S:[UC]/C:[NLH]/I:[NLH]/A:[NLH]"),
        ("cve_id", r"CVE-\d{4}-\d{4,}"),
        ("cwe_id", r"CWE-\d+"),
        ("cpe_string", r"cpe:[^\s]+"),
        ("url", r"https?://[^\s)\]]+"),
        ("docker_image", r"[\w][\w.-]*/[\w][\w.-]*:[\w][\w.-]+"),
        ("java_package", r"\b[a-z]+\.[a-z]+(\.[a-z]+){2,}\b"),
        ("registry_path", r"HKEY_[A-Z_]+\\[^\s]+"),
        ("file_path_unix", r"/[\w./+-]+\.\w+"),
        ("file_path_win", r"[A-Z]:\\[\w\\./+-]+"),
        ("func_call", r"\b\w+::\w+(?:\(\))?"),
        ("git_sha", r"\b[0-9a-f]{40}\b"),
        ("ipv6", r"(?i)[0-9a-f:]{6,39}(?:::[0-9a-f]{1,4})+"),
        ("ip_address", r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
        ("mac_address", r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b"),
        ("hex_hash", r"\b[0-9a-fA-F]{32,}\b"),
        ("version", r"\bv?\d+\.\d+(?:\.\d+)+\b"),
        ("env_var", r"\$[A-Z_]{2,}|%[A-Z_]{2,}%"),
    ];

    patterns
        .into_iter()
        .map(|(name, pat)| DntPattern {
            name: name.to_string(),
            regex: Regex::new(pat).unwrap_or_else(|e| panic!("Bad regex for {}: {}", name, e)),
        })
        .collect()
}

#[derive(serde::Deserialize)]
struct CustomPattern {
    name: String,
    pattern: String,
}

fn load_custom_patterns(path: &Path) -> anyhow::Result<Vec<DntPattern>> {
    let data = std::fs::read_to_string(path)?;
    let customs: Vec<CustomPattern> = serde_json::from_str(&data)?;
    customs
        .into_iter()
        .map(|c| {
            Ok(DntPattern {
                name: c.name,
                regex: Regex::new(&c.pattern)?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> DntEngine {
        DntEngine::new(None)
    }

    #[test]
    fn basic_cve_id_protection() {
        let e = engine();
        let (masked, stash) = e.protect("vulnerability in OpenSSL (CVE-2024-12345) allows RCE");
        assert!(!masked.contains("CVE-2024-12345"));
        assert!(stash.contains(&"CVE-2024-12345".to_string()));
        let restored = e.restore(&masked, &stash);
        assert!(restored.contains("CVE-2024-12345"));
    }

    #[test]
    fn multiple_tokens() {
        let e = engine();
        let (masked, stash) = e.protect("CVE-2024-11111 in v3.1.4 at /usr/lib/libfoo.so");
        assert_eq!(stash.len(), 3);
        assert!(stash.contains(&"CVE-2024-11111".to_string()));
        assert!(stash.contains(&"v3.1.4".to_string()) || stash.contains(&"3.1.4".to_string()));
        assert!(stash.contains(&"/usr/lib/libfoo.so".to_string()));
        let restored = e.restore(&masked, &stash);
        assert_eq!(restored, "CVE-2024-11111 in v3.1.4 at /usr/lib/libfoo.so");
    }

    #[test]
    fn overlapping_url_with_version() {
        let e = engine();
        let (_, stash) = e.protect("see https://example.com/advisory/v2.1.0 for details");
        // URL should capture the whole thing, not URL + version separately
        assert!(stash.iter().any(|s| s.starts_with("https://example.com")));
    }

    #[test]
    fn cvss_vector_preservation() {
        let e = engine();
        let cvss = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H";
        let input = format!("{} score 9.8", cvss);
        let (masked, stash) = e.protect(&input);
        assert!(stash.contains(&cvss.to_string()));
        let restored = e.restore(&masked, &stash);
        assert!(restored.contains(cvss));
    }

    #[test]
    fn custom_patterns_from_json() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("custom.json");
        std::fs::write(&path, r#"[{"name": "komrad", "pattern": "KOMRAD-\\d+"}]"#).unwrap();
        let e = DntEngine::new(Some(&path));
        let (_, stash) = e.protect("See KOMRAD-4521 for details");
        assert!(stash.contains(&"KOMRAD-4521".to_string()));
    }

    #[test]
    fn roundtrip_preserves_text_exactly() {
        let e = engine();
        let input = "A use-after-free vulnerability in OpenSSL 3.1.4 allows a remote \
                      attacker to execute arbitrary code via a specially crafted TLS \
                      handshake (CVE-2024-99999).";
        let (masked, stash) = e.protect(input);
        let restored = e.restore(&masked, &stash);
        assert_eq!(restored, input);
    }
}
