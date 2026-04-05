use aho_corasick::AhoCorasick;
use std::collections::HashMap;
use std::path::Path;

pub struct GlossaryMiss {
    pub source_term: String,
    pub expected_translation: String,
}

pub struct Glossary {
    automaton: AhoCorasick,
    terms: Vec<(String, String)>, // (en_lower, ru)
}

impl Glossary {
    pub fn new(custom_path: Option<&Path>) -> Self {
        let mut terms: Vec<(String, String)> = BUILTIN_GLOSSARY
            .iter()
            .map(|(en, ru)| (en.to_lowercase(), ru.to_string()))
            .collect();

        if let Some(path) = custom_path {
            match load_custom_terms(path) {
                Ok(custom) => terms.extend(custom),
                Err(e) => tracing::warn!(
                    "Failed to load custom glossary from {}: {}",
                    path.display(),
                    e
                ),
            }
        }

        let patterns: Vec<&str> = terms.iter().map(|(en, _)| en.as_str()).collect();
        let automaton = AhoCorasick::builder()
            .ascii_case_insensitive(true)
            .build(&patterns)
            .expect("Failed to build glossary automaton");

        Self { automaton, terms }
    }

    pub fn check(&self, source: &str, translated: &str) -> Vec<GlossaryMiss> {
        let source_lower = source.to_lowercase();
        let translated_lower = translated.to_lowercase();
        let mut misses = Vec::new();

        for mat in self.automaton.find_iter(&source_lower) {
            let (_, ref expected_ru) = self.terms[mat.pattern().as_usize()];
            if !translated_lower.contains(&expected_ru.to_lowercase()) {
                let (ref en_term, _) = self.terms[mat.pattern().as_usize()];
                misses.push(GlossaryMiss {
                    source_term: en_term.clone(),
                    expected_translation: expected_ru.clone(),
                });
            }
        }

        // Deduplicate by source term
        misses.sort_by(|a, b| a.source_term.cmp(&b.source_term));
        misses.dedup_by(|a, b| a.source_term == b.source_term);

        misses
    }
}

fn load_custom_terms(path: &Path) -> anyhow::Result<Vec<(String, String)>> {
    let data = std::fs::read_to_string(path)?;
    let map: HashMap<String, String> = serde_json::from_str(&data)?;
    Ok(map
        .into_iter()
        .map(|(en, ru)| (en.to_lowercase(), ru))
        .collect())
}

pub(crate) const BUILTIN_GLOSSARY: &[(&str, &str)] = &[
    // Vulnerability types
    ("vulnerability", "уязвимость"),
    ("remote code execution", "удалённое выполнение кода"),
    ("arbitrary code execution", "выполнение произвольного кода"),
    ("denial of service", "отказ в обслуживании"),
    ("denial-of-service", "отказ в обслуживании"),
    ("buffer overflow", "переполнение буфера"),
    ("heap overflow", "переполнение кучи"),
    ("stack overflow", "переполнение стека"),
    ("stack-based buffer overflow", "переполнение буфера на стеке"),
    ("heap-based buffer overflow", "переполнение буфера в куче"),
    ("integer overflow", "целочисленное переполнение"),
    ("use after free", "использование после освобождения"),
    ("use-after-free", "использование после освобождения"),
    ("double free", "двойное освобождение"),
    ("null pointer dereference", "разыменование нулевого указателя"),
    ("out-of-bounds read", "чтение за границами буфера"),
    ("out-of-bounds write", "запись за границами буфера"),
    ("out of bounds read", "чтение за границами буфера"),
    ("out of bounds write", "запись за границами буфера"),
    ("race condition", "состояние гонки"),
    ("privilege escalation", "повышение привилегий"),
    ("elevation of privilege", "повышение привилегий"),
    ("information disclosure", "раскрытие информации"),
    ("information leak", "утечка информации"),
    ("memory leak", "утечка памяти"),
    ("memory corruption", "повреждение памяти"),
    ("type confusion", "путаница типов"),
    ("cross-site scripting", "межсайтовый скриптинг"),
    ("cross site scripting", "межсайтовый скриптинг"),
    ("sql injection", "SQL-инъекция"),
    ("command injection", "внедрение команд"),
    ("code injection", "внедрение кода"),
    ("path traversal", "обход пути"),
    ("directory traversal", "обход каталога"),
    ("server-side request forgery", "подделка серверных запросов"),
    ("cross-site request forgery", "подделка межсайтовых запросов"),
    ("authentication bypass", "обход аутентификации"),
    ("authorization bypass", "обход авторизации"),
    ("improper input validation", "ненадлежащая проверка входных данных"),
    ("improper access control", "ненадлежащий контроль доступа"),
    ("insufficient verification", "недостаточная проверка"),
    ("insecure deserialization", "небезопасная десериализация"),
    ("xml external entity", "внешняя сущность XML"),
    ("symlink attack", "атака через символические ссылки"),
    (
        "format string vulnerability",
        "уязвимость форматной строки",
    ),
    ("uninitialized memory", "неинициализированная память"),
    ("dangling pointer", "висячий указатель"),
    // CVSS / severity
    ("attack vector", "вектор атаки"),
    ("attack complexity", "сложность атаки"),
    ("base score", "базовая оценка"),
    (
        "critical severity",
        "критическая степень опасности",
    ),
    ("high severity", "высокая степень опасности"),
    ("medium severity", "средняя степень опасности"),
    ("low severity", "низкая степень опасности"),
    // General security
    ("remote attacker", "удалённый злоумышленник"),
    ("local attacker", "локальный злоумышленник"),
    (
        "authenticated attacker",
        "аутентифицированный злоумышленник",
    ),
    (
        "unauthenticated attacker",
        "неаутентифицированный злоумышленник",
    ),
    ("threat actor", "субъект угрозы"),
    ("exploit", "эксплойт"),
    ("payload", "полезная нагрузка"),
    ("proof of concept", "доказательство концепции"),
    ("proof-of-concept", "доказательство концепции"),
    ("patch", "исправление"),
    ("workaround", "обходное решение"),
    ("mitigation", "меры по снижению риска"),
    ("affected versions", "затронутые версии"),
    ("fixed in version", "исправлено в версии"),
    ("security advisory", "рекомендация по безопасности"),
    ("security bulletin", "бюллетень безопасности"),
    ("malicious input", "вредоносные входные данные"),
    ("crafted request", "специально сформированный запрос"),
    ("specially crafted", "специально сформированный"),
    ("sensitive information", "конфиденциальная информация"),
    ("confidentiality", "конфиденциальность"),
    ("integrity", "целостность"),
    ("availability", "доступность"),
    ("zero-day", "уязвимость нулевого дня"),
    ("zero day", "уязвимость нулевого дня"),
    ("supply chain attack", "атака на цепочку поставок"),
    ("backdoor", "бэкдор"),
    ("ransomware", "программа-вымогатель"),
    ("phishing", "фишинг"),
    ("spear phishing", "целевой фишинг"),
    ("brute force", "перебор"),
    ("brute-force attack", "атака перебором"),
    ("man-in-the-middle", "атака посредника"),
    (
        "hardcoded credentials",
        "жёстко заданные учётные данные",
    ),
    ("hardcoded password", "жёстко заданный пароль"),
    (
        "default credentials",
        "учётные данные по умолчанию",
    ),
    ("session fixation", "фиксация сессии"),
    ("session hijacking", "перехват сессии"),
    ("clickjacking", "кликджекинг"),
    ("open redirect", "открытое перенаправление"),
    (
        "security misconfiguration",
        "ошибка конфигурации безопасности",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn glossary() -> Glossary {
        Glossary::new(None)
    }

    #[test]
    fn detect_present_term_no_miss() {
        let g = glossary();
        let misses = g.check(
            "buffer overflow in libxml2",
            "переполнение буфера в libxml2",
        );
        // "переполнение буфера" is present → no miss for "buffer overflow"
        assert!(
            !misses.iter().any(|m| m.source_term == "buffer overflow"),
            "Should not report miss when translation is correct"
        );
    }

    #[test]
    fn detect_missing_term() {
        let g = glossary();
        let misses = g.check(
            "remote code execution allows attacker to...",
            "удалённое исполнение кода позволяет атакующему...",
        );
        // "исполнение" instead of "выполнение" → miss
        assert!(misses
            .iter()
            .any(|m| m.source_term == "remote code execution"));
    }

    #[test]
    fn case_insensitive_source_matching() {
        let g = glossary();
        let misses = g.check(
            "A Buffer Overflow vulnerability",
            "something wrong here",
        );
        assert!(misses.iter().any(|m| m.source_term == "buffer overflow"));
    }

    #[test]
    fn custom_terms_from_json() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("glossary.json");
        std::fs::write(&path, r#"{"zero-day": "уязвимость нулевого дня"}"#).unwrap();
        let g = Glossary::new(Some(&path));
        let misses = g.check(
            "zero-day exploit found",
            "эксплойт нулевого дня обнаружен",
        );
        // "уязвимость нулевого дня" not in output → miss
        assert!(misses.iter().any(|m| m.source_term == "zero-day"));
    }

    #[test]
    fn multiple_terms_in_one_text() {
        let g = glossary();
        let misses = g.check(
            "SQL injection and cross-site scripting in auth bypass",
            "no matching translation here",
        );
        assert!(misses.iter().any(|m| m.source_term == "sql injection"));
        assert!(misses
            .iter()
            .any(|m| m.source_term == "cross-site scripting"));
    }
}
