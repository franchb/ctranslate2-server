use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Result, bail};
use clap::Parser;
use ctranslate2_server::config::Args;
use ctranslate2_server::translator::TranslationPipeline;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::registry::LookupSpan;

#[derive(Parser, Debug)]
#[command(about = "Benchmark translation models through the production pipeline")]
struct BenchmarkArgs {
    /// Input text file to translate
    #[arg(long)]
    input: PathBuf,

    /// Models to benchmark, comma-separated as name:type:path
    /// Example: opus-mt:opus:/path/to/opus,nllb-600m:nllb:/path/to/nllb
    #[arg(long, value_delimiter = ',')]
    models: Vec<String>,

    /// Beam size for beam search
    #[arg(long, default_value = "4")]
    beam_size: usize,

    /// Number of warm runs to average
    #[arg(long, default_value = "5")]
    warm_runs: usize,

    /// Number of threads for translation
    #[arg(long, default_value = "4")]
    threads: usize,

    /// Show per-stage profiling breakdown
    #[arg(long)]
    profile: bool,
}

struct ModelEntry {
    name: String,
    model_type: String,
    backend: String,
    path: PathBuf,
}

#[derive(Clone, Default)]
struct ProfileTiming {
    dnt_protect_ms: f64,
    inference_ms: f64,
    dnt_restore_ms: f64,
    glossary_ms: f64,
}

struct BenchmarkResult {
    name: String,
    disk_mb: f64,
    rss_model_mb: f64,
    load_time_s: f64,
    cold_full_ms: f64,
    warm_full_ms: f64,
    warm_full_stdev: f64,
    avg_sentence_ms: f64,
    full_translation: String,
    sentence_translations: Vec<String>,
    profile: Option<ProfileTiming>,
}

// --- Span timing layer ---

#[derive(Clone)]
struct SpanTimings(Arc<Mutex<HashMap<String, Vec<f64>>>>);

impl SpanTimings {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(HashMap::new())))
    }

    fn take_averages(&self) -> HashMap<String, f64> {
        let mut map = self.0.lock().unwrap();
        let mut avgs = HashMap::new();
        for (name, times) in map.drain() {
            if !times.is_empty() {
                avgs.insert(name, times.iter().sum::<f64>() / times.len() as f64);
            }
        }
        avgs
    }

    fn clear(&self) {
        self.0.lock().unwrap().clear();
    }
}

struct TimingLayer {
    timings: SpanTimings,
}

impl<S: tracing::Subscriber + for<'a> LookupSpan<'a>> tracing_subscriber::Layer<S> for TimingLayer {
    fn on_enter(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            span.extensions_mut()
                .insert(Instant::now());
        }
    }

    fn on_exit(&self, id: &tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let name = span.name().to_string();
            if let Some(start) = span.extensions_mut().remove::<Instant>() {
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                self.timings
                    .0
                    .lock()
                    .unwrap()
                    .entry(name)
                    .or_default()
                    .push(elapsed_ms);
            }
        }
    }
}

// --- Helpers ---

fn parse_model_entry(s: &str) -> Result<ModelEntry> {
    let parts: Vec<&str> = s.splitn(4, ':').collect();
    if parts.len() == 3 {
        // Legacy format: name:type:path (defaults to ct2 backend)
        return Ok(ModelEntry {
            name: parts[0].to_string(),
            model_type: parts[1].to_string(),
            backend: "ct2".to_string(),
            path: PathBuf::from(parts[2]),
        });
    }
    if parts.len() == 4 {
        // New format: name:type:backend:path
        return Ok(ModelEntry {
            name: parts[0].to_string(),
            model_type: parts[1].to_string(),
            backend: parts[2].to_string(),
            path: PathBuf::from(parts[3]),
        });
    }
    bail!(
        "Invalid model spec '{}': expected name:type:backend:path (e.g., nllb-q8:nllb:llamacpp:/path/to/model.gguf)",
        s
    );
}

fn dir_size_mb(path: &Path) -> f64 {
    let mut total: u64 = 0;
    if let Ok(entries) = walkdir(path) {
        for size in entries {
            total += size;
        }
    }
    total as f64 / (1024.0 * 1024.0)
}

fn walkdir(path: &Path) -> Result<Vec<u64>> {
    let mut sizes = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if ft.is_file() {
            sizes.push(entry.metadata()?.len());
        } else if ft.is_dir() {
            sizes.extend(walkdir(&entry.path())?);
        }
    }
    Ok(sizes)
}

fn read_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest.trim().trim_end_matches(" kB").trim().parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

fn split_sentences(text: &str) -> Vec<String> {
    sentencex::segment("en", text.trim())
        .into_iter()
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

fn stdev(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let m = mean(values);
    let variance = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
    variance.sqrt()
}

async fn benchmark_model(
    entry: &ModelEntry,
    text: &str,
    sentences: &[String],
    beam_size: usize,
    threads: usize,
    warm_runs: usize,
    timings: Option<&SpanTimings>,
) -> Result<BenchmarkResult> {
    let disk_mb = dir_size_mb(&entry.path);

    let rss_before = read_rss_mb().unwrap_or(0.0);

    let gguf_model_path = if entry.backend == "llamacpp" {
        Some(entry.path.clone())
    } else {
        None
    };
    let args = Args {
        model_path: entry.path.clone(),
        compute_type: "int8".to_string(),
        beam_size,
        num_threads: threads,
        port: 0,
        host: "127.0.0.1".to_string(),
        dnt_patterns_path: None,
        glossary_path: None,
        model_type: entry.model_type.clone(),
        backend: entry.backend.clone(),
        target_lang: "rus_Cyrl".to_string(),
        source_lang: "eng_Latn".to_string(),
        gguf_model_path,
        max_chunk_tokens: 450,
    };

    let load_start = Instant::now();
    let pipeline = TranslationPipeline::from_args(&args)?;
    let load_time_s = load_start.elapsed().as_secs_f64();

    let rss_after = read_rss_mb().unwrap_or(0.0);
    let rss_model_mb = rss_after - rss_before;

    // Cold full-text
    let cold_start = Instant::now();
    let full_translation = pipeline.translate(text).await?;
    let cold_full_ms = cold_start.elapsed().as_secs_f64() * 1000.0;

    // Clear any cold-run timings
    if let Some(t) = timings {
        t.clear();
    }

    // Warm full-text
    let mut warm_times = Vec::with_capacity(warm_runs);
    for _ in 0..warm_runs {
        let start = Instant::now();
        pipeline.translate(text).await?;
        warm_times.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    let warm_full_ms = mean(&warm_times);
    let warm_full_stdev = stdev(&warm_times);

    // Collect profile from warm runs
    let profile = timings.map(|t| {
        let avgs = t.take_averages();
        ProfileTiming {
            dnt_protect_ms: avgs.get("dnt_protect").copied().unwrap_or(0.0),
            inference_ms: avgs.get("inference").copied().unwrap_or(0.0),
            dnt_restore_ms: avgs.get("dnt_restore").copied().unwrap_or(0.0),
            glossary_ms: avgs.get("glossary_check").copied().unwrap_or(0.0),
        }
    });

    // Per-sentence warm
    let mut sentence_translations = Vec::with_capacity(sentences.len());
    let mut sentence_avg_times = Vec::with_capacity(sentences.len());

    for sent in sentences {
        let mut times = Vec::with_capacity(warm_runs);
        let mut translated = String::new();
        for _ in 0..warm_runs {
            let start = Instant::now();
            translated = pipeline.translate(sent).await?;
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        sentence_avg_times.push(mean(&times));
        sentence_translations.push(translated);
    }

    Ok(BenchmarkResult {
        name: entry.name.clone(),
        disk_mb,
        rss_model_mb,
        load_time_s,
        cold_full_ms,
        warm_full_ms,
        warm_full_stdev,
        avg_sentence_ms: mean(&sentence_avg_times),
        full_translation,
        sentence_translations,
        profile,
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = BenchmarkArgs::parse();

    // Set up tracing: optional profiling layer + warning-level fmt
    let timings = if args.profile {
        Some(SpanTimings::new())
    } else {
        None
    };

    if let Some(ref t) = timings {
        // When profiling, allow info-level spans from the translation pipeline
        // so the timing layer can capture them, while keeping fmt output at warn
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| "ctranslate2_server=info,warn".into());
        let timing_layer = TimingLayer {
            timings: t.clone(),
        };
        let subscriber = tracing_subscriber::registry()
            .with(timing_layer)
            .with(tracing_subscriber::fmt::layer())
            .with(env_filter);
        tracing::subscriber::set_global_default(subscriber)?;
    } else {
        let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| "warn".into());
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .finish();
        tracing::subscriber::set_global_default(subscriber)?;
    }

    let text = std::fs::read_to_string(&args.input)?;
    let text = text.trim();
    let sentences = split_sentences(text);

    let entries: Vec<ModelEntry> = args
        .models
        .iter()
        .map(|s| parse_model_entry(s))
        .collect::<Result<_>>()?;

    println!("Input: {} chars, {} sentences", text.len(), sentences.len());
    println!(
        "Beam size: {}, warm runs: {}, threads: {}{}",
        args.beam_size,
        args.warm_runs,
        args.threads,
        if args.profile { ", profiling: ON" } else { "" },
    );
    println!("{}", "=".repeat(80));

    let mut results = Vec::new();
    for entry in &entries {
        println!("\n--- {} ({}) ---", entry.name, entry.model_type);

        if !entry.path.exists() {
            eprintln!(
                "  SKIP — model dir not found: {}",
                entry.path.display()
            );
            continue;
        }

        match benchmark_model(
            entry,
            text,
            &sentences,
            args.beam_size,
            args.threads,
            args.warm_runs,
            timings.as_ref(),
        )
        .await
        {
            Ok(r) => {
                println!(
                    "  Loaded in {:.1}s, RSS +{:.0} MB",
                    r.load_time_s, r.rss_model_mb
                );
                results.push(r);
            }
            Err(e) => {
                eprintln!("  ERROR — {}", e);
            }
        }
    }

    if results.is_empty() {
        println!("\nNo models available to benchmark.");
        return Ok(());
    }

    // Summary table
    println!("\n{}", "=".repeat(80));
    println!("BENCHMARK RESULTS");
    println!("{}", "=".repeat(80));
    println!(
        "{:<18} {:>8} {:>8} {:>7} {:>9} {:>9} {:>9}",
        "Model", "Disk", "RAM", "Load", "Cold", "Warm", "Avg/Sent"
    );
    println!(
        "{:<18} {:>8} {:>8} {:>7} {:>9} {:>9} {:>9}",
        "", "(MB)", "(MB)", "(s)", "(ms)", "(ms)", "(ms)"
    );
    println!("{}", "-".repeat(80));
    for r in &results {
        println!(
            "{:<18} {:>7.0}  {:>7.0}  {:>6.1}  {:>8.0}  {:>5.0}\u{00b1}{:<3.0} {:>8.0}",
            r.name,
            r.disk_mb,
            r.rss_model_mb,
            r.load_time_s,
            r.cold_full_ms,
            r.warm_full_ms,
            r.warm_full_stdev,
            r.avg_sentence_ms,
        );
    }

    // Profile breakdown
    if args.profile {
        println!("\n{}", "=".repeat(80));
        println!("PROFILE BREAKDOWN (avg of warm runs)");
        println!("{}", "=".repeat(80));
        println!(
            "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12}",
            "Model", "DNT Prot", "Inference", "DNT Rest", "Glossary", "Total"
        );
        println!(
            "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12}",
            "", "(ms)", "(ms)", "(ms)", "(ms)", "(ms)"
        );
        println!("{}", "-".repeat(80));
        for r in &results {
            if let Some(ref p) = r.profile {
                let total = p.dnt_protect_ms + p.inference_ms + p.dnt_restore_ms + p.glossary_ms;
                println!(
                    "{:<18} {:>11.1}  {:>11.1}  {:>11.1}  {:>11.1}  {:>11.1}",
                    r.name,
                    p.dnt_protect_ms,
                    p.inference_ms,
                    p.dnt_restore_ms,
                    p.glossary_ms,
                    total,
                );
            }
        }
    }

    // Translations
    println!("\n{}", "=".repeat(80));
    println!("TRANSLATIONS (full text)");
    println!("{}", "=".repeat(80));
    for r in &results {
        println!("\n--- {} ---", r.name);
        println!("{}", r.full_translation);
    }

    // Per-sentence comparison
    println!("\n{}", "=".repeat(80));
    println!("PER-SENTENCE COMPARISON");
    println!("{}", "=".repeat(80));
    for (i, sent) in sentences.iter().enumerate() {
        println!("\n[EN] {}", sent);
        for r in &results {
            println!("  [{:<16}] {}", r.name, r.sentence_translations[i]);
        }
    }

    Ok(())
}
