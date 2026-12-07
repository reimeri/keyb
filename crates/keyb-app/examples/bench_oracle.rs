//! Oracle throughput benchmark (SPEC §11): WPM on held-out English per model.
//!
//! The M1 oracle test sentence closely resembles the PPM seed corpus; these
//! sentences are held out so PPM vs LLM is a fair comparison and the M2 exit
//! criterion ("oracle ≥ 25 WPM on held-out English") is measured honestly.
//!
//! Usage: bench_oracle [ppm|llama|both|score] [per-sentence timeout in seconds]
//! `score` measures next-character log loss without a steering deadline.
//!
//! The llama run paces the simulation to the wall clock (inference races real
//! frames, exactly as it would for a human), so it takes as long as the
//! simulated typing. It also reports consumed upgrades per predict call.
//! This is not a cache-miss or frame-level fallback rate: requests can be shed.

use keyb_core::sim::{run_oracle, OracleParams};
use keyb_core::{Alphabet, Engine, EngineParams, LanguageModel};
use keyb_lm_llama::{LlamaConfig, LlamaLm};
use keyb_lm_ppm::PpmModel;

pub const HELD_OUT: &[&str] = &[
    "please call stella and ask her to bring these things with her from the store",
    "the council will meet on thursday to discuss the new housing proposal",
    "she poured the coffee slowly while reading the letter from her brother",
    "our flight leaves early in the morning so we should pack tonight",
    "the museum was quiet except for a group of students sketching the statues",
];

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Counts predictions (including oracle lookahead) and upgrades delivered.
struct Instrumented<L> {
    inner: L,
    requests: Arc<AtomicUsize>,
    upgrades: Arc<AtomicUsize>,
}

impl<L: LanguageModel> LanguageModel for Instrumented<L> {
    fn predict(&mut self, context: &[u8]) -> Vec<f64> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.inner.predict(context)
    }

    fn predict_with_priority(&mut self, context: &[u8], priority: f32) -> Vec<f64> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.inner.predict_with_priority(context, priority)
    }

    fn update_priorities(&mut self, priorities: &[(Vec<u8>, f32)]) {
        self.inner.update_priorities(priorities);
    }

    fn has_pending_work(&self) -> bool {
        self.inner.has_pending_work()
    }

    fn poll_upgrades(&mut self) -> Vec<(Vec<u8>, Vec<f64>)> {
        let u = self.inner.poll_upgrades();
        self.upgrades.fetch_add(u.len(), Ordering::Relaxed);
        u
    }

    fn frame_hint(&mut self, ctx: &[u8]) {
        self.inner.frame_hint(ctx);
    }

    fn release(&mut self, ctx: &[u8]) {
        self.inner.release(ctx);
    }

    fn learn(&mut self, context: &[u8], sym: u8) {
        self.inner.learn(context, sym);
    }

    fn unlearn(&mut self, context: &[u8], sym: u8) {
        self.inner.unlearn(context, sym);
    }

    fn alphabet_len(&self) -> usize {
        self.inner.alphabet_len()
    }
}

fn run(
    name: &str,
    mk: impl Fn(&Alphabet) -> Box<dyn LanguageModel>,
    realtime: bool,
    max_secs: f64,
) {
    println!("== {name} ==");
    let mut wpms = Vec::new();
    let mut all_completed = true;
    for (i, target) in HELD_OUT.iter().enumerate() {
        let alphabet = Alphabet::english_v1();
        let (requests, upgrades) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let lm = Box::new(Instrumented {
            inner: mk(&alphabet),
            requests: requests.clone(),
            upgrades: upgrades.clone(),
        });
        let mut e = Engine::new(alphabet, lm, EngineParams::default());
        e.set_viewport_px(800.0);
        e.speed_bits = 6.0;
        let params = OracleParams {
            realtime,
            max_secs,
            ..Default::default()
        };
        let r = run_oracle(&mut e, target, &params, 42 + i as u64);
        let (req, upg) = (
            requests.load(Ordering::Relaxed),
            upgrades.load(Ordering::Relaxed),
        );
        println!(
            "[{}] completed={} chars={:3} secs={:6.1} wpm={:5.1} upgrades/predict={:4.1}%  \"{}...\"",
            i,
            r.completed,
            r.chars,
            r.secs,
            r.wpm,
            100.0 * upg as f64 / req.max(1) as f64,
            &target[..target.len().min(40)]
        );
        all_completed &= r.completed;
        wpms.push(r.wpm);
    }
    let mean = wpms.iter().sum::<f64>() / wpms.len() as f64;
    println!("{name} held-out mean: {mean:.1} WPM  (all completed: {all_completed})\n");
}

/// Score the intended next character, not the next tokenizer-specific token.
/// Use a fresh model per sentence, no user learning, and wait for the real
/// upgrade (never accidentally score a PPM cache miss as an LLM prediction).
fn score_prefixes(cfg: LlamaConfig) {
    use std::time::{Duration, Instant};
    let alphabet = Alphabet::english_v1();
    let mut bits = 0.0;
    let mut ppm_bits = 0.0;
    let mut count = 0;
    for text in HELD_OUT {
        let syms = alphabet.encode(text);
        let mut lm = LlamaLm::new(&alphabet, cfg.clone()).expect("model loads");
        let mut ppm = PpmModel::seeded(&alphabet);
        // Longest prefix first, empty prefix last: the idle worker speculates
        // from the empty hint only once that prefix has been computed. Every
        // prefix is thus a new request with an observable upgrade.
        for i in (0..syms.len()).rev() {
            let ctx = &syms[..i];
            let next = syms[i] as usize;
            lm.predict(ctx);
            let start = Instant::now();
            let dist = loop {
                if let Some((_, dist)) = lm.poll_upgrades().into_iter().find(|(k, _)| k == ctx) {
                    break dist;
                }
                assert!(
                    start.elapsed() < Duration::from_secs(10),
                    "no upgrade for {ctx:?}"
                );
                std::thread::sleep(Duration::from_millis(1));
            };
            bits -= dist[next].log2();
            ppm_bits -= ppm.predict(ctx)[next].log2();
            count += 1;
        }
    }
    println!(
        "{count} characters: LLM blend {:.3} bits/char; seeded PPM {:.3} bits/char",
        bits / count as f64,
        ppm_bits / count as f64
    );
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "both".into());
    if mode == "score" {
        score_prefixes(LlamaConfig::default());
        return;
    }
    let max_secs = std::env::args()
        .nth(2)
        .map_or(OracleParams::default().max_secs, |s| {
            s.parse::<f64>()
                .expect("timeout must be a positive number of seconds")
        });
    assert!(max_secs.is_finite() && max_secs > 0.0, "invalid timeout");
    if mode == "ppm" || mode == "both" {
        run("ppm", |a| Box::new(PpmModel::seeded(a)), false, max_secs);
    }
    if mode == "llama" || mode == "both" {
        let cfg = LlamaConfig::default();
        if !cfg.model_path.exists() {
            eprintln!("no model at {}", cfg.model_path.display());
            std::process::exit(1);
        }
        run(
            "llama (realtime)",
            move |a| Box::new(LlamaLm::new(a, cfg.clone()).expect("model loads")),
            true,
            max_secs,
        );
    }
}
