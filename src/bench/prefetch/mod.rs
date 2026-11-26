//! Stage 4: does a learned policy beat LRU on a recorded access trace? This module holds the
//! workload generator, the model tables it replays, the reference policies, and the check that
//! scores them on the held-out traces; see `docs/design/stage4-prefetch.md`.

use std::{error::Error, fmt, fs::File, path::Path};

use serde::Serialize;

use crate::gguf;
use crate::loader::policy::{HitStats, Lru, ResidencyPolicy, simulate};

pub mod oracle;
pub mod workload;

use oracle::{Belady, Mru};
use workload::{ModelTable, Trace, Workload, generate};

/// The traces that decide the bar. None of them ran before this check existed: the design was
/// tuned on seeds below 1000, and `EmbedHeavy` is a workload the tuning never ran.
pub const HELD_OUT: &[(Workload, u64)] = &[
    (Workload::Chat, 1000),
    (Workload::Rerank, 1001),
    (Workload::Qmd, 1002),
    (Workload::Qmd, 1003),
    (Workload::EmbedHeavy, 1004),
];

/// Budgets, as percentages of a trace's working set.
pub const BUDGETS: [u64; 3] = [25, 50, 75];

/// Builds a fresh predictor for one replay.
pub type Predictor = fn() -> Box<dyn ResidencyPolicy>;

/// One policy's result on the scored window.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Score {
    pub hit_rate: f64,
    pub bytes_read: u64,
}

impl Score {
    fn new(stats: &HitStats) -> Self {
        Self {
            hit_rate: stats.hit_rate(),
            bytes_read: stats.bytes_read,
        }
    }
}

/// Every policy on one trace at one budget, scored on the same window.
#[derive(Debug, Serialize)]
pub struct Scores {
    /// Sweeps that start inside the scored window. MB per sweep divides by this.
    pub sweeps: u64,
    /// LRU without prefetch.
    pub lru: Score,
    /// LRU with block prefetch, the loader's default. Its hit rate is mostly synchronous prefetch.
    pub lru_block: Score,
    pub mru: Score,
    pub predictor: Score,
    /// A reference, not a ceiling: with tensors of unequal size it is not optimal.
    pub belady: Score,
}

impl Scores {
    pub fn mb_per_sweep(&self, s: Score) -> f64 {
        s.bytes_read as f64 / 1e6 / self.sweeps as f64
    }
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub workload: Workload,
    pub seed: u64,
    pub working_set: u64,
    pub budget_pct: u64,
    #[serde(flatten)]
    pub scores: Scores,
}

/// An item of the bar in section 4 of the design.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar {
    /// Item 1: a higher hit rate than LRU, prefetch off for both.
    HitRateOverLru,
    /// Item 2: at least 10% fewer bytes than LRU with block prefetch. Where Belady does not reach
    /// 10% fewer, at most 1% more than Belady instead.
    BytesUnderLruBlock,
    /// Item 3: on `qmd`, a higher hit rate than MRU.
    HitRateOverMru,
}

impl fmt::Display for Bar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Bar::HitRateOverLru => "1",
            Bar::BytesUnderLruBlock => "2",
            Bar::HitRateOverMru => "3",
        })
    }
}

impl Row {
    /// The bar items this row fails.
    pub fn failed(&self) -> Vec<Bar> {
        let s = &self.scores;
        let ten_under = |b: u64| b as f64 <= 0.9 * s.lru_block.bytes_read as f64;
        let bytes_ok = ten_under(s.predictor.bytes_read)
            || (!ten_under(s.belady.bytes_read)
                && s.predictor.bytes_read as f64 <= 1.01 * s.belady.bytes_read as f64);
        let mut failed = vec![];
        if s.predictor.hit_rate <= s.lru.hit_rate {
            failed.push(Bar::HitRateOverLru);
        }
        if !bytes_ok {
            failed.push(Bar::BytesUnderLruBlock);
        }
        if self.workload == Workload::Qmd && s.predictor.hit_rate <= s.mru.hit_rate {
            failed.push(Bar::HitRateOverMru);
        }
        failed
    }
}

/// The first access scored: the first sweep start at or after a quarter of the accesses, so
/// the window holds whole sweeps.
pub fn warmup(trace: &Trace) -> usize {
    let len = trace.accesses.len();
    trace
        .sweep_starts
        .iter()
        .copied()
        .find(|&s| s * 4 >= len)
        .unwrap_or(len)
}

pub fn score(trace: &Trace, budget_pct: u64, predictor: Predictor) -> Scores {
    let budget = trace.working_set * budget_pct / 100;
    let warmup = warmup(trace);
    let run = |p: Box<dyn ResidencyPolicy>| {
        Score::new(&simulate(p, &trace.specs, &trace.accesses, budget, warmup))
    };
    Scores {
        sweeps: trace.sweeps_from(warmup),
        lru: run(Box::new(Lru::without_prefetch())),
        lru_block: run(Box::new(Lru::new())),
        mru: run(Box::<Mru>::default()),
        predictor: run(predictor()),
        belady: run(Box::new(Belady::new(&trace.accesses, trace.specs.len()))),
    }
}

/// Every trace at every budget, generated from the committed fixtures.
pub fn run(traces: &[(Workload, u64)], predictor: Predictor) -> Vec<Row> {
    let models = fixtures();
    traces
        .iter()
        .flat_map(|&(workload, seed)| {
            let trace = generate(&models, workload, seed);
            BUDGETS.map(|budget_pct| Row {
                workload,
                seed,
                working_set: trace.working_set,
                budget_pct,
                scores: score(&trace, budget_pct, predictor),
            })
        })
        .collect()
}

/// The rows that fail the bar, with the items each fails. Empty means the bar holds.
pub fn check(rows: &[Row]) -> Vec<(&Row, Vec<Bar>)> {
    rows.iter()
        .map(|r| (r, r.failed()))
        .filter(|(_, f)| !f.is_empty())
        .collect()
}

/// Hit rate / MB read per sweep for every policy. A star marks a hit rate made of synchronous
/// prefetches.
pub fn to_markdown(rows: &[Row]) -> String {
    let mut out = String::from(
        "| trace | budget | scored sweeps | LRU | LRU + block | MRU | ReuseInterval | Belady (reference) | fails |\n\
         |---|---|---|---|---|---|---|---|---|\n",
    );
    for r in rows {
        let s = &r.scores;
        let cell =
            |x: Score, star: &str| format!("{:.3}{star} / {:.1}", x.hit_rate, s.mb_per_sweep(x));
        let failed = r.failed();
        let fails = if failed.is_empty() {
            "none".to_owned()
        } else {
            failed
                .iter()
                .map(Bar::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        out.push_str(&format!(
            "| {}, seed {} ({:.0} MB) | {}% | {} | {} | {} | {} | {} | {} | {fails} |\n",
            r.workload.name(),
            r.seed,
            r.working_set as f64 / 1e6,
            r.budget_pct,
            s.sweeps,
            cell(s.lru, ""),
            cell(s.lru_block, "*"),
            cell(s.mru, ""),
            cell(s.predictor, ""),
            cell(s.belady, ""),
        ));
    }
    out
}

/// The three qmd models, in the order `workload::generate` takes them: query expansion,
/// reranker, embedding. Regenerate one with `elastic bench prefetch --dump-index <gguf>`.
pub const MODEL_FILES: [&str; 3] = [
    "hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf",
    "hf_ggml-org_qwen3-reranker-0.6b-q8_0.gguf",
    "hf_ggml-org_embeddinggemma-300M-Q8_0.gguf",
];

const MODEL_TSVS: [&str; 3] = [
    include_str!("models/query-expansion-1.7b-q4_k_m.tsv"),
    include_str!("models/qwen3-reranker-0.6b-q8_0.tsv"),
    include_str!("models/embeddinggemma-300m-q8_0.tsv"),
];

/// The committed tensor tables of [`MODEL_FILES`].
pub fn fixtures() -> [ModelTable; 3] {
    MODEL_TSVS.map(|tsv| ModelTable::from_tsv(tsv).expect("committed fixture parses"))
}

/// The TSV of a GGUF file's tensor table, as committed under `models/`.
pub fn dump_index(path: &Path) -> Result<String, Box<dyn Error>> {
    let index = gguf::parse(&File::open(path)?)?;
    Ok(ModelTable::from_index(&index)?.to_tsv())
}

#[cfg(test)]
mod tests;
