//! The fixtures match the GGUF headers they were dumped from, and a seed fixes a trace whose
//! sweeps have the shape a forward pass has. The fixture check skips when a model is not on
//! this machine; the trace checks run on the committed fixtures alone.

use std::path::PathBuf;

use super::workload::{
    Builder, EMBEDDING, EXPANSION, ModelTable, RERANKER, Sweeper, Trace, Workload, generate, specs,
    working_set,
};
use super::*;
use crate::gguf::TensorId;
use crate::loader::ledger::{PAGE_SIZE, TensorSpec};

const WORKLOADS: [Workload; 4] = [
    Workload::Chat,
    Workload::Rerank,
    Workload::Qmd,
    Workload::EmbedHeavy,
];

fn model_path(file: &str) -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
        .join(".cache/qmd/models")
        .join(file)
}

#[test]
fn fixtures_match_the_gguf_headers() {
    for (file, tsv) in MODEL_FILES.iter().zip(MODEL_TSVS) {
        let path = model_path(file);
        if !path.exists() {
            eprintln!("skipping: {} not present", path.display());
            continue;
        }
        assert_eq!(dump_index(&path).unwrap(), tsv, "{file}");
    }
}

#[test]
fn fixtures_round_trip_through_tsv() {
    for (model, tsv) in fixtures().iter().zip(MODEL_TSVS) {
        assert_eq!(model.to_tsv(), tsv);
    }
}

#[test]
fn a_tensor_outside_the_execution_order_is_an_error() {
    let tsv = format!("{}mystery.weight\t0\t1\n", MODEL_TSVS[RERANKER]);
    assert!(ModelTable::from_tsv(&tsv).is_err());
    assert!(ModelTable::from_tsv(&MODEL_TSVS[RERANKER].replace("qwen3", "llama")).is_err());
}

#[test]
fn a_duplicate_tensor_name_is_an_error() {
    let first = MODEL_TSVS[RERANKER].lines().nth(1).unwrap();
    let tsv = format!("{}{first}\n", MODEL_TSVS[RERANKER]);
    assert!(ModelTable::from_tsv(&tsv).is_err());
}

#[test]
fn a_page_shared_by_two_tensors_is_counted_once() {
    let specs = [
        TensorSpec::from_byte_range(0..PAGE_SIZE + 1, None),
        TensorSpec::from_byte_range(PAGE_SIZE + 1..2 * PAGE_SIZE + 1, None),
    ];
    let ids = [TensorId(0), TensorId(1)];
    assert_eq!(working_set(&specs, &ids), 3 * PAGE_SIZE);
    assert_eq!(
        working_set(&specs, &[ids[1], ids[0], ids[1]]),
        3 * PAGE_SIZE
    );
}

#[test]
fn a_seed_fixes_the_trace_and_a_new_seed_changes_it() {
    let models = fixtures();
    for w in WORKLOADS {
        let a = generate(&models, w, 7);
        let b = generate(&models, w, 7);
        let c = generate(&models, w, 8);
        assert_eq!(a.accesses, b.accesses);
        assert_eq!(a.working_set, b.working_set);
        assert_ne!(a.accesses, c.accesses);
    }
}

/// One forward pass found in a trace: the model it ran on and whether it read the head.
#[derive(Debug, PartialEq)]
struct Pass {
    start: usize,
    model: usize,
    head: bool,
}

/// Split a trace into passes, asserting each has the shape of a forward pass: every block
/// tensor once in block order, then either no head or every head tensor once. No pass reads
/// `token_embd`.
fn passes(models: &[ModelTable; 3], trace: &Trace) -> Vec<Pass> {
    let mut starts = vec![];
    let mut n = 0;
    for m in models {
        starts.push(n);
        n += m.tensors().len();
    }
    let locate = |i: usize| {
        let k = starts.iter().rposition(|&s| s <= i).unwrap();
        (k, &models[k].tensors()[i - starts[k]].name)
    };
    let is_block = |name: &str| name.starts_with("blk.");

    let ids: Vec<_> = trace.accesses.iter().map(|t| locate(t.index())).collect();
    assert!(ids.iter().all(|(_, n)| *n != "token_embd.weight"));

    let mut out = vec![];
    let mut i = 0;
    while i < ids.len() {
        let start = i;
        let k = ids[i].0;
        let blocks: Vec<&String> = models[k]
            .tensors()
            .iter()
            .map(|t| &t.name)
            .filter(|n| is_block(n))
            .collect();
        let mut tensors = std::collections::BTreeSet::new();
        let mut head_set = std::collections::BTreeSet::new();
        let mut last_block = 0;
        for &(kj, name) in &ids[i..i + blocks.len()] {
            assert_eq!(kj, k, "a pass stays on one model");
            let b: u32 = name.split('.').nth(1).unwrap().parse().unwrap();
            assert!(b >= last_block, "blocks in order: {name}");
            last_block = b;
            assert!(tensors.insert(name), "{name} twice in a pass");
        }
        assert_eq!(tensors.len(), blocks.len());
        i += blocks.len();
        let head_start = i;
        while i < ids.len() && ids[i].0 == k && !is_block(ids[i].1) {
            assert!(head_set.insert(ids[i].1), "{} twice in a pass", ids[i].1);
            i += 1;
        }
        let expected: std::collections::BTreeSet<&String> = models[k]
            .tensors()
            .iter()
            .map(|t| &t.name)
            .filter(|n| !is_block(n) && *n != "token_embd.weight")
            .collect();
        let head = i > head_start;
        assert!(
            !head || head_set == expected,
            "a head is whole: {head_set:?}"
        );
        assert!(!head || ids[head_start].1 == "output_norm.weight");
        out.push(Pass {
            start,
            model: k,
            head,
        });
    }
    out
}

#[test]
fn every_sweep_has_the_shape_of_a_forward_pass() {
    let models = fixtures();
    for w in WORKLOADS {
        let trace = generate(&models, w, 7);
        let ps = passes(&models, &trace);
        assert_eq!(ps.len(), trace.sweep_starts.len());
        let starts: Vec<_> = ps.iter().map(|p| p.start).collect();
        assert_eq!(starts, trace.sweep_starts);
    }
}

#[test]
fn each_workload_runs_the_models_it_names() {
    let models = fixtures();
    let used = |w, k| {
        passes(&models, &generate(&models, w, 7))
            .iter()
            .any(|p| p.model == k)
    };
    assert_eq!(
        [EXPANSION, RERANKER, EMBEDDING].map(|k| used(Workload::Chat, k)),
        [true, false, false]
    );
    assert_eq!(
        [EXPANSION, RERANKER, EMBEDDING].map(|k| used(Workload::Rerank, k)),
        [false, true, false]
    );
    assert_eq!(
        [EXPANSION, RERANKER, EMBEDDING].map(|k| used(Workload::Qmd, k)),
        [true, true, true]
    );
    assert_eq!(
        [EXPANSION, RERANKER, EMBEDDING].map(|k| used(Workload::EmbedHeavy, k)),
        [true, false, true]
    );
}

#[test]
fn only_the_last_prompt_ubatch_reads_the_head() {
    let models = fixtures();
    let m = Sweeper::new(&models[EXPANSION], 0);
    let shape = |tokens| {
        let mut b = Builder::default();
        b.prompt(&m, tokens);
        let trace = Trace {
            specs: vec![],
            accesses: b.accesses,
            sweep_starts: b.sweep_starts,
            working_set: 0,
        };
        let ps = passes(&models, &trace);
        ps.iter().map(|p| p.head).collect::<Vec<_>>()
    };
    assert_eq!(shape(20), [true]);
    assert_eq!(shape(512), [true]);
    assert_eq!(shape(513), [false, true]);
    assert_eq!(shape(1500), [false, false, true]);
}

/// What a patched `llama-eval-callback` read on Metal for each of [`MODEL_FILES`]: one prompt ubatch, then
/// one decode step. `docs/design/probes/stage4_recorded/` has the patch and the reducer.
const RECORDED: [&str; 3] = [
    include_str!("recorded/query-expansion-1.7b-q4_k_m.txt"),
    include_str!("recorded/qwen3-reranker-0.6b-q8_0.txt"),
    include_str!("recorded/embeddinggemma-300m-q8_0.txt"),
];

/// The weight names after each `# pass <name>` line of a recorded fixture.
fn recorded_passes(txt: &str) -> Vec<(&str, Vec<&str>)> {
    let mut out: Vec<(&str, Vec<&str>)> = vec![];
    for line in txt.lines() {
        if let Some(name) = line.strip_prefix("# pass ") {
            out.push((name, vec![]));
        } else if !line.starts_with('#') {
            out.last_mut().expect("a pass header first").1.push(line);
        }
    }
    out
}

#[test]
fn a_sweep_reads_weights_in_the_order_llama_cpp_was_recorded_reading_them() {
    let models = fixtures();
    for (k, txt) in RECORDED.iter().enumerate() {
        let m = Sweeper::new(&models[k], 0);
        let mut prompt = Builder::default();
        prompt.prompt(&m, 8);
        let mut decode = Builder::default();
        decode.decode(&m, 1);
        let generated = [("prompt", prompt), ("decode", decode)].map(|(pass, b)| {
            let names: Vec<&str> = b
                .accesses
                .iter()
                .map(|t| models[k].tensors()[t.index()].name.as_str())
                .collect();
            (pass, names)
        });
        let recorded = recorded_passes(txt);
        assert_eq!(recorded.len(), generated.len(), "{}", MODEL_FILES[k]);
        for ((pass, want), (gpass, got)) in recorded.iter().zip(&generated) {
            assert_eq!(pass, gpass);
            let i = (0..want.len().max(got.len())).find(|&i| want.get(i) != got.get(i));
            assert!(
                i.is_none(),
                "{} {pass} pass: access {} is {:?}, llama.cpp read {:?}",
                MODEL_FILES[k],
                i.unwrap_or(0),
                i.and_then(|i| got.get(i)),
                i.and_then(|i| want.get(i)),
            );
        }
    }
}

#[test]
fn the_chat_working_set_is_the_design_figure() {
    let models = fixtures();
    let mb = generate(&models, Workload::Chat, 7).working_set as f64 / 1e6;
    assert!((1100.0..1115.0).contains(&mb), "{mb} MB, design says 1107");
}

#[test]
fn sweeps_from_counts_sweeps_starting_in_the_window() {
    let trace = Trace {
        specs: vec![],
        accesses: vec![],
        sweep_starts: vec![0, 3, 5, 9],
        working_set: 0,
    };
    assert_eq!(trace.sweeps_from(0), 4);
    assert_eq!(
        trace.sweeps_from(3),
        3,
        "a sweep starting at the boundary counts"
    );
    assert_eq!(trace.sweeps_from(4), 2, "a straddling sweep does not");
    assert_eq!(trace.sweeps_from(10), 0);
}

#[test]
fn the_window_counts_the_sweeps_a_mixed_trace_was_built_with() {
    let models = fixtures();
    let (specs, bases) = specs(&models);
    let [exp, rerank, embed] =
        [EXPANSION, RERANKER, EMBEDDING].map(|k| Sweeper::new(&models[k], bases[k]));
    let mut b = Builder::default();
    // Four identical rounds of six sweeps, three of them head-less prompt ubatches. A quarter of
    // the accesses ends exactly at the second round, so the window holds three rounds.
    for _ in 0..4 {
        b.prompt(&exp, 1500);
        b.prompt(&rerank, 600);
        b.prompt(&embed, 1);
    }
    assert_eq!(b.sweep_starts.len(), 24);
    let working_set = working_set(&specs, &b.accesses);
    let trace = Trace {
        specs,
        accesses: b.accesses,
        sweep_starts: b.sweep_starts,
        working_set,
    };
    assert_eq!(warmup(&trace), trace.accesses.len() / 4);
    let scores = score(&trace, 50, || Box::new(Lru::without_prefetch()));
    assert_eq!(scores.sweeps, 18);
    assert_eq!(
        scores.mb_per_sweep(scores.lru),
        scores.lru.bytes_read as f64 / 1e6 / 18.0
    );
}

fn score_of(hit_rate: f64, bytes_read: u64) -> Score {
    Score {
        hit_rate,
        bytes_read,
    }
}

/// A row that passes every item: the predictor out-hits LRU and MRU and reads 10% less than
/// LRU with block prefetch. Tests change one field at a time.
fn passing_row(workload: Workload) -> Row {
    Row {
        workload,
        seed: 0,
        working_set: 0,
        budget_pct: 50,
        scores: Scores {
            sweeps: 1,
            lru: score_of(0.5, 20_000),
            lru_block: score_of(0.7, 10_000),
            mru: score_of(0.4, 20_000),
            predictor: score_of(0.6, 9_000),
            belady: score_of(0.8, 8_000),
        },
    }
}

#[test]
fn a_row_that_beats_every_reference_fails_nothing() {
    assert_eq!(passing_row(Workload::Qmd).failed(), vec![]);
}

#[test]
fn item_1_fails_when_the_predictor_ties_or_trails_lru() {
    for hit_rate in [0.5, 0.4] {
        let mut row = passing_row(Workload::Chat);
        row.scores.predictor.hit_rate = hit_rate;
        assert_eq!(row.failed(), vec![Bar::HitRateOverLru]);
    }
}

#[test]
fn item_2_needs_ten_percent_fewer_bytes_than_lru_with_block() {
    let mut row = passing_row(Workload::Chat);
    row.scores.predictor.bytes_read = 9_001;
    assert_eq!(row.failed(), vec![Bar::BytesUnderLruBlock]);
    row.scores.predictor.bytes_read = 9_000;
    assert_eq!(row.failed(), vec![]);
}

#[test]
fn item_2_falls_back_to_belady_only_where_belady_misses_ten_percent() {
    let mut row = passing_row(Workload::Chat);
    // Belady reads 5% fewer than LRU + block, so the predictor may read 1% more than Belady.
    row.scores.belady.bytes_read = 9_500;
    row.scores.predictor.bytes_read = 9_594;
    assert_eq!(row.failed(), vec![]);
    row.scores.predictor.bytes_read = 9_597;
    assert_eq!(row.failed(), vec![Bar::BytesUnderLruBlock]);
    // Belady reads 10% fewer: the fallback is off, and 1% over Belady is not enough.
    row.scores.belady.bytes_read = 8_950;
    row.scores.predictor.bytes_read = 9_020;
    assert_eq!(row.failed(), vec![Bar::BytesUnderLruBlock]);
}

#[test]
fn item_3_fails_a_qmd_row_that_ties_or_trails_mru() {
    for hit_rate in [0.6, 0.7] {
        let mut row = passing_row(Workload::Qmd);
        row.scores.mru.hit_rate = hit_rate;
        assert_eq!(row.failed(), vec![Bar::HitRateOverMru]);
    }
}

#[test]
fn item_3_is_not_applied_off_qmd() {
    for workload in [Workload::Chat, Workload::Rerank, Workload::EmbedHeavy] {
        let mut row = passing_row(workload);
        row.scores.mru.hit_rate = 0.9;
        assert_eq!(row.failed(), vec![]);
    }
}
