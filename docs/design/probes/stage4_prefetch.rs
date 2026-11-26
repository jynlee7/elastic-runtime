//! Stage 4 design probe: replays transformer access order over real GGUF tensor lists through
//! `simulate`'s ledger and prints hit rate and MB read per sweep for each policy.
//!
//! To run it, copy it into `tests/` and pass the three qmd models, in this order:
//! MODELS=$M/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf:$M/hf_ggml-org_qwen3-reranker-0.6b-q8_0.gguf:$M/hf_ggml-org_embeddinggemma-300M-Q8_0.gguf \
//!   cargo test --release --test stage4_prefetch -- --ignored --nocapture
//! `DEAD=<n>` sets the dead-tensor rule, `QSEED=<n>` the qmd seed. Numbers are in
//! docs/design/stage4-prefetch.md.
use std::time::Duration;

use elastic::gguf::{self, ModelIndex, TensorId};
use elastic::loader::ledger::{Access, Intent, PAGE_SIZE, Residency, ResidencyView, TensorSpec};
use elastic::loader::policy::{Lru, ResidencyPolicy};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

const QWEN3: &[&str] = &[
    "attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
    "ffn_norm", "ffn_gate", "ffn_up", "ffn_down",
];
const GEMMA: &[&str] = &[
    "attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output",
    "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm",
];

/// One forward pass in execution order, token_embd excluded (row reads).
fn sweep(idx: &ModelIndex, base: u32, with_head: bool) -> Vec<TensorId> {
    let roles = if idx.architecture() == Some("gemma-embedding") { GEMMA } else { QWEN3 };
    let nblk = (0..).take_while(|&b| !idx.block_tensors(b).is_empty()).count() as u32;
    let mut out = vec![];
    let id = |n: &str| idx.by_name(n).map(|t| TensorId(t.0 + base));
    for b in 0..nblk {
        for r in roles {
            if let Some(t) = id(&format!("blk.{b}.{r}.weight")) {
                out.push(t);
            }
        }
    }
    if with_head {
        for n in ["output_norm.weight", "output.weight", "cls.output.weight", "dense_2.weight", "dense_3.weight"] {
            if let Some(t) = id(n) {
                out.push(t);
            }
        }
    }
    out
}

struct Models {
    idx: Vec<ModelIndex>,
    base: Vec<u32>,
    specs: Vec<TensorSpec>,
}

fn load(paths: &[String]) -> Models {
    let mut idx = vec![];
    let mut base = vec![];
    let mut specs = vec![];
    let mut page_off = 0u64;
    for (k, p) in paths.iter().enumerate() {
        let i = gguf::parse(&std::fs::File::open(p).unwrap()).unwrap();
        base.push(specs.len() as u32);
        for (_, t) in i.iter() {
            let mut s = TensorSpec::from_byte_range(t.offset..t.offset + t.len.0, t.block());
            s.pages = s.pages.start + page_off..s.pages.end + page_off;
            s.group = s.group.map(|g| g + 10_000 * k as u32);
            specs.push(s);
        }
        page_off += i.file_len().0.div_ceil(PAGE_SIZE);
        idx.push(i);
    }
    Models { idx, base, specs }
}

/// An access sequence and the index where each sweep starts.
#[derive(Default)]
struct Trace {
    seq: Vec<TensorId>,
    starts: Vec<usize>,
}
impl Trace {
    fn push(&mut self, sweep: Vec<TensorId>) {
        self.starts.push(self.seq.len());
        self.seq.extend(sweep);
    }
}

fn chat(m: &Models, k: usize, seed: u64, requests: usize) -> Trace {
    let mut r = Rng(seed);
    let mut out = Trace::default();
    for _ in 0..requests {
        let prompt = r.range(20, 1500);
        let ubatches = prompt.div_ceil(512);
        for u in 0..ubatches {
            out.push(sweep(&m.idx[k], m.base[k], u + 1 == ubatches));
        }
        for _ in 0..r.range(10, 120) {
            out.push(sweep(&m.idx[k], m.base[k], true));
        }
    }
    out
}

/// qmd query: expansion on model 0, embedding on model 2, rerank on model 1.
fn qmd(m: &Models, seed: u64, queries: usize) -> Trace {
    let mut r = Rng(seed);
    let mut out = Trace::default();
    for _ in 0..queries {
        out.push(sweep(&m.idx[0], m.base[0], true));
        for _ in 0..r.range(20, 80) {
            out.push(sweep(&m.idx[0], m.base[0], true));
        }
        for _ in 0..r.range(1, 3) {
            out.push(sweep(&m.idx[2], m.base[2], true));
        }
        for _ in 0..r.range(5, 20) {
            out.push(sweep(&m.idx[1], m.base[1], true));
        }
    }
    out
}

struct Mru {
    last: Vec<u64>,
}
impl ResidencyPolicy for Mru {
    fn on_access(&mut self, id: TensorId, _: bool, at: Duration) {
        self.last[id.index()] = at.as_nanos() as u64 + 1;
    }
    fn on_evict(&mut self, _: TensorId) {}
    fn choose_victim(&mut self, v: &ResidencyView<'_>) -> Option<TensorId> {
        v.evictable().max_by_key(|&id| (self.last[id.index()], id))
    }
}

struct Belady {
    next_use: Vec<u64>,
    nxt: Vec<u64>,
}
impl Belady {
    fn new(seq: &[TensorId], n: usize) -> Self {
        let mut next_use = vec![u64::MAX; seq.len()];
        let mut seen = vec![u64::MAX; n];
        for i in (0..seq.len()).rev() {
            next_use[i] = seen[seq[i].index()];
            seen[seq[i].index()] = i as u64;
        }
        Self { next_use, nxt: seen }
    }
}
impl ResidencyPolicy for Belady {
    fn on_access(&mut self, id: TensorId, _: bool, at: Duration) {
        self.nxt[id.index()] = self.next_use[at.as_nanos() as usize];
    }
    fn on_evict(&mut self, _: TensorId) {}
    fn choose_victim(&mut self, v: &ResidencyView<'_>) -> Option<TensorId> {
        v.evictable().max_by_key(|&id| (self.nxt[id.index()], id))
    }
}

/// Online reuse-interval predictor with successor prefetch.
struct Reuse {
    now: u64,
    last: Vec<Option<u64>>,
    interval: Vec<Option<u64>>,
    succ: Vec<Option<TensorId>>,
    prev: Option<TensorId>,
    prefetch: bool,
    dead_after: u64,
}
impl Reuse {
    fn new(n: usize, prefetch: bool) -> Self {
        Self { now: 0, last: vec![None; n], interval: vec![None; n], succ: vec![None; n], prev: None, prefetch, dead_after: std::env::var("DEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(2) }
    }
    /// Predicted next use; u64::MAX = not expected (never reused, or dead).
    fn predict(&self, id: TensorId) -> u64 {
        match (self.last[id.index()], self.interval[id.index()]) {
            (Some(l), Some(i)) => {
                if self.now - l > self.dead_after * i {
                    u64::MAX
                } else {
                    (l + i).max(self.now + 1)
                }
            }
            _ => u64::MAX,
        }
    }
    fn key(&self, id: TensorId) -> (u64, u64, TensorId) {
        (self.predict(id), self.last[id.index()].unwrap_or(0), id)
    }
}
impl ResidencyPolicy for Reuse {
    /// Time is this policy's own count of demand accesses, not `at`. The loader's `at` is wall
    /// time and includes reads and pauses, so intervals in it would not match intervals in steps.
    fn on_access(&mut self, id: TensorId, _: bool, _: Duration) {
        self.now += 1;
        let t = self.now;
        let i = id.index();
        if let Some(l) = self.last[i] {
            self.interval[i] = Some(t - l);
        }
        self.last[i] = Some(t);
        if let Some(p) = self.prev {
            self.succ[p.index()] = Some(id);
        }
        self.prev = Some(id);
    }
    fn on_evict(&mut self, _: TensorId) {}
    fn choose_victim(&mut self, v: &ResidencyView<'_>) -> Option<TensorId> {
        v.evictable().max_by_key(|&id| self.key(id))
    }
    fn prefetch_after(&mut self, id: TensorId, v: &ResidencyView<'_>) -> Vec<TensorId> {
        if !self.prefetch {
            return vec![];
        }
        let Some(c) = self.succ[id.index()] else { return vec![] };
        if v.state(c) != elastic::loader::ledger::TensorState::Cold {
            return vec![];
        }
        let free = v.budget_pages().saturating_sub(v.charged_pages());
        if free >= v.pages(c) {
            return vec![c];
        }
        // Worth it only if some evictable tensor is predicted to be needed later than c (now+1).
        // A demand load of c next step could evict `id` itself; prefetching now, with `id` pinned,
        // must not evict something needed sooner than `id`.
        let worst = v.evictable().map(|t| self.key(t)).max();
        match worst {
            Some(w) if w >= self.key(id) => vec![c],
            _ => vec![],
        }
    }
}

/// Offline: per-tensor Belady friendliness learned on a prefix, then frozen.
struct Table {
    friendly: Vec<u32>,
    last: Vec<u64>,
}
fn train_table(specs: &[TensorSpec], seq: &[TensorId], budget: u64, until: usize) -> Vec<u32> {
    let n = specs.len();
    // Hits per tensor under Belady over the training prefix.
    let mut hits = vec![0u32; n];
    let mut l2 = Residency::new(specs, budget, Box::new(Belady::new(&seq[..until], n)));
    for (i, &id) in seq[..until].iter().enumerate() {
        let at = Duration::from_nanos(i as u64);
        match l2.admit(id, Intent::Pin, at) {
            Ok(Access::Hit { .. }) => hits[id.index()] += 1,
            Ok(Access::Warm(_)) => { l2.warmed(id, at); }
            _ => {}
        }
        l2.unpin(id, at);
    }
    hits
}
impl ResidencyPolicy for Table {
    fn on_access(&mut self, id: TensorId, _: bool, at: Duration) {
        self.last[id.index()] = at.as_nanos() as u64 + 1;
    }
    fn on_evict(&mut self, _: TensorId) {}
    fn choose_victim(&mut self, v: &ResidencyView<'_>) -> Option<TensorId> {
        v.evictable().min_by_key(|&id| (self.friendly.get(id.index()).copied().unwrap_or(0), self.last[id.index()], id))
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    hits: u64,
    misses: u64,
    bytes_read: u64,
    prefetched_bytes: u64,
}

fn sim(policy: Box<dyn ResidencyPolicy>, specs: &[TensorSpec], seq: &[TensorId], budget: u64, score_from: usize) -> Stats {
    let mut l = Residency::new(specs, budget, policy);
    let mut s = Stats::default();
    for (i, &id) in seq.iter().enumerate() {
        let at = Duration::from_nanos(i as u64);
        let scored = i >= score_from;
        match l.admit(id, Intent::Pin, at) {
            Ok(Access::Hit { .. }) => s.hits += scored as u64,
            Ok(Access::Warm(a)) => {
                if scored {
                    s.misses += 1;
                    s.bytes_read += a.warm.len * PAGE_SIZE;
                }
                l.warmed(id, at);
            }
            _ => panic!("rejected"),
        }
        for t in l.prefetch_candidates(id) {
            if let Ok(Access::Warm(a)) = l.admit(t, Intent::Prefetch, at) {
                if scored {
                    s.bytes_read += a.warm.len * PAGE_SIZE;
                    s.prefetched_bytes += a.warm.len * PAGE_SIZE;
                }
                l.warmed(t, at);
            }
        }
        l.unpin(id, at);
    }
    s
}

/// Bytes of the distinct pages the trace touches. A page shared by two tensors counts once, as
/// the ledger charges it once.
fn working_set(specs: &[TensorSpec], seq: &[TensorId]) -> u64 {
    let mut seen = vec![false; specs.len()];
    let mut pages = std::collections::HashSet::new();
    for &t in seq {
        if !std::mem::replace(&mut seen[t.index()], true) {
            pages.extend(specs[t.index()].pages.clone());
        }
    }
    pages.len() as u64 * PAGE_SIZE
}

fn table(name: &str, m: &Models, t: &Trace) {
    let seq = &t.seq[..];
    let ws = working_set(&m.specs, seq);
    let n = m.specs.len();
    // Scoring starts at the first sweep boundary at or after a quarter of the accesses, so the
    // scored window holds whole sweeps and MB/sweep divides by the sweeps it actually holds.
    let first = t.starts.partition_point(|&s| s < seq.len() / 4);
    let score_from = t.starts[first];
    let scored_sweeps = (t.starts.len() - first) as f64;
    println!("\n## {name}: {} accesses, {} sweeps, working set {:.0} MB (scored from access {score_from}, {scored_sweeps} sweeps)", seq.len(), t.starts.len(), ws as f64 / 1e6);
    println!("{:>6} {:<22} {:>8} {:>12} {:>12}", "budget", "policy", "hit", "MB read/sweep", "MB pref/swp");
    for pct in [25, 50, 75] {
        let budget = ws * pct / 100;
        let rows: Vec<(&str, Box<dyn ResidencyPolicy>)> = vec![
            ("lru", Box::new(Lru::without_prefetch())),
            ("lru+block", Box::new(Lru::new())),
            ("mru", Box::new(Mru { last: vec![0; n] })),
            ("reuse (evict only)", Box::new(Reuse::new(n, false))),
            ("reuse+succ", Box::new(Reuse::new(n, true))),
            ("belady (no prefetch)", Box::new(Belady::new(seq, n))),
            ("table@same budget", Box::new(Table { friendly: train_table(&m.specs, seq, budget, score_from), last: vec![0; n] })),
            ("table@50% budget", Box::new(Table { friendly: train_table(&m.specs, seq, ws / 2, score_from), last: vec![0; n] })),
        ];
        for (pname, p) in rows {
            let s = sim(p, &m.specs, seq, budget, score_from);
            println!(
                "{:>5}% {:<22} {:>8.4} {:>12.1} {:>12.1}",
                pct,
                pname,
                s.hits as f64 / (s.hits + s.misses) as f64,
                s.bytes_read as f64 / 1e6 / scored_sweeps,
                s.prefetched_bytes as f64 / 1e6 / scored_sweeps
            );
        }
    }
}

#[test]
#[ignore]
fn proto() {
    let paths: Vec<String> = std::env::var("MODELS").unwrap().split(':').map(String::from).collect();
    let m = load(&paths);
    table("chat on qwen3-1.7B (seed 7)", &m, &chat(&m, 0, 7, 6));
    let qs: u64 = std::env::var("QSEED").ok().and_then(|v| v.parse().ok()).unwrap_or(11);
    table(&format!("qmd pipeline, shared budget (seed {qs})"), &m, &qmd(&m, qs, 6));
    table("chat on qwen3-reranker-0.6B (seed 3)", &m, &chat(&m, 1, 3, 6));
}
