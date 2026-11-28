//! The access sequence a transformer's forward pass makes over its weight tensors, generated from
//! a model's tensor table and a seed. Nothing here reads a model file: tables come from
//! [`ModelTable::from_index`] or from the committed TSV fixtures.

use std::{collections::HashMap, error::Error, fmt};

use crate::gguf::{ModelIndex, TensorId};
use crate::loader::ledger::{PAGE_SIZE, TensorSpec};

/// Tokens one forward pass takes (llama.cpp's default ubatch).
const UBATCH: u64 = 512;
/// Group ids of different models must not collide when their specs share one ledger.
const GROUP_STRIDE: u32 = 10_000;

const CHAT_REQUESTS: usize = 6;
const RERANK_BATCHES: usize = 6;
const QMD_QUERIES: usize = 6;
const EMBED_BATCHES: usize = 12;
/// A chat request follows every this many embedding batches in `EmbedHeavy`.
const EMBED_BATCHES_PER_CHAT: usize = 4;

/// Position of each model in the array every workload takes.
pub const EXPANSION: usize = 0;
pub const RERANKER: usize = 1;
pub const EMBEDDING: usize = 2;

/// Execution order inside a block, by tensor-name role, as a `llama-eval-callback` run of each
/// qmd model on the Metal backend recorded it (`recorded/`). The two architectures read Q, K and V
/// in different orders.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arch {
    Qwen3,
    GemmaEmbedding,
}

impl Arch {
    const ALL: [Arch; 2] = [Arch::Qwen3, Arch::GemmaEmbedding];

    /// The `general.architecture` string.
    pub fn name(self) -> &'static str {
        match self {
            Arch::Qwen3 => "qwen3",
            Arch::GemmaEmbedding => "gemma-embedding",
        }
    }

    pub fn from_name(name: &str) -> Result<Self, TableError> {
        Self::ALL
            .into_iter()
            .find(|a| a.name() == name)
            .ok_or_else(|| TableError(format!("unknown architecture {name:?}")))
    }

    fn roles(self) -> &'static [&'static str] {
        match self {
            Arch::Qwen3 => &[
                "attn_norm",
                "attn_q",
                "attn_v",
                "attn_k",
                "attn_q_norm",
                "attn_k_norm",
                "attn_output",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ],
            Arch::GemmaEmbedding => &[
                "attn_norm",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_q_norm",
                "attn_k_norm",
                "attn_output",
                "post_attention_norm",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
                "post_ffw_norm",
            ],
        }
    }

    /// The tensors read after the last block, in order. Which exist depends on the model.
    fn head(self) -> &'static [&'static str] {
        match self {
            Arch::Qwen3 => &["output_norm.weight", "output.weight", "cls.output.weight"],
            Arch::GemmaEmbedding => &["output_norm.weight", "dense_2.weight", "dense_3.weight"],
        }
    }
}

/// Inference reads a few rows of this per token. At tensor granularity one access would charge
/// all of it, so it is in the table and never in a trace.
const TOKEN_EMBD: &str = "token_embd.weight";

#[derive(Debug)]
pub struct TableError(String);

impl fmt::Display for TableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for TableError {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableRow {
    pub name: String,
    /// Absolute file offset.
    pub offset: u64,
    pub len: u64,
}

/// One model's tensors in file order, and the order a forward pass reads them in.
#[derive(Clone, Debug)]
pub struct ModelTable {
    arch: Arch,
    tensors: Vec<TableRow>,
    /// Indices into `tensors`: every block's tensors in block and role order.
    body: Vec<u32>,
    head: Vec<u32>,
}

impl ModelTable {
    /// Fails when a tensor is neither `token_embd`, a head tensor, nor a role of a contiguous
    /// run of complete blocks, so a new architecture cannot be silently swept in the wrong order.
    pub fn new(arch: Arch, tensors: Vec<TableRow>) -> Result<Self, TableError> {
        let mut by_name = HashMap::new();
        for (i, t) in tensors.iter().enumerate() {
            if by_name.insert(t.name.as_str(), i as u32).is_some() {
                return Err(TableError(format!("duplicate tensor {}", t.name)));
            }
        }
        let blocks = tensors.iter().filter_map(|t| block_of(&t.name)).max();
        let mut body = Vec::new();
        for b in 0..blocks.map_or(0, |m| m + 1) {
            for role in arch.roles() {
                let name = format!("blk.{b}.{role}.weight");
                let &i = by_name
                    .get(name.as_str())
                    .ok_or_else(|| TableError(format!("missing tensor {name}")))?;
                body.push(i);
            }
        }
        let head: Vec<u32> = arch
            .head()
            .iter()
            .filter_map(|n| by_name.get(n).copied())
            .collect();
        if head.is_empty() {
            return Err(TableError("no head tensors".into()));
        }
        if let Some(stray) = tensors.iter().find(|t| {
            let i = by_name[t.name.as_str()];
            t.name != TOKEN_EMBD && !body.contains(&i) && !head.contains(&i)
        }) {
            return Err(TableError(format!(
                "tensor {} is not in the {} execution order",
                stray.name,
                arch.name()
            )));
        }
        Ok(Self {
            arch,
            tensors,
            body,
            head,
        })
    }

    pub fn from_index(index: &ModelIndex) -> Result<Self, TableError> {
        let arch = Arch::from_name(index.architecture().unwrap_or("none"))?;
        let tensors = index
            .iter()
            .map(|(_, t)| TableRow {
                name: t.name.clone(),
                offset: t.offset,
                len: t.len.0,
            })
            .collect();
        Self::new(arch, tensors)
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    pub fn tensors(&self) -> &[TableRow] {
        &self.tensors
    }

    /// `# arch <name>`, then `name`, `offset` and `len` per tensor, tab-separated.
    pub fn to_tsv(&self) -> String {
        let mut out = format!("# arch {}\n", self.arch.name());
        for t in &self.tensors {
            out.push_str(&format!("{}\t{}\t{}\n", t.name, t.offset, t.len));
        }
        out
    }

    pub fn from_tsv(tsv: &str) -> Result<Self, TableError> {
        let mut lines = tsv.lines();
        let arch = lines
            .next()
            .and_then(|l| l.strip_prefix("# arch "))
            .ok_or_else(|| TableError("first line must be `# arch <name>`".into()))?;
        let tensors = lines
            .map(|l| {
                let mut f = l.split('\t');
                let (Some(name), Some(offset), Some(len), None) =
                    (f.next(), f.next(), f.next(), f.next())
                else {
                    return Err(TableError(format!("expected name, offset, len: {l:?}")));
                };
                let num = |s: &str| {
                    s.parse()
                        .map_err(|_| TableError(format!("bad number in {l:?}")))
                };
                Ok(TableRow {
                    name: name.to_owned(),
                    offset: num(offset)?,
                    len: num(len)?,
                })
            })
            .collect::<Result<_, _>>()?;
        Self::new(Arch::from_name(arch)?, tensors)
    }

    /// The end of the last tensor's last page, so another file's pages can follow without
    /// sharing one.
    fn pages(&self) -> u64 {
        let end = self.tensors.iter().map(|t| t.offset + t.len).max();
        end.unwrap_or(0).div_ceil(PAGE_SIZE)
    }
}

/// `N` for a tensor named `blk.N.<rest>`.
fn block_of(name: &str) -> Option<u32> {
    let (digits, _) = name.strip_prefix("blk.")?.split_once('.')?;
    digits.parse().ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Workload {
    /// Requests on the expansion model: prompts of 20 to 1500 tokens, then 10 to 120 decoded.
    Chat,
    /// Batches of prompt sweeps on the reranker.
    Rerank,
    /// The qmd query path on one budget: expansion, then embedding, then reranking.
    Qmd,
    /// Embedding batches with a chat request every few.
    EmbedHeavy,
}

impl Workload {
    pub fn name(self) -> &'static str {
        match self {
            Workload::Chat => "chat",
            Workload::Rerank => "rerank",
            Workload::Qmd => "qmd",
            Workload::EmbedHeavy => "embed-heavy",
        }
    }
}

pub struct Trace {
    /// Every tensor of all three models, with page and group offsets so one ledger can hold them.
    pub specs: Vec<TensorSpec>,
    pub accesses: Vec<TensorId>,
    /// Index in `accesses` where each sweep begins, ascending.
    pub sweep_starts: Vec<usize>,
    /// Bytes of the distinct tensors in `accesses`. Budgets are fractions of this.
    pub working_set: u64,
}

impl Trace {
    /// Sweeps that start at or after access `from`. A sweep straddling `from` is not counted.
    pub fn sweeps_from(&self, from: usize) -> u64 {
        (self.sweep_starts.len() - self.sweep_starts.partition_point(|&s| s < from)) as u64
    }
}

/// One model's sweep, as ids in the shared `specs`.
pub(super) struct Sweeper {
    body: Vec<TensorId>,
    head: Vec<TensorId>,
}

impl Sweeper {
    pub(super) fn new(model: &ModelTable, base: u32) -> Self {
        let ids = |v: &[u32]| v.iter().map(|&i| TensorId(base + i)).collect();
        Self {
            body: ids(&model.body),
            head: ids(&model.head),
        }
    }
}

#[derive(Default)]
pub(super) struct Builder {
    pub(super) accesses: Vec<TensorId>,
    pub(super) sweep_starts: Vec<usize>,
}

impl Builder {
    /// One forward pass. Only a pass that produces logits reads the head.
    fn sweep(&mut self, m: &Sweeper, logits: bool) {
        self.sweep_starts.push(self.accesses.len());
        self.accesses.extend(&m.body);
        if logits {
            self.accesses.extend(&m.head);
        }
    }

    /// A prompt is one sweep per ubatch, and only the last one reads the head.
    pub(super) fn prompt(&mut self, m: &Sweeper, tokens: u64) {
        let ubatches = tokens.div_ceil(UBATCH);
        for u in 1..=ubatches {
            self.sweep(m, u == ubatches);
        }
    }

    pub(super) fn decode(&mut self, m: &Sweeper, tokens: u64) {
        for _ in 0..tokens {
            self.sweep(m, true);
        }
    }

    fn chat_request(&mut self, m: &Sweeper, rng: &mut Rng) {
        let prompt = rng.range(20..=1500);
        self.prompt(m, prompt);
        let decoded = rng.range(10..=120);
        self.decode(m, decoded);
    }
}

pub fn generate(models: &[ModelTable; 3], workload: Workload, seed: u64) -> Trace {
    let (specs, bases) = specs(models);
    let [exp, rerank, embed] =
        [EXPANSION, RERANKER, EMBEDDING].map(|k| Sweeper::new(&models[k], bases[k]));
    let mut rng = Rng(seed);
    let mut b = Builder::default();
    match workload {
        Workload::Chat => {
            for _ in 0..CHAT_REQUESTS {
                b.chat_request(&exp, &mut rng);
            }
        }
        Workload::Rerank => {
            for _ in 0..RERANK_BATCHES {
                let n = rng.range(5..=20);
                b.decode(&rerank, n);
            }
        }
        Workload::Qmd => {
            for _ in 0..QMD_QUERIES {
                b.prompt(&exp, 1);
                let n = rng.range(20..=80);
                b.decode(&exp, n);
                let n = rng.range(1..=3);
                b.decode(&embed, n);
                let n = rng.range(5..=20);
                b.decode(&rerank, n);
            }
        }
        Workload::EmbedHeavy => {
            for i in 1..=EMBED_BATCHES {
                let n = rng.range(1..=3);
                b.decode(&embed, n);
                if i % EMBED_BATCHES_PER_CHAT == 0 {
                    b.chat_request(&exp, &mut rng);
                }
            }
        }
    }
    let working_set = working_set(&specs, &b.accesses);
    Trace {
        specs,
        accesses: b.accesses,
        sweep_starts: b.sweep_starts,
        working_set,
    }
}

/// The models' tensors back to back in one id space, each model's pages after the last's.
pub(super) fn specs(models: &[ModelTable; 3]) -> (Vec<TensorSpec>, [u32; 3]) {
    let mut specs = Vec::new();
    let mut bases = [0; 3];
    let mut page_off = 0;
    for (k, model) in models.iter().enumerate() {
        bases[k] = specs.len() as u32;
        for t in &model.tensors {
            let block = block_of(&t.name);
            let mut s = TensorSpec::from_byte_range(t.offset..t.offset + t.len, block);
            s.pages = s.pages.start + page_off..s.pages.end + page_off;
            s.group = s.group.map(|g| g + GROUP_STRIDE * k as u32);
            specs.push(s);
        }
        page_off += model.pages();
    }
    (specs, bases)
}

/// Bytes of the pages the accesses touch, counted the way the ledger charges: a page shared by
/// neighbouring tensors is one page.
pub(super) fn working_set(specs: &[TensorSpec], accesses: &[TensorId]) -> u64 {
    let mut ranges: Vec<_> = accesses
        .iter()
        .map(|t| specs[t.index()].pages.clone())
        .collect();
    ranges.sort_unstable_by_key(|r| r.start);
    let mut pages = 0;
    let mut covered = 0;
    for r in ranges.into_iter().filter(|r| r.start < r.end) {
        let start = r.start.max(covered);
        if r.end > start {
            pages += r.end - start;
            covered = r.end;
        }
    }
    pages * PAGE_SIZE
}

/// SplitMix64, so the crate takes no dependency and a seed means the same trace everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, r: std::ops::RangeInclusive<u64>) -> u64 {
        let (lo, hi) = r.into_inner();
        lo + self.next() % (hi - lo + 1)
    }
}
