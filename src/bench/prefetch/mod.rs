//! Stage 4: does a learned policy beat LRU on a recorded access trace? This module holds the
//! workload generator, the model tables it replays, and the reference policies; see `docs/design/stage4-prefetch.md`.

use std::{error::Error, fs::File, path::Path};

use crate::gguf;

pub mod oracle;
pub mod workload;

use workload::ModelTable;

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
