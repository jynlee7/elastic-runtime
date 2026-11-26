//! A writer for synthetic GGUF v3 files, for this module's tests and later PRs' tests.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::{fs, io};

use super::{GgmlType, TensorInfo};
use crate::bench::sys::set_nocache;
use crate::stats::Bytes;

/// How much `write_streaming` writes per call, and so its whole memory cost.
const CHUNK: usize = 8 << 20;

struct Entry {
    name: String,
    type_id: u32,
    dims: Vec<u64>,
    /// Offset from the data start; laid out after the previous tensor when `None`.
    offset: Option<u64>,
    len: u64,
}

/// Builds a GGUF v3 file in memory. Tensor bytes are filled with the tensor's index plus one,
/// so tests can tell the tensors apart.
pub struct GgufBuilder {
    alignment: u32,
    architecture: Option<String>,
    entries: Vec<Entry>,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self {
            alignment: 32,
            architecture: Some("llama".into()),
            entries: Vec::new(),
        }
    }
}

impl GgufBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alignment(mut self, alignment: u32) -> Self {
        self.alignment = alignment;
        self
    }

    pub fn architecture(mut self, arch: Option<&str>) -> Self {
        self.architecture = arch.map(str::to_owned);
        self
    }

    /// Append a tensor after the previous one.
    pub fn tensor(mut self, name: &str, dtype: GgmlType, dims: &[u64]) -> Self {
        let len = dtype.tensor_bytes(dims).expect("dims must suit the type");
        self.entries.push(Entry {
            name: name.into(),
            type_id: dtype.id(),
            dims: dims.to_vec(),
            offset: None,
            len,
        });
        self
    }

    /// Append a tensor at an explicit offset from the data start, to build overlaps.
    pub fn tensor_at(mut self, name: &str, dtype: GgmlType, dims: &[u64], offset: u64) -> Self {
        self = self.tensor(name, dtype, dims);
        self.entries.last_mut().expect("just pushed").offset = Some(offset);
        self
    }

    /// Append a tensor with a raw type id, to build files with unknown types.
    pub fn tensor_raw_type(mut self, name: &str, type_id: u32, dims: &[u64]) -> Self {
        self.entries.push(Entry {
            name: name.into(),
            type_id,
            dims: dims.to_vec(),
            offset: None,
            len: 0,
        });
        self
    }

    /// The header, padded to the data start, and where every tensor sits after it.
    fn layout(&self) -> Layout {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        let mut kv_count = 4u64; // alignment, flag, tokens, scores
        if self.architecture.is_some() {
            kv_count += 1;
        }
        out.extend_from_slice(&kv_count.to_le_bytes());

        // Metadata of several shapes so skipping by type is exercised.
        if let Some(arch) = &self.architecture {
            put_str(&mut out, "general.architecture");
            out.extend_from_slice(&8u32.to_le_bytes());
            put_str(&mut out, arch);
        }
        put_str(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&self.alignment.to_le_bytes());
        put_str(&mut out, "synth.flag");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(1);
        put_str(&mut out, "synth.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&3u64.to_le_bytes());
        for tok in ["<s>", "</s>", "hello"] {
            put_str(&mut out, tok);
        }
        put_str(&mut out, "synth.scores");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&1.5f32.to_le_bytes());
        out.extend_from_slice(&2.5f32.to_le_bytes());

        let alignment = u64::from(self.alignment).max(1);
        let mut next = 0u64;
        let mut placed = Vec::new();
        for e in &self.entries {
            let offset = e.offset.unwrap_or(next);
            placed.push(offset);
            next = (offset + e.len).next_multiple_of(alignment);
            put_str(&mut out, &e.name);
            out.extend_from_slice(&(e.dims.len() as u32).to_le_bytes());
            for d in &e.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&e.type_id.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }

        let data_start = (out.len() as u64).next_multiple_of(alignment);
        out.resize(data_start as usize, 0);
        let data_len = self
            .entries
            .iter()
            .zip(&placed)
            .map(|(e, o)| o + e.len)
            .max()
            .unwrap_or(0);
        Layout {
            header: out,
            placed,
            data_len,
        }
    }

    pub fn build(&self) -> Vec<u8> {
        let Layout {
            mut header,
            placed,
            data_len,
        } = self.layout();
        let data_start = header.len();
        header.resize(data_start + data_len as usize, 0);
        for (i, (e, o)) in self.entries.iter().zip(&placed).enumerate() {
            let start = data_start + *o as usize;
            header[start..start + e.len as usize].fill(fill_byte(i));
        }
        header
    }

    /// The tensor table a parser must read back from this file.
    pub fn expected_table(&self) -> Vec<TensorInfo> {
        let layout = self.layout();
        let data_start = layout.header.len() as u64;
        self.entries
            .iter()
            .zip(&layout.placed)
            .map(|(e, o)| TensorInfo {
                name: e.name.clone(),
                dtype: GgmlType::from_id(e.type_id).expect("a known type"),
                dims: e.dims.clone(),
                offset: data_start + o,
                len: Bytes(e.len),
            })
            .collect()
    }

    /// Writes the file that `build` would return without holding its tensors in memory: one
    /// `CHUNK` buffer, and `F_NOCACHE` so the pages written do not stay resident. Tensors must
    /// be laid out in order without overlap, which `tensor` guarantees. Fails if `path` exists.
    /// The layout is checked before the file is created, and a failed write removes the file
    /// this call created, so a retry starts clean.
    pub fn write_streaming(&self, path: &Path) -> io::Result<()> {
        self.write_streaming_through(path, |file| file)
    }

    /// `write_streaming`, writing through `wrap(file)`; tests wrap the file to make writes fail.
    fn write_streaming_through<W: Write>(
        &self,
        path: &Path,
        wrap: impl FnOnce(fs::File) -> W,
    ) -> io::Result<()> {
        let layout = self.layout();
        self.check_no_overlap(&layout.placed)?;
        let file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        let written = set_nocache(&file).and_then(|()| self.stream(wrap(file), layout));
        if written.is_err() {
            let _ = fs::remove_file(path);
        }
        written
    }

    fn check_no_overlap(&self, placed: &[u64]) -> io::Result<()> {
        let mut end = 0u64;
        for (e, &offset) in self.entries.iter().zip(placed) {
            if offset < end {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("tensor {} overlaps the one before it", e.name),
                ));
            }
            end = offset + e.len;
        }
        Ok(())
    }

    fn stream<W: Write>(&self, mut out: W, layout: Layout) -> io::Result<()> {
        let Layout {
            header,
            placed,
            data_len,
        } = layout;
        out.write_all(&header)?;
        drop(header);

        let mut buf = vec![0u8; CHUNK];
        let mut written = 0u64;
        for (i, (e, &offset)) in self.entries.iter().zip(&placed).enumerate() {
            write_repeated(&mut out, &mut buf, 0, offset - written)?;
            write_repeated(&mut out, &mut buf, fill_byte(i), e.len)?;
            written = offset + e.len;
        }
        debug_assert_eq!(written, data_len);
        out.flush()
    }

    pub fn write_to(&self, path: &Path) -> io::Result<()> {
        fs::write(path, self.build())
    }
}

struct Layout {
    header: Vec<u8>,
    placed: Vec<u64>,
    data_len: u64,
}

/// The byte that fills the tensor at `index`, so tests can tell tensors apart.
fn fill_byte(index: usize) -> u8 {
    (index as u8).wrapping_add(1)
}

/// Writes `len` copies of `byte` through `buf`, refilling it only when its byte changes.
fn write_repeated(file: &mut impl Write, buf: &mut [u8], byte: u8, mut len: u64) -> io::Result<()> {
    if buf[0] != byte {
        buf.fill(byte);
    }
    while len > 0 {
        let n = len.min(buf.len() as u64) as usize;
        file.write_all(&buf[..n])?;
        len -= n as u64;
    }
    Ok(())
}

/// A llama-style model: `blocks` blocks of Q4_K attention and feed-forward weights, norms in
/// F32, and a Q4_K embedding and output matrix.
pub fn model_like(blocks: u32, hidden: u64, ffn: u64, vocab: u64) -> GgufBuilder {
    let kv = hidden / 4;
    let mut b = GgufBuilder::new().tensor("token_embd.weight", GgmlType::Q4K, &[hidden, vocab]);
    for n in 0..blocks {
        let t = |part: &str| format!("blk.{n}.{part}.weight");
        b = b
            .tensor(&t("attn_norm"), GgmlType::F32, &[hidden])
            .tensor(&t("attn_q"), GgmlType::Q4K, &[hidden, hidden])
            .tensor(&t("attn_k"), GgmlType::Q4K, &[hidden, kv])
            .tensor(&t("attn_v"), GgmlType::Q4K, &[hidden, kv])
            .tensor(&t("attn_output"), GgmlType::Q4K, &[hidden, hidden])
            .tensor(&t("ffn_norm"), GgmlType::F32, &[hidden])
            .tensor(&t("ffn_gate"), GgmlType::Q4K, &[hidden, ffn])
            .tensor(&t("ffn_up"), GgmlType::Q4K, &[hidden, ffn])
            .tensor(&t("ffn_down"), GgmlType::Q4K, &[ffn, hidden]);
    }
    b.tensor("output_norm.weight", GgmlType::F32, &[hidden])
        .tensor("output.weight", GgmlType::Q4K, &[hidden, vocab])
}

/// An 8B-shaped model (32 blocks, hidden 4096, vocabulary 128256) whose feed-forward width is
/// chosen so the file is within one width step of `size` bytes. A real 8B has width 14336 and is
/// about 4.5 GiB, so larger sizes widen it. Fails if `size` leaves less than one width step for
/// the feed-forward tensors.
pub fn model_8b_like(size: u64) -> Result<GgufBuilder, TooSmall> {
    const BLOCKS: u32 = 32;
    const HIDDEN: u64 = 4096;
    const VOCAB: u64 = 128_256;
    const STEP: u64 = 256;
    let fixed = model_like(BLOCKS, HIDDEN, 0, VOCAB).layout().data_len;
    let per_step = model_like(BLOCKS, HIDDEN, STEP, VOCAB).layout().data_len - fixed;
    let steps = size.saturating_sub(fixed) / per_step;
    if steps == 0 {
        return Err(TooSmall {
            min: Bytes(fixed + per_step),
        });
    }
    Ok(model_like(BLOCKS, HIDDEN, steps * STEP, VOCAB))
}

/// `model_8b_like` was asked for fewer bytes than the smallest model it can build.
#[derive(Debug)]
pub struct TooSmall {
    pub min: Bytes,
}

impl std::fmt::Display for TooSmall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "too small for an 8B-like model; the minimum is {} MiB",
            self.min.0.div_ceil(1 << 20)
        )
    }
}

impl std::error::Error for TooSmall {}

/// A representative model: a few types, two blocks, and tensors outside any block.
pub fn sample() -> GgufBuilder {
    GgufBuilder::new()
        .tensor("token_embd.weight", GgmlType::Q8_0, &[64, 8])
        .tensor("blk.0.attn_norm.weight", GgmlType::F32, &[64])
        .tensor("blk.0.attn_q.weight", GgmlType::Q4K, &[256, 4])
        .tensor("blk.1.attn_norm.weight", GgmlType::F16, &[64])
        .tensor("blk.1.attn_q.weight", GgmlType::Q6K, &[256, 2])
        .tensor("output_norm.weight", GgmlType::Bf16, &[64])
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// A file in the system temp dir, removed on drop.
pub struct TempFile(PathBuf);

impl TempFile {
    pub fn with_bytes(bytes: &[u8]) -> io::Result<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        // `create_new` refuses an existing name, including a symlink planted in a shared
        // temp dir, so the write can never follow a link to someone else's file.
        loop {
            let name = format!(
                "elastic-gguf-{}-{}.gguf",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            );
            let path = std::env::temp_dir().join(name);
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    io::Write::write_all(&mut file, bytes)?;
                    return Ok(Self(path));
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fails every write after `budget` bytes, as a full disk would.
    struct FullDisk {
        file: fs::File,
        budget: usize,
    }

    impl Write for FullDisk {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.budget == 0 {
                return Err(io::Error::other("no space left on device"));
            }
            let n = bytes.len().min(self.budget);
            self.budget -= n;
            self.file.write(&bytes[..n])
        }

        fn flush(&mut self) -> io::Result<()> {
            self.file.flush()
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("elastic-{name}-{}.gguf", std::process::id()));
        let _ = fs::remove_file(&path);
        path
    }

    #[test]
    fn a_write_failure_removes_the_file_and_a_retry_succeeds() {
        let model = GgufBuilder::new().tensor("a", GgmlType::F32, &[1024]);
        let path = scratch("stream-full");
        let err = model
            .write_streaming_through(&path, |file| FullDisk { file, budget: 100 })
            .unwrap_err();
        assert_eq!(err.to_string(), "no space left on device");
        assert!(!path.exists());

        model.write_streaming(&path).unwrap();
        assert!(fs::read(&path).unwrap() == model.build());
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn an_overlap_creates_no_file() {
        let model = GgufBuilder::new()
            .tensor("a", GgmlType::F32, &[64])
            .tensor_at("b", GgmlType::F32, &[64], 8);
        let path = scratch("stream-overlap");
        let err = model.write_streaming(&path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(!path.exists());
    }

    #[test]
    fn a_refused_existing_file_is_left_alone() {
        let path = scratch("stream-exists");
        fs::write(&path, b"keep").unwrap();
        let err = GgufBuilder::new().write_streaming(&path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&path).unwrap(), b"keep");
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_size_below_the_minimum_names_the_minimum() {
        let err = model_8b_like(320 << 20)
            .err()
            .expect("320 MiB is too small");
        assert!(err.to_string().contains("minimum is"), "{err}");
        let min = err.min;
        assert!(model_8b_like(min.0).is_ok());
        assert!(model_8b_like(min.0 - 1).is_err());
    }
}
