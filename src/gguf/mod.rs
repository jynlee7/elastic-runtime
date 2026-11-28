//! Pure GGUF v3 parser: a file's header becomes an immutable [`ModelIndex`].
//!
//! The header is read with buffered reads, never mapped. Every length or count taken from the
//! file is checked against the bytes left in the file before it is used to allocate or skip,
//! so malformed input produces a [`GgufError`] and never a panic or a huge allocation.

mod types;

pub mod testutil;

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};

use crate::stats::Bytes;

pub use types::GgmlType;

const MAGIC: [u8; 4] = *b"GGUF";
const VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;
/// ggml's `GGML_MAX_DIMS`.
const MAX_DIMS: u32 = 4;
/// Longest tensor name or retained metadata string accepted.
const MAX_STRING: u64 = 1 << 20;
const MAX_ARRAY_DEPTH: u32 = 4;
/// Smallest encoded size of one key-value pair (empty key + value type) and of one tensor info.
const MIN_KV_BYTES: u64 = 8 + 4;
const MIN_TENSOR_INFO_BYTES: u64 = 8 + 4 + 4 + 8;

/// Index of a tensor in file order. The residency ledger, the policy and the trace use the same
/// id; they also build ids from raw numbers (a decoded trace, a simulation), so the field is public.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct TensorId(pub u32);

impl TensorId {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: GgmlType,
    pub dims: Vec<u64>,
    /// Absolute file offset.
    pub offset: u64,
    /// Byte length, from the type's block size and type size times the element count.
    pub len: Bytes,
}

impl TensorInfo {
    /// `N` for a tensor named `blk.N.<rest>`.
    pub fn block(&self) -> Option<u32> {
        let (digits, _) = self.name.strip_prefix("blk.")?.split_once('.')?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        digits.parse().ok()
    }
}

#[derive(Debug)]
pub struct ModelIndex {
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, TensorId>,
    blocks: HashMap<u32, Vec<TensorId>>,
    file_len: Bytes,
    data_start: u64,
    alignment: u64,
    architecture: Option<String>,
}

impl ModelIndex {
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn get(&self, id: TensorId) -> &TensorInfo {
        &self.tensors[id.index()]
    }

    pub fn by_name(&self, name: &str) -> Option<TensorId> {
        self.by_name.get(name).copied()
    }

    /// Tensors in file order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (TensorId, &TensorInfo)> {
        self.tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (TensorId(i as u32), t))
    }

    /// Every tensor of `blk.N`, in file order.
    pub fn block_tensors(&self, n: u32) -> &[TensorId] {
        self.blocks.get(&n).map_or(&[], Vec::as_slice)
    }

    /// The `blk.N` group a tensor belongs to, itself included. Empty for tensors outside any block.
    pub fn block_group(&self, id: TensorId) -> &[TensorId] {
        self.get(id).block().map_or(&[], |n| self.block_tensors(n))
    }

    pub fn file_len(&self) -> Bytes {
        self.file_len
    }

    /// Absolute offset where the tensor data section starts (already aligned).
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// `general.architecture`, when present.
    pub fn architecture(&self) -> Option<&str> {
        self.architecture.as_deref()
    }
}

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    /// A read or skip of `need` bytes at `at` would pass the end of the file.
    Truncated {
        at: u64,
        need: u64,
    },
    /// A count that cannot fit in the bytes left in the file.
    AbsurdCount {
        what: &'static str,
        count: u64,
    },
    UnknownMetadataType(u32),
    UnknownTensorType {
        tensor: String,
        id: u32,
    },
    BadMetadata(&'static str),
    BadTensor {
        tensor: String,
        why: &'static str,
    },
    DuplicateTensor(String),
    SpanPastEof {
        tensor: String,
        end: u64,
        file_len: u64,
    },
    Overlap {
        a: String,
        b: String,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::BadMagic(m) => write!(f, "not a GGUF file (magic {m:?})"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::Truncated { at, need } => {
                write!(f, "truncated: need {need} bytes at offset {at}")
            }
            Self::AbsurdCount { what, count } => {
                write!(f, "{what} count {count} cannot fit in the file")
            }
            Self::UnknownMetadataType(t) => write!(f, "unknown metadata value type {t}"),
            Self::UnknownTensorType { tensor, id } => {
                write!(f, "tensor {tensor:?} has unknown ggml type {id}")
            }
            Self::BadMetadata(why) => write!(f, "bad metadata: {why}"),
            Self::BadTensor { tensor, why } => write!(f, "bad tensor {tensor:?}: {why}"),
            Self::DuplicateTensor(n) => write!(f, "duplicate tensor name {n:?}"),
            Self::SpanPastEof {
                tensor,
                end,
                file_len,
            } => {
                write!(
                    f,
                    "tensor {tensor:?} ends at {end}, past file length {file_len}"
                )
            }
            Self::Overlap { a, b } => write!(f, "tensors {a:?} and {b:?} overlap"),
        }
    }
}

impl std::error::Error for GgufError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Parse the header of a GGUF v3 file into a tensor index.
pub fn parse(file: &File) -> Result<ModelIndex, GgufError> {
    let file_len = file.metadata()?.len();
    parse_reader(file, file_len)
}

/// Like [`parse`], over any seekable source of `file_len` bytes.
pub fn parse_reader<R: Read + Seek>(mut r: R, file_len: u64) -> Result<ModelIndex, GgufError> {
    r.seek(SeekFrom::Start(0))?;
    let mut rd = Reader {
        r: BufReader::new(r),
        pos: 0,
        len: file_len,
    };

    let magic = rd.array::<4>()?;
    if magic != MAGIC {
        return Err(GgufError::BadMagic(magic));
    }
    let version = rd.u32()?;
    if version != VERSION {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = rd.u64()?;
    let kv_count = rd.u64()?;
    rd.check_count("tensor", tensor_count, MIN_TENSOR_INFO_BYTES)?;
    rd.check_count("metadata", kv_count, MIN_KV_BYTES)?;
    // The tensor count is later narrowed to u32 ids.
    if tensor_count > u64::from(u32::MAX) {
        return Err(GgufError::AbsurdCount {
            what: "tensor",
            count: tensor_count,
        });
    }

    let mut alignment = DEFAULT_ALIGNMENT;
    let mut architecture = None;
    for _ in 0..kv_count {
        let key = rd.string(MAX_STRING)?;
        let ty = rd.u32()?;
        match (key.as_str(), ty) {
            ("general.alignment", TY_U32) => {
                alignment = u64::from(rd.u32()?);
                if !alignment.is_power_of_two() {
                    return Err(GgufError::BadMetadata(
                        "general.alignment is not a power of two",
                    ));
                }
            }
            ("general.alignment", _) => {
                return Err(GgufError::BadMetadata("general.alignment is not a u32"));
            }
            ("general.architecture", TY_STRING) => architecture = Some(rd.string(MAX_STRING)?),
            _ => rd.skip_value(ty, 0)?,
        }
    }

    struct RawInfo {
        name: String,
        dtype: GgmlType,
        dims: Vec<u64>,
        rel_offset: u64,
        len: u64,
    }
    // Grow as records are read: the declared count is only checked against the whole file
    // length, so reserving it up front would let a malformed header force a huge allocation.
    let mut raw = Vec::new();
    for _ in 0..tensor_count {
        let name = rd.string(MAX_STRING)?;
        let n_dims = rd.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(GgufError::BadTensor {
                tensor: name,
                why: "dimension count out of range",
            });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(rd.u64()?);
        }
        let type_id = rd.u32()?;
        let rel_offset = rd.u64()?;
        let Some(dtype) = GgmlType::from_id(type_id) else {
            return Err(GgufError::UnknownTensorType {
                tensor: name,
                id: type_id,
            });
        };
        let Some(len) = dtype.tensor_bytes(&dims) else {
            return Err(GgufError::BadTensor {
                tensor: name,
                why: "first dimension is not a whole number of blocks, or size overflows",
            });
        };
        raw.push(RawInfo {
            name,
            dtype,
            dims,
            rel_offset,
            len,
        });
    }

    let data_start = rd
        .pos
        .checked_next_multiple_of(alignment)
        .ok_or(GgufError::BadMetadata("data start overflows"))?;

    let mut tensors = Vec::with_capacity(raw.len());
    let mut by_name = HashMap::with_capacity(raw.len());
    let mut blocks: HashMap<u32, Vec<TensorId>> = HashMap::new();
    for (i, t) in raw.into_iter().enumerate() {
        let id = TensorId(i as u32);
        let span_err = |name: &str| GgufError::SpanPastEof {
            tensor: name.to_owned(),
            end: u64::MAX,
            file_len,
        };
        if t.rel_offset % alignment != 0 {
            return Err(GgufError::BadTensor {
                tensor: t.name,
                why: "offset is not a multiple of the alignment",
            });
        }
        let offset = data_start
            .checked_add(t.rel_offset)
            .ok_or_else(|| span_err(&t.name))?;
        let end = offset.checked_add(t.len).ok_or_else(|| span_err(&t.name))?;
        if end > file_len {
            return Err(GgufError::SpanPastEof {
                tensor: t.name,
                end,
                file_len,
            });
        }
        if by_name.insert(t.name.clone(), id).is_some() {
            return Err(GgufError::DuplicateTensor(t.name));
        }
        let info = TensorInfo {
            name: t.name,
            dtype: t.dtype,
            dims: t.dims,
            offset,
            len: Bytes(t.len),
        };
        if let Some(n) = info.block() {
            blocks.entry(n).or_default().push(id);
        }
        tensors.push(info);
    }

    check_no_overlap(&tensors)?;

    Ok(ModelIndex {
        tensors,
        by_name,
        blocks,
        file_len: Bytes(file_len),
        data_start,
        alignment,
        architecture,
    })
}

fn check_no_overlap(tensors: &[TensorInfo]) -> Result<(), GgufError> {
    let mut spans: Vec<&TensorInfo> = tensors.iter().filter(|t| t.len.0 > 0).collect();
    spans.sort_by_key(|t| t.offset);
    for w in spans.windows(2) {
        // Offsets and lengths were checked not to overflow, so the end is exact.
        if w[0].offset + w[0].len.0 > w[1].offset {
            return Err(GgufError::Overlap {
                a: w[0].name.clone(),
                b: w[1].name.clone(),
            });
        }
    }
    Ok(())
}

// GGUF metadata value types.
const TY_U32: u32 = 4;
const TY_STRING: u32 = 8;
const TY_ARRAY: u32 = 9;

/// Encoded size of a fixed-size metadata value type.
fn fixed_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// A forward-only reader that knows the file length and its own position.
struct Reader<R: Read + Seek> {
    r: BufReader<R>,
    pos: u64,
    len: u64,
}

impl<R: Read + Seek> Reader<R> {
    fn need(&self, n: u64) -> Result<(), GgufError> {
        match self.pos.checked_add(n) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(GgufError::Truncated {
                at: self.pos,
                need: n,
            }),
        }
    }

    /// Fail when `count` items of at least `min_each` bytes cannot fit in the rest of the file.
    fn check_count(&self, what: &'static str, count: u64, min_each: u64) -> Result<(), GgufError> {
        let fits = count
            .checked_mul(min_each)
            .is_some_and(|total| self.need(total).is_ok());
        if fits {
            Ok(())
        } else {
            Err(GgufError::AbsurdCount { what, count })
        }
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        self.need(N as u64)?;
        let mut buf = [0u8; N];
        self.r.read_exact(&mut buf).map_err(GgufError::Io)?;
        self.pos += N as u64;
        Ok(buf)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self, max: u64) -> Result<String, GgufError> {
        let n = self.u64()?;
        self.need(n)?;
        if n > max {
            return Err(GgufError::BadMetadata("string too long"));
        }
        let mut buf = vec![0u8; n as usize];
        self.r.read_exact(&mut buf).map_err(GgufError::Io)?;
        self.pos += n;
        String::from_utf8(buf).map_err(|_| GgufError::BadMetadata("string is not UTF-8"))
    }

    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        self.need(n)?;
        // `need` bounds n by the file length, which fits in i64 for any real file.
        let delta = i64::try_from(n).map_err(|_| GgufError::Truncated {
            at: self.pos,
            need: n,
        })?;
        self.r.seek_relative(delta)?;
        self.pos += n;
        Ok(())
    }

    fn skip_string(&mut self) -> Result<(), GgufError> {
        let n = self.u64()?;
        self.skip(n)
    }

    fn skip_value(&mut self, ty: u32, depth: u32) -> Result<(), GgufError> {
        if let Some(size) = fixed_size(ty) {
            return self.skip(size);
        }
        match ty {
            TY_STRING => self.skip_string(),
            TY_ARRAY => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::BadMetadata("arrays nested too deeply"));
                }
                let elem = self.u32()?;
                let count = self.u64()?;
                if let Some(size) = fixed_size(elem) {
                    self.check_count("array", count, size)?;
                    return self.skip(count * size);
                }
                // A string is at least a u64 length; a nested array a u32 type and a u64 count.
                let min = match elem {
                    TY_STRING => 8,
                    TY_ARRAY => 12,
                    _ => return Err(GgufError::UnknownMetadataType(elem)),
                };
                self.check_count("array", count, min)?;
                for _ in 0..count {
                    self.skip_value(elem, depth + 1)?;
                }
                Ok(())
            }
            _ => Err(GgufError::UnknownMetadataType(ty)),
        }
    }
}

#[cfg(test)]
mod tests;
