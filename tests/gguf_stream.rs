//! The streaming writer: it must produce the file `build` produces, parse back to the tensor
//! table it was given, and not hold the tensors in memory. Tests take `serial` because the
//! footprint checks must not run beside a test that holds a whole file.

use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use elastic::bench::synth;
use elastic::gguf::testutil::{GgufBuilder, model_8b_like, model_like};
use elastic::gguf::{GgmlType, parse};
use elastic::stats::Bytes;

const MIB: u64 = 1 << 20;
/// What the writer's footprint may grow by, whatever the file's size.
const FOOTPRINT_LIMIT: u64 = 64 * MIB;

fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A path in the temp dir that does not exist yet and is removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("elastic-{name}-{}.gguf", std::process::id()));
        let _ = fs::remove_file(&path);
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn small_model() -> GgufBuilder {
    model_like(4, 1024, 2816, 32_000)
}

#[test]
fn streamed_file_matches_build_byte_for_byte() {
    let _serial = serial();
    let model = small_model();
    let file = Scratch::new("stream-eq");
    model.write_streaming(&file.0).unwrap();
    let streamed = fs::read(&file.0).unwrap();
    assert!(streamed.len() as u64 > 32 * MIB);
    assert!(streamed == model.build());
}

#[test]
fn streamed_file_parses_back_to_the_same_table() {
    let _serial = serial();
    let model = GgufBuilder::new()
        .alignment(64)
        .tensor("a", GgmlType::F32, &[3])
        .tensor_at("b", GgmlType::Q4K, &[256, 3], 4096)
        .tensor("c", GgmlType::F16, &[7]);
    let file = Scratch::new("stream-gap");
    model.write_streaming(&file.0).unwrap();
    let index = parse(&File::open(&file.0).unwrap()).unwrap();
    let table: Vec<_> = index.iter().map(|(_, t)| t.clone()).collect();
    assert_eq!(table, model.expected_table());
    assert!(fs::read(&file.0).unwrap() == model.build());
}

#[test]
fn overlapping_tensors_and_existing_files_are_refused() {
    let _serial = serial();
    let overlap = GgufBuilder::new()
        .tensor("a", GgmlType::F32, &[64])
        .tensor_at("b", GgmlType::F32, &[64], 8);
    let file = Scratch::new("stream-refuse");
    let err = overlap.write_streaming(&file.0).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(!file.0.exists());

    fs::write(&file.0, b"keep").unwrap();
    let err = small_model().write_streaming(&file.0).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
}

/// Writes `model`, then checks the footprint, the parsed table and each tensor's first and last
/// byte. Returns the file's length.
fn write_and_check(model: &GgufBuilder, file: &Scratch) -> u64 {
    let report = synth::write_measured(model, &file.0).unwrap();
    assert!(
        report.footprint_growth.0 < FOOTPRINT_LIMIT,
        "the writer's footprint grew by {} MiB",
        report.footprint_growth.0 / MIB
    );

    let handle = File::open(&file.0).unwrap();
    let index = parse(&handle).unwrap();
    let table: Vec<_> = index.iter().map(|(_, t)| t.clone()).collect();
    assert!(table == model.expected_table());
    assert_eq!(index.file_len(), report.file_len);

    for (i, t) in table.iter().enumerate() {
        let mut ends = [0u8; 2];
        handle.read_exact_at(&mut ends[..1], t.offset).unwrap();
        handle
            .read_exact_at(&mut ends[1..], t.offset + t.len.0 - 1)
            .unwrap();
        assert_eq!(ends, [(i as u8).wrapping_add(1); 2], "{}", t.name);
    }
    report.file_len.0
}

#[test]
fn a_320_mib_write_stays_under_the_footprint_limit() {
    let _serial = serial();
    let file = Scratch::new("stream-small");
    let len = write_and_check(&model_like(32, 1024, 4096, 32_000), &file);
    assert!(len > 256 * MIB);
}

/// Writes 6 GiB. Run alone: `cargo test --release --test gguf_stream -- --ignored`.
#[test]
#[ignore = "writes 6 GiB"]
fn a_6_gib_write_parses_back_under_the_footprint_limit() {
    let _serial = serial();
    let file = Scratch::new("stream-6gib");
    let len = write_and_check(&model_8b_like(6 << 30).unwrap(), &file);
    assert!(len > 5 << 30 && len < 7 << 30, "{len}");
}

#[test]
fn synth_below_the_minimum_size_is_an_error_naming_it() {
    let file = Scratch::new("synth-small");
    let err = synth::run(&file.0, Bytes(320 * MIB)).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(err.to_string().contains("minimum is"), "{err}");
    assert!(!file.0.exists());
}
