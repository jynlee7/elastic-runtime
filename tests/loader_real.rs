//! A smoke version of the Stage 2 check on the 1.7B model file that `qmd` caches locally: serve
//! every tensor twice through a 384 MiB budget, compare each tensor's hash with a `pread` hash,
//! and track how much of the file is in RAM. Skipped when the file is absent.
//!
//! Run with `cargo test --release --test loader_real -- --nocapture` for meaningful throughput.
//! Other processes can take pages, so only the upper bound is asserted.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use elastic::gguf;
use elastic::loader::policy::Lru;
use elastic::loader::{Budget, Loader};
use elastic::stats::Bytes;

const MODEL: &str = ".cache/qmd/models/hf_tobil_qmd-query-expansion-1.7B-q4_k_m.gguf";
const MIB: u64 = 1 << 20;
const BUDGET: u64 = 384 * MIB;
/// The design's bound on read-ahead and rounding beyond the budget.
const SLACK: u64 = 64 * MIB;
/// How often to measure the whole mapping with `mincore`, which takes about 40 ms per GiB.
const SAMPLE_EVERY: Duration = Duration::from_millis(100);

/// A fast 64-bit hash of a byte slice. Not cryptographic: it only has to tell equal from unequal.
fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0x243f_6a88_85a3_08d3 ^ bytes.len() as u64;
    let (words, tail) = bytes.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29);
    }
    for &b in tail {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn serves_the_real_model_twice_through_a_384_mib_budget() {
    let path: PathBuf = std::env::var_os("HOME")
        .map_or_else(PathBuf::new, PathBuf::from)
        .join(MODEL);
    if !path.exists() {
        eprintln!("skipped: {} is not on this machine", path.display());
        return;
    }
    let wall = Instant::now();

    // Reference hashes through plain `pread`, which also fills the cache with the whole file. The
    // loader's `open` then invalidates it, so the passes below start cold.
    let reference_file = File::open(&path).unwrap();
    let index = gguf::parse(&reference_file).unwrap();
    let file_len = index.file_len().0;
    assert!(
        file_len >= 3 * BUDGET,
        "the file must be at least 3x the budget"
    );
    let mut buf = Vec::new();
    let reference: Vec<u64> = index
        .iter()
        .map(|(_, t)| {
            buf.resize(t.len.0 as usize, 0);
            reference_file.read_exact_at(&mut buf, t.offset).unwrap();
            hash(&buf)
        })
        .collect();
    drop((buf, reference_file));
    // SAFETY: the test only reads the model file, and nothing else writes it while the test runs.
    let loader =
        unsafe { Loader::open(&path, Budget(Bytes(BUDGET)), Box::new(Lru::new())) }.unwrap();
    let cold = loader.resident_bytes().unwrap().0;
    assert!(
        cold <= SLACK,
        "open must start cold, but {cold} bytes are in RAM"
    );

    let (mut get_time, mut hash_time, mut sample_time) =
        (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let (mut max_resident, mut max_charged, mut samples, mut bytes_read) = (0, 0, 0, 0u64);
    let mut last_sample = Instant::now();
    for pass in 0..2 {
        for (id, info) in loader.tensors() {
            let t = Instant::now();
            let guard = loader.get(id).unwrap();
            get_time += t.elapsed();

            let t = Instant::now();
            let h = hash(&guard);
            hash_time += t.elapsed();
            assert_eq!(
                h,
                reference[id.id().index()],
                "pass {pass}, tensor {}",
                info.name
            );
            bytes_read += info.len.0;

            max_charged = max_charged.max(loader.usage().charged);
            if last_sample.elapsed() >= SAMPLE_EVERY {
                let t = Instant::now();
                max_resident = max_resident.max(loader.resident_bytes().unwrap().0);
                samples += 1;
                sample_time += t.elapsed();
                last_sample = Instant::now();
            }
        }
    }
    max_resident = max_resident.max(loader.resident_bytes().unwrap().0);

    let gib = |bytes: u64, time: Duration| bytes as f64 / (1u64 << 30) as f64 / time.as_secs_f64();
    eprintln!(
        "file {} MiB, budget {} MiB, {} tensors x 2 passes, {} MiB read\n\
         max resident {} MiB ({samples} samples between gets), max charged {} MiB\n\
         get {:.2} GiB/s, get and hash {:.2} GiB/s, wall {:.1} s (sampling {:.1} s)",
        file_len / MIB,
        BUDGET / MIB,
        loader.index().len(),
        bytes_read / MIB,
        max_resident / MIB,
        max_charged / MIB,
        gib(bytes_read, get_time),
        gib(bytes_read, get_time + hash_time),
        wall.elapsed().as_secs_f64(),
        sample_time.as_secs_f64(),
    );
    assert!(
        max_resident <= BUDGET + SLACK,
        "{max_resident} bytes in RAM"
    );
    assert!(max_charged <= BUDGET, "{max_charged} bytes charged");
}
