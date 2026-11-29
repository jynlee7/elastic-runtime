//! `elastic load` on a synthetic model bigger than its budget.

use std::process::Command;

use elastic::gguf::testutil::{GgufBuilder, TempFile};
use elastic::gguf::{GgmlType, parse_reader};
use serde_json::Value;

const MIB: u64 = 1 << 20;

#[test]
fn load_streams_every_tensor_and_prints_usage_under_the_budget() {
    // Twelve 2 MiB tensors: 24 MiB through a 6 MiB budget.
    let mut builder = GgufBuilder::new();
    for i in 0..12 {
        builder = builder.tensor(&format!("blk.{i}.w"), GgmlType::F32, &[1024, 512]);
    }
    let bytes = builder.build();
    let file = TempFile::with_bytes(&bytes).unwrap();
    std::fs::File::open(file.path())
        .unwrap()
        .sync_all()
        .unwrap();
    let index = parse_reader(std::io::Cursor::new(&bytes), bytes.len() as u64).unwrap();
    let tensor_bytes: u64 = index.iter().map(|(_, t)| t.len.0).sum();

    let out = Command::new(env!("CARGO_BIN_EXE_elastic"))
        .args(["load", file.path().to_str().unwrap(), "--budget", "6"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let num = |k: &str| {
        report[k]
            .as_u64()
            .unwrap_or_else(|| panic!("no {k} in {report}"))
    };

    assert_eq!(num("tensors"), 12);
    assert_eq!(num("bytes_read"), tensor_bytes);
    assert_eq!(num("file"), bytes.len() as u64);
    assert_eq!(num("budget"), 6 * MIB);
    assert_eq!(num("pinned"), 0);
    assert!(num("max_charged") <= 6 * MIB);
    assert!(num("charged") <= 6 * MIB);
    assert!(num("resident") <= 6 * MIB + 2 * MIB, "{report}");
}

#[test]
fn load_reports_a_tensor_over_the_budget() {
    let bytes = GgufBuilder::new()
        .tensor("big", GgmlType::F32, &[1024, 1024])
        .build();
    let file = TempFile::with_bytes(&bytes).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_elastic"))
        .args(["load", file.path().to_str().unwrap(), "--budget", "1"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("over the 1048576 byte budget"), "{stderr}");
}
