//! A bench's `--json` path is checked before the bench runs, and a valid one still gets the
//! report.

use std::path::Path;
use std::process::{Command, Output};

use elastic::gguf::GgmlType;
use elastic::gguf::testutil::{GgufBuilder, TempFile};

/// Run `bench serve --evict none` on a 4 MiB model under a 1 MiB budget, a control whose bar
/// holds, writing its JSON report to `json`.
fn serve_with_json(json: &Path) -> Output {
    let bytes = (0..16)
        .fold(GgufBuilder::new(), |b, i| {
            b.tensor(&format!("t{i}"), GgmlType::F32, &[64 << 10])
        })
        .build();
    let model = TempFile::with_bytes(&bytes).unwrap();
    Command::new(env!("CARGO_BIN_EXE_elastic"))
        .args(["bench", "serve", "--model"])
        .arg(model.path())
        .args([
            "--budget", "1", "--evict", "none", "--passes", "1", "--json",
        ])
        .arg(json)
        .output()
        .expect("run elastic")
}

#[test]
fn an_unwritable_json_path_fails_before_the_bench_runs() {
    let json = std::env::temp_dir()
        .join(format!("elastic-no-such-dir-{}", std::process::id()))
        .join("r.json");
    let out = serve_with_json(&json);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "stderr: {stderr:?}");
    assert_eq!(
        stderr.lines().count(),
        1,
        "no pass may run first: {stderr:?}"
    );
    assert!(
        stderr.contains(json.to_str().unwrap()),
        "stderr: {stderr:?}"
    );
    assert!(out.stdout.is_empty());
}

#[test]
fn a_valid_json_path_gets_the_report_and_stdout_the_table() {
    let json = std::env::temp_dir().join(format!("elastic-bench-json-{}.json", std::process::id()));
    let out = serve_with_json(&json);
    let written = std::fs::read_to_string(&json);
    let _ = std::fs::remove_file(&json);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr:?}");
    let report: serde_json::Value = serde_json::from_str(&written.unwrap()).unwrap();
    assert!(report.is_object(), "{report}");
    assert!(
        String::from_utf8_lossy(&out.stdout).contains('|'),
        "no table on stdout"
    );
}

#[test]
fn a_pipe_json_path_gets_the_report() {
    // `output()` hands the child a pipe for stdout, which takes writes but rejects truncation.
    let out = serve_with_json(Path::new("/dev/stdout"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let report = &stdout[stdout.find("\n{").expect("no JSON on stdout") + 1..];
    let report: serde_json::Value = serde_json::from_str(report).unwrap();
    assert!(report.is_object(), "{report}");
}
