//! A bench's `--json` path is checked before the bench runs, and a valid one still gets the
//! report.

use std::fs::OpenOptions;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use elastic::gguf::GgmlType;
use elastic::gguf::testutil::{GgufBuilder, TempFile};

/// Run `bench serve --evict none` on a 4 MiB model under a 1 MiB budget, a control whose bar
/// holds, writing its JSON report to `json`.
fn serve_with_json(json: &Path) -> Output {
    serve_with_json_to(json, Stdio::piped())
}

/// [`serve_with_json`] with the child's stdout sent to `stdout`.
fn serve_with_json_to(json: &Path, stdout: Stdio) -> Output {
    serve_with_json_via(Command::new(env!("CARGO_BIN_EXE_elastic")), json, stdout)
}

/// [`serve_with_json_to`], run by `command`, to which the bench's arguments are appended.
fn serve_with_json_via(mut command: Command, json: &Path, stdout: Stdio) -> Output {
    let bytes = (0..16)
        .fold(GgufBuilder::new(), |b, i| {
            b.tensor(&format!("t{i}"), GgmlType::F32, &[64 << 10])
        })
        .build();
    let model = TempFile::with_bytes(&bytes).unwrap();
    command
        .args(["bench", "serve", "--model"])
        .arg(model.path())
        .args([
            "--budget", "1", "--evict", "none", "--passes", "1", "--json",
        ])
        .arg(json)
        .stdout(stdout)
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

/// Run with `--json /dev/stdout` and stdout sent to a file that holds `before` and is opened
/// with `options`, the way `> out.txt` and `>> out.txt` do, and return the file afterwards.
fn json_to_stdout_redirected(options: &OpenOptions, before: &str) -> String {
    let path = std::env::temp_dir().join(format!(
        "elastic-bench-stdout-{}-{}.txt",
        std::process::id(),
        before.len()
    ));
    std::fs::write(&path, before).unwrap();
    let stdout = options.open(&path).unwrap();
    let out = serve_with_json_to(Path::new("/dev/stdout"), stdout.into());
    let written = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr:?}");
    written
}

fn assert_table_then_report(written: &str) {
    assert!(
        !written.contains('\0'),
        "NUL bytes where the table was: {written:?}"
    );
    let start = written.find("\n{").expect("no JSON in the file") + 1;
    assert!(
        written[..start].contains('|'),
        "no table before the JSON: {written:?}"
    );
    let report: serde_json::Value = serde_json::from_str(&written[start..]).unwrap();
    assert!(report.is_object(), "{report}");
}

#[test]
fn json_to_stdout_redirected_to_a_file_keeps_the_table() {
    let written = json_to_stdout_redirected(OpenOptions::new().write(true).truncate(true), "");
    assert_table_then_report(&written);
}

#[test]
fn json_to_stdout_appended_to_a_file_keeps_what_was_there() {
    let before = "an earlier run\n";
    let written = json_to_stdout_redirected(OpenOptions::new().append(true), before);
    assert!(
        written.starts_with(before),
        "earlier contents lost: {written:?}"
    );
    assert_table_then_report(&written[before.len()..]);
}

#[test]
fn json_to_stdout_whose_reader_left_exits_0() {
    // `--json /dev/stdout | head -1`, with head gone before anything is written.
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out = serve_with_json_to(Path::new("/dev/stdout"), writer.into());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr:?}");
    assert!(!stderr.contains("elastic:"), "stderr: {stderr:?}");
}

#[test]
fn json_to_an_append_descriptor_keeps_what_was_there() {
    let path = std::env::temp_dir().join(format!("elastic-bench-fd3-{}.json", std::process::id()));
    let before = "an earlier run\n";
    std::fs::write(&path, before).unwrap();
    // `--json /dev/fd/3 3>>runs.json`, the way a user collects every run's report in one file.
    let mut shell = Command::new("sh");
    shell
        .args(["-c", r#"exec "$@" 3>>"$0""#])
        .arg(&path)
        .arg(env!("CARGO_BIN_EXE_elastic"));
    let out = serve_with_json_via(shell, Path::new("/dev/fd/3"), Stdio::piped());
    let written = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr:?}");
    let report = written
        .strip_prefix(before)
        .unwrap_or_else(|| panic!("earlier contents lost: {written:?}"));
    let report: serde_json::Value = serde_json::from_str(report).unwrap();
    assert!(report.is_object(), "{report}");
}
