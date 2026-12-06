//! A subcommand whose stdout reader has gone away (`| head`, `| true`) stops quietly and exits 0,
//! unless it is a bench whose bar failed.

use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use elastic::gguf::GgmlType;
use elastic::gguf::testutil::{GgufBuilder, TempFile};

/// Run `elastic args` with its stdout a pipe whose read end is closed before it starts, so its
/// first write fails with EPIPE. Kills it if it outlives the deadline. Returns its exit status
/// and stderr.
fn run_into_closed_pipe(args: &[&str]) -> (ExitStatus, String) {
    let (reader, writer) = std::io::pipe().expect("create pipe");
    drop(reader);
    let mut child = Command::new(env!("CARGO_BIN_EXE_elastic"))
        .args(args)
        .stdout(writer)
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn elastic");
    let deadline = Instant::now() + Duration::from_secs(10);
    while child.try_wait().expect("poll elastic").is_none() {
        if Instant::now() >= deadline {
            child.kill().expect("kill elastic");
            let out = child.wait_with_output().expect("wait for elastic");
            panic!(
                "{args:?} still running after 10s, stderr: {:?}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().expect("wait for elastic");
    (
        out.status,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// As [`run_into_closed_pipe`], asserting exit 0 with nothing on stderr.
fn assert_quiet_exit_0(args: &[&str]) {
    let (status, stderr) = run_into_closed_pipe(args);
    assert!(status.success(), "{args:?}: {status:?}, stderr: {stderr:?}");
    assert_eq!(stderr, "", "{args:?}");
}

#[test]
fn bench_prefetch_dump_index_exits_0_into_a_closed_pipe() {
    // One qwen3 block, the smallest model `--dump-index` accepts.
    let roles = [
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
    ];
    let bytes = roles
        .iter()
        .fold(GgufBuilder::new().architecture(Some("qwen3")), |b, role| {
            b.tensor(&format!("blk.0.{role}.weight"), GgmlType::F32, &[64])
        })
        .tensor("output_norm.weight", GgmlType::F32, &[64])
        .build();
    let file = TempFile::with_bytes(&bytes).unwrap();
    let path = file.path().to_str().unwrap();
    assert_quiet_exit_0(&["bench", "prefetch", "--dump-index", path]);
}

#[test]
fn stats_watch_stops_and_exits_0_into_a_closed_pipe() {
    // Without the stop, `--watch` prints forever and the deadline kills it.
    assert_quiet_exit_0(&["stats", "--watch", "10"]);
}

/// Run `bench serve --evict none` on a 4 MiB model under `budget_mib` into a closed pipe.
fn serve_no_evict_control(budget_mib: &str) -> (ExitStatus, String) {
    let bytes = (0..16)
        .fold(GgufBuilder::new(), |b, i| {
            b.tensor(&format!("t{i}"), GgmlType::F32, &[64 << 10])
        })
        .build();
    let file = TempFile::with_bytes(&bytes).unwrap();
    let path = file.path().to_str().unwrap();
    let args = [
        "bench", "serve", "--model", path, "--budget", budget_mib, "--evict", "none",
    ];
    run_into_closed_pipe(&args)
}

#[test]
fn bench_with_a_failed_bar_exits_nonzero_into_a_closed_pipe() {
    // The no-evict control holds only if RAM peaks above 3x the budget, which a model smaller
    // than the budget never does.
    let (status, stderr) = serve_no_evict_control("64");
    assert!(
        !status.success(),
        "a failed bar exited 0, stderr: {stderr:?}"
    );
    assert!(stderr.contains("see the table"), "stderr: {stderr:?}");
}

#[test]
fn bench_with_a_passing_bar_exits_0_into_a_closed_pipe() {
    // The whole 4 MiB model is resident, above 3x a 1 MiB budget.
    let (status, stderr) = serve_no_evict_control("1");
    assert!(status.success(), "{status:?}, stderr: {stderr:?}");
}
