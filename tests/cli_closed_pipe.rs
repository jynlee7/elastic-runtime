//! A subcommand whose stdout reader has gone away (`| head`, `| true`) stops quietly and exits 0.

use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use elastic::gguf::GgmlType;
use elastic::gguf::testutil::{GgufBuilder, TempFile};

/// Run `elastic args` with its stdout a pipe whose read end is closed before it starts, so its
/// first write fails with EPIPE. Kills it if it outlives the deadline. Returns its stderr after
/// asserting it exited 0.
fn run_into_closed_pipe(args: &[&str]) -> String {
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
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "{args:?}: {:?}, stderr: {stderr:?}",
        out.status
    );
    stderr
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
    let stderr = run_into_closed_pipe(&["bench", "prefetch", "--dump-index", path]);
    assert_eq!(stderr, "");
}

#[test]
fn stats_watch_stops_and_exits_0_into_a_closed_pipe() {
    // Without the stop, `--watch` prints forever and the deadline kills it.
    let stderr = run_into_closed_pipe(&["stats", "--watch", "10"]);
    assert_eq!(stderr, "");
}
