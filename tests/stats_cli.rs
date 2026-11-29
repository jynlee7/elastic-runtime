use std::process::{Command, Output};

fn stats(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_elastic"))
        .arg("stats")
        .args(args)
        .output()
        .expect("run elastic stats")
}

/// The error is one line on stderr, the process exits non-zero, and nothing is printed in Rust's
/// `Debug` form.
fn one_line_error(out: &Output) -> String {
    assert!(
        !out.status.success(),
        "expected failure, got {:?}",
        out.status
    );
    assert!(out.stdout.is_empty(), "stdout: {:?}", out.stdout);
    let stderr = String::from_utf8(out.stderr.clone()).unwrap();
    assert_eq!(stderr.lines().count(), 1, "stderr: {stderr:?}");
    assert!(!stderr.contains("Os {"), "stderr: {stderr:?}");
    stderr
}

#[test]
fn pid_owned_by_another_user_names_pid_and_sudo() {
    // Root can read launchd's footprint, so there is no error to check.
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let stderr = one_line_error(&stats(&["--pid", "1"]));
    assert!(stderr.contains("pid 1"), "stderr: {stderr:?}");
    assert!(
        stderr.contains("Operation not permitted"),
        "stderr: {stderr:?}"
    );
    assert!(stderr.contains("sudo"), "stderr: {stderr:?}");
}

#[test]
fn missing_pid_reports_no_such_process() {
    let stderr = one_line_error(&stats(&["--pid", "999999", "--watch", "100"]));
    assert!(stderr.contains("pid 999999"), "stderr: {stderr:?}");
    assert!(stderr.contains("No such process"), "stderr: {stderr:?}");
    assert!(!stderr.contains("sudo"), "stderr: {stderr:?}");
}
