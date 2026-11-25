use std::process::Command;

use elastic::stats::{Bytes, PressureLevel, SystemMemory, self_footprint};

/// Pages per counter in `vm_stat` output, keyed by its label.
fn vm_stat(label: &str) -> u64 {
    let out = Command::new("vm_stat").output().expect("run vm_stat");
    let text = String::from_utf8(out.stdout).unwrap();
    let line = text
        .lines()
        .find(|l| l.starts_with(label))
        .unwrap_or_else(|| panic!("no {label:?} line in vm_stat"));
    let (_, value) = line.split_once(':').unwrap();
    value.trim().trim_end_matches('.').parse().unwrap()
}

/// The counters move while we read them, and `vm_stat` is a separate process started in between.
/// So we read `SystemMemory` before and after `vm_stat` and require its value to fall within the
/// observed range, widened by 5% or 2048 pages (32 MiB at 16 KiB pages), whichever is larger.
/// The slack covers small counters like free pages, where a few MiB of churn is a large fraction.
fn assert_close(label: &str, before: u64, after: u64, reported: u64) {
    let (lo, hi) = (before.min(after), before.max(after));
    let slack = (hi / 20).max(2048);
    assert!(
        reported + slack >= lo && reported <= hi + slack,
        "{label}: vm_stat {reported}, ours {before}..{after}, slack {slack}"
    );
}

#[test]
fn page_counts_match_vm_stat() {
    let before = SystemMemory::read().unwrap();
    let labels = [
        ("Pages free", before.free.0),
        ("Pages active", before.active.0),
        ("Pages inactive", before.inactive.0),
        ("Pages speculative", before.speculative.0),
        ("Pages wired down", before.wired.0),
        ("Pages occupied by compressor", before.compressor.0),
        ("Pages purgeable", before.purgeable.0),
    ];
    let reported: Vec<u64> = labels.iter().map(|(l, _)| vm_stat(l)).collect();
    let after = SystemMemory::read().unwrap();
    let after = [
        after.free.0,
        after.active.0,
        after.inactive.0,
        after.speculative.0,
        after.wired.0,
        after.compressor.0,
        after.purgeable.0,
    ];
    for (i, (label, b)) in labels.iter().enumerate() {
        assert_close(label, *b, after[i], reported[i]);
    }
}

#[test]
fn page_size_matches_vm_stat_header() {
    let out = Command::new("vm_stat").output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let size: u64 = text
        .split("page size of ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(SystemMemory::read().unwrap().page_size, Bytes(size));
}

#[test]
fn live_pressure_level_decodes() {
    let level = SystemMemory::read().unwrap().pressure;
    assert!(matches!(
        level,
        PressureLevel::Normal | PressureLevel::Warn | PressureLevel::Critical
    ));
}

#[test]
fn total_and_swap_are_sane() {
    let mem = SystemMemory::read().unwrap();
    assert!(mem.total.0 >= 4 << 30);
    assert!(mem.swap.used <= mem.swap.total);
}

#[test]
fn self_footprint_tracks_touched_memory() {
    const SIZE: usize = 256 << 20;
    let before = self_footprint().unwrap().0;
    // Non-zero, varying bytes so the compressor cannot make the pages free.
    let mut buf = vec![0u8; SIZE];
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = (i as u8).wrapping_mul(31) ^ 0xA5;
    }
    std::hint::black_box(&buf);
    let after = self_footprint().unwrap().0;
    let grew = after.saturating_sub(before) as f64;
    assert!(
        (0.9..1.2).contains(&(grew / SIZE as f64)),
        "footprint grew {grew} bytes for {SIZE} touched"
    );
}
