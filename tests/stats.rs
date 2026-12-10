use std::{
    process::Command,
    time::{Duration, Instant},
};

use elastic::{
    bench::release::word,
    stats::{Bytes, PressureLevel, SystemMemory, self_footprint},
};

/// One `vm_stat` run, as page counts keyed by label.
fn vm_stat() -> Vec<(String, u64)> {
    let out = Command::new("vm_stat").output().expect("run vm_stat");
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| {
            let (label, value) = line.split_once(':')?;
            Some((
                label.to_string(),
                value.trim().trim_end_matches('.').parse().ok()?,
            ))
        })
        .collect()
}

fn count(report: &[(String, u64)], label: &str) -> u64 {
    report
        .iter()
        .find(|(l, _)| l == label)
        .unwrap_or_else(|| panic!("no {label:?} line in vm_stat"))
        .1
}

/// The counters move while we read them, and `vm_stat` is a separate process started in between.
/// So we read `SystemMemory` before and after `vm_stat` and require its value to fall within the
/// observed range, widened by 5% or 2048 pages (32 MiB at 16 KiB pages), whichever is larger.
/// The slack covers small counters like free pages, where a few MiB of churn is a large fraction.
fn close(before: u64, after: u64, reported: u64) -> bool {
    let (lo, hi) = (before.min(after), before.max(after));
    let slack = (hi / 20).max(2048);
    reported + slack >= lo && reported <= hi + slack
}

fn counters(m: &SystemMemory) -> [u64; 7] {
    [
        m.free.0,
        m.active.0,
        m.inactive.0,
        m.speculative.0,
        m.wired.0,
        m.compressor.0,
        m.purgeable.0,
    ]
}

const LABELS: [&str; 7] = [
    "Pages free",
    "Pages active",
    "Pages inactive",
    "Pages speculative",
    "Pages wired down",
    "Pages occupied by compressor",
    "Pages purgeable",
];

/// Tests in this file run in parallel, and `self_footprint_tracks_touched_memory` touches and
/// frees 256 MiB, which moves the system page counters the `vm_stat` comparison reads. Both take
/// this lock so they never overlap (issue #10).
static MEMORY_CHURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The kernel rate-limits `host_statistics64` for non-platform callers: each global 1-second
/// window serves 2 to 10 live reads, and later reads get the last cached snapshot (xnu
/// `rate_limit_host_statistics`). `vm_stat` is a platform binary and always reads live. So under
/// churn our reads can lag `vm_stat` by up to a second, and other tests here, or any process
/// polling the same counters, can spend the window's live reads. A mismatch is retried after
/// waiting out the window, so the retry's reads are live. A reader that is actually wrong fails
/// every time. On failure every counter is printed; `ours N..N` with equal ends points to a cached
/// read.
#[test]
fn page_counts_match_vm_stat() {
    let _serial = MEMORY_CHURN.lock().unwrap_or_else(|e| e.into_inner());
    let mut last = String::new();
    for attempt in 0..5 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(1100));
        }
        let before = counters(&SystemMemory::read().unwrap());
        let report = vm_stat();
        let after = counters(&SystemMemory::read().unwrap());
        let bad: Vec<String> = LABELS
            .iter()
            .enumerate()
            .filter(|&(i, label)| !close(before[i], after[i], count(&report, label)))
            .map(|(i, label)| {
                format!(
                    "{label}: vm_stat {}, ours {}..{}",
                    count(&report, label),
                    before[i],
                    after[i]
                )
            })
            .collect();
        if bad.is_empty() {
            return;
        }
        let all: Vec<String> = LABELS
            .iter()
            .enumerate()
            .map(|(i, label)| {
                format!(
                    "{label} {}/{}..{}",
                    count(&report, label),
                    before[i],
                    after[i]
                )
            })
            .collect();
        last = format!("{} [vm_stat/ours: {}]", bad.join("; "), all.join(", "));
    }
    panic!("no attempt matched vm_stat: {last}");
}

/// Page counts and byte sizes sit side by side in the JSON, so each page count says so in its
/// name (issue #72). Unsuffixed sizes are bytes.
#[test]
fn json_names_page_counts_by_unit() {
    let json = serde_json::to_value(SystemMemory::read().unwrap()).unwrap();
    let mut keys: Vec<&str> = json
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "active_pages",
            "cached",
            "compressor_pages",
            "free_pages",
            "inactive_pages",
            "page_size",
            "pressure",
            "purgeable_pages",
            "speculative_pages",
            "swap",
            "total",
            "wired_pages",
        ]
    );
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
    let _serial = MEMORY_CHURN.lock().unwrap_or_else(|e| e.into_inner());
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

/// Reads `SystemMemory` more often than one rate-limit window serves live (at most 10), so the
/// next `host_statistics64` read in this window returns the cached snapshot.
fn spend_rate_limit_window() {
    for _ in 0..12 {
        SystemMemory::read().unwrap();
    }
}

/// Pages of `len` bytes at `addr` that `mincore` reports resident, in bytes.
fn resident_bytes(addr: *mut libc::c_void, len: usize, page_size: u64) -> u64 {
    let mut flags = vec![0 as libc::c_char; len.div_ceil(page_size as usize)];
    // SAFETY: `addr..addr + len` is one live mapping and `flags` has one entry per page of it.
    assert_eq!(unsafe { libc::mincore(addr, len, flags.as_mut_ptr()) }, 0);
    let pages = flags
        .iter()
        .filter(|&&f| f & libc::MINCORE_INCORE as libc::c_char != 0)
        .count();
    pages as u64 * page_size
}

/// Issue #55: with the window spent, `free` must still be live. The test maps 512 MiB, fills it,
/// spends the window, unmaps it, and requires `free` to rise by at least half the resident part
/// within 100 ms. Only reads whose `host_statistics64` counters still equal the pre-unmap read
/// count: a read from a fresh window would let a `host_statistics64` free count see the pages
/// too. Other processes can take freed pages first, so a miss is retried.
#[test]
fn free_pages_stay_live_after_rate_limit_window_is_spent() {
    let _serial = MEMORY_CHURN.lock().unwrap_or_else(|e| e.into_inner());
    const SIZE: usize = 512 << 20;
    let host = |m: &SystemMemory| (m.active, m.inactive, m.wired, m.compressor);
    let mut misses = Vec::new();
    for attempt in 0..3 {
        // SAFETY: a fresh anonymous private mapping, checked against MAP_FAILED.
        let region = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANON | libc::MAP_PRIVATE,
                -1,
                0,
            )
        };
        assert_ne!(region, libc::MAP_FAILED);
        // SAFETY: `region` is SIZE writable, page-aligned bytes that nothing else references.
        let words = unsafe { std::slice::from_raw_parts_mut(region.cast::<u64>(), SIZE / 8) };
        // Incompressible, non-zero words, so the compressor cannot shrink or free the pages.
        for (i, w) in words.iter_mut().enumerate() {
            *w = word(attempt, i as u64);
        }
        std::hint::black_box(&words);

        spend_rate_limit_window();
        let before = SystemMemory::read().unwrap();
        let resident = resident_bytes(region, SIZE, before.page_size.0);
        // SAFETY: unmaps exactly the region mapped above; `words` is not used after this.
        assert_eq!(unsafe { libc::munmap(region, SIZE) }, 0);
        let deadline = Instant::now() + Duration::from_millis(100);
        let mut rise = 0;
        while Instant::now() < deadline {
            let now = SystemMemory::read().unwrap();
            if host(&now) == host(&before) {
                rise = rise.max(now.free.0.saturating_sub(before.free.0) * now.page_size.0);
            }
        }
        if resident >= (SIZE / 2) as u64 && rise >= resident / 2 {
            return;
        }
        misses.push(format!(
            "rose {} of {} MiB resident",
            rise >> 20,
            resident >> 20
        ));
        std::thread::sleep(Duration::from_millis(1100));
    }
    panic!("free did not rise within 100 ms of freeing 512 MiB: {misses:?}");
}

/// Issue #55: once the window is spent, `host_statistics64` repeats its last snapshot, and
/// `SystemMemory` must say so. 30 reads in a row span at most two windows, one of them gets at
/// least 15, and a window serves at most 10 live, so some read here repeats the one before it.
#[test]
fn repeated_snapshot_is_marked_cached() {
    let cached = (0..30)
        .filter(|_| SystemMemory::read().unwrap().cached)
        .count();
    assert!(cached > 0, "no read of 30 was marked cached");
}
