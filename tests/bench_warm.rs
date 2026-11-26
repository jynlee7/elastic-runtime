//! Runs every warm path with every eviction once at a small size, beside a small hog, and
//! checks what must hold on any Mac. Absolute numbers are never checked: CI runs on different
//! hardware.

use elastic::bench::warm::{self, Config, Evict, HogSpec, Warm};
use elastic::stats::{Bytes, PressureLevel};

const SIZE: u64 = 16 << 20;
const HOG: u64 = 32 << 20;

#[test]
fn every_warm_path_and_eviction_runs_and_behaves() {
    let config = Config {
        size: Bytes(SIZE),
        repeats: 1,
        warms: Warm::ALL.to_vec(),
        evicts: Evict::ALL.to_vec(),
        dir: std::env::temp_dir(),
        hog: Some(HogSpec {
            exe: env!("CARGO_BIN_EXE_elastic").into(),
            size: Bytes(HOG),
        }),
    };
    let report = warm::run(&config, |_| {}).unwrap();
    assert!(report.stopped_early.is_none());
    assert!(
        report.rejected.is_empty(),
        "a file written with F_NOCACHE starts cold: {:?}",
        report.rejected
    );
    assert_eq!(report.trials.len(), Warm::ALL.len() * Evict::ALL.len());
    assert_eq!(report.warm_summaries.len(), Warm::ALL.len());
    assert_eq!(
        report.evict_summaries.len(),
        Warm::ALL.len() * Evict::ALL.len()
    );
    let pages = SIZE / report.page_size.0;

    for t in &report.trials {
        let what = format!("{}/{}", t.warm.name(), t.evict.name());
        assert_eq!(t.pages, pages);
        assert!(
            t.hog_footprint.unwrap().0 >= HOG,
            "the hog holds its memory: {what}"
        );
        let resident = t.after.map(|p| p.resident);
        // Holds at any pressure: pages can only leave the cache, never come back unasked.
        if t.evict == Evict::MsInvalidate {
            assert_eq!(resident, [0; 3], "{what} drops the file's pages");
        }
        // Under pressure other processes may legitimately take this trial's pages, so the
        // "stays resident" and "no disk faults" checks only run when pressure stayed normal.
        let calm = std::iter::once(t.before_evict.pressure)
            .chain(t.after.iter().map(|p| p.system.pressure))
            .all(|p| p == PressureLevel::Normal);
        if !calm {
            eprintln!("{what}: pressure was not normal; residency checks skipped");
            continue;
        }
        assert_eq!(
            t.resident_after_touch, pages,
            "the touch leaves every page resident: {what}"
        );
        match t.warm {
            Warm::Fault => {
                assert_eq!(t.resident_before_touch, 0, "{what}");
                assert!(t.touch_faults.major > 0, "faults read from disk: {what}");
            }
            Warm::Pread => {
                assert_eq!(t.resident_before_touch, pages, "{what}");
                assert_eq!(t.touch_faults.major, 0, "pread-warmed pages: {what}");
            }
            Warm::Rdadvise => {}
        }
        if t.evict != Evict::MsInvalidate {
            assert_eq!(resident, [pages; 3], "{what} leaves the file cached");
        }
        assert!(t.warm_to_touch_ns >= t.warm_ns + t.touch_ns, "{what}");
    }

    let markdown = report.to_markdown();
    for w in Warm::ALL {
        assert_eq!(markdown.matches(&format!("\n| {} |", w.name())).count(), 1);
    }
    for e in Evict::ALL {
        assert_eq!(
            markdown.matches(&format!("\n| {} |", e.name())).count(),
            Warm::ALL.len()
        );
    }
}
