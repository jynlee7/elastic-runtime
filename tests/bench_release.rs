//! Runs every release mechanism once at a small size and checks what must hold on any Mac.
//! Absolute numbers are never checked: CI runs on different hardware.
//!
//! One test in this binary, so no other test moves this process's footprint mid-trial.

use elastic::bench::release::{self, Config, Mechanism, Trial};
use elastic::stats::Bytes;

const SIZE: u64 = 16 << 20;

fn trial(trials: &[Trial], mechanism: Mechanism) -> &Trial {
    trials.iter().find(|t| t.mechanism == mechanism).unwrap()
}

#[test]
fn every_mechanism_runs_and_behaves() {
    let config = Config {
        size: Bytes(SIZE),
        repeats: 1,
        mechanisms: Mechanism::ALL.to_vec(),
        dir: std::env::temp_dir(),
    };
    let report = release::run(&config, |_| {}).unwrap();
    assert!(report.stopped_early.is_none());
    assert_eq!(report.trials.len(), Mechanism::ALL.len());
    assert_eq!(report.summaries.len(), Mechanism::ALL.len());
    let size_mib = (SIZE >> 20) as f64;
    let pages = SIZE / report.page_size.0;

    for t in &report.trials {
        assert_eq!(t.pages, pages);
        assert!(t.refault_ns > 0, "{:?}", t.mechanism);
        assert!(t.survived_pages <= pages);
        if t.mechanism.is_file() {
            // Clean file pages are not charged to the footprint, and the file always reads
            // back intact.
            assert!(t.footprint_growth_mib() < size_mib / 4.0, "{t:#?}");
            assert_eq!(t.survived_pages, pages, "{:?}", t.mechanism);
        } else {
            // Dirty anonymous pages are.
            assert!(t.footprint_growth_mib() > size_mib * 0.9, "{t:#?}");
        }
    }

    let munmap = trial(&report.trials, Mechanism::Munmap);
    assert!(munmap.footprint_drop_mib() > size_mib * 0.9, "{munmap:#?}");
    assert_eq!(munmap.survived_pages, 0, "a fresh mapping is zero-filled");

    let reusable = trial(&report.trials, Mechanism::FreeReusable);
    assert!(
        reusable.footprint_drop_mib() > size_mib * 0.9,
        "{reusable:#?}"
    );

    let purgeable = trial(&report.trials, Mechanism::Purgeable);
    assert!(
        purgeable.footprint_drop_mib() > size_mib * 0.9,
        "{purgeable:#?}"
    );
    let purged = purgeable.purged.unwrap();
    assert!(
        purged || purgeable.survived_pages == pages,
        "a purgeable region that was not purged keeps its contents: {purgeable:#?}"
    );

    let control = trial(&report.trials, Mechanism::Control);
    assert_eq!(control.survived_pages, pages);
    assert!(control.footprint_drop_mib().abs() < size_mib / 4.0);

    let markdown = report.to_markdown();
    for m in Mechanism::ALL {
        assert_eq!(markdown.matches(&format!("\n| {} |", m.name())).count(), 2);
    }
}
