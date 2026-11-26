//! The stage 4 bar on the held-out traces, from the committed fixtures, so it holds in CI
//! without model files. The control puts LRU in the predictor's seat to prove the check can fail.

use elastic::bench::prefetch::{self, Bar, HELD_OUT};
use elastic::loader::policy::{Lru, ReuseInterval};

#[test]
fn the_predictor_passes_the_bar_on_every_held_out_trace() {
    let rows = prefetch::run(HELD_OUT, || Box::new(ReuseInterval::new()));
    assert!(
        prefetch::check(&rows).is_empty(),
        "\n{}",
        prefetch::to_markdown(&rows)
    );
}

#[test]
fn the_check_fails_with_lru_as_the_predictor() {
    let rows = prefetch::run(HELD_OUT, || Box::new(Lru::without_prefetch()));
    let failures = prefetch::check(&rows);
    assert_eq!(
        failures.len(),
        rows.len(),
        "\n{}",
        prefetch::to_markdown(&rows)
    );
    assert!(
        failures
            .iter()
            .all(|(_, f)| f.contains(&Bar::HitRateOverLru)),
        "LRU cannot beat itself"
    );
}
