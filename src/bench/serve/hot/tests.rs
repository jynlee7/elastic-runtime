//! Short runs of both modes on the synthetic 64 MiB GGUF. Bounds the kernel can break under
//! memory pressure are asserted only while pressure stays normal.

use super::*;
use crate::bench::serve::tests::model;
use crate::gguf::testutil::TempFile;

const MIB: u64 = 1 << 20;

fn calm() -> bool {
    SystemMemory::read().unwrap().pressure == PressureLevel::Normal
}

fn config(file: &TempFile, budget: u64, evict: Evict, warm: Warm) -> Config {
    Config {
        model: file.path().to_owned(),
        budget: Bytes(budget),
        evict,
        warm,
        order: Order::EvictFirst,
    }
}

fn run_hot(
    config: &Config,
    passes: usize,
    steal_every: u64,
    on_pass: impl FnMut(usize, &HotPass),
) -> io::Result<HotReport> {
    // SAFETY: the model is the test's own temp file, which nothing writes after it is built.
    unsafe { super::run_hot(config, passes, steal_every, on_pass) }
}

fn run_resize(
    config: &Config,
    cycle: Cycle,
    on_step: impl FnMut(&Step),
) -> io::Result<ResizeReport> {
    // SAFETY: as in `run_hot`.
    unsafe { super::run_resize(config, cycle, on_step) }
}

fn passes(report: &[Criterion], check: Check) -> bool {
    report.iter().find(|c| c.check == check).unwrap().pass
}

#[test]
fn the_hot_set_is_first_fit_in_file_order() {
    let file = model();
    let index = crate::gguf::parse(&File::open(file.path()).unwrap()).unwrap();
    let tensors: Vec<_> = index.iter().map(|(id, t)| (id, t.clone())).collect();
    // The 8 MiB embedding comes first and does not fit 4 MiB, so the walk skips it and takes
    // the blocks' tensors after it.
    let set = hot_set(&tensors, 4 * MIB);
    assert!(!set.contains(&0));
    assert!(!set.is_empty());
    let used: u64 = set
        .iter()
        .map(|&i| tensor_pages(&tensors[i].1) * PAGE_SIZE)
        .sum();
    assert!(used <= 4 * MIB);
    assert_eq!(hot_set(&tensors, u64::MAX).len(), tensors.len());
}

#[test]
fn hot_passes_hit_and_read_back_every_stolen_page() {
    let file = model();
    let report = run_hot(
        &config(&file, 128 * MIB, Evict::Invalidate, Warm::Pread),
        4,
        4,
        |_, _| {},
    )
    .unwrap();
    assert!(report.holds, "{:?}", report.criteria);
    assert_eq!(report.hot_tensors, report.tensors);
    let first = &report.passes[0];
    assert_eq!(first.misses, first.gets, "pass 1 is cold");
    assert_eq!(report.passes[1].stolen, Bytes(0));
    for p in &report.passes[2..] {
        assert!(p.stolen.0 > 0);
        // The kernel can only take more under pressure, so this holds at any pressure.
        assert!(
            p.reread.0 >= p.stolen.0 - p.stolen_in_ram.0,
            "read back {:?} of {:?} stolen",
            p.reread,
            p.stolen
        );
    }
    assert!(report.probe.is_some(), "pass 2 has clean hits");
}

#[test]
fn with_fault_warming_stolen_pages_are_not_read_back() {
    let file = model();
    let report = run_hot(
        &config(&file, 128 * MIB, Evict::Invalidate, Warm::Fault),
        3,
        4,
        |_, _| {},
    )
    .unwrap();
    assert!(report.holds);
    assert_eq!(report.passes[2].reread, Bytes(0));
    assert!(report.probe.is_none(), "a faulting hit is not a clean one");
}

#[test]
fn resizing_under_two_clients_keeps_bytes_right_and_ram_under_budget() {
    let file = model();
    let cycle = Cycle {
        every: Duration::from_millis(50),
        floor: Bytes(12 * MIB),
        length: Duration::from_millis(1000),
    };
    let report = run_resize(
        &config(&file, 32 * MIB, Evict::Invalidate, Warm::Pread),
        cycle,
        |_| {},
    )
    .unwrap();
    assert!(passes(&report.criteria, Check::Hashes));
    assert!(
        passes(&report.criteria, Check::Errors),
        "{:?}",
        report.clients
    );
    // Pressure only takes pages, so the bounds hold at any pressure.
    for check in [Check::Resident, Check::Frozen, Check::InFlight] {
        assert!(
            passes(&report.criteria, check),
            "{check:?}: {:?}",
            report.steps
        );
    }
    // Each step reads `mincore` twice and waits for the clients, so it can run late: check that
    // both directions happened, not how many steps fit the second.
    for to in [cycle.floor, Bytes(32 * MIB)] {
        assert!(
            report.steps.iter().any(|s| s.to == to),
            "{:?}",
            report.steps
        );
    }
    assert!(report.clients.iter().all(|c| c.gets > 0));
    assert!(passes(&report.criteria, Check::Resizes));
    assert!(passes(&report.criteria, Check::Reads));
    // Draining the trace at every step must lose no event: each successful get is a hit or a miss.
    let gets: u64 = report.clients.iter().map(|c| c.gets).sum();
    assert_eq!(report.hits + report.misses, gets);
}

#[test]
fn with_dontneed_eviction_the_quiescent_bound_fails() {
    let file = model();
    let cycle = Cycle {
        every: Duration::from_millis(50),
        floor: Bytes(12 * MIB),
        length: Duration::from_millis(500),
    };
    let was_calm = calm();
    let report = run_resize(
        &config(&file, 32 * MIB, Evict::Dontneed, Warm::Pread),
        cycle,
        |_| {},
    )
    .unwrap();
    assert!(passes(&report.criteria, Check::Hashes));
    if was_calm && calm() {
        assert!(report.holds, "{:?}", report.steps);
    } else {
        eprintln!("pressure was not normal: the DONTNEED control not asserted");
    }
}

#[test]
fn a_control_holds_only_when_its_bound_fails() {
    let resident = |pass| Criterion {
        check: Check::Resident,
        value: 0.0,
        limit: 0.0,
        pass,
    };
    assert!(holds(
        Evict::Dontneed,
        Warm::Pread,
        Order::EvictFirst,
        &[resident(false)]
    ));
    assert!(!holds(
        Evict::Dontneed,
        Warm::Pread,
        Order::EvictFirst,
        &[resident(true)]
    ));
    assert!(holds(
        Evict::Invalidate,
        Warm::Pread,
        Order::EvictFirst,
        &[resident(true)]
    ));
    assert!(!holds(
        Evict::Invalidate,
        Warm::Pread,
        Order::EvictFirst,
        &[resident(false)]
    ));
    let frozen = |pass| Criterion {
        check: Check::Frozen,
        ..resident(pass)
    };
    // The read-first control breaks the budget only inside a get, so the quiescent bound may hold.
    assert!(holds(
        Evict::Invalidate,
        Warm::Pread,
        Order::ReadFirst,
        &[resident(true), frozen(false)]
    ));
    assert!(!holds(
        Evict::Invalidate,
        Warm::Pread,
        Order::ReadFirst,
        &[resident(false), frozen(true)]
    ));
}

#[test]
fn bad_schedules_are_errors_not_panics() {
    let file = model();
    let c = config(&file, 32 * MIB, Evict::Invalidate, Warm::Pread);
    let floor_above = Cycle {
        every: Duration::from_millis(50),
        floor: Bytes(64 * MIB),
        length: Duration::from_millis(100),
    };
    let err = run_resize(&c, floor_above, |_| {}).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    // A period longer than the run would skip every resize and pass on no readings.
    let too_long = Cycle {
        every: Duration::from_millis(200),
        floor: Bytes(12 * MIB),
        length: Duration::ZERO,
    };
    let err = run_resize(&c, too_long, |_| {}).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    let err = run_hot(&c, 1, 4, |_, _| {}).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn only_a_too_large_at_a_shrunk_budget_is_explained_by_a_resize() {
    let too_large = |budget| LoadError::TooLarge {
        tensor: TensorId(0),
        len: Bytes(200 * MIB),
        budget: Bytes(budget),
    };
    let full = Bytes(1024 * MIB);
    let mut errors = Errors::default();
    errors.count(too_large(128 * MIB), full);
    errors.count(
        LoadError::Pinned {
            need: Bytes(MIB),
            pinned: Bytes(MIB),
            budget: Bytes(MIB),
        },
        full,
    );
    assert_eq!(errors.unexplained(), 0);
    errors.count(too_large(full.0), full);
    errors.count(LoadError::Io(io::Error::other("disk")), full);
    assert_eq!(errors.unexplained(), 2);
}

#[test]
fn a_run_with_no_resizes_or_reads_does_not_hold() {
    let c = |check, value| at_least(check, value, 1.0);
    let ok = [c(Check::Resizes, 1.0), c(Check::Reads, 1.0)];
    let none = [c(Check::Resizes, 0.0), c(Check::Reads, 0.0)];
    for (evict, warm) in [
        (Evict::Invalidate, Warm::Pread),
        (Evict::Invalidate, Warm::Fault),
    ] {
        assert!(holds(evict, warm, Order::EvictFirst, &ok));
        assert!(!holds(evict, warm, Order::EvictFirst, &none));
    }
    let resident_fails = Criterion {
        check: Check::Resident,
        value: 1.0,
        limit: 0.0,
        pass: false,
    };
    assert!(!holds(
        Evict::Dontneed,
        Warm::Pread,
        Order::EvictFirst,
        &[none[0], none[1], resident_fails]
    ));
}

#[test]
fn stealing_stays_inside_the_hot_set() {
    let file = model();
    // 4 MiB leaves the 8 MiB embedding out of the hot set.
    let report = run_hot(
        &config(&file, 4 * MIB, Evict::Invalidate, Warm::Pread),
        4,
        1,
        |_, _| {},
    )
    .unwrap();
    assert!(report.hot_tensors < report.tensors);
    for p in &report.passes[2..] {
        // Every page is stolen at `every` 1, so the count is the hot set's pages, at most its
        // bytes plus one page of slack per tensor for shared boundaries.
        assert!(p.stolen.0 > 0);
        assert!(
            p.stolen.0 <= report.hot_bytes.0 + report.hot_tensors as u64 * PAGE_SIZE,
            "stole {:?} from a hot set of {:?}",
            p.stolen,
            report.hot_bytes
        );
    }
}

fn step(to: u64, still_pinned: u64) -> Step {
    let frozen = Frozen {
        resident: Bytes(0),
        held_ms: 0.0,
        scans: 2,
    };
    Step {
        at_ms: 0.0,
        to: Bytes(to),
        took_ms: 0.0,
        met_deadline: true,
        charged_after: Bytes(0),
        still_pinned: Bytes(still_pinned),
        concurrent: Bytes(0),
        frozen,
        frozen_first: false,
        in_flight: None,
        in_flight_bound: Bytes(0),
        gate_wait_ms: 0.0,
        quiescent: Bytes(0),
        quiescent_charged: Bytes(0),
        quiescent_pinned: Bytes(0),
        pressure: PressureLevel::Normal,
        swap_used: Bytes(0),
    }
}

#[test]
fn bound_saturates_where_either_addition_overflows() {
    // Adding `still_pinned` overflows: the first sum is `u64::MAX`, and so is the second.
    assert_eq!(step(u64::MAX, 1).bound(), Bytes(u64::MAX));
    // Adding `still_pinned` fits, and only adding `RESIDENT_SLACK` overflows.
    assert_eq!(step(u64::MAX - 1, 0).bound(), Bytes(u64::MAX));
    // Below the edge nothing saturates.
    assert_eq!(step(MIB, MIB).bound(), Bytes(2 * MIB + RESIDENT_SLACK.0));
}

/// Every excess of a step whose readings are all `reading` and whose bounds are near `budget`.
fn excesses(reading: u64, budget: u64) -> [i64; 4] {
    let mut s = step(budget, 0);
    s.quiescent = Bytes(reading);
    s.frozen.resident = Bytes(reading);
    s.concurrent = Bytes(reading);
    s.in_flight = Some(s.frozen);
    s.in_flight_bound = Bytes(budget);
    [
        s.excess(),
        s.frozen_excess(),
        s.concurrent_excess(),
        s.in_flight_excess().unwrap(),
    ]
}

#[test]
fn excess_keeps_its_sign_when_the_bound_is_2_63_or_more() {
    // `--budget 8796093022206` puts the budget at 2^63 bytes; a real reading is far under it.
    assert!(excesses(MIB, 1 << 63).iter().all(|&e| e < 0));
    // The largest budget saturates the bounds at `u64::MAX`, more headroom than an i64 holds.
    assert_eq!(excesses(0, u64::MAX), [i64::MIN; 4]);
    // A reading over a bound of 2^63 or more is over by the difference.
    let [quiescent, frozen, concurrent, in_flight] = excesses(u64::MAX, 1 << 63);
    let over_bound = i64::MAX - RESIDENT_SLACK.0 as i64;
    assert_eq!([quiescent, frozen, concurrent], [over_bound; 3]);
    assert_eq!(in_flight, i64::MAX);
}
