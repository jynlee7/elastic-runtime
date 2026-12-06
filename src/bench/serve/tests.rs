//! The criteria judge each bound on its own, and a CI-sized run on a synthetic 64 MiB GGUF passes
//! the bounds it controls and breaks the `mincore` bound when eviction is off. Throughput,
//! footprint and fault counts depend on the machine and on other tests in this process, so the
//! runs here do not assert them.

use super::*;
use crate::gguf::GgmlType;
use crate::gguf::testutil::{GgufBuilder, TempFile};

const BUDGET: Bytes = Bytes(16 * MIB);

fn passing() -> Measured {
    Measured {
        file: Bytes(1223 * MIB),
        budget: Bytes(384 * MIB),
        mismatches: 0,
        max_resident: Bytes(385 * MIB),
        max_charged: Bytes(384 * MIB),
        footprint_growth: Bytes(20 * MIB),
        ssd_bytes: Bytes(3 << 30),
        read_ns: 1_500_000_000,
        major_faults: 100,
        pages_touched: 200_000,
    }
}

fn failed(m: &Measured) -> Vec<Check> {
    criteria(m)
        .into_iter()
        .filter(|c| !c.pass)
        .map(|c| c.check)
        .collect()
}

#[test]
fn a_run_inside_every_bound_passes() {
    assert_eq!(failed(&passing()), []);
}

/// The CLI accepts budgets up to 2^64 - 2^20 bytes, past `u64::MAX` once the slack is added.
#[test]
fn the_largest_budget_fails_only_the_file_ratio() {
    let m = Measured {
        budget: Bytes(u64::MAX - MIB + 1),
        ..passing()
    };
    assert_eq!(failed(&m), [Check::FileRatio]);
}

type Break = fn(&mut Measured);

#[test]
fn each_bound_fails_on_its_own() {
    let cases: [(Check, Break); 7] = [
        (Check::FileRatio, |m| m.file = Bytes(3 * m.budget.0 - 1)),
        (Check::Hashes, |m| m.mismatches = 1),
        (Check::Resident, |m| {
            m.max_resident = Bytes(m.budget.0 + RESIDENT_SLACK.0 + 1)
        }),
        (Check::Charged, |m| m.max_charged = Bytes(m.budget.0 + 1)),
        (Check::Footprint, |m| {
            m.footprint_growth = Bytes(MAX_FOOTPRINT_GROWTH.0 + 1)
        }),
        // 3 GiB in 2.6 s is 1.15 GiB/s.
        (Check::Throughput, |m| m.read_ns = 2_600_000_000),
        (Check::MajorFaults, |m| {
            m.major_faults = m.pages_touched / 100 + 1
        }),
    ];
    for (check, break_it) in cases {
        let mut m = passing();
        break_it(&mut m);
        assert_eq!(failed(&m), [check]);
    }
}

#[test]
fn the_no_eviction_control_holds_only_above_3x_the_budget() {
    let at = |resident: u64| Measured {
        max_resident: Bytes(resident),
        ..passing()
    };
    let budget = passing().budget.0;
    assert!(holds(Evict::None, Warm::Pread, &at(3 * budget + 1), &[]));
    assert!(!holds(Evict::None, Warm::Pread, &at(3 * budget), &[]));
}

#[test]
fn the_hash_is_the_same_in_chunks_and_sees_one_changed_byte() {
    let mut bytes: Vec<u8> = (0..100_003u32).map(|i| (i * 7) as u8).collect();
    let mut chunked = Hasher::new();
    for chunk in bytes.chunks(BLOCK * 100) {
        chunked.update(chunk);
    }
    let whole = hash(&bytes);
    assert_eq!(chunked.finish(), whole);
    bytes[50_000] ^= 1;
    assert_ne!(hash(&bytes), whole);
    // A zero tail is not the same as no tail.
    assert_ne!(hash(&[0; 33]), hash(&[0; 32]));
}

/// One 8 MiB embedding, then 14 blocks of a 4 KiB norm and two 2 MiB matrices: just over 64 MiB.
pub(in crate::bench::serve) fn model() -> TempFile {
    let mut builder = GgufBuilder::new().tensor("token_embd.weight", GgmlType::F32, &[1024, 2048]);
    for b in 0..14 {
        builder = builder
            .tensor(&format!("blk.{b}.attn_norm.weight"), GgmlType::F32, &[1024])
            .tensor(
                &format!("blk.{b}.attn_q.weight"),
                GgmlType::F32,
                &[1024, 512],
            )
            .tensor(
                &format!("blk.{b}.ffn_up.weight"),
                GgmlType::F32,
                &[1024, 512],
            );
    }
    let file = TempFile::with_bytes(&builder.build()).unwrap();
    // Dirty pages are not clean, so `open`'s invalidation could not drop them.
    File::open(file.path()).unwrap().sync_all().unwrap();
    file
}

fn serve(file: &TempFile, evict: Evict) -> Report {
    serve_with(file, evict, Warm::Pread)
}

fn serve_with(file: &TempFile, evict: Evict, warm: Warm) -> Report {
    let config = Config {
        model: file.path().to_owned(),
        budget: BUDGET,
        passes: 2,
        evict,
        warm,
        stride: 1,
    };
    // SAFETY: the model is the test's own temp file, which nothing writes after it is built.
    unsafe { run(&config, |_, _| {}) }.unwrap()
}

fn verdict(report: &Report, check: Check) -> bool {
    report
        .criteria
        .iter()
        .find(|c| c.check == check)
        .unwrap()
        .pass
}

#[test]
fn the_loader_serves_every_byte_under_the_budget() {
    let file = model();
    let report = serve(&file, Evict::Invalidate);
    for check in [
        Check::FileRatio,
        Check::Hashes,
        Check::Resident,
        Check::Charged,
    ] {
        assert!(verdict(&report, check), "{check:?}: {:?}", report.measured);
    }
    assert_eq!(report.passes.len(), 2);
    assert_eq!(report.samples.len(), 2 * (report.tensors + 1));
    // The budget is a quarter of the file, so a sweep in file order misses on every get.
    for pass in &report.passes {
        assert_eq!(pass.misses, report.tensors);
    }
    assert!(
        report.measured.max_resident.0 > BUDGET.0 / 2,
        "the sweep must fill the budget"
    );
}

#[test]
fn with_eviction_off_the_mincore_bound_fails_and_the_control_holds() {
    let file = model();
    let report = serve(&file, Evict::None);
    assert!(!verdict(&report, Check::Resident));
    assert!(verdict(&report, Check::Hashes));
    assert!(report.holds, "{:?}", report.measured);
    // Only the first pass reads from SSD.
    assert_eq!(report.passes[1].misses, 0);
}

#[test]
fn with_dontneed_eviction_the_mincore_bound_fails_and_the_control_holds() {
    // DONTNEED leaves evicted pages in RAM. Under memory pressure the kernel may take them anyway,
    // which would make the control look broken for a reason unrelated to the loader.
    let calm = || SystemMemory::read().unwrap().pressure == crate::stats::PressureLevel::Normal;
    let file = model();
    let was_calm = calm();
    let report = serve_with(&file, Evict::Dontneed, Warm::Pread);
    assert!(verdict(&report, Check::Hashes));
    if was_calm && calm() {
        assert!(!verdict(&report, Check::Resident), "{:?}", report.measured);
        assert!(report.holds);
    } else {
        eprintln!("pressure was not normal: the DONTNEED control's mincore bound not asserted");
    }
}

#[test]
fn the_fault_control_holds_only_if_throughput_and_faults_both_fail() {
    let criteria = |throughput: bool, faults: bool| {
        [
            Criterion {
                check: Check::Throughput,
                value: 0.0,
                limit: 0.0,
                pass: throughput,
            },
            Criterion {
                check: Check::MajorFaults,
                value: 0.0,
                limit: 0.0,
                pass: faults,
            },
        ]
    };
    let m = |_: ()| passing();
    assert!(holds(
        Evict::Invalidate,
        Warm::Fault,
        &m(()),
        &criteria(false, false)
    ));
    assert!(!holds(
        Evict::Invalidate,
        Warm::Fault,
        &m(()),
        &criteria(true, false)
    ));
    assert!(!holds(
        Evict::Invalidate,
        Warm::Fault,
        &m(()),
        &criteria(false, true)
    ));
}

#[test]
fn a_zero_stride_or_pass_count_is_an_error_not_a_panic() {
    let file = model();
    for (stride, passes) in [(0, 2), (1, 0)] {
        let config = Config {
            model: file.path().to_owned(),
            budget: BUDGET,
            passes,
            evict: Evict::Invalidate,
            warm: Warm::Pread,
            stride,
        };
        // SAFETY: as in `serve_with`.
        let err = unsafe { run(&config, |_, _| {}) }.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }
}
