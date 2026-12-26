//! The runtime on a synthetic model of sixteen 4 MiB tensors. None starts on a page boundary, so
//! each touches 257 pages.

use std::{fs, os::unix::fs::symlink, thread, time::Duration};

use serde_json::Value;

use super::*;
use crate::{
    gguf::{
        GgmlType,
        testutil::{GgufBuilder, TempFile},
    },
    loader::{hot_set, ledger::PAGE_SIZE, policy::Lru, tensor_pages},
};

const MIB: u64 = 1 << 20;
const FULL: Bytes = Bytes(64 * MIB);
const FLOOR: Bytes = Bytes(8 * MIB);

/// Sets the runtime's stop flag when dropped. A failed check inside `thread::scope` must still
/// stop the runtime, or the scope waits on it forever.
struct Stop<'a>(&'a AtomicBool);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

fn model() -> TempFile {
    let mut model = GgufBuilder::new();
    for i in 0..16 {
        model = model.tensor(&format!("blk.{i}.w"), GgmlType::F32, &[1024, 1024]);
    }
    TempFile::with_bytes(&model.build()).unwrap()
}

fn open(model: &TempFile, budget: Bytes) -> Loader {
    // SAFETY: the temp file is this test's own, and nothing writes it after it is built.
    unsafe { Loader::open(model.path(), Budget(budget), Box::new(Lru::new())) }.unwrap()
}

fn options(hold: bool) -> Options {
    Options {
        config: Config {
            full: FULL,
            floor: FLOOR,
            grace: Duration::from_secs(10),
            pressure_grace: Duration::from_secs(60),
            shrink_deadline: Duration::from_secs(1),
        },
        hold,
        paused: false,
        games_file: None,
        marked: Marked::new(),
        games_file_error: None,
    }
}

fn lines(path: &std::path::Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn states(lines: &[Value]) -> Vec<&Value> {
    lines.iter().filter(|l| l["line"] == "state").collect()
}

fn wait_for_passes(counters: &HoldCounters, passes: u64) {
    while counters.snapshot().passes < passes {
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn the_hold_client_stops_missing_once_its_set_is_resident() {
    let model = model();
    // Two tensors' bytes fit 8 MiB, but their pages take 513 of its 512.
    let loader = open(&model, FLOOR);
    let first = loader.index().iter().next().unwrap().1;
    assert_eq!(first.len.0, 4 * MIB);
    assert_eq!(tensor_pages(first), 4 * MIB / PAGE_SIZE + 1);

    let (counters, quit) = (HoldCounters::default(), AtomicBool::new(false));
    thread::scope(|scope| {
        scope.spawn(|| counters.run(&loader, &quit));
        wait_for_passes(&counters, 1);
        let cold = counters.snapshot().misses;
        wait_for_passes(&counters, 6);
        quit.store(true, Relaxed);
        let after = counters.snapshot();
        assert_eq!(after.misses, cold, "{after:?}");
        assert!(after.hits > 0, "{after:?}");
    });
}

/// The warmer fills the budget with the hot set the hold client reads, and evicts none of it to
/// warm a tensor past it. A tensor warmed past it took the room of one the hold client was about
/// to `get`, which then failed `Pinned` (#156).
#[test]
fn a_warm_job_leaves_the_hot_set_of_the_budget_resident() {
    let model = model();
    let loader = open(&model, FLOOR);
    let warmer = Warmer::default();
    let (warm, requests) = mpsc::channel();
    warmer.request(&warm);
    drop(warm);
    warmer.run(&loader, &requests);

    let hot = hot_set(loader.tensors(), FLOOR.0);
    assert!(!hot.is_empty());
    for (id, t) in loader.tensors() {
        assert_eq!(loader.is_resident(id), hot.contains(&id), "{}", t.name);
    }
}

/// The hold line names the first tensor whose `get` failed, and the error.
#[test]
fn the_hold_line_names_the_tensor_whose_get_failed_and_why() {
    let model = model();
    // The hot set is the first tensor alone, and a second pinned tensor leaves it no room.
    let loader = open(&model, FLOOR);
    let second = loader.tensors().nth(1).unwrap().0;
    let _pinned = loader.get(second).unwrap();

    let (counters, quit) = (HoldCounters::default(), AtomicBool::new(false));
    thread::scope(|scope| {
        let _quit = Stop(&quit);
        scope.spawn(|| counters.run(&loader, &quit));
        let start = Instant::now();
        while counters.snapshot().get_errors == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "no get failed");
            thread::sleep(Duration::from_millis(1));
        }
    });

    let line = serde_json::to_value(EventLine::Hold(counters.snapshot())).unwrap();
    let first = &line["first_error"];
    assert_eq!(first["tensor"], "blk.0.w", "{line}");
    assert_eq!(first["step"], "get", "{line}");
    let error = first["error"].as_str().unwrap();
    assert!(error.contains("pinned"), "{error}");
}

#[test]
fn a_grow_is_published_as_warming_before_the_warmer_starts() {
    let model = model();
    let loader = open(&model, FULL);
    let events = TempFile::with_bytes(b"").unwrap();
    let mut log = EventLog::create(Some(events.path()), model.path()).unwrap();
    let options = options(false);
    let (warmer, counters) = (Warmer::default(), HoldCounters::default());
    // No warmer thread runs yet, so every job sent stays queued.
    let (warm, requests) = mpsc::channel();
    let mut control = Control {
        loader: &loader,
        options: &options,
        log: &mut log,
        publisher: &Publisher::default(),
        warmer: &warmer,
        counters: &counters,
        warm: Some(warm),
        sampler: &Sampler::default(),
        sample: None,
        controller: Controller::new(options.config),
        seq: 0,
        games_file_error: None,
        last_resize: None,
        state: None,
        hold: HoldStats::default(),
    };
    let now = Instant::now();
    control
        .step(now, Input::Pressure(PressureLevel::Critical))
        .unwrap();
    control.step(now, Input::Pause(true)).unwrap();

    control.stop_warmer();
    warmer.run(&loader, &requests);
    control.refresh().unwrap();

    let lines = lines(events.path());
    let states = states(&lines);
    let grown = states
        .iter()
        .position(|s| s["last_resize"]["to"] == FULL.0)
        .expect("a grow");
    assert_eq!(states[grown]["warming"], true, "{}", states[grown]);
    assert_eq!(states.last().unwrap()["warming"], false);
}

#[test]
fn the_last_lines_are_the_final_state_after_the_warmer_stops_then_the_hold_counters() {
    let model = model();
    let loader = open(&model, FULL);
    let events = TempFile::with_bytes(b"").unwrap();
    let mut log = EventLog::create(Some(events.path()), model.path()).unwrap();
    let (tx, inputs) = mpsc::channel();
    tx.send(Msg::Pressure(PressureLevel::Critical)).unwrap();
    // The grow queues a warm pass that is still running when the inputs disconnect.
    tx.send(Msg::Pause(true)).unwrap();
    drop(tx);
    run(
        &loader,
        &options(true),
        &inputs,
        &mut log,
        &Publisher::default(),
        &AtomicBool::new(false),
    )
    .unwrap();

    let lines = lines(events.path());
    let [.., state, hold] = lines.as_slice() else {
        panic!("{lines:?}");
    };
    assert_eq!(hold["line"], "hold");
    assert_eq!(state["line"], "state");
    assert_eq!(state["warming"], false, "{state}");
    // Nothing touches the ledger after the final state.
    assert_eq!(state["charged"], loader.usage().charged, "{state}");
}

#[test]
fn the_events_file_may_not_be_the_model_under_any_name() {
    let model = model();
    let before = fs::read(model.path()).unwrap();
    // A unique name to put the links beside.
    let dir = TempFile::with_bytes(b"").unwrap();
    let soft = dir.path().with_extension("soft");
    let hard = dir.path().with_extension("hard");
    symlink(model.path(), &soft).unwrap();
    fs::hard_link(model.path(), &hard).unwrap();

    for path in [model.path(), soft.as_path(), hard.as_path()] {
        let error = EventLog::create(Some(path), model.path()).err();
        assert_eq!(
            error.map(|e| e.kind()),
            Some(io::ErrorKind::InvalidInput),
            "{}",
            path.display()
        );
    }
    assert_eq!(fs::read(model.path()).unwrap(), before);

    // Another file is truncated as before.
    let other = TempFile::with_bytes(b"old line\n").unwrap();
    EventLog::create(Some(other.path()), model.path()).unwrap();
    assert_eq!(fs::read(other.path()).unwrap(), b"");
    let _ = (fs::remove_file(soft), fs::remove_file(hard));
}

/// Sends `msg` and returns how long a state line matching `want` took to appear after it.
fn lag_until(
    tx: &mpsc::Sender<Msg>,
    events: &std::path::Path,
    msg: Msg,
    want: impl Fn(&Value) -> bool,
) -> Duration {
    let before = lines(events).len();
    let start = Instant::now();
    tx.send(msg).unwrap();
    loop {
        let lines = lines(events);
        if lines[before..]
            .iter()
            .any(|l| l["line"] == "state" && want(l))
        {
            return start.elapsed();
        }
        assert!(start.elapsed() < Duration::from_secs(3), "no matching line");
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_change_that_does_not_resize_is_published_within_100_ms() {
    let model = model();
    let loader = open(&model, FULL);
    let events = TempFile::with_bytes(b"").unwrap();
    let mut log = EventLog::create(Some(events.path()), model.path()).unwrap();
    let (tx, inputs) = mpsc::channel();
    let (stop, options) = (AtomicBool::new(false), options(false));
    let publisher = Publisher::default();
    let (loader, stop, options, publisher) = (&loader, &stop, &options, &publisher);
    thread::scope(|scope| {
        let runtime = scope.spawn(move || run(loader, options, &inputs, &mut log, publisher, stop));
        let _stop = Stop(stop);
        // Let the startup state and its warm pass settle, so the 1 s refresh is far off.
        thread::sleep(Duration::from_millis(300));
        let lags = [
            lag_until(
                &tx,
                events.path(),
                Msg::Pressure(PressureLevel::Warn),
                |s| s["pressure"] == "warn",
            ),
            lag_until(&tx, events.path(), Msg::Pause(true), |s| {
                s["paused"] == true
            }),
            lag_until(&tx, events.path(), Msg::Pause(false), |s| {
                s["paused"] == false
            }),
        ];
        stop.store(true, Relaxed);
        runtime.join().unwrap().unwrap();
        for lag in lags {
            assert!(lag <= Duration::from_millis(100), "{lags:?}");
        }
        // Samples refresh every 250 ms while the warmer runs. The bound leaves room for a loaded runner.
        let lines = lines(events.path());
        let states = states(&lines);
        for pair in states.windows(2) {
            if pair[0]["warming"] == true {
                let gap = pair[1]["at"].as_f64().unwrap() - pair[0]["at"].as_f64().unwrap();
                assert!(gap <= 0.4, "{gap}: {} then {}", pair[0], pair[1]);
            }
        }
    });
}

#[test]
fn a_failed_games_save_is_published_until_a_save_succeeds() {
    let model = model();
    let loader = open(&model, FULL);
    let events = TempFile::with_bytes(b"").unwrap();
    let mut log = EventLog::create(Some(events.path()), model.path()).unwrap();
    // A file where the games file's directory should be fails the save, even for root.
    let blocker = TempFile::with_bytes(b"").unwrap();
    let options = Options {
        games_file: Some(blocker.path().join("games.json")),
        ..options(false)
    };
    let (warmer, counters) = (Warmer::default(), HoldCounters::default());
    let (warm, _requests) = mpsc::channel();
    let mut control = Control {
        loader: &loader,
        options: &options,
        log: &mut log,
        publisher: &Publisher::default(),
        warmer: &warmer,
        counters: &counters,
        warm: Some(warm),
        sampler: &Sampler::default(),
        sample: None,
        controller: Controller::new(options.config),
        seq: 0,
        games_file_error: None,
        last_resize: None,
        state: None,
        hold: HoldStats::default(),
    };
    let treat = |treat| {
        Input::Treat(Treat {
            bundle_id: "com.apple.TextEdit".to_owned().try_into().unwrap(),
            treat,
        })
    };

    control.step(Instant::now(), treat(true)).unwrap();
    let failed = lines(events.path()).pop().unwrap();
    assert_eq!(failed["candidates"][0]["marked"], true, "{failed}");
    let why = failed["games_file_error"].as_str().unwrap_or_default();
    assert!(why.starts_with("cannot save "), "{failed}");

    fs::remove_file(blocker.path()).unwrap();
    fs::create_dir(blocker.path()).unwrap();
    control.step(Instant::now(), treat(false)).unwrap();
    let saved = lines(events.path()).pop().unwrap();
    assert_eq!(saved["games_file_error"], Value::Null, "{saved}");
    assert!(blocker.path().join("games.json").exists());
    fs::remove_dir_all(blocker.path()).unwrap();
}

#[test]
fn a_model_file_truncated_under_the_runtime_stops_it_with_an_error_naming_the_file() {
    cut_under_the_runtime(false);
}

#[test]
fn a_model_file_truncated_under_a_holding_runtime_stops_it_with_an_error_naming_the_file() {
    cut_under_the_runtime(true);
}

/// Cuts the model to 0 bytes once the warm pass ends and checks that the runtime stops within a
/// second with an error that names the file.
fn cut_under_the_runtime(hold: bool) {
    let model = model();
    // SAFETY: this test breaks the contract on purpose, but only after the warm pass ends. The
    // hold client reads with `pread`, so nothing reads through the mapping once the file is cut.
    let loader = unsafe { Loader::open(model.path(), Budget(FULL), Box::new(Lru::new())) }.unwrap();
    let events = TempFile::with_bytes(b"").unwrap();
    let mut log = EventLog::create(Some(events.path()), model.path()).unwrap();
    let (_tx, inputs) = mpsc::channel();
    let (stop, options) = (AtomicBool::new(false), options(hold));
    let publisher = Publisher::default();
    let (loader, stop, options, publisher) = (&loader, &stop, &options, &publisher);
    thread::scope(|scope| {
        let runtime = scope.spawn(move || run(loader, options, &inputs, &mut log, publisher, stop));
        let _stop = Stop(stop);
        let start = Instant::now();
        while !states(&lines(events.path()))
            .iter()
            .any(|s| s["warming"] == false && s["charged"].as_u64() > Some(0))
        {
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "the warm pass never ended"
            );
            thread::sleep(Duration::from_millis(2));
        }
        fs::OpenOptions::new()
            .write(true)
            .open(model.path())
            .unwrap()
            .set_len(0)
            .unwrap();
        let cut = Instant::now();
        while !runtime.is_finished() && cut.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(2));
        }
        let took = cut.elapsed();
        stop.store(true, Relaxed);
        let error = runtime
            .join()
            .unwrap()
            .expect_err("the runtime ran on over a cut file");
        assert!(took < Duration::from_secs(1), "{took:?}");
        let message = error.to_string();
        assert!(
            message.contains(&model.path().display().to_string()),
            "{message}"
        );
        assert!(message.contains("changed since open"), "{message}");
    });
}

/// The menu shows `resident` as the model's memory, so it must follow the bytes in RAM, not the
/// loader's charge: after a warm, after the kernel takes pages the loader still charges, and after
/// a shrink (#137). No hold client runs, so nothing reads the taken pages back.
#[test]
fn resident_in_the_state_line_follows_the_model_bytes_in_ram_not_the_charge() {
    let model = model();
    let loader = open(&model, FULL);
    let events = TempFile::with_bytes(b"").unwrap();
    let mut log = EventLog::create(Some(events.path()), model.path()).unwrap();
    let (tx, inputs) = mpsc::channel();
    let (stop, options) = (AtomicBool::new(false), options(false));
    let publisher = Publisher::default();
    let (loader, stop, options, publisher) = (&loader, &stop, &options, &publisher);
    let bytes = |state: &Value, key: &str| state[key].as_u64().unwrap();
    // The sampler scans at least a second apart.
    let last_state_when = |want: &dyn Fn(&Value) -> bool| {
        let start = Instant::now();
        loop {
            let lines = lines(events.path());
            let last = states(&lines).last().map(|s| (*s).clone());
            if let Some(state) = last.clone().filter(|s| want(s)) {
                return state;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "no matching line after {last:?}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    };
    thread::scope(|scope| {
        let runtime = scope.spawn(move || run(loader, options, &inputs, &mut log, publisher, stop));
        let _stop = Stop(stop);
        let warm = last_state_when(&|s| s["warming"] == false && bytes(s, "resident") > 0);

        // Another process, or memory pressure, takes a resident tensor's pages.
        let (_, tensor) = loader
            .tensors()
            .find(|&(id, _)| loader.is_resident(id))
            .unwrap();
        let start = (tensor.offset / PAGE_SIZE * PAGE_SIZE) as usize;
        loader.steal(start..start + tensor.len.0 as usize).unwrap();
        let taken = bytes(&warm, "resident") - tensor.len.0 / 2;
        let stolen = last_state_when(&|s| bytes(s, "resident") < taken);

        tx.send(Msg::Pressure(PressureLevel::Critical)).unwrap();
        let shrunk =
            last_state_when(&|s| s["budget"] == FLOOR.0 && bytes(s, "resident") <= FLOOR.0);
        stop.store(true, Relaxed);
        runtime.join().unwrap().unwrap();

        assert!(bytes(&warm, "charged") > FULL.0 / 2, "{warm}");
        assert!(
            bytes(&warm, "resident") <= bytes(&warm, "charged"),
            "{warm}"
        );
        assert!(
            bytes(&stolen, "resident") < bytes(&stolen, "charged"),
            "{stolen}"
        );
        assert!(bytes(&shrunk, "charged") <= FLOOR.0, "{shrunk}");
    });
}
