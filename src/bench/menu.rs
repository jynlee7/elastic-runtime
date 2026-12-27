//! Stage 5 unit 5: the PLAN predicate end to end. `elastic run` holds a small synthetic model, the
//! menu-bar app subscribes to its socket, and the bench launches Chess, pauses, resumes and quits
//! Chess. For each action it measures how long the app took to apply a state line that shows it.
//! Section 3 of `docs/design/stage5-menubar.md` defines each mark.
//!
//! Every time here is wall-clock unix seconds, the clock of the `--events` file and of the app's
//! `ELASTIC_MENU_TRACE`. An action's time is when the change happened: Chess's process start for
//! launch, its `NOTE_EXIT` for quit, and for pause and resume the bench's clock just before it
//! writes the request to its own connection. The watcher's `app` line is kept as a diagnostic.
//!
//! With `delay` set, the app reads through a relay that holds each line for `delay`. That is the
//! control: a client that is late must make the bench fail.

use std::{
    collections::HashSet,
    fs,
    io::{self, BufRead, BufReader, Write},
    os::unix::net::{UnixListener, UnixStream},
    path::{Path, PathBuf},
    process::{self, Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant, SystemTime},
};

use serde::{Deserialize, Serialize};

use super::{
    ChildSocket,
    resize::{Chess, Quit, find_new_chess, poll, quit_running_chess, unix},
    sys::{process_start, signal},
};
use crate::gguf::testutil::model_like;
use crate::launches::sys::list_pids;
use crate::stats::Bytes;

const MIB: u64 = 1 << 20;
/// The design's bar: the app shows an action within this of it.
pub const LIMIT: f64 = 1.0;
pub const RUNS: usize = 5;
/// Quiet time between actions, so each action's lines are alone.
const SETTLE: Duration = Duration::from_millis(1500);
const STEP_LIMIT: Duration = Duration::from_secs(8);
const START_LIMIT: Duration = Duration::from_secs(10);
const STOP_LIMIT: Duration = Duration::from_secs(10);
const BETWEEN_RUNS: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Debug)]
pub struct Config {
    /// The `.app` bundle, built by `menubar/make-app.sh`.
    pub app: PathBuf,
    pub runs: usize,
    /// The runtime's budget. The model is a fixed small one that fits it.
    pub size: Bytes,
    /// The control: the relay holds each line this long before the app sees it.
    pub delay: Duration,
    /// This binary, which runs `elastic run`.
    pub exe: PathBuf,
    pub dir: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    Launch,
    Pause,
    Resume,
    Quit,
}

const ACTIONS: [Action; 4] = [Action::Launch, Action::Pause, Action::Resume, Action::Quit];

/// One action in one run.
#[derive(Clone, Debug, Serialize)]
pub struct Mark {
    pub action: Action,
    /// When the change happened: Chess's process start for launch, its `NOTE_EXIT` (`t_exit`) for
    /// quit, the request write for pause and resume.
    pub at: f64,
    /// When the runtime learned of it: the watcher's `app` line for launch and quit, `at` for
    /// pause and resume.
    pub seen_at: f64,
    /// The first state line that shows the action, and when the control thread built it.
    pub seq: Option<u64>,
    pub line_at: Option<f64>,
    /// When the app applied a line with that `seq` or a later one.
    pub shown_at: Option<f64>,
    /// `shown_at - at`, the number the bar judges. It includes the watcher's delay.
    pub lag: Option<f64>,
    /// Per field: the first line after the action whose value differs from the last line before
    /// it, and the lag until the app showed it. `None` when no line changed that field.
    pub fields: Vec<(&'static str, Option<f64>)>,
    /// For launch, the budget's shrink after it; for quit, its grow back. The bar does not judge
    /// either, because pressure can make the shrink before the launch and hold the grow while it
    /// is critical or still in its grace.
    pub resize: Option<Resize>,
}

/// The first line after a launch whose budget is smaller than before it, or after a quit whose
/// budget is larger.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Resize {
    /// From the action until the app showed that line. `None` when the budget had not changed
    /// that way by the end of the run.
    pub lag: Option<f64>,
    /// That line's cause: `game` or `games_quit`, or a pressure cause such as `pressure_eased`.
    pub cause: Option<String>,
    /// The pressure level on the line that showed the action.
    pub pressure: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Run {
    pub void: Option<String>,
    pub marks: Vec<Mark>,
    pub state_lines: usize,
    pub trace_lines: usize,
    /// Over every line the app applied in the run, the time from the control thread building it
    /// to the app applying it. Footprint and pressure ride on these lines.
    pub apply_lag_max: Option<f64>,
    /// How many times the footprint, and the pressure level, changed from one line to the next.
    pub footprint_changes: usize,
    pub pressure_changes: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub delay_ms: u64,
    pub model_mib: u64,
    pub runs: Vec<Run>,
    /// The largest lag per action, `None` when a run never showed it.
    pub worst: Vec<(Action, Option<f64>)>,
    pub pass: bool,
}

pub fn run(config: &Config, mut on_run: impl FnMut(&Run)) -> io::Result<Report> {
    let model = config
        .dir
        .join(format!("elastic-menu-{}.gguf", process::id()));
    model_like(8, 1024, 2048, 8192).write_streaming(&model)?;
    let _model = Remove(model.clone());
    let model_len = fs::metadata(&model)?.len();
    if model_len > config.size.0 {
        return Err(io::Error::other("the model is larger than the budget"));
    }
    quit_running_chess()?;
    let mut runs = Vec::new();
    for n in 0..config.runs {
        if n > 0 {
            thread::sleep(BETWEEN_RUNS);
        }
        let run = match run_one(config, &model, n) {
            Ok(run) => run,
            Err(e) => Run {
                void: Some(e.to_string()),
                marks: Vec::new(),
                state_lines: 0,
                trace_lines: 0,
                apply_lag_max: None,
                footprint_changes: 0,
                pressure_changes: 0,
            },
        };
        on_run(&run);
        runs.push(run);
    }
    let (worst, pass) = judge(&runs, config.runs);
    Ok(Report {
        delay_ms: config.delay.as_millis() as u64,
        model_mib: config.size.0 / MIB,
        runs,
        worst,
        pass,
    })
}

/// The worst lag per action, and whether all `expected` runs are non-void with every worst lag
/// within the bar.
fn judge(runs: &[Run], expected: usize) -> (Vec<(Action, Option<f64>)>, bool) {
    let worst: Vec<_> = ACTIONS
        .iter()
        .map(|&a| {
            let lags = runs
                .iter()
                .map(|r| r.marks.iter().find(|m| m.action == a)?.lag);
            let worst = lags.clone().try_fold(0.0_f64, |w, l| Some(w.max(l?)));
            (a, worst)
        })
        .collect();
    let pass = runs.len() == expected
        && runs.iter().all(|r| r.void.is_none())
        && worst.iter().all(|(_, w)| w.is_some_and(|w| w <= LIMIT));
    (worst, pass)
}

struct Remove(PathBuf);
impl Drop for Remove {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// A child that is stopped when dropped.
struct Proc(Child, libc::c_int);
impl Proc {
    fn stop(&mut self) {
        if matches!(self.0.try_wait(), Ok(Some(_))) {
            return;
        }
        let _ = signal(self.0.id().cast_signed(), self.1);
        let deadline = Instant::now() + STOP_LIMIT;
        while Instant::now() < deadline {
            if matches!(self.0.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Drop for Proc {
    fn drop(&mut self) {
        self.stop();
    }
}

#[derive(Debug, Deserialize)]
struct State {
    seq: u64,
    at: f64,
    budget: Bytes,
    paused: bool,
    games: Vec<String>,
    footprint: Bytes,
    pressure: String,
    last_resize: Option<LastResize>,
}

#[derive(Debug, Deserialize)]
struct LastResize {
    cause: Cause,
}

#[derive(Debug, Deserialize)]
struct Cause {
    kind: String,
}

#[derive(Debug, Deserialize)]
struct AppLine {
    event: String,
    at: f64,
    pid: i32,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "line", rename_all = "lowercase")]
enum Line {
    State(State),
    App(AppLine),
    Hold,
}

impl State {
    fn cause(&self) -> Option<&str> {
        self.last_resize.as_ref().map(|r| r.cause.kind.as_str())
    }
}

/// The events file as it is now. An unfinished last line is skipped.
fn read_events(path: &Path) -> io::Result<(Vec<State>, Vec<AppLine>)> {
    let text = fs::read_to_string(path).unwrap_or_default();
    let complete = text.rfind('\n').map_or("", |end| &text[..end]);
    let (mut states, mut apps) = (Vec::new(), Vec::new());
    for line in complete.lines().filter(|l| !l.trim().is_empty()) {
        match serde_json::from_str(line).map_err(io::Error::other)? {
            Line::State(s) => states.push(s),
            Line::App(a) => apps.push(a),
            Line::Hold => {}
        }
    }
    Ok((states, apps))
}

/// `(seq, unix seconds)` for each line the app applied.
fn read_trace(path: &Path) -> Vec<(u64, f64)> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (seq, at) = l.split_once(' ')?;
            Some((seq.parse().ok()?, at.parse().ok()?))
        })
        .collect()
}

/// Waits until `find` returns something from the events file.
fn wait_events<T>(
    events: &Path,
    mut find: impl FnMut(&[State], &[AppLine]) -> Option<T>,
) -> io::Result<Option<T>> {
    let deadline = Instant::now() + STEP_LIMIT;
    while Instant::now() < deadline {
        let (states, apps) = read_events(events)?;
        if let Some(found) = find(&states, &apps) {
            return Ok(Some(found));
        }
        thread::sleep(POLL);
    }
    Ok(None)
}

fn connect(path: &Path) -> io::Result<UnixStream> {
    let deadline = Instant::now() + START_LIMIT;
    loop {
        match UnixStream::connect(path) {
            Ok(s) => return Ok(s),
            Err(e) if Instant::now() >= deadline => return Err(e),
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// Forwards the runtime's lines to the one client that connects to `listen`, each held for
/// `delay`, and forwards the client's requests at once.
fn relay(listen: &Path, upstream: &Path, delay: Duration) -> io::Result<()> {
    let listener = UnixListener::bind(listen)?;
    let upstream = upstream.to_owned();
    thread::spawn(move || {
        let Ok((client, _)) = listener.accept() else {
            return;
        };
        let Ok(server) = connect(&upstream) else {
            return;
        };
        let (Ok(mut requests), Ok(mut lines)) = (server.try_clone(), client.try_clone()) else {
            return;
        };
        thread::spawn(move || {
            let _ = io::copy(&mut &client, &mut requests);
        });
        let (tx, rx) = mpsc::channel::<(Instant, String)>();
        thread::spawn(move || {
            for (at, line) in rx {
                thread::sleep((at + delay).saturating_duration_since(Instant::now()));
                if lines.write_all(line.as_bytes()).is_err() {
                    return;
                }
            }
        });
        for line in BufReader::new(server).lines().map_while(Result::ok) {
            if tx.send((Instant::now(), line + "\n")).is_err() {
                return;
            }
        }
    });
    Ok(())
}

fn run_one(config: &Config, model: &Path, n: usize) -> io::Result<Run> {
    let tag = format!("elastic-menu-{}-{n}", process::id());
    let (events, trace) = (
        config.dir.join(format!("{tag}.events")),
        config.dir.join(format!("{tag}.trace")),
    );
    let socket = ChildSocket::new(&config.dir, &tag)?;
    let relayed = config.dir.join(format!("{tag}r.sock"));
    // Nothing marks a game here, so the file stays unwritten. Naming it keeps the run off the
    // user's own list.
    let games = config.dir.join(format!("{tag}.games"));
    let _cleanup = [&events, &trace, &relayed, &games].map(|p| Remove(p.clone()));
    let mib = config.size.0 / MIB;
    // Grace 0 makes a quit grow at once, so the quit and its grow are one action.
    let mut runtime = Proc(
        Command::new(&config.exe)
            .arg("run")
            .arg("--model")
            .arg(model)
            .args([
                "--budget",
                &mib.to_string(),
                "--floor",
                &(mib / 2).to_string(),
            ])
            .args(["--grace", "0"])
            .arg("--events")
            .arg(&events)
            .arg("--socket")
            .arg(socket.path())
            .arg("--games-file")
            .arg(&games)
            .stdout(Stdio::null())
            .spawn()?,
        libc::SIGTERM,
    );
    let mut client = connect(socket.path())?;
    let app_socket = if config.delay.is_zero() {
        socket.path().to_owned()
    } else {
        relay(&relayed, socket.path(), config.delay)?;
        relayed.clone()
    };
    let _app = Proc(
        Command::new(config.app.join("Contents/MacOS/ElasticMenu"))
            .arg(&app_socket)
            .env("ELASTIC_MENU_TRACE", &trace)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?,
        libc::SIGTERM,
    );
    // The app shows its first line, so what follows measures changes, not startup.
    if poll(START_LIMIT, POLL, || !read_trace(&trace).is_empty()).is_none() {
        return Err(io::Error::other("the app applied no line within 10 s"));
    }
    thread::sleep(SETTLE);

    let mut marks: Vec<Mark> = Vec::new();
    let before: HashSet<i32> = list_pids()?.into_iter().collect();
    let pid = {
        let status = Command::new("open").args(["-a", "Chess"]).status()?;
        if !status.success() {
            return Err(io::Error::other(format!(
                "open -a Chess exited with {status}"
            )));
        }
        find_new_chess(&before)?.ok_or_else(|| io::Error::other("no Chess pid within 10 s"))?
    };
    let chess = Chess::arm(pid)?;
    let t_start = unix(process_start(pid)?);
    let t_launch = wait_events(&events, |_, apps| {
        apps.iter()
            .find(|a| a.event == "launch" && a.pid == pid)
            .map(|a| a.at)
    })?
    .ok_or_else(|| io::Error::other("no launch line in --events"))?;
    marks.push(mark(
        Action::Launch,
        t_start,
        t_launch,
        &events,
        &trace,
        shows_launch,
    )?);
    thread::sleep(SETTLE);

    for (action, paused) in [(Action::Pause, true), (Action::Resume, false)] {
        let request = format!("{{\"pause\":{paused}}}\n");
        let t = unix(SystemTime::now());
        client.write_all(request.as_bytes())?;
        marks.push(mark(action, t, t, &events, &trace, |s| s.paused == paused)?);
        thread::sleep(SETTLE);
    }

    // A Chess that ignores the request for 5 s is killed, and that exit is the one shown.
    let t_exit = match chess.quit()? {
        Quit::Exited(at) | Quit::Killed(Some(at)) => unix(at),
        Quit::Killed(None) => {
            return Err(io::Error::other(
                "Chess did not exit within 15 s of the quit request",
            ));
        }
    };
    let t_quit = wait_events(&events, |_, apps| {
        apps.iter()
            .find(|a| a.event == "quit" && a.pid == pid)
            .map(|a| a.at)
    })?
    .ok_or_else(|| io::Error::other("no quit line in --events"))?;
    marks.push(mark(
        Action::Quit,
        t_exit,
        t_quit,
        &events,
        &trace,
        shows_quit,
    )?);
    thread::sleep(SETTLE);

    // Stopping the runtime writes the final lines, so read the counts before it.
    let states = read_events(&events)?.0;
    let trace_entries = read_trace(&trace);
    let apply_lag_max = trace_entries
        .iter()
        .filter_map(|&(seq, t)| Some(t - states.iter().find(|s| s.seq == seq)?.at))
        .reduce(f64::max);
    let ends: Vec<f64> = marks
        .iter()
        .skip(1)
        .map(|m| m.at)
        .chain([f64::INFINITY])
        .collect();
    for (mark, end) in marks.iter_mut().zip(ends) {
        mark.fields = fields(&states, &trace_entries, mark.at, end);
        mark.resize = resize(&states, &trace_entries, mark);
    }
    let changes = |differs: &dyn Fn(&State, &State) -> bool| {
        states.windows(2).filter(|w| differs(&w[0], &w[1])).count()
    };
    runtime.stop();
    Ok(Run {
        void: None,
        marks,
        state_lines: states.len(),
        trace_lines: trace_entries.len(),
        apply_lag_max,
        footprint_changes: changes(&|a, b| a.footprint != b.footprint),
        pressure_changes: changes(&|a, b| a.pressure != b.pressure),
    })
}

/// Per field, the lag until the app showed the first line in `[at, end)` whose value differs from
/// the last line before `at`. Read after the whole run, so a change that comes late in the
/// window is counted.
fn fields(
    states: &[State],
    trace: &[(u64, f64)],
    at: f64,
    end: f64,
) -> Vec<(&'static str, Option<f64>)> {
    let Some(base) = states.iter().rev().find(|s| s.at < at) else {
        return Vec::new();
    };
    let after = |differs: &dyn Fn(&State) -> bool| {
        let s = states
            .iter()
            .find(|s| s.at >= at && s.at < end && differs(s))?;
        let shown = trace.iter().find(|&&(seq, _)| seq >= s.seq)?.1;
        Some(shown - at)
    };
    vec![
        ("budget", after(&|s| s.budget != base.budget)),
        ("cause", after(&|s| s.cause() != base.cause())),
        ("paused", after(&|s| s.paused != base.paused)),
        ("games", after(&|s| s.games != base.games)),
        ("footprint", after(&|s| s.footprint != base.footprint)),
        ("pressure", after(&|s| s.pressure != base.pressure)),
    ]
}

/// A launch is shown when Chess joins `games`. The shrink is not part of it: pressure may have
/// shrunk the budget to the floor already.
fn shows_launch(s: &State) -> bool {
    s.games.iter().any(|g| g == "Chess")
}

/// A quit is shown when Chess leaves `games`. The grow back is not part of it: the runtime holds
/// that grow while pressure is critical or still in its grace.
fn shows_quit(s: &State) -> bool {
    !s.games.iter().any(|g| g == "Chess")
}

/// The shrink after a launch or the grow after a quit, read after the whole run. `None` for
/// pause and resume, and when the action was never shown.
fn resize(states: &[State], trace: &[(u64, f64)], action: &Mark) -> Option<Resize> {
    let resized: fn(u64, u64) -> bool = match action.action {
        Action::Launch => |before, now| now < before,
        Action::Quit => |before, now| now > before,
        Action::Pause | Action::Resume => return None,
    };
    let shown = states.iter().find(|s| Some(s.seq) == action.seq)?;
    let before = states.iter().rev().find(|s| s.at < action.at)?.budget;
    let line = states
        .iter()
        .find(|s| s.at >= action.at && resized(before.0, s.budget.0));
    Some(Resize {
        lag: line.and_then(|l| Some(trace.iter().find(|&&(seq, _)| seq >= l.seq)?.1 - action.at)),
        cause: line.and_then(|l| l.cause()).map(str::to_owned),
        pressure: shown.pressure.clone(),
    })
}

/// Finds the first state line at or after `seen_at` for which `shows` holds, then the app's trace
/// entry for it. The lag runs from `at`, when the change happened.
fn mark(
    action: Action,
    at: f64,
    seen_at: f64,
    events: &Path,
    trace: &Path,
    shows: impl Fn(&State) -> bool,
) -> io::Result<Mark> {
    let found = wait_events(events, |states, _| {
        states.iter().position(|s| s.at >= seen_at && shows(s))
    })?;
    // The app gets up to a second beyond the bar to show it, so a late line is measured, not lost.
    let shown = |seq: u64| {
        poll(Duration::from_secs(3), POLL, || {
            read_trace(trace).iter().any(|&(s, _)| s >= seq)
        })
        .and_then(|_| read_trace(trace).into_iter().find(|&(s, _)| s >= seq))
        .map(|(_, t)| t)
    };
    let (states, _) = read_events(events)?;
    let Some(i) = found else {
        return Ok(Mark {
            action,
            at,
            seen_at,
            seq: None,
            line_at: None,
            shown_at: None,
            lag: None,
            fields: Vec::new(),
            resize: None,
        });
    };
    let line = &states[i];
    let shown_at = shown(line.seq);
    Ok(Mark {
        action,
        at,
        seen_at,
        seq: Some(line.seq),
        line_at: Some(line.at),
        shown_at,
        lag: shown_at.map(|t| t - at),
        fields: Vec::new(),
        resize: None,
    })
}

impl Report {
    pub fn to_markdown(&self) -> String {
        use std::fmt::Write as _;
        let ms = |v: Option<f64>| v.map_or("never".to_owned(), |v| format!("{:.0}", v * 1e3));
        let mut out = String::new();
        let _ = writeln!(
            out,
            "| run | launch ms | pause ms | resume ms | quit ms | from watcher ms (launch/quit) | publish ms (launch/pause/resume/quit) | worst apply ms (all lines) | footprint / pressure changes | shrink after launch ms (cause, pressure) | grow after quit ms (cause, pressure) |\n|---|---|---|---|---|---|---|---|---|---|---|"
        );
        for (i, r) in self.runs.iter().enumerate() {
            if let Some(v) = &r.void {
                let _ = writeln!(out, "| {} | void: {v} | | | | | | | | | |", i + 1);
                continue;
            }
            let find = |a| r.marks.iter().find(|m: &&Mark| m.action == a);
            let lag = |a| ms(find(a).and_then(|m| m.lag));
            let watched = |a| ms(find(a).and_then(|m| Some(m.shown_at? - m.seen_at)));
            let publish: Vec<_> = r
                .marks
                .iter()
                .map(|m| ms(m.line_at.map(|t| t - m.seen_at)))
                .collect();
            // `missing` names a resize that had not come by the end of the run: `none` for a
            // launch's shrink, `held` for a quit's grow.
            let resize = |a, missing| {
                find(a)
                    .and_then(|m| m.resize.as_ref())
                    .map_or("never".to_owned(), |r: &Resize| match r.lag {
                        Some(lag) => format!(
                            "{:.0} ({}, {})",
                            lag * 1e3,
                            r.cause.as_deref().unwrap_or("none"),
                            r.pressure
                        ),
                        None => format!("{missing} ({})", r.pressure),
                    })
            };
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} | {} / {} | {} | {} | {} / {} | {} | {} |",
                i + 1,
                lag(Action::Launch),
                lag(Action::Pause),
                lag(Action::Resume),
                lag(Action::Quit),
                watched(Action::Launch),
                watched(Action::Quit),
                publish.join(" / "),
                ms(r.apply_lag_max),
                r.footprint_changes,
                r.pressure_changes,
                resize(Action::Launch, "none"),
                resize(Action::Quit, "held"),
            );
        }
        let _ = writeln!(
            out,
            "\n| action | worst lag ms | bar ms | result |\n|---|---|---|---|"
        );
        for (a, w) in &self.worst {
            let ok = w.is_some_and(|w| w <= LIMIT);
            let _ = writeln!(
                out,
                "| {a:?} | {} | {:.0} | {} |",
                ms(*w),
                LIMIT * 1e3,
                if ok { "pass" } else { "fail" }
            );
        }
        let _ = writeln!(
            out,
            "\nVerdict: {}",
            if self.pass { "pass" } else { "fail" }
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(seq: u64, at: f64, footprint: u64) -> State {
        State {
            seq,
            at,
            budget: Bytes(0),
            paused: false,
            games: Vec::new(),
            footprint: Bytes(footprint),
            pressure: "normal".into(),
            last_resize: None,
        }
    }

    #[test]
    fn a_field_that_changes_late_in_the_window_is_counted() {
        let states = [state(1, 0.0, 10), state(2, 1.0, 10), state(3, 1.9, 20)];
        let trace = [(1, 0.1), (2, 1.1), (3, 2.0)];
        let footprint = |end| {
            fields(&states, &trace, 0.5, end)
                .into_iter()
                .find(|f| f.0 == "footprint")
                .unwrap()
                .1
        };
        assert!((footprint(5.0).unwrap() - 1.5).abs() < 1e-9);
        assert_eq!(footprint(1.5), None);
    }

    /// A mark the app showed 1 ms after the action.
    fn quick(action: Action) -> Mark {
        Mark {
            action,
            at: 0.0,
            seen_at: 0.0,
            seq: Some(1),
            line_at: Some(0.0),
            shown_at: Some(0.001),
            lag: Some(0.001),
            fields: Vec::new(),
            resize: None,
        }
    }

    /// One run of quick marks with `real` in place of its own.
    fn run_with(real: Mark) -> Run {
        let marks = ACTIONS
            .iter()
            .map(|&a| {
                if a == real.action {
                    real.clone()
                } else {
                    quick(a)
                }
            })
            .collect();
        Run {
            void: None,
            marks,
            state_lines: 2,
            trace_lines: 2,
            apply_lag_max: None,
            footprint_changes: 0,
            pressure_changes: 0,
        }
    }

    /// Whether one run passes with `real` in place of its quick mark.
    fn passes(real: Mark) -> bool {
        judge(&[run_with(real)], 1).1
    }

    #[test]
    fn the_table_shows_the_launch_shrink_and_its_cause() {
        let launch = |resize| Mark {
            resize: Some(resize),
            ..quick(Action::Launch)
        };
        let runs = vec![
            run_with(launch(Resize {
                lag: Some(0.003),
                cause: Some("game".into()),
                pressure: "normal".into(),
            })),
            run_with(launch(Resize {
                lag: None,
                cause: None,
                pressure: "warn".into(),
            })),
        ];
        let (worst, pass) = judge(&runs, 2);
        let table = Report {
            delay_ms: 0,
            model_mib: 32,
            runs,
            worst,
            pass,
        }
        .to_markdown();
        let row = |n: usize| {
            table
                .lines()
                .find(|l| l.starts_with(&format!("| {n} |")))
                .unwrap()
        };
        assert!(
            row(1).ends_with("| 3 (game, normal) | never |"),
            "{}",
            row(1)
        );
        assert!(row(2).ends_with("| none (warn) | never |"), "{}", row(2));
    }

    /// Writes `events` and `trace` to temp files that are removed when the guard drops.
    fn files(name: &str, events: &[&str], trace: &str) -> (PathBuf, PathBuf, [Remove; 2]) {
        let dir = std::env::temp_dir();
        let tag = format!("elastic-menu-test-{name}-{}", process::id());
        let (e, t) = (
            dir.join(format!("{tag}.events")),
            dir.join(format!("{tag}.trace")),
        );
        fs::write(
            &e,
            events.iter().map(|l| format!("{l}\n")).collect::<String>(),
        )
        .unwrap();
        fs::write(&t, trace).unwrap();
        let cleanup = [&e, &t].map(|p| Remove(p.clone()));
        (e, t, cleanup)
    }

    /// Chess starts at 100 s, the watcher reports it at 105 s, and the app shows it 10 ms later.
    #[test]
    fn a_launch_the_watcher_saw_late_fails() {
        let (events, trace, _cleanup) = files(
            "launch",
            &[
                r#"{"line":"state","seq":1,"at":99.0,"budget":0,"paused":false,"games":[],"footprint":0,"pressure":"normal","last_resize":null}"#,
                r#"{"line":"state","seq":2,"at":105.005,"budget":0,"paused":false,"games":["Chess"],"footprint":0,"pressure":"normal","last_resize":{"cause":{"kind":"game"}}}"#,
            ],
            "1 99.001\n2 105.01\n",
        );
        let launch = |at| mark(Action::Launch, at, 105.0, &events, &trace, shows_launch).unwrap();
        let late = launch(100.0);
        assert!((late.lag.unwrap() - 5.01).abs() < 1e-9);
        assert!(!passes(late));
        assert!(passes(launch(105.0)));
    }

    /// Lines `elastic run --grace 0` wrote when pressure went critical, then warn, before Chess
    /// launched: the budget is already at the floor, so Chess joins `games` with no shrink and the
    /// cause stays `pressure`.
    const SHRUNK: [&str; 2] = [
        r#"{"line":"state","seq":6,"at":965.280,"budget":33554432,"paused":false,"games":[],"footprint":6635904,"pressure":"warn","last_resize":{"cause":{"kind":"pressure"}}}"#,
        r#"{"line":"state","seq":7,"at":965.783,"budget":33554432,"paused":false,"games":["Chess"],"footprint":6635904,"pressure":"warn","last_resize":{"cause":{"kind":"pressure"}}}"#,
    ];

    #[test]
    fn a_launch_whose_shrink_pressure_already_made_passes() {
        let (events, trace, _cleanup) = files("shrunk", &SHRUNK, "6 965.281\n7 965.79\n");
        let launch = mark(
            Action::Launch,
            965.7,
            965.782,
            &events,
            &trace,
            shows_launch,
        )
        .unwrap();
        assert_eq!(launch.seq, Some(7));
        assert!((launch.lag.unwrap() - 0.090).abs() < 1e-9);
        let states = read_events(&events).unwrap().0;
        assert_eq!(
            resize(&states, &read_trace(&trace), &launch),
            Some(Resize {
                lag: None,
                cause: None,
                pressure: "warn".into(),
            })
        );
        assert!(passes(launch));
    }

    /// Lines `elastic run --grace 0` wrote when pressure went critical under Chess and stayed
    /// critical past its quit: Chess leaves `games` at once, the budget stays at the floor, and the
    /// cause is still `game`.
    const HELD: [&str; 2] = [
        r#"{"line":"state","seq":8,"at":751.489,"budget":33554432,"paused":false,"games":["Chess"],"footprint":0,"pressure":"critical","last_resize":{"cause":{"kind":"game","name":"Chess"}}}"#,
        r#"{"line":"state","seq":9,"at":753.990,"budget":33554432,"paused":false,"games":[],"footprint":0,"pressure":"critical","last_resize":{"cause":{"kind":"game","name":"Chess"}}}"#,
    ];
    /// The grow once the pressure grace ends, as the runtime wrote it when pressure eased under
    /// Chess, moved to follow `HELD`.
    const PRESSURE_EASED: &str = r#"{"line":"state","seq":13,"at":755.4,"budget":67108864,"paused":false,"games":[],"footprint":0,"pressure":"warn","last_resize":{"cause":{"kind":"pressure_eased"}}}"#;

    #[test]
    fn a_quit_whose_grow_pressure_holds_passes() {
        let (events, trace, _cleanup) = files("held", &HELD, "8 751.49\n9 753.995\n");
        let quit = mark(Action::Quit, 753.985, 753.99, &events, &trace, shows_quit).unwrap();
        assert_eq!(quit.seq, Some(9));
        assert!((quit.lag.unwrap() - 0.010).abs() < 1e-9);
        let states = read_events(&events).unwrap().0;
        assert_eq!(
            resize(&states, &read_trace(&trace), &quit),
            Some(Resize {
                lag: None,
                cause: None,
                pressure: "critical".into(),
            })
        );
        assert!(passes(quit));
    }

    #[test]
    fn a_grow_held_by_pressure_reports_its_lag_and_cause() {
        let (events, trace, _cleanup) = files(
            "eased",
            &[HELD[0], HELD[1], PRESSURE_EASED],
            "8 751.49\n9 753.995\n13 755.405\n",
        );
        let quit = mark(Action::Quit, 753.985, 753.99, &events, &trace, shows_quit).unwrap();
        let grow = resize(&read_events(&events).unwrap().0, &read_trace(&trace), &quit).unwrap();
        assert!((grow.lag.unwrap() - 1.42).abs() < 1e-9);
        assert_eq!(grow.cause.as_deref(), Some("pressure_eased"));
        assert_eq!(grow.pressure, "critical");
        assert!(passes(quit));
    }
}
