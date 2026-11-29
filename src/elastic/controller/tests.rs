use std::{path::PathBuf, time::SystemTime};

use super::*;

const FULL: Bytes = Bytes(5120);
const FLOOR: Bytes = Bytes(256);
const GRACE: Duration = Duration::from_secs(10);
const PRESSURE_GRACE: Duration = Duration::from_secs(60);
const DEADLINE: Duration = Duration::from_millis(500);

fn config() -> Config {
    Config {
        full: FULL,
        floor: FLOOR,
        grace: GRACE,
        pressure_grace: PRESSURE_GRACE,
        shrink_deadline: DEADLINE,
    }
}

fn app(pid: i32, name: &str, is_game: bool) -> App {
    App {
        pid,
        bundle_id: Some(format!("com.example.{name}")),
        name: name.to_string(),
        path: PathBuf::from(format!("/Applications/{name}.app")),
        category: None,
        is_game,
    }
}

fn apps(running: Vec<App>) -> Input {
    Input::Apps(AppsChanged {
        at: SystemTime::UNIX_EPOCH,
        events: vec![],
        running,
    })
}

/// Drives a controller over a fake clock.
struct Script {
    controller: Controller,
    t0: Instant,
}

impl Script {
    fn new() -> Self {
        Self {
            controller: Controller::new(config()),
            t0: Instant::now(),
        }
    }

    fn at(&self, secs: u64) -> Instant {
        self.t0 + Duration::from_secs(secs)
    }

    fn step(&mut self, secs: u64, input: Input) -> Step {
        let now = self.at(secs);
        self.controller.step(now, input)
    }
}

fn resize(budget: Bytes, cause: Cause, deadline: Instant) -> Option<Target> {
    Some(Target {
        budget,
        cause,
        deadline,
    })
}

fn game(name: &str) -> Cause {
    Cause::Game {
        name: name.to_string(),
    }
}

fn quit(name: &str) -> Cause {
    Cause::GamesQuit {
        name: name.to_string(),
    }
}

#[test]
fn game_launch_shrinks_to_the_floor_with_a_deadline() {
    let mut s = Script::new();
    let step = s.step(5, apps(vec![app(1, "Chess", true)]));
    assert_eq!(
        step.resize,
        resize(FLOOR, game("Chess"), s.at(5) + DEADLINE)
    );
    assert_eq!(step.wake_at, None);
}

#[test]
fn quit_grows_back_only_after_the_grace() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Chess", true)]));

    let step = s.step(20, apps(vec![]));
    assert_eq!(step.resize, None);
    assert_eq!(step.wake_at, Some(s.at(30)));

    let step = s.step(29, Input::Tick);
    assert_eq!(
        step,
        Step {
            resize: None,
            wake_at: Some(s.at(30))
        }
    );

    let step = s.step(30, Input::Tick);
    assert_eq!(
        step.resize,
        resize(FULL, quit("Chess"), s.at(30) + DEADLINE)
    );
    assert_eq!(step.wake_at, None);
}

#[test]
fn relaunch_inside_the_grace_never_grows() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Launcher", true)]));
    s.step(5, apps(vec![]));
    let step = s.step(8, apps(vec![app(2, "Game", true)]));
    assert_eq!(step, Step::default());
    // The old grace deadline passes with the new game still running.
    assert_eq!(s.step(15, Input::Tick), Step::default());
    // The grace restarts from the second quit.
    let step = s.step(20, apps(vec![]));
    assert_eq!(step.wake_at, Some(s.at(30)));
}

#[test]
fn overlapping_games_grow_only_after_the_last_quits() {
    let mut s = Script::new();
    let a = app(1, "A", true);
    let b = app(2, "B", true);
    assert!(s.step(0, apps(vec![a.clone()])).resize.is_some());
    assert_eq!(s.step(1, apps(vec![a.clone(), b.clone()])), Step::default());
    // The first game quits, the second keeps the runtime small, and the timer stays off.
    assert_eq!(s.step(2, apps(vec![b])), Step::default());
    assert_eq!(s.step(100, Input::Tick), Step::default());
    let step = s.step(101, apps(vec![]));
    assert_eq!(step.wake_at, Some(s.at(111)));
    assert_eq!(s.step(111, Input::Tick).resize.unwrap().cause, quit("B"));
}

#[test]
fn a_game_running_at_start_shrinks_on_the_baseline() {
    let mut s = Script::new();
    let step = s.step(0, apps(vec![app(1, "Chess", true), app(2, "Notes", false)]));
    assert_eq!(step.resize.unwrap().budget, FLOOR);
    assert_eq!(s.controller.games().len(), 1);
    assert_eq!(s.controller.games()[0].name, "Chess");
}

#[test]
fn a_non_game_app_does_not_shrink() {
    let mut s = Script::new();
    let step = s.step(0, apps(vec![app(1, "Notes", false)]));
    assert_eq!(step, Step::default());
    assert!(s.controller.games().is_empty());
}

#[test]
fn an_app_the_watcher_marked_with_a_game_rule_counts_as_a_game() {
    // `--game <bundle-id>` reaches the controller as `is_game: true` from the watcher.
    let mut s = Script::new();
    let mut port = app(1, "Port", false);
    port.is_game = true;
    assert_eq!(
        s.step(0, apps(vec![port])).resize.unwrap().cause,
        game("Port")
    );
}

#[test]
fn warn_pressure_does_nothing() {
    let mut s = Script::new();
    assert_eq!(
        s.step(0, Input::Pressure(PressureLevel::Warn)),
        Step::default()
    );
}

#[test]
fn critical_pressure_shrinks_and_eases_after_the_pressure_grace() {
    let mut s = Script::new();
    let step = s.step(0, Input::Pressure(PressureLevel::Critical));
    assert_eq!(
        step.resize,
        resize(FLOOR, Cause::Pressure, s.at(0) + DEADLINE)
    );

    let step = s.step(5, Input::Pressure(PressureLevel::Warn));
    assert_eq!(
        step,
        Step {
            resize: None,
            wake_at: Some(s.at(65))
        }
    );
    // The game grace is over by now, the pressure grace is not.
    assert_eq!(s.step(20, Input::Tick).resize, None);

    let step = s.step(65, Input::Tick);
    assert_eq!(
        step.resize,
        resize(FULL, Cause::PressureEased, s.at(65) + DEADLINE)
    );
}

#[test]
fn pressure_back_to_critical_during_the_grace_stays_small() {
    let mut s = Script::new();
    s.step(0, Input::Pressure(PressureLevel::Critical));
    s.step(1, Input::Pressure(PressureLevel::Normal));
    assert_eq!(
        s.step(2, Input::Pressure(PressureLevel::Critical)),
        Step::default()
    );
}

#[test]
fn a_game_outranks_pressure_and_pressure_holds_after_the_game() {
    let mut s = Script::new();
    s.step(0, Input::Pressure(PressureLevel::Critical));
    // The game arrives while small: no new resize.
    assert_eq!(
        s.step(1, apps(vec![app(1, "Chess", true)])),
        Step::default()
    );
    // The game quits but pressure is still critical: stay small, no timer.
    assert_eq!(s.step(2, apps(vec![])), Step::default());
    // Pressure then eases under the pressure grace, since pressure was the last reason.
    let step = s.step(3, Input::Pressure(PressureLevel::Normal));
    assert_eq!(step.wake_at, Some(s.at(63)));
}

#[test]
fn pressure_that_ends_under_a_game_still_waits_out_the_pressure_grace() {
    let mut s = Script::new();
    s.step(0, Input::Pressure(PressureLevel::Critical));
    s.step(1, apps(vec![app(1, "Chess", true)]));
    s.step(2, Input::Pressure(PressureLevel::Normal));
    // The game grace would end at 13, the pressure grace at 62.
    let step = s.step(3, apps(vec![]));
    assert_eq!(step.wake_at, Some(s.at(62)));
    assert_eq!(s.step(13, Input::Tick).resize, None);

    let step = s.step(62, Input::Tick);
    assert_eq!(
        step.resize,
        resize(FULL, Cause::PressureEased, s.at(62) + DEADLINE)
    );
}

#[test]
fn a_short_game_during_the_pressure_grace_does_not_cut_it() {
    let mut s = Script::new();
    s.step(0, Input::Pressure(PressureLevel::Critical));
    s.step(0, Input::Pressure(PressureLevel::Normal));
    s.step(1, apps(vec![app(1, "Chess", true)]));
    let step = s.step(2, apps(vec![]));
    assert_eq!(step.wake_at, Some(s.at(60)));
    assert_eq!(s.step(12, Input::Tick).resize, None);

    let step = s.step(60, Input::Tick);
    assert_eq!(
        step.resize,
        resize(FULL, Cause::PressureEased, s.at(60) + DEADLINE)
    );
}

#[test]
fn a_pause_forgets_the_pressure_grace() {
    let mut s = Script::new();
    s.step(0, Input::Pressure(PressureLevel::Critical));
    s.step(1, Input::Pressure(PressureLevel::Normal));
    s.step(2, Input::Pause(true));
    s.step(3, Input::Pause(false));
    s.step(4, apps(vec![app(1, "Chess", true)]));
    let step = s.step(5, apps(vec![]));
    assert_eq!(step.wake_at, Some(s.at(15)));
}

#[test]
fn pause_while_shrunk_grows_and_ignores_games_until_resumed() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Chess", true)]));

    let step = s.step(1, Input::Pause(true));
    assert_eq!(step.resize, resize(FULL, Cause::Paused, s.at(1) + DEADLINE));

    // A new game and critical pressure change nothing while paused.
    assert_eq!(
        s.step(2, apps(vec![app(1, "Chess", true), app(2, "Go", true)])),
        Step::default()
    );
    assert_eq!(
        s.step(3, Input::Pressure(PressureLevel::Critical)),
        Step::default()
    );

    let step = s.step(4, Input::Pause(false));
    assert_eq!(
        step.resize,
        resize(FLOOR, Cause::Resumed, s.at(4) + DEADLINE)
    );
}

#[test]
fn resuming_with_nothing_running_changes_nothing() {
    let mut s = Script::new();
    s.step(0, Input::Pause(true));
    assert_eq!(s.step(1, Input::Pause(false)), Step::default());
}

#[test]
fn pausing_during_the_grace_cancels_the_timer() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Chess", true)]));
    s.step(1, apps(vec![]));
    let step = s.step(2, Input::Pause(true));
    assert_eq!(step.wake_at, None);
    assert_eq!(step.resize.unwrap().cause, Cause::Paused);
    // Resumed after the game left: already full, so nothing to do.
    assert_eq!(s.step(3, Input::Pause(false)), Step::default());
}

#[test]
fn repeating_an_input_emits_no_new_resize() {
    let mut s = Script::new();
    let running = vec![app(1, "Chess", true)];
    assert!(s.step(0, apps(running.clone())).resize.is_some());
    for t in 1..4 {
        assert_eq!(s.step(t, apps(running.clone())), Step::default());
        assert_eq!(
            s.step(t, Input::Pressure(PressureLevel::Warn)),
            Step::default()
        );
        assert_eq!(s.step(t, Input::Tick), Step::default());
    }
    s.step(5, apps(vec![]));
    assert!(s.step(15, Input::Tick).resize.is_some());
    for t in 16..19 {
        assert_eq!(s.step(t, apps(vec![])), Step::default());
        assert_eq!(s.step(t, Input::Tick), Step::default());
    }
}

#[test]
fn a_zero_grace_grows_on_the_quit_itself() {
    let mut s = Script {
        controller: Controller::new(Config {
            grace: Duration::ZERO,
            ..config()
        }),
        t0: Instant::now(),
    };
    s.step(0, apps(vec![app(1, "Chess", true)]));
    let step = s.step(1, apps(vec![]));
    assert_eq!(step.resize.unwrap().budget, FULL);
    assert_eq!(step.wake_at, None);
}

fn treat(name: &str, on: bool) -> Input {
    Input::Treat(Treat {
        bundle_id: format!("com.example.{name}").try_into().unwrap(),
        treat: on,
    })
}

fn candidate(name: &str, marked: bool) -> Candidate {
    Candidate {
        bundle_id: format!("com.example.{name}").try_into().unwrap(),
        name: name.to_string(),
        marked,
    }
}

#[test]
fn marking_a_running_non_game_app_shrinks_now_with_its_name_as_the_cause() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Steam", false)]));
    assert_eq!(s.controller.candidates(), [candidate("Steam", false)]);

    let step = s.step(3, treat("Steam", true));
    assert_eq!(
        step.resize,
        resize(FLOOR, game("Steam"), s.at(3) + DEADLINE)
    );
    assert_eq!(s.controller.games()[0].name, "Steam");
    assert_eq!(s.controller.candidates(), [candidate("Steam", true)]);
}

#[test]
fn unmarking_a_running_app_grows_back_after_the_grace() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Steam", false)]));
    s.step(1, treat("Steam", true));

    let step = s.step(5, treat("Steam", false));
    assert_eq!(step.resize, None);
    assert_eq!(step.wake_at, Some(s.at(5) + GRACE));
    let step = s.step(15, Input::Tick);
    assert_eq!(
        step.resize,
        resize(FULL, quit("Steam"), s.at(15) + DEADLINE)
    );
    assert_eq!(s.controller.candidates(), [candidate("Steam", false)]);
}

#[test]
fn a_mark_applies_to_an_app_that_launches_later() {
    let mut s = Script::new();
    assert_eq!(s.step(0, treat("Steam", true)), Step::default());
    // Not running, so it stays listed to unmark, under its bundle id.
    let listed = s.controller.candidates();
    assert_eq!(listed.len(), 1);
    assert!(listed[0].marked);
    assert_eq!(listed[0].name, "com.example.Steam");
    let step = s.step(2, apps(vec![app(1, "Steam", false)]));
    assert_eq!(step.resize.unwrap().cause, game("Steam"));
}

#[test]
fn a_restart_keeps_the_marks() {
    let mut first = Script::new();
    first.step(0, apps(vec![app(1, "Steam", false)]));
    first.step(1, treat("Steam", true));

    let mut second = Script::new();
    second.controller = Controller::with_marked(config(), first.controller.marked().clone());
    let step = second.step(0, apps(vec![app(1, "Steam", false)]));
    assert_eq!(step.resize.unwrap().cause, game("Steam"));
}

#[test]
fn a_declared_game_is_not_a_candidate_and_unmarking_it_changes_nothing() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Chess", true), app(2, "Notes", false)]));
    assert_eq!(s.controller.candidates(), [candidate("Notes", false)]);
    assert_eq!(s.step(1, treat("Chess", false)), Step::default());
    assert_eq!(s.controller.games()[0].name, "Chess");
}

#[test]
fn marking_while_paused_waits_for_resume() {
    let mut s = Script::new();
    s.step(0, apps(vec![app(1, "Steam", false)]));
    s.step(1, Input::Pause(true));
    assert_eq!(s.step(2, treat("Steam", true)), Step::default());
    let step = s.step(3, Input::Pause(false));
    assert_eq!(step.resize.unwrap().cause, Cause::Resumed);
}

#[test]
fn candidates_are_sorted_and_list_each_app_once() {
    let mut s = Script::new();
    let mut helper = app(3, "Zed", false);
    helper.bundle_id = Some("com.example.Zed".into());
    s.step(
        0,
        apps(vec![app(1, "Zed", false), app(2, "Atom", false), helper]),
    );
    s.step(1, treat("Atom", true));
    assert_eq!(
        s.controller.candidates(),
        [candidate("Atom", true), candidate("Zed", false)]
    );
}

#[test]
fn copies_of_one_bundle_with_different_names_list_once() {
    let mut s = Script::new();
    let mut copy = app(2, "Zed Z", false);
    copy.bundle_id = Some("com.example.Zed".into());
    let mut between = app(3, "Zed M", false);
    between.bundle_id = Some("com.example.M".into());
    s.step(0, apps(vec![app(1, "Zed", false), between, copy]));
    let ids: Vec<_> = s
        .controller
        .candidates()
        .into_iter()
        .map(|c| c.bundle_id.to_string())
        .collect();
    assert_eq!(ids, ["com.example.Zed", "com.example.M"]);
}
