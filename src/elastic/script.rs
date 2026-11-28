//! A scripted stand-in for the watcher and the pressure listener, so a test can drive the real
//! process without launching apps. `elastic run --script <file>` reads one JSON object per line:
//!
//! ```text
//! {"wait_ms": 300, "launch": "Chess", "at": 1700000000.25}
//! {"wait_ms": 800, "quit": "Chess", "at": 1700000001.5}
//! {"wait_ms": 100, "pressure": "critical"}
//! {"wait_ms": 0, "launch": "Notes", "bundle_id": "com.apple.Notes", "game": false}
//! ```
//!
//! Each step sleeps `wait_ms`, then sends what the watcher or listener would. `at` is the scan
//! time the watcher would stamp on the event. A step without `at` is stamped with the time the
//! player sends it, so a test can measure the lag from that stamp. Scripted apps are games unless a launch says `"game": false`. Only a
//! launch can name a bundle id.

use std::{
    io,
    path::{Path, PathBuf},
    sync::mpsc::Sender,
    thread::{self, JoinHandle},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::Deserialize;

use super::runtime::Msg;
use crate::{
    launches::{App, AppEvent, AppsChanged},
    stats::PressureLevel,
};

#[derive(Deserialize)]
struct Step {
    wait_ms: u64,
    #[serde(flatten)]
    what: What,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum What {
    Launch {
        launch: String,
        at: Option<f64>,
        bundle_id: Option<String>,
        game: Option<bool>,
    },
    Quit {
        quit: String,
        at: Option<f64>,
    },
    Pressure {
        pressure: PressureLevel,
    },
}

/// Parses the script, then plays it on a thread that ends with the last step.
pub fn play(path: &Path, tx: Sender<Msg>) -> io::Result<JoinHandle<()>> {
    let steps = std::fs::read_to_string(path)?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<Vec<Step>, _>>()
        .map_err(io::Error::other)?;
    Ok(thread::spawn(move || {
        let mut running: Vec<App> = Vec::new();
        let _ = tx.send(Msg::Apps(AppsChanged {
            at: SystemTime::now(),
            events: Vec::new(),
            running: Vec::new(),
        }));
        for (pid, step) in (1..).zip(steps) {
            thread::sleep(Duration::from_millis(step.wait_ms));
            let msg = match step.what {
                What::Launch {
                    launch,
                    at,
                    bundle_id,
                    game,
                } => {
                    let app = app(pid, &launch, bundle_id, game.unwrap_or(true));
                    let at = stamp(at);
                    running.push(app.clone());
                    apps(at, AppEvent::Launch { at, app }, &running)
                }
                What::Quit { quit, at } => {
                    let Some(i) = running.iter().position(|app| app.name == quit) else {
                        continue;
                    };
                    let (at, app) = (stamp(at), running.remove(i));
                    apps(at, AppEvent::Quit { at, app }, &running)
                }
                What::Pressure { pressure } => Msg::Pressure(pressure),
            };
            if tx.send(msg).is_err() {
                return;
            }
        }
    }))
}

/// `at` as a time, or the time of this call when the step has none.
fn stamp(at: Option<f64>) -> SystemTime {
    at.map_or_else(SystemTime::now, |secs| {
        UNIX_EPOCH + Duration::from_secs_f64(secs)
    })
}

fn app(pid: i32, name: &str, bundle_id: Option<String>, is_game: bool) -> App {
    App {
        pid,
        bundle_id,
        name: name.to_string(),
        path: PathBuf::from(format!("/Applications/{name}.app")),
        category: None,
        is_game,
    }
}

fn apps(at: SystemTime, event: AppEvent, running: &[App]) -> Msg {
    Msg::Apps(AppsChanged {
        at,
        events: vec![event],
        running: running.to_vec(),
    })
}
