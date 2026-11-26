//! A scripted stand-in for the watcher and the pressure listener, so a test can drive the real
//! process without launching apps. `elastic run --script <file>` reads one JSON object per line:
//!
//! ```text
//! {"wait_ms": 300, "launch": "Chess", "at": 1700000000.25}
//! {"wait_ms": 800, "quit": "Chess", "at": 1700000001.5}
//! {"wait_ms": 100, "pressure": "critical"}
//! ```
//!
//! Each step sleeps `wait_ms`, then sends what the watcher or listener would. `at` is the scan
//! time the watcher would stamp on the event. Scripted apps are games.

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
    Launch { launch: String, at: f64 },
    Quit { quit: String, at: f64 },
    Pressure { pressure: PressureLevel },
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
                What::Launch { launch, at } => {
                    let app = app(pid, &launch);
                    running.push(app.clone());
                    apps(at, AppEvent::Launch { at: time(at), app }, &running)
                }
                What::Quit { quit, at } => {
                    let Some(i) = running.iter().position(|app| app.name == quit) else {
                        continue;
                    };
                    let app = running.remove(i);
                    apps(at, AppEvent::Quit { at: time(at), app }, &running)
                }
                What::Pressure { pressure } => Msg::Pressure(pressure),
            };
            if tx.send(msg).is_err() {
                return;
            }
        }
    }))
}

fn time(unix_seconds: f64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs_f64(unix_seconds)
}

fn app(pid: i32, name: &str) -> App {
    App {
        pid,
        bundle_id: None,
        name: name.to_string(),
        path: PathBuf::from(format!("/Applications/{name}.app")),
        category: None,
        is_game: true,
    }
}

fn apps(at: f64, event: AppEvent, running: &[App]) -> Msg {
    Msg::Apps(AppsChanged {
        at: time(at),
        events: vec![event],
        running: running.to_vec(),
    })
}
