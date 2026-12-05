use std::{
    error::Error,
    sync::mpsc,
};

use elastic::launches::{self, GameRules};

/// Print one JSON line per app launch or quit until interrupted.
#[derive(clap::Args)]
pub struct Args {}

pub fn run(_: Args) -> Result<(), Box<dyn Error>> {
    let (tx, changes) = mpsc::channel();
    let _watcher = launches::watch(GameRules::default(), move |change| {
        let _ = tx.send(change);
    })?;
    for change in changes {
        for event in change.events {
            super::println(serde_json::to_string(&event)?)?;
        }
    }
    Err("launch watcher stopped unexpectedly".into())
}
