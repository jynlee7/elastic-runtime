//! Measurements that decide the runtime's design. All kernel access goes through [`sys`],
//! the only module here with `unsafe`.

pub mod menu;
pub mod pair;
pub mod prefetch;
pub mod preflight;
pub mod release;
pub mod resize;
pub mod serve;
pub mod synth;
pub(crate) mod sys;
pub mod warm;

use std::{
    fs, io,
    path::{Path, PathBuf},
};

/// A per-run `--socket` path for a bench's `elastic run` child, so the child never contends for
/// the per-user default socket with a runtime the user already runs. The socket lives in a
/// directory this run creates, so dropping it removes only what the child made there: the
/// socket and the `.lock` beside it. Drop it after the child has stopped.
pub(crate) struct ChildSocket(PathBuf);

impl ChildSocket {
    /// Fails if `dir/tag` already exists, since another run may own it.
    pub(crate) fn new(dir: &Path, tag: &str) -> io::Result<Self> {
        let own = dir.join(tag);
        fs::create_dir(&own)?;
        Ok(Self(own.join("elastic.sock")))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ChildSocket {
    fn drop(&mut self) {
        if let Some(own) = self.0.parent() {
            let _ = fs::remove_dir_all(own);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};

    use super::*;
    use crate::elastic::socket::{Publisher, Server, default_path};

    fn serve(path: &Path) -> Server {
        let (tx, _inputs) = mpsc::channel();
        Server::start(path, &Arc::new(Publisher::default()), &tx).unwrap()
    }

    #[test]
    fn child_socket_leaves_nothing_after_its_server() {
        let dir = std::env::temp_dir();
        let tag = format!("elastic-childsock-{}", std::process::id());
        let child = ChildSocket::new(&dir, &tag).unwrap();
        let sock = child.path().to_owned();
        assert_ne!(sock, default_path().unwrap());

        drop(serve(&sock));
        drop(child);
        assert!(!dir.join(&tag).exists());
    }

    #[test]
    fn child_socket_never_removes_what_another_run_serves() {
        let dir = std::env::temp_dir();
        let tag = format!("elastic-childsock-taken-{}", std::process::id());
        let first = ChildSocket::new(&dir, &tag).unwrap();
        let sock = first.path().to_owned();
        let _server = serve(&sock);

        drop(ChildSocket::new(&dir, &tag));
        assert!(
            sock.exists(),
            "a second run with the same tag removed the live socket"
        );
    }
}
