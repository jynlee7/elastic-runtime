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
    fs,
    path::{Path, PathBuf},
};

use crate::elastic::socket;

/// A per-run `--socket` path for a bench's `elastic run` child, so the child never contends for
/// the per-user default socket with a runtime the user already runs. Dropping it removes the
/// socket and the `.lock` the child leaves beside it, so drop it after the child has stopped.
pub(crate) struct ChildSocket(PathBuf);

impl ChildSocket {
    pub(crate) fn new(dir: &Path, tag: &str) -> Self {
        Self(dir.join(format!("{tag}.sock")))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ChildSocket {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_file(socket::lock_path(&self.0));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};

    use super::*;
    use crate::elastic::socket::{Publisher, Server};

    #[test]
    fn child_socket_leaves_nothing_after_its_server() {
        let dir = std::env::temp_dir();
        let tag = format!("elastic-childsock-{}", std::process::id());
        let child = ChildSocket::new(&dir, &tag);
        let (sock, lock) = (child.path().to_owned(), socket::lock_path(child.path()));
        assert_ne!(sock, socket::default_path().unwrap());

        let (tx, _inputs) = mpsc::channel();
        let server = Server::start(&sock, &Arc::new(Publisher::default()), &tx).unwrap();
        assert!(sock.exists() && lock.exists());
        drop(server);
        assert!(lock.exists(), "the server leaves its lock behind");
        drop(child);
        assert!(!sock.exists() && !lock.exists());
    }
}
