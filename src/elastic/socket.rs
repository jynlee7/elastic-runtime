//! The state socket: a Unix stream socket where each client receives the runtime's latest state
//! line and can pause and resume resizing. See `docs/design/stage5-menubar.md`.
//!
//! The control thread publishes each state line to a [`Publisher`] and never waits on a client.
//! Each client has a writer thread that sends the latest line once its socket accepts bytes, so a
//! slow client skips the lines it was too slow to read.

use std::{
    ffi::{CStr, OsString},
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStringExt,
            fs::{FileTypeExt, OpenOptionsExt, PermissionsExt},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::Sender,
    },
    thread,
    time::Duration,
};

use serde::Deserialize;

use super::{games::Treat, runtime::Msg};

/// How long a writer waits for a new line before it checks whether its client left.
const WRITER_POLL: Duration = Duration::from_millis(200);
/// The longest request line. A longer one closes the connection.
const MAX_REQUEST: u64 = 1024;

/// Client to server, one JSON object per line with exactly one key.
#[derive(Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Request {
    /// `{"pause":true}`
    Pause(bool),
    /// `{"game":{"bundle_id":"com.apple.TextEdit","treat":true}}`
    Game(Treat),
}

impl From<Request> for Msg {
    fn from(request: Request) -> Self {
        match request {
            Request::Pause(paused) => Self::Pause(paused),
            Request::Game(treat) => Self::Treat(treat),
        }
    }
}

#[derive(Clone)]
pub struct Published {
    pub seq: u64,
    /// The state line with its newline.
    pub line: Arc<str>,
}

/// The latest state line. The control thread is the only writer, and each client's writer thread
/// reads it.
pub struct Publisher {
    slot: Mutex<Published>,
    changed: Condvar,
}

impl Default for Publisher {
    /// Holds no line yet, at `seq` 0.
    fn default() -> Self {
        Self {
            slot: Mutex::new(Published {
                seq: 0,
                line: Arc::from(""),
            }),
            changed: Condvar::new(),
        }
    }
}

impl Publisher {
    /// Called by the control thread with the line it also writes to `--events`. Never blocks on a
    /// client.
    pub fn publish(&self, seq: u64, line: Arc<str>) {
        *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Published { seq, line };
        self.changed.notify_all();
    }

    /// Returns the latest line once its `seq` is above `seen`, or `None` after `timeout`.
    pub fn next_after(&self, seen: u64, timeout: Duration) -> Option<Published> {
        let slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let (slot, _) = self
            .changed
            .wait_timeout_while(slot, timeout, |latest| latest.seq <= seen)
            .unwrap_or_else(PoisonError::into_inner);
        (slot.seq > seen).then(|| slot.clone())
    }
}

/// `<darwin user temp dir>/elastic-<uid>.sock`. The temp dir comes from `confstr`, not `$TMPDIR`,
/// because a login item and a shell can see different environments.
pub fn default_path() -> io::Result<PathBuf> {
    let mut buf = [0 as libc::c_char; libc::PATH_MAX as usize];
    // SAFETY: `buf` is writable for its stated length.
    let len = unsafe { libc::confstr(libc::_CS_DARWIN_USER_TEMP_DIR, buf.as_mut_ptr(), buf.len()) };
    if len == 0 || len > buf.len() {
        return Err(io::Error::other("confstr(_CS_DARWIN_USER_TEMP_DIR) failed"));
    }
    // SAFETY: `confstr` wrote a NUL-terminated string that fits in `buf`.
    let dir = unsafe { CStr::from_ptr(buf.as_ptr()) };
    // SAFETY: `getuid` has no preconditions.
    let uid = unsafe { libc::getuid() };
    let dir = PathBuf::from(OsString::from_vec(dir.to_bytes().to_vec()));
    Ok(dir.join(format!("elastic-{uid}.sock")))
}

/// `<path>.lock`, whose `flock` makes the socket at `path` one runtime's own. A runtime leaves
/// it behind when it exits.
pub fn lock_path(path: &Path) -> PathBuf {
    let mut lock = path.as_os_str().to_owned();
    lock.push(".lock");
    PathBuf::from(lock)
}

/// The bound socket and the lock that makes it ours. Dropping it unlinks the socket and then
/// releases the lock. The accept and client threads end with the process.
pub struct Server {
    path: PathBuf,
    _lock: File,
}

impl Server {
    /// Takes the lock, replaces a stale socket, binds, and starts accepting clients, whose pause
    /// requests go to `inputs`.
    ///
    /// The lock is an exclusive non-blocking `flock` on `<path>.lock`, held for the server's
    /// lifetime. A held lock means another runtime owns the socket. With the lock taken, a socket
    /// at `path` is stale and is unlinked. Anything else there, a symlink included, is an error
    /// and is left alone. The lock covers the check, the unlink and the bind, so two runtimes
    /// started together cannot both bind, and the kernel releases it on a crash.
    pub fn start(
        path: &Path,
        publisher: &Arc<Publisher>,
        inputs: &Sender<Msg>,
    ) -> io::Result<Self> {
        let lock = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(lock_path(path))?;
        // SAFETY: `lock` owns the descriptor for the call.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let error = io::Error::last_os_error();
            return Err(if error.kind() == io::ErrorKind::WouldBlock {
                io::Error::new(
                    io::ErrorKind::AddrInUse,
                    format!("another elastic run already serves {}", path.display()),
                )
            } else {
                error
            });
        }
        match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_socket() => fs::remove_file(path)?,
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("--socket {} exists and is not a socket", path.display()),
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let listener = UnixListener::bind(path)?;
        let server = Self {
            path: path.to_owned(),
            _lock: lock,
        };
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        let (publisher, inputs) = (Arc::clone(publisher), inputs.clone());
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (publisher, inputs) = (Arc::clone(&publisher), inputs.clone());
                thread::spawn(move || serve(&stream, &publisher, &inputs));
            }
        });
        Ok(server)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Runs a client's writer on this thread and its reader on another, until either side ends.
fn serve(stream: &UnixStream, publisher: &Publisher, inputs: &Sender<Msg>) {
    let Ok(read) = stream.try_clone() else {
        return;
    };
    let gone = Arc::new(AtomicBool::new(false));
    let reader_gone = Arc::clone(&gone);
    let inputs = inputs.clone();
    thread::spawn(move || {
        read_requests(read, &inputs);
        reader_gone.store(true, Relaxed);
    });
    write_states(stream, publisher, &gone);
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

/// Sends each request as a `Msg`. A line that is not a [`Request`] ends the loop, so the
/// control thread sees only typed messages.
fn read_requests(stream: UnixStream, inputs: &Sender<Msg>) {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    loop {
        line.clear();
        // A line that does not end in a newline is too long, or the client left mid-line.
        let read = (&mut reader).take(MAX_REQUEST).read_line(&mut line);
        if read.is_err() || !line.ends_with('\n') {
            break;
        }
        match serde_json::from_str::<Request>(&line) {
            Ok(request) => {
                if inputs.send(request.into()).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let _ = reader.get_ref().shutdown(std::net::Shutdown::Both);
}

/// Sends the latest line at once, then each newer one. While a write blocks on a full socket, the
/// publisher moves on, and the next line sent is the latest.
fn write_states(mut stream: &UnixStream, publisher: &Publisher, gone: &AtomicBool) {
    let mut seen = 0;
    while !gone.load(Relaxed) {
        let Some(latest) = publisher.next_after(seen, WRITER_POLL) else {
            continue;
        };
        if stream.write_all(latest.line.as_bytes()).is_err() {
            return;
        }
        seen = latest.seq;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_have_exactly_one_known_key() {
        let parse = |text| serde_json::from_str::<Request>(text).ok();
        assert_eq!(parse(r#"{"pause":true}"#), Some(Request::Pause(true)));
        let game = parse(r#"{"game":{"bundle_id":"com.apple.TextEdit","treat":false}}"#);
        assert!(matches!(game, Some(Request::Game(t)) if !t.treat));
        for bad in [
            r#"{}"#,
            r#"{"pause":"yes"}"#,
            r#"{"pause":true,"extra":1}"#,
            r#"{"pause":true,"game":{"bundle_id":"a","treat":true}}"#,
            r#"{"game":true}"#,
            r#"{"game":{"bundle_id":"a b","treat":true}}"#,
            r#"{"game":{"bundle_id":"a"}}"#,
            r#"{"other":1}"#,
        ] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }
}
