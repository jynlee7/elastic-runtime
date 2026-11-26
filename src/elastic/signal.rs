//! SIGTERM and SIGINT as a flag the control thread polls.

use std::{
    ffi::c_int,
    io,
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

static TERMINATED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: c_int) {
    TERMINATED.store(true, Relaxed);
}

/// Installs handlers for SIGTERM and SIGINT and returns the flag they set.
pub fn terminated() -> io::Result<&'static AtomicBool> {
    let handler: extern "C" fn(c_int) = on_signal;
    for signal in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: `on_signal` only stores to an atomic, which is async-signal-safe.
        if unsafe { libc::signal(signal, handler as libc::sighandler_t) } == libc::SIG_ERR {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(&TERMINATED)
}
