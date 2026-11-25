//! `libproc` calls. The only `unsafe` in the launch watcher.

use std::{ffi::OsString, io, os::unix::ffi::OsStringExt, path::PathBuf};

/// `PROC_ALL_PIDS` from `<sys/proc_info.h>`; the `libc` crate does not export it.
const PROC_ALL_PIDS: u32 = 1;
/// `PROC_PIDPATHINFO_MAXSIZE` is 4 * MAXPATHLEN.
const PATH_MAX_SIZE: usize = 4096;

/// Every pid on the system.
pub fn list_pids() -> io::Result<Vec<libc::pid_t>> {
    // SAFETY: a null buffer asks for the size in bytes needed.
    let bytes = unsafe { libc::proc_listpids(PROC_ALL_PIDS, 0, std::ptr::null_mut(), 0) };
    if bytes <= 0 {
        return Err(io::Error::last_os_error());
    }
    // Room for processes that start between the two calls.
    let mut pids = vec![0 as libc::pid_t; bytes as usize / size_of::<libc::pid_t>() + 64];
    // SAFETY: `pids` is writable for exactly the byte length passed.
    let written = unsafe {
        libc::proc_listpids(
            PROC_ALL_PIDS,
            0,
            pids.as_mut_ptr().cast(),
            (pids.len() * size_of::<libc::pid_t>()) as libc::c_int,
        )
    };
    if written <= 0 {
        return Err(io::Error::last_os_error());
    }
    pids.truncate(written as usize / size_of::<libc::pid_t>());
    pids.retain(|&pid| pid != 0);
    Ok(pids)
}

/// The executable path of `pid`; an error if it already exited or is not ours to inspect.
pub fn pid_path(pid: libc::pid_t) -> io::Result<PathBuf> {
    let mut buf = vec![0u8; PATH_MAX_SIZE];
    // SAFETY: `buf` is writable for the size passed.
    let len = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if len <= 0 {
        return Err(io::Error::last_os_error());
    }
    buf.truncate(len as usize);
    Ok(PathBuf::from(OsString::from_vec(buf)))
}
