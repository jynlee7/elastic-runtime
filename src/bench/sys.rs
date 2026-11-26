//! The only module in `bench` with `unsafe`. It wraps the kernel calls that are not about mapped
//! regions: cache control for a file descriptor, the process's fault counters, and what `bench
//! resize` reads about another process (its start time, its exit, its first window). Mapped
//! regions live in [`crate::loader::sys`], which the loader and the benches share.

use std::{
    ffi::c_void,
    fs::File,
    io,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Turns off the unified buffer cache for reads and writes through `file` (`F_NOCACHE`).
pub fn set_nocache(file: &File) -> io::Result<()> {
    // SAFETY: plain fcntl on a valid descriptor.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Asks the kernel to read `len` bytes at `offset` into the buffer cache (`F_RDADVISE`). It
/// returns before the read completes.
pub fn read_advise(file: &File, offset: u64, len: usize) -> io::Result<()> {
    let mut advice = libc::radvisory {
        ra_offset: i64::try_from(offset).map_err(io::Error::other)?,
        ra_count: i32::try_from(len).map_err(io::Error::other)?,
    };
    // SAFETY: fcntl reads the radvisory it is given; the descriptor is valid.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &mut advice) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// This process's page fault counters from `getrusage`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Faults {
    /// Faults served without I/O (`ru_minflt`).
    pub minor: u64,
    /// Faults that waited on I/O (`ru_majflt`).
    pub major: u64,
}

impl Faults {
    pub fn now() -> Self {
        // SAFETY: rusage is plain data and getrusage fills it.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: valid pointer to a rusage; RUSAGE_SELF cannot fail.
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        let count = |n: libc::c_long| u64::try_from(n).unwrap_or(0);
        Self {
            minor: count(usage.ru_minflt),
            major: count(usage.ru_majflt),
        }
    }

    /// Faults between two readings. The counts are process-wide and can go *down* when threads
    /// exit (seen with tests running in parallel), so the difference saturates at 0 rather than
    /// underflowing; a reading that spans other threads' work is approximate either way.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            minor: self.minor.saturating_sub(earlier.minor),
            major: self.major.saturating_sub(earlier.major),
        }
    }
}

/// The one-minute load average (`getloadavg`).
pub fn load_average() -> io::Result<f64> {
    let mut avg = [0f64; 1];
    // SAFETY: getloadavg writes at most `nelem` doubles into the buffer.
    if unsafe { libc::getloadavg(avg.as_mut_ptr(), 1) } == 1 {
        Ok(avg[0])
    } else {
        Err(io::Error::other("getloadavg failed"))
    }
}

/// Sends `signal` to `pid`.
pub fn signal(pid: libc::pid_t, signal: libc::c_int) -> io::Result<()> {
    // SAFETY: kill takes plain integers.
    if unsafe { libc::kill(pid, signal) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// When `pid` started, from `proc_pidinfo(PROC_PIDTBSDINFO)`, in wall-clock time.
pub fn process_start(pid: libc::pid_t) -> io::Result<SystemTime> {
    // SAFETY: proc_bsdinfo is plain data.
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = size_of::<libc::proc_bsdinfo>() as libc::c_int;
    // SAFETY: `info` is writable for `size` bytes.
    let written =
        unsafe { libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, (&raw mut info).cast(), size) };
    if written != size {
        return Err(io::Error::last_os_error());
    }
    Ok(UNIX_EPOCH
        + Duration::from_secs(info.pbi_start_tvsec)
        + Duration::from_micros(info.pbi_start_tvusec))
}

/// A `kqueue` armed with `NOTE_EXIT` on one process.
pub struct ExitWatch {
    kq: OwnedFd,
    /// Set when the process had already exited when the watch was armed.
    gone: Option<SystemTime>,
}

impl ExitWatch {
    pub fn arm(pid: libc::pid_t) -> io::Result<Self> {
        // SAFETY: kqueue takes no arguments.
        let fd = unsafe { libc::kqueue() };
        if fd == -1 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `fd` is a fresh descriptor that nothing else owns.
        let kq = unsafe { OwnedFd::from_raw_fd(fd) };
        let change = libc::kevent {
            ident: pid as usize,
            filter: libc::EVFILT_PROC,
            flags: libc::EV_ADD | libc::EV_ONESHOT,
            fflags: libc::NOTE_EXIT,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        // SAFETY: one change from a valid struct, no output buffer.
        let rc = unsafe {
            libc::kevent(
                kq.as_raw_fd(),
                &change,
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        };
        let gone = match rc {
            -1 if io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) => {
                Some(SystemTime::now())
            }
            -1 => return Err(io::Error::last_os_error()),
            _ => None,
        };
        Ok(Self { kq, gone })
    }

    /// Waits up to `timeout` for the exit. Returns when it was seen, or `None` on timeout.
    pub fn wait(&self, timeout: Duration) -> io::Result<Option<SystemTime>> {
        if self.gone.is_some() {
            return Ok(self.gone);
        }
        let limit = libc::timespec {
            tv_sec: timeout.as_secs() as libc::time_t,
            tv_nsec: libc::c_long::from(timeout.subsec_nanos()),
        };
        // SAFETY: kevent is plain data.
        let mut event: libc::kevent = unsafe { std::mem::zeroed() };
        // SAFETY: no changes, room for one event, a valid timeout.
        let n = unsafe {
            libc::kevent(
                self.kq.as_raw_fd(),
                std::ptr::null(),
                0,
                &mut event,
                1,
                &limit,
            )
        };
        match n {
            -1 => Err(io::Error::last_os_error()),
            0 => Ok(None),
            _ => Ok(Some(SystemTime::now())),
        }
    }
}

type CFTypeRef = *const c_void;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFArrayGetCount(array: CFTypeRef) -> isize;
    fn CFArrayGetValueAtIndex(array: CFTypeRef, index: isize) -> CFTypeRef;
    fn CFDictionaryGetValue(dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    fn CFNumberGetValue(number: CFTypeRef, kind: isize, out: *mut c_void) -> bool;
    fn CFRelease(object: CFTypeRef);
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGWindowListCopyWindowInfo(option: u32, relative_to: u32) -> CFTypeRef;
    static kCGWindowOwnerPID: CFTypeRef;
    static kCGWindowLayer: CFTypeRef;
}

const ON_SCREEN_ONLY: u32 = 1;
const NULL_WINDOW: u32 = 0;
const CF_NUMBER_SINT32: isize = 3;

/// Whether `pid` owns an on-screen window in layer 0, the layer of normal app windows. Reads
/// `CGWindowListCopyWindowInfo`, which needs no permission for the owner and the layer.
pub fn has_window(pid: libc::pid_t) -> bool {
    // SAFETY: the list is a CFArray of CFDictionaries that this function owns and releases. Each
    // value read from it is borrowed from the list and used before the release.
    unsafe {
        let list = CGWindowListCopyWindowInfo(ON_SCREEN_ONLY, NULL_WINDOW);
        if list.is_null() {
            return false;
        }
        let int = |dict: CFTypeRef, key: CFTypeRef| {
            let number = CFDictionaryGetValue(dict, key);
            let mut out: i32 = -1;
            let ok = !number.is_null()
                && CFNumberGetValue(number, CF_NUMBER_SINT32, (&raw mut out).cast());
            ok.then_some(out)
        };
        let found = (0..CFArrayGetCount(list)).any(|i| {
            let window = CFArrayGetValueAtIndex(list, i);
            int(window, kCGWindowOwnerPID) == Some(pid) && int(window, kCGWindowLayer) == Some(0)
        });
        CFRelease(list);
        found
    }
}
