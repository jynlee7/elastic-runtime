//! The only module in `bench` with `unsafe`. It wraps the kernel calls that are not about mapped
//! regions: cache control for a file descriptor and the process's fault counters. Mapped regions
//! live in [`crate::loader::sys`], which the loader and the benches share.

use std::{fs::File, io, os::fd::AsRawFd};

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
