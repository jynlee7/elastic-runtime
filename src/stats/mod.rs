//! Memory readings for the machine and for single processes.
//!
//! Byte counts and page counts are different types so they cannot be mixed by accident.
//! All kernel access goes through [`sys`], the only module with `unsafe`.

mod sys;

use std::{
    io,
    sync::{Mutex, PoisonError},
};

use serde::{Deserialize, Serialize};

pub use sys::Result;

/// A size in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Bytes(pub u64);

/// A count of VM pages. Convert with [`Pages::to_bytes`]; the page size is 16 KiB on Apple Silicon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Pages(pub u64);

impl Pages {
    pub fn to_bytes(self, page_size: Bytes) -> Bytes {
        Bytes(self.0 * page_size.0)
    }
}

/// The kernel's memory pressure level (`kern.memorystatus_vm_pressure_level`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PressureLevel {
    #[default]
    Normal,
    Warn,
    Critical,
}

impl TryFrom<i32> for PressureLevel {
    type Error = io::Error;

    /// Decodes the sysctl value (`DISPATCH_MEMORYPRESSURE_*`: 1, 2 or 4).
    fn try_from(raw: i32) -> io::Result<Self> {
        match raw {
            1 => Ok(Self::Normal),
            2 => Ok(Self::Warn),
            4 => Ok(Self::Critical),
            _ => Err(io::Error::other(format!("unknown pressure level {raw}"))),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Swap {
    pub used: Bytes,
    pub total: Bytes,
}

/// A snapshot of system memory. The page counts use `vm_stat`'s conventions. In JSON each page
/// count ends in `_pages` and every other size is in bytes.
///
/// `free`, `speculative`, `purgeable`, `swap` and `pressure` come from sysctls and are always
/// live. `active`, `inactive`, `wired` and `compressor` have no sysctl and come from
/// `host_statistics64`, which the kernel rate-limits for third-party processes: each global
/// 1-second window serves 2 to 10 live reads, and later reads get the last cached snapshot.
/// `cached` marks such a reading.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SystemMemory {
    pub page_size: Bytes,
    pub total: Bytes,
    /// Free pages, not counting speculative ones (as `vm_stat` prints it).
    #[serde(rename = "free_pages")]
    pub free: Pages,
    #[serde(rename = "active_pages")]
    pub active: Pages,
    #[serde(rename = "inactive_pages")]
    pub inactive: Pages,
    #[serde(rename = "speculative_pages")]
    pub speculative: Pages,
    #[serde(rename = "wired_pages")]
    pub wired: Pages,
    /// Pages the compressor itself occupies, not the pages it stores.
    #[serde(rename = "compressor_pages")]
    pub compressor: Pages,
    #[serde(rename = "purgeable_pages")]
    pub purgeable: Pages,
    pub swap: Swap,
    pub pressure: PressureLevel,
    /// The `host_statistics64` counters (`active`, `inactive`, `wired`, `compressor`) repeat the
    /// previous read in this process exactly, down to the system-wide fault count, so they are a
    /// cached snapshot up to a second old.
    pub cached: bool,
}

/// The `host_statistics64` counters a reading keeps, plus the system-wide fault count, which
/// grows between any two live reads on a running system.
#[derive(Clone, Copy, PartialEq, Eq)]
struct VmCounters {
    active: u32,
    inactive: u32,
    wired: u32,
    compressor: u32,
    faults: u64,
}

/// The counters of the last `host_statistics64` reply, to spot a repeated (cached) one. The rate
/// limit is system-wide, so one record per process is enough.
static LAST_VM: Mutex<Option<VmCounters>> = Mutex::new(None);

impl SystemMemory {
    pub fn read() -> Result<Self> {
        let vm = sys::vm_info()?;
        let counters = VmCounters {
            active: vm.active_count,
            inactive: vm.inactive_count,
            wired: vm.wire_count,
            compressor: vm.compressor_page_count,
            faults: vm.faults,
        };
        let previous = LAST_VM
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(counters);
        let swap = sys::swap_usage()?;
        let pages = |count: u32| Pages(u64::from(count));
        Ok(Self {
            page_size: Bytes(sys::page_size()?),
            total: Bytes(sys::mem_size()?),
            free: pages(sys::page_count(c"vm.page_free_count")?),
            active: pages(counters.active),
            inactive: pages(counters.inactive),
            speculative: pages(sys::page_count(c"vm.page_speculative_count")?),
            wired: pages(counters.wired),
            compressor: pages(counters.compressor),
            purgeable: pages(sys::page_count(c"vm.page_purgeable_count")?),
            swap: Swap {
                used: Bytes(swap.used),
                total: Bytes(swap.total),
            },
            pressure: PressureLevel::try_from(sys::pressure_level()?)?,
            cached: previous == Some(counters),
        })
    }
}

/// Memory the kernel can hand out without evicting anything: free, speculative and purgeable
/// pages. Read from the `vm.page_*_count` sysctls, so it is live. The three counters are read
/// one after another, not atomically.
pub fn cheap_room() -> Result<Bytes> {
    let pages = [
        sys::page_count(c"vm.page_free_count")?,
        sys::page_count(c"vm.page_speculative_count")?,
        sys::page_count(c"vm.page_purgeable_count")?,
    ];
    let total = pages.iter().map(|&p| u64::from(p)).sum();
    Ok(Pages(total).to_bytes(Bytes(sys::page_size()?)))
}

/// Swap in use and swap allocated (`vm.swapusage`). Live, like [`cheap_room`].
pub fn swap() -> Result<Swap> {
    let swap = sys::swap_usage()?;
    Ok(Swap {
        used: Bytes(swap.used),
        total: Bytes(swap.total),
    })
}

/// Installed RAM (`hw.memsize`).
pub fn total_memory() -> Result<Bytes> {
    sys::mem_size().map(Bytes)
}

/// Physical footprint of `pid` (`ri_phys_footprint`): the figure Activity Monitor's
/// "Memory" column and `footprint(1)` report.
pub fn process_footprint(pid: i32) -> Result<Bytes> {
    sys::rusage(pid).map(|r| Bytes(r.ri_phys_footprint))
}

/// Bytes `pid` has read from storage since it started (`ri_diskio_bytesread`). Reads served from
/// the buffer cache do not count.
pub fn process_disk_read(pid: i32) -> Result<Bytes> {
    sys::rusage(pid).map(|r| Bytes(r.ri_diskio_bytesread))
}

pub fn self_footprint() -> Result<Bytes> {
    process_footprint(std::process::id().cast_signed())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_level_decodes() {
        assert_eq!(PressureLevel::try_from(1).unwrap(), PressureLevel::Normal);
        assert_eq!(PressureLevel::try_from(2).unwrap(), PressureLevel::Warn);
        assert_eq!(PressureLevel::try_from(4).unwrap(), PressureLevel::Critical);
        assert!(PressureLevel::try_from(3).is_err());
        assert!(PressureLevel::try_from(0).is_err());
    }
}
