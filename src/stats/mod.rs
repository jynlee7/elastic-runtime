//! Memory readings for the machine and for single processes.
//!
//! Byte counts and page counts are different types so they cannot be mixed by accident.
//! All kernel access goes through [`sys`], the only module with `unsafe`.

mod sys;

use std::io;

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

/// A snapshot of system memory. The page counts use `vm_stat`'s conventions.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SystemMemory {
    pub page_size: Bytes,
    pub total: Bytes,
    /// Free pages, not counting speculative ones (as `vm_stat` prints it).
    pub free: Pages,
    pub active: Pages,
    pub inactive: Pages,
    pub speculative: Pages,
    pub wired: Pages,
    /// Pages the compressor itself occupies, not the pages it stores.
    pub compressor: Pages,
    pub purgeable: Pages,
    pub swap: Swap,
    pub pressure: PressureLevel,
}

impl SystemMemory {
    pub fn read() -> Result<Self> {
        let vm = sys::vm_info()?;
        let swap = sys::swap_usage()?;
        let pages = |count: u32| Pages(u64::from(count));
        Ok(Self {
            page_size: Bytes(sys::page_size()?),
            total: Bytes(sys::mem_size()?),
            free: pages(vm.free_count.saturating_sub(vm.speculative_count)),
            active: pages(vm.active_count),
            inactive: pages(vm.inactive_count),
            speculative: pages(vm.speculative_count),
            wired: pages(vm.wire_count),
            compressor: pages(vm.compressor_page_count),
            purgeable: pages(vm.purgeable_count),
            swap: Swap {
                used: Bytes(swap.used),
                total: Bytes(swap.total),
            },
            pressure: PressureLevel::try_from(sys::pressure_level()?)?,
        })
    }
}

/// Memory the kernel can hand out without evicting anything: free, speculative and purgeable
/// pages. Read from the `vm.page_*_count` sysctls, so it is live, where [`SystemMemory::read`]
/// can repeat a snapshot up to a second old (`host_statistics64` is rate-limited for
/// third-party processes). The three counters are read one after another, not atomically.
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
