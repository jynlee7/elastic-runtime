//! The only module in `bench` with `unsafe`. It owns mapped regions and wraps the kernel calls
//! that map, advise, invalidate, purge and unmap them.

use std::{
    fs::File,
    io,
    mem::ManuallyDrop,
    ops::Deref,
    os::fd::AsRawFd,
    ptr::{self, NonNull},
};

use mach2::{
    kern_return::KERN_SUCCESS,
    traps::mach_task_self,
    vm::{mach_vm_allocate, mach_vm_deallocate, mach_vm_purgable_control},
    vm_purgable::VM_PURGABLE_SET_STATE,
    vm_statistics::{VM_FLAGS_ANYWHERE, VM_FLAGS_PURGABLE},
};

pub use libc::{MADV_DONTNEED, MADV_FREE, MADV_FREE_REUSABLE, MADV_FREE_REUSE};
pub use mach2::vm_purgable::{VM_PURGABLE_EMPTY, VM_PURGABLE_NONVOLATILE, VM_PURGABLE_VOLATILE};

const WORD: usize = size_of::<u64>();

#[derive(Clone, Copy)]
enum Origin {
    Mmap,
    Mach,
}

/// A mapped range of `len` bytes, unmapped on drop. Reads go through volatile loads because
/// the kernel may replace the pages' contents after an madvise or a purge.
pub struct Mapping {
    addr: NonNull<u64>,
    len: usize,
    origin: Origin,
}

fn mach_result(kr: i32, call: &str) -> io::Result<()> {
    if kr == KERN_SUCCESS {
        Ok(())
    } else {
        Err(io::Error::other(format!("{call} failed: kern_return {kr}")))
    }
}

impl Mapping {
    fn mmap(len: usize, prot: i32, flags: i32, fd: i32) -> io::Result<Self> {
        // SAFETY: a fresh mapping at an address the kernel picks; no existing memory is touched.
        let addr = unsafe { libc::mmap(ptr::null_mut(), len, prot, flags, fd, 0) };
        if addr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            addr: NonNull::new(addr.cast()).expect("mmap returned null"),
            len,
            origin: Origin::Mmap,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// The `index`th u64 of the mapping.
    pub fn read_word(&self, index: usize) -> u64 {
        assert!(index < self.len / WORD);
        // SAFETY: in bounds, aligned (mappings are page aligned), and mapped readable.
        unsafe { self.addr.add(index).read_volatile() }
    }

    pub fn advise(&self, advice: i32) -> io::Result<()> {
        // SAFETY: the range is exactly this mapping.
        if unsafe { libc::madvise(self.addr.as_ptr().cast(), self.len, advice) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// `msync(MS_INVALIDATE)` over the whole mapping.
    pub fn invalidate(&self) -> io::Result<()> {
        // SAFETY: the range is exactly this mapping.
        if unsafe { libc::msync(self.addr.as_ptr().cast(), self.len, libc::MS_INVALIDATE) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// How many of the mapping's pages `mincore` reports resident.
    pub fn resident_pages(&self, page_size: usize) -> io::Result<usize> {
        let mut vec = vec![0 as libc::c_char; self.len.div_ceil(page_size)];
        // SAFETY: `vec` holds one byte per page of the range, as mincore requires.
        let rc = unsafe { libc::mincore(self.addr.as_ptr().cast(), self.len, vec.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(vec
            .iter()
            .filter(|&&v| i32::from(v) & libc::MINCORE_INCORE != 0)
            .count())
    }

    /// Unmaps now and reports the result, instead of on drop.
    pub fn unmap(self) -> io::Result<()> {
        let this = ManuallyDrop::new(self);
        // SAFETY: the mapping is ours and `this` is never used or dropped again.
        unsafe { this.release() }
    }

    /// # Safety
    /// Call at most once, and never touch the mapping afterwards.
    unsafe fn release(&self) -> io::Result<()> {
        match self.origin {
            Origin::Mmap => {
                // SAFETY: per the caller, the range is ours and dead after this.
                if unsafe { libc::munmap(self.addr.as_ptr().cast(), self.len) } == 0 {
                    Ok(())
                } else {
                    Err(io::Error::last_os_error())
                }
            }
            Origin::Mach => {
                // SAFETY: as above; the range came from mach_vm_allocate.
                let kr = unsafe {
                    mach_vm_deallocate(mach_task_self(), self.addr.as_ptr() as u64, self.len as u64)
                };
                mach_result(kr, "mach_vm_deallocate")
            }
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: drop runs once and the mapping is dead after it.
        let _ = unsafe { self.release() };
    }
}

/// Private, writable memory with no file behind it.
pub struct Anon(Mapping);

impl Anon {
    pub fn map(len: usize) -> io::Result<Self> {
        Mapping::mmap(
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
        )
        .map(Self)
    }

    /// A Mach purgeable region (`VM_FLAGS_PURGABLE`), nonvolatile until told otherwise.
    pub fn purgeable(len: usize) -> io::Result<Self> {
        let mut addr = 0u64;
        // SAFETY: the kernel picks the address and writes it to `addr`.
        let kr = unsafe {
            mach_vm_allocate(
                mach_task_self(),
                &mut addr,
                len as u64,
                VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE,
            )
        };
        mach_result(kr, "mach_vm_allocate")?;
        Ok(Self(Mapping {
            addr: NonNull::new(addr as *mut u64).expect("mach_vm_allocate returned null"),
            len,
            origin: Origin::Mach,
        }))
    }

    pub fn words_mut(&mut self) -> &mut [u64] {
        // SAFETY: the mapping is writable, aligned, `len` bytes long, and borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.0.addr.as_ptr(), self.0.len / WORD) }
    }

    pub fn write_word(&mut self, index: usize, value: u64) {
        assert!(index < self.0.len / WORD);
        // SAFETY: in bounds, aligned, writable.
        unsafe { self.0.addr.add(index).write_volatile(value) }
    }

    /// Sets a purgeable region's state (`VM_PURGABLE_*`) and returns the state it had before.
    pub fn set_purgeable_state(&self, state: i32) -> io::Result<i32> {
        let mut state = state;
        // SAFETY: the address starts a purgeable region we own; `state` is in/out.
        let kr = unsafe {
            mach_vm_purgable_control(
                mach_task_self(),
                self.0.addr.as_ptr() as u64,
                VM_PURGABLE_SET_STATE,
                &mut state,
            )
        };
        mach_result(kr, "mach_vm_purgable_control")?;
        Ok(state)
    }

    pub fn unmap(self) -> io::Result<()> {
        self.0.unmap()
    }
}

impl Deref for Anon {
    type Target = Mapping;
    fn deref(&self) -> &Mapping {
        &self.0
    }
}

/// A read-only shared mapping of a file's first `len` bytes.
pub struct FileMap(Mapping);

impl FileMap {
    pub fn map(file: &File, len: usize) -> io::Result<Self> {
        Mapping::mmap(len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd()).map(Self)
    }

    pub fn unmap(self) -> io::Result<()> {
        self.0.unmap()
    }
}

impl Deref for FileMap {
    type Target = Mapping;
    fn deref(&self) -> &Mapping {
        &self.0
    }
}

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

    pub fn since(self, earlier: Self) -> Self {
        Self {
            minor: self.minor - earlier.minor,
            major: self.major - earlier.major,
        }
    }
}
