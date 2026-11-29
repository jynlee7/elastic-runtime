//! The only module with `unsafe` for mapped regions. It owns them and wraps the kernel calls that
//! map, advise, invalidate, probe, purge and unmap them, so the loader and the benches measure
//! and use one copy of each call. (`Anon` exists for the benches; the loader maps files only.)

use std::{
    fs::File,
    io,
    mem::ManuallyDrop,
    ops::{Deref, Range},
    os::fd::AsRawFd,
    ptr::{self, NonNull},
    sync::OnceLock,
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

/// The kernel's page size (16 KiB on Apple Silicon).
pub fn page_size() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| {
        // SAFETY: sysconf takes a name and has no other input.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(size).expect("sysconf(_SC_PAGESIZE) failed")
    })
}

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
        self.advise_range(0..self.len, advice)
    }

    /// `madvise` over `range`. The start must be page aligned.
    pub fn advise_range(&self, range: Range<usize>, advice: i32) -> io::Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let addr = self.range_addr(&range);
        // SAFETY: the range was checked to lie inside this mapping.
        if unsafe { libc::madvise(addr, range.len(), advice) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// The address of byte `range.start`, after checking the range lies in the mapping and starts
    /// on a page boundary, as `msync` and `mincore` require.
    fn range_addr(&self, range: &Range<usize>) -> *mut libc::c_void {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "range {range:?} is outside a mapping of {} bytes",
            self.len
        );
        assert!(
            range.start.is_multiple_of(page_size()),
            "range start {} is not page aligned",
            range.start
        );
        // SAFETY: `range.start <= self.len`, so the offset stays within the mapping.
        unsafe { self.addr.as_ptr().cast::<u8>().add(range.start).cast() }
    }

    /// `msync(MS_INVALIDATE)` over `range`: drops its clean pages from the buffer cache. The start
    /// must be page aligned.
    pub fn invalidate(&self, range: Range<usize>) -> io::Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let addr = self.range_addr(&range);
        // SAFETY: the range was checked to lie inside this mapping.
        if unsafe { libc::msync(addr, range.len(), libc::MS_INVALIDATE) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }

    /// One flag per page of `range`: does `mincore` report it resident? The start must be page
    /// aligned.
    pub fn incore(&self, range: Range<usize>) -> io::Result<Vec<bool>> {
        if range.is_empty() {
            return Ok(Vec::new());
        }
        let addr = self.range_addr(&range);
        let mut vec = vec![0 as libc::c_char; range.len().div_ceil(page_size())];
        // SAFETY: the range lies inside this mapping and `vec` holds one byte per page of it, as
        // mincore requires.
        let rc = unsafe { libc::mincore(addr, range.len(), vec.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(vec
            .iter()
            .map(|&v| i32::from(v) & libc::MINCORE_INCORE != 0)
            .collect())
    }

    /// How many of the mapping's pages `mincore` reports resident.
    pub fn resident_pages(&self) -> io::Result<usize> {
        self.resident_pages_into(&mut vec![0; self.len.div_ceil(page_size())])
    }

    /// [`Mapping::resident_pages`] into a caller's buffer of one byte per page, so it allocates
    /// nothing. A bench that has suspended threads which may hold the allocator's lock needs that.
    pub fn resident_pages_into(&self, flags: &mut [libc::c_char]) -> io::Result<usize> {
        assert_eq!(
            flags.len(),
            self.len.div_ceil(page_size()),
            "one flag per page"
        );
        if self.len == 0 {
            return Ok(0);
        }
        // SAFETY: the whole mapping, with one byte per page of it, as mincore requires.
        let rc = unsafe { libc::mincore(self.addr.as_ptr().cast(), self.len, flags.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(flags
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
///
/// The file must not be truncated or rewritten while it is mapped: reads past a truncation fault
/// (SIGBUS), and rewritten bytes would change under a live `&[u8]`. [`FileMap::map`] is unsafe, so
/// each caller states why its file stays unchanged. Each public function that maps a caller's
/// file (`Loader::open` and the benches that take a model path) is unsafe with the same contract.
pub struct FileMap(Mapping);

// SAFETY: the mapping is read-only. Every method takes `&self` and either reads mapped memory or
// calls a syscall the kernel serialises.
unsafe impl Send for FileMap {}
// SAFETY: as above.
unsafe impl Sync for FileMap {}

impl FileMap {
    /// Maps the first `len` bytes of `file`, read-only and shared.
    ///
    /// # Safety
    ///
    /// The file must not be truncated or rewritten while the mapping lives (see the type's
    /// contract).
    pub unsafe fn map(file: &File, len: usize) -> io::Result<Self> {
        Mapping::mmap(len, libc::PROT_READ, libc::MAP_SHARED, file.as_raw_fd()).map(Self)
    }

    /// The mapped bytes in `range`. Pages the kernel dropped refault from the file on access.
    pub fn bytes(&self, range: Range<usize>) -> &[u8] {
        assert!(
            range.start <= range.end && range.end <= self.0.len,
            "range {range:?} is outside a mapping of {} bytes",
            self.0.len
        );
        // SAFETY: the range is inside a live PROT_READ mapping that outlives `&self`, and the
        // file is not modified while mapped, as `map`'s caller promised.
        unsafe {
            std::slice::from_raw_parts(
                self.0.addr.as_ptr().cast::<u8>().add(range.start),
                range.len(),
            )
        }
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

/// Turns kernel read-ahead on or off for reads through `file` (`F_RDAHEAD`). Off, a buffered
/// `pread` caches only the bytes it was asked for. On, sequential reads pull in about 4 MiB past
/// the end of the range, which the ledger does not charge.
pub fn set_readahead(file: &File, on: bool) -> io::Result<()> {
    // SAFETY: plain fcntl on a valid descriptor.
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, i32::from(on)) } == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
