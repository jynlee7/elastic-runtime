//! The only module with `unsafe`. Each function wraps one kernel call and returns plain data.

use std::{ffi::CStr, io, mem, ptr};

pub type Result<T> = io::Result<T>;

/// Raw counters from `host_statistics64(HOST_VM_INFO64)`.
pub fn vm_info() -> Result<libc::vm_statistics64> {
    let mut info: libc::vm_statistics64 = unsafe { mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `info` is a vm_statistics64 and `count` is its size in integers, as the call requires.
    let kr = unsafe {
        libc::host_statistics64(
            mach2::mach_init::mach_host_self(),
            libc::HOST_VM_INFO64,
            ptr::from_mut(&mut info).cast(),
            &mut count,
        )
    };
    if kr == libc::KERN_SUCCESS {
        Ok(info)
    } else {
        Err(io::Error::other(format!(
            "host_statistics64 failed: kern_return {kr}"
        )))
    }
}

/// `proc_pid_rusage(RUSAGE_INFO_V2)` of `pid`.
pub fn rusage(pid: libc::pid_t) -> Result<libc::rusage_info_v2> {
    let mut info: libc::rusage_info_v2 = unsafe { mem::zeroed() };
    // SAFETY: the kernel fills a rusage_info_v2 at the address we pass for flavor V2.
    let rc = unsafe {
        libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V2, ptr::from_mut(&mut info).cast())
    };
    if rc == 0 {
        Ok(info)
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Reads a fixed-size sysctl value by name. `T` must be plain data matching the kernel's layout.
fn sysctl<T: Copy>(name: &CStr) -> Result<T> {
    let mut value: T = unsafe { mem::zeroed() };
    let mut len = mem::size_of::<T>();
    // SAFETY: `value` is `len` writable bytes; no new value is set.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            ptr::from_mut(&mut value).cast(),
            &mut len,
            ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        Err(io::Error::last_os_error())
    } else if len != mem::size_of::<T>() {
        Err(io::Error::other(format!(
            "sysctl {name:?} returned {len} bytes"
        )))
    } else {
        Ok(value)
    }
}

pub fn mem_size() -> Result<u64> {
    sysctl(c"hw.memsize")
}

pub fn page_size() -> Result<u64> {
    sysctl(c"hw.pagesize")
}

/// A `vm.page_*_count` counter, in pages. Unlike `host_statistics64`, these sysctls are not
/// rate-limited for third-party processes, so each read is live.
pub fn page_count(name: &CStr) -> Result<u32> {
    sysctl(name)
}

pub fn pressure_level() -> Result<i32> {
    sysctl(c"kern.memorystatus_vm_pressure_level")
}

/// Mirrors `struct xsw_usage` from `<sys/sysctl.h>`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct SwapUsage {
    pub total: u64,
    pub avail: u64,
    pub used: u64,
    pub page_size: u32,
    pub encrypted: bool,
}

pub fn swap_usage() -> Result<SwapUsage> {
    sysctl(c"vm.swapusage")
}
