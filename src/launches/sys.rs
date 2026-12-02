//! `libproc` and LaunchServices calls. The only `unsafe` in the launch watcher.

use std::{
    ffi::{OsString, c_char, c_void},
    io,
    os::unix::ffi::OsStringExt,
    path::PathBuf,
};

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

/// The parent pid of `pid`; `None` if it already exited.
pub fn parent_pid(pid: libc::pid_t) -> Option<libc::pid_t> {
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdshortinfo>::uninit();
    let size = size_of::<libc::proc_bsdshortinfo>() as libc::c_int;
    // SAFETY: `info` is writable for the size passed, and is read only if all of it was written.
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDT_SHORTBSDINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    // SAFETY: the call filled the whole struct.
    (written == size).then(|| unsafe { info.assume_init() }.pbsi_ppid as libc::pid_t)
}

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> *const c_void;
    fn sel_registerName(name: *const c_char) -> *const c_void;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

/// `NSApplicationActivationPolicyRegular`: an app with a Dock icon and a menu bar.
const ACTIVATION_POLICY_REGULAR: isize = 0;

/// Whether LaunchServices has registered `pid` as a regular app, read from
/// `NSRunningApplication(processIdentifier:)` and its `activationPolicy`.
///
/// A command-line tool that runs a bundle's main executable, such as `python3` re-execing into
/// `Python.app`, is never registered. An app registers when it checks in, which can lag its
/// exec. The lookup is a plain query with no main-thread or run-loop contract.
pub fn is_registered_app(pid: libc::pid_t) -> bool {
    type Lookup = unsafe extern "C" fn(*const c_void, *const c_void, libc::pid_t) -> *const c_void;
    type Policy = unsafe extern "C" fn(*const c_void, *const c_void) -> isize;
    // SAFETY: the class and selectors are AppKit's, and each `objc_msgSend` is cast to the
    // signature of the method it sends. The returned object is autoreleased, so it lives until
    // the pool pushed here is popped, after its last use.
    unsafe {
        let class = objc_getClass(c"NSRunningApplication".as_ptr());
        if class.is_null() {
            return false;
        }
        let send = objc_msgSend as unsafe extern "C" fn();
        let lookup: Lookup = std::mem::transmute(send);
        let policy: Policy = std::mem::transmute(send);
        let pool = objc_autoreleasePoolPush();
        let select = sel_registerName(c"runningApplicationWithProcessIdentifier:".as_ptr());
        let app = lookup(class, select, pid);
        let regular = !app.is_null()
            && policy(app, sel_registerName(c"activationPolicy".as_ptr()))
                == ACTIVATION_POLICY_REGULAR;
        objc_autoreleasePoolPop(pool);
        regular
    }
}
