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

/// `argv[0]` of `pid` as its memory holds it now, read with `KERN_PROCARGS2`. Unlike
/// [`pid_path`], this sees a process writing over its own arguments, as Wine's loader does to
/// show the Windows program it runs. An error if `pid` exited or is not ours to inspect.
pub fn argv0(pid: libc::pid_t) -> io::Result<String> {
    let mut mib = [libc::CTL_KERN, libc::KERN_PROCARGS2, pid];
    let mut len = 0;
    // SAFETY: a null buffer asks for the size in bytes needed, written to `len`.
    let sized = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if sized != 0 {
        return Err(io::Error::last_os_error());
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` is writable for the `len` bytes passed, and the kernel writes back how many
    // it filled.
    let read = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            3,
            buf.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if read != 0 {
        return Err(io::Error::last_os_error());
    }
    buf.truncate(len);
    let argv0 = argv0_of(&buf).ok_or_else(|| io::Error::other("no argv[0]"))?;
    Ok(String::from_utf8_lossy(argv0).into_owned())
}

/// `argv[0]` in a `KERN_PROCARGS2` buffer: `argc`, then the executable path, NUL-padded, then
/// `argv`, each string NUL-terminated, then the environment. `None` when `argc` is 0, where the
/// string after the path is the environment's first.
fn argv0_of(buf: &[u8]) -> Option<&[u8]> {
    let (argc, strings) = buf.split_first_chunk()?;
    if libc::c_int::from_ne_bytes(*argc) == 0 {
        return None;
    }
    strings.split(|&b| b == 0).filter(|s| !s.is_empty()).nth(1)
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

/// What LaunchServices knows of a pid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Registration {
    /// Not registered. The lookup answers in-process, in about 1 µs.
    None,
    /// Registered with an accessory or prohibited activation policy, such as `storeuid` or
    /// `UserNotificationCenter`. The lookup of a registered pid is a round trip to
    /// launchservicesd, about 33 µs.
    NotRegular,
    /// Registered as a regular app that has not finished launching. Its policy is not final yet:
    /// LaunchServices registers an app as regular before its code runs, so an app that calls
    /// `setActivationPolicy(.accessory)` at start reads as regular here for 13 to 290 ms.
    Launching,
    /// Registered as a regular app, with a Dock icon and a menu bar, that has finished launching.
    Regular,
}

/// How LaunchServices has registered `pid`, read from `NSRunningApplication(processIdentifier:)`,
/// its `activationPolicy` and, for a regular app, `isFinishedLaunching`.
///
/// A command-line tool that runs a bundle's main executable, such as `python3` re-execing into
/// `Python.app`, is never registered. An app registers when it checks in, which can lag its
/// exec. The lookup is a plain query with no main-thread or run-loop contract.
pub fn registration(pid: libc::pid_t) -> Registration {
    type Lookup = unsafe extern "C" fn(*const c_void, *const c_void, libc::pid_t) -> *const c_void;
    type Policy = unsafe extern "C" fn(*const c_void, *const c_void) -> isize;
    type Flag = unsafe extern "C" fn(*const c_void, *const c_void) -> bool;
    // SAFETY: the class and selectors are AppKit's, and each `objc_msgSend` is cast to the
    // signature of the method it sends. The returned object is autoreleased, so it lives until
    // the pool pushed here is popped, after its last use.
    unsafe {
        let class = objc_getClass(c"NSRunningApplication".as_ptr());
        if class.is_null() {
            return Registration::None;
        }
        let send = objc_msgSend as unsafe extern "C" fn();
        let lookup: Lookup = std::mem::transmute(send);
        let policy: Policy = std::mem::transmute(send);
        let flag: Flag = std::mem::transmute(send);
        let pool = objc_autoreleasePoolPush();
        let select = sel_registerName(c"runningApplicationWithProcessIdentifier:".as_ptr());
        let app = lookup(class, select, pid);
        let registration = if app.is_null() {
            Registration::None
        } else if policy(app, sel_registerName(c"activationPolicy".as_ptr()))
            != ACTIVATION_POLICY_REGULAR
        {
            Registration::NotRegular
        } else if flag(app, sel_registerName(c"isFinishedLaunching".as_ptr())) {
            Registration::Regular
        } else {
            Registration::Launching
        };
        objc_autoreleasePoolPop(pool);
        registration
    }
}

#[cfg(test)]
mod tests {
    use super::argv0_of;

    fn procargs(argc: libc::c_int, strings: &[&str]) -> Vec<u8> {
        let mut buf = argc.to_ne_bytes().to_vec();
        for s in strings {
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
        }
        buf
    }

    #[test]
    fn argv0_is_the_first_argument_after_the_padded_executable_path() {
        let buf = procargs(
            2,
            &["/bin/wine", "", "", r"C:\Games\Game.exe", "-x", "HOME=/u"],
        );
        assert_eq!(argv0_of(&buf), Some(&br"C:\Games\Game.exe"[..]));
    }

    #[test]
    fn no_argv0_when_argc_is_zero() {
        let buf = procargs(0, &["/bin/wine", "", "HOME=/u"]);
        assert_eq!(argv0_of(&buf), None);
    }
}
