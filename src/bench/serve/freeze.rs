//! A `mincore` scan of the loader's file that no client can change while it runs.
//!
//! A whole-file scan of the real model takes about 40 ms. Two clients evicting and warming
//! tensors during it make it count a victim's pages before they leave and the new tensor's after
//! they arrive, an excess no single instant had. [`freeze`] suspends the threads that use the
//! loader with Mach's `thread_suspend`, waits until each is off the CPU and out of the kernel,
//! and scans twice. Neither scan allocates or takes a lock, because a suspended thread may hold
//! the allocator's lock or the loader's.
//!
//! What a frozen scan can and cannot see:
//!
//! - It reads a state the system really reached. A suspended thread finishes the syscall it is in
//!   and stops before its next user instruction, and the scan starts only once every thread is
//!   stopped and two scans agree. Only the kernel's own page reclaim changes the file's pages after
//!   that, and reclaim only removes them, so it can make the scan read low, never high.
//! - It samples instants when every thread sits between syscalls or in user code: mid-`get`,
//!   between the victims' `msync` and the tensor's `pread`, between `pread` chunks, holding a
//!   guard, or waiting on the loader's lock. A thread inside a `pread` finishes it, which only adds
//!   pages, so an overshoot during a read is still there when the scan runs. A thread inside an
//!   `msync` finishes it, which removes pages, so an excess made of pages in an `msync` that is
//!   already running is missed. Such an excess is visible only when a freeze lands before that
//!   `msync` starts.

use std::{io, thread, time::Instant};

use mach2::thread_act::{thread_resume, thread_suspend};

use crate::loader::Loader;
use crate::stats::Bytes;

/// The Mach port of the calling thread, for [`freeze`]. It needs no deallocation: it is the
/// pthread's own port, not a new send right.
pub fn this_thread() -> libc::mach_port_t {
    // SAFETY: `pthread_self` is always a valid thread of this process.
    unsafe { libc::pthread_mach_thread_np(libc::pthread_self()) }
}

/// What one frozen scan read.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Frozen {
    pub resident: Bytes,
    /// From the first `thread_suspend` to the last `thread_resume`.
    pub held_ms: f64,
    /// Scans taken. Two means the first pair agreed; more means a thread was still finishing a
    /// syscall when the state check passed.
    pub scans: u32,
}

/// The longest a freeze waits for the threads to settle before it gives up with
/// [`io::ErrorKind::TimedOut`]. A suspended thread that is runnable stops only once the scheduler
/// next puts it on a CPU, and one in a disk wait only once the read completes, so on a loaded
/// machine the wait is run-queue and disk latency, which no limit bounds.
const SETTLE_LIMIT_MS: f64 = 1000.0;

/// Suspends `threads`, scans the loader's file once nothing they do can change it, and resumes
/// them. `flags` comes from [`Loader::scan_buffer`]. `while_frozen` runs after the scan with the
/// threads still suspended, for a reading the caller must take at the same instant; it must not
/// allocate or lock.
pub fn freeze<T>(
    loader: &Loader,
    threads: &[libc::mach_port_t],
    flags: &mut [libc::c_char],
    while_frozen: impl FnOnce() -> T,
) -> io::Result<(Frozen, T)> {
    let start = Instant::now();
    let suspended = Suspended::new(threads);
    // Nothing in this block may allocate, so failures are plain values until the threads resume.
    let outcome = (|| {
        if let Some(kr) = suspended.failed {
            return Err(Failure::Suspend(kr));
        }
        let mut scans = 0;
        loop {
            while !threads.iter().all(|&t| settled(t)) {
                if start.elapsed().as_secs_f64() * 1e3 > SETTLE_LIMIT_MS {
                    return Err(Failure::Settle);
                }
                thread::yield_now();
            }
            let a = loader.resident_bytes_into(flags).map_err(Failure::Scan)?;
            let b = loader.resident_bytes_into(flags).map_err(Failure::Scan)?;
            scans += 2;
            if a == b {
                return Ok((a, scans, while_frozen()));
            }
        }
    })();
    drop(suspended);
    let (resident, scans, extra) = outcome.map_err(|f| match f {
        Failure::Suspend(kr) => io::Error::other(format!("thread_suspend: kern_return {kr}")),
        Failure::Settle => {
            io::Error::new(io::ErrorKind::TimedOut, "a suspended thread did not settle")
        }
        Failure::Scan(e) => e,
    })?;
    Ok((
        Frozen {
            resident,
            held_ms: start.elapsed().as_secs_f64() * 1e3,
            scans,
        },
        extra,
    ))
}

enum Failure {
    Suspend(i32),
    Settle,
    Scan(io::Error),
}

/// Suspends threads on creation and resumes the ones it suspended on drop, on every exit from
/// [`freeze`].
struct Suspended<'a> {
    threads: &'a [libc::mach_port_t],
    count: usize,
    /// The `kern_return` of the first `thread_suspend` that failed. Later threads stay running.
    failed: Option<i32>,
}

impl<'a> Suspended<'a> {
    fn new(threads: &'a [libc::mach_port_t]) -> Self {
        let mut this = Self {
            threads,
            count: 0,
            failed: None,
        };
        for &t in threads {
            // SAFETY: a thread port of this process; drop resumes it.
            let kr = unsafe { thread_suspend(t) };
            if kr != 0 {
                this.failed = Some(kr);
                break;
            }
            this.count += 1;
        }
        this
    }
}

impl Drop for Suspended<'_> {
    fn drop(&mut self) {
        for &t in &self.threads[..self.count] {
            // SAFETY: suspended by `new`.
            unsafe { thread_resume(t) };
        }
    }
}

/// Whether a suspended thread is off the CPU and not in an uninterruptible kernel wait, such as
/// a `pread` waiting on the disk. A suspended thread that has stopped reports `WAITING`.
fn settled(t: libc::mach_port_t) -> bool {
    // SAFETY: zeroed is a valid thread_basic_info; thread_info fills it.
    let mut info: libc::thread_basic_info = unsafe { std::mem::zeroed() };
    let mut count = libc::THREAD_BASIC_INFO_COUNT;
    // SAFETY: `info` holds THREAD_BASIC_INFO_COUNT words, as `count` says.
    let kr = unsafe {
        libc::thread_info(
            t,
            libc::THREAD_BASIC_INFO as u32,
            (&raw mut info).cast(),
            &mut count,
        )
    };
    kr == 0
        && !matches!(
            info.run_state,
            libc::TH_STATE_RUNNING | libc::TH_STATE_UNINTERRUPTIBLE
        )
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use super::*;
    use crate::bench::serve::RESIDENT_SLACK;
    use crate::loader::{Budget, Order, Paths, policy::Lru};
    use crate::stats::{PressureLevel, SystemMemory};

    const MIB: u64 = 1 << 20;
    /// Fits the 8 MiB embedding and one 2 MiB tensor, so each `get` of the embedding evicts.
    const BUDGET: Bytes = Bytes(10 * MIB);
    const FREEZES: usize = 300;
    /// A freeze that times out costs the full `SETTLE_LIMIT_MS`, so 50 of them add about a minute
    /// and mean the worker barely runs. A worker starved at background QoS under 16 busy loops
    /// timed out at most 28 of 300 times.
    const SETTLED_FLOOR: usize = FREEZES - 50;

    fn calm() -> bool {
        SystemMemory::read().unwrap().pressure == PressureLevel::Normal
    }

    /// Runs `work` on a thread until `sample` returns, handing `sample` that thread's port.
    fn with_worker<T>(
        work: impl Fn(&AtomicBool) + Sync,
        sample: impl FnOnce(&[libc::mach_port_t]) -> T,
    ) -> T {
        let (stop, port) = (AtomicBool::new(false), AtomicU64::new(0));
        thread::scope(|s| {
            s.spawn(|| {
                port.store(u64::from(this_thread()), Ordering::SeqCst);
                work(&stop);
            });
            while port.load(Ordering::SeqCst) == 0 {
                thread::yield_now();
            }
            // Stops the worker even when `sample` panics, so a failing test fails instead of hanging.
            struct Stop<'a>(&'a AtomicBool);
            impl Drop for Stop<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Relaxed);
                }
            }
            let _stop = Stop(&stop);
            sample(&[port.load(Ordering::SeqCst) as libc::mach_port_t])
        })
    }

    #[test]
    fn a_frozen_thread_makes_no_progress_and_resumes_after() {
        let file = crate::bench::serve::tests::model();
        // SAFETY: the temp file is this test's own, and nothing writes it after it is built.
        let loader =
            unsafe { Loader::open(file.path(), Budget(BUDGET), Box::new(Lru::new())) }.unwrap();
        let count = AtomicU64::new(0);
        with_worker(
            |stop| {
                while !stop.load(Ordering::Relaxed) {
                    count.fetch_add(1, Ordering::Relaxed);
                }
            },
            |threads| {
                let mut flags = loader.scan_buffer();
                let (frozen, (before, after)) = freeze(&loader, threads, &mut flags, || {
                    let before = count.load(Ordering::Relaxed);
                    // Spin rather than sleep, so the worker would have had a CPU to run on.
                    let until = Instant::now() + std::time::Duration::from_millis(20);
                    while Instant::now() < until {}
                    (before, count.load(Ordering::Relaxed))
                })
                .unwrap();
                assert_eq!(before, after, "the suspended thread ran");
                assert!(frozen.scans >= 2);
                let resumed = count.load(Ordering::Relaxed);
                while count.load(Ordering::Relaxed) == resumed {
                    thread::yield_now();
                }
            },
        );
    }

    /// Freezes a thread that cycles the synthetic model's tensors through a 10 MiB budget
    /// [`FREEZES`] times, and returns the largest frozen `mincore` and how many freezes timed out.
    /// A freeze that timed out read nothing, so it is skipped; at least [`SETTLED_FLOOR`] must
    /// settle.
    fn max_frozen(order: Order) -> (Bytes, usize) {
        let file = crate::bench::serve::tests::model();
        let paths = Paths {
            order,
            ..Paths::default()
        };
        // SAFETY: the temp file is this test's own, and nothing writes it after it is built.
        let loader =
            unsafe { Loader::open_with(file.path(), Budget(BUDGET), Box::new(Lru::new()), paths) }
                .unwrap();
        let ids: Vec<_> = loader.tensors().map(|(id, _)| id).take(6).collect();
        let read: Vec<Bytes> = with_worker(
            |stop| {
                while !stop.load(Ordering::Relaxed) {
                    for &id in &ids {
                        drop(loader.get(id).unwrap());
                    }
                }
            },
            |threads| {
                let mut flags = loader.scan_buffer();
                (0..FREEZES)
                    .filter_map(|_| {
                        thread::sleep(std::time::Duration::from_micros(300));
                        match freeze(&loader, threads, &mut flags, || ()) {
                            Ok((frozen, ())) => Some(frozen.resident),
                            Err(e) if e.kind() == io::ErrorKind::TimedOut => None,
                            Err(e) => panic!("{e}"),
                        }
                    })
                    .collect()
            },
        );
        let skipped = FREEZES - read.len();
        assert!(
            read.len() >= SETTLED_FLOOR,
            "{skipped} of {FREEZES} freezes timed out: too loaded to test on"
        );
        if skipped > 0 {
            eprintln!("{skipped} of {FREEZES} freezes timed out and were skipped");
        }
        (read.into_iter().max().unwrap(), skipped)
    }

    #[test]
    fn a_frozen_scan_never_finds_the_loader_over_budget() {
        // The kernel only takes pages, so this holds at any pressure.
        let (max, _) = max_frozen(Order::EvictFirst);
        assert!(max.0 <= BUDGET.0 + RESIDENT_SLACK.0, "{max:?} in RAM");
    }

    #[test]
    fn a_frozen_scan_sees_a_read_before_its_eviction() {
        let was_calm = calm();
        let (max, skipped) = max_frozen(Order::ReadFirst);
        if !(was_calm && calm()) {
            eprintln!("pressure was not normal: the read-first control not asserted");
        } else if skipped > 0 {
            // A worker too starved to settle rarely stops between its read and its eviction: in
            // one such run with 24 timeouts, none of the 276 settled freezes caught the overshoot.
            eprintln!("a freeze timed out: the read-first control not asserted");
        } else {
            // Reading the embedding before evicting its 8 MiB of victims holds both.
            assert!(max.0 > BUDGET.0 + RESIDENT_SLACK.0, "only {max:?} in RAM");
        }
    }
}
