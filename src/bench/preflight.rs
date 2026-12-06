//! A check that runs before `bench pair` or `bench resize` does any work. It refuses a session
//! the machine cannot hold, because a full-size session that cannot warm its file ends void
//! after minutes of work (see `docs/bench/resize.md`).
//!
//! The data shape is [`Machine`] (four sysctl readings) and [`Session`] (budget and allocation).
//! [`decide`] is a pure function of the two, so the recorded void runs are unit tests.
//!
//! # The rule
//!
//! A session holds `budget` bytes of file resident and then lets a second process take `alloc`
//! bytes, so it needs `demand = budget + alloc` of RAM. Memory that is free, speculative or
//! purgeable (`cheap_room`) costs nothing to take. The rest, `displaced`, pushes someone else's
//! pages into the compressor and swap. The kernel keeps a 5 GiB file resident only while the
//! swap already in use plus the memory the session displaces stays within RAM:
//!
//! ```text
//! refuse when swap_used + displaced > ram
//! ```
//!
//! Swap in use is the measure, not `total - used`. The kernel adds swap files on demand (session
//! B of `resize.md` ended with 14336 MiB total after starting at 12288), so `total` is not a
//! limit, and a rebooted machine starts with almost none.
//!
//! The bound is inferred, not measured. No session has passed at the design's size. Five
//! recorded sessions bracket it (see the tests): the three that started at 10.5-11.2 GiB of
//! swap with `displaced` near 8.9 GiB (`swap_used + displaced` of 19.4-20.1 GiB) all failed to
//! warm 5 GiB, and the two that warmed a 2-2.5 GiB budget had 14.4-15.5 GiB. RAM (16 GiB here) is
//! the round number in that gap, on the cautious side of its midpoint, because a refusal costs
//! a rerun and a void session costs the whole session.

use std::fmt::Write as _;

use crate::{
    launches::sys as procs,
    stats::{self, Bytes},
};

/// What the machine has, read live from sysctls (see [`stats::cheap_room`]).
#[derive(Clone, Copy, Debug)]
pub struct Machine {
    pub ram: Bytes,
    pub swap_used: Bytes,
    pub swap_total: Bytes,
    pub cheap_room: Bytes,
}

impl Machine {
    pub fn read() -> stats::Result<Self> {
        let swap = stats::swap()?;
        Ok(Self {
            ram: stats::total_memory()?,
            swap_used: swap.used,
            swap_total: swap.total,
            cheap_room: stats::cheap_room()?,
        })
    }
}

/// What a session asks of the machine.
#[derive(Clone, Copy, Debug)]
pub struct Session {
    /// The file bytes the runtime keeps resident before the game launches.
    pub budget: Bytes,
    /// What the second process allocates.
    pub alloc: Bytes,
}

/// Why a session was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shortfall {
    pub demand: Bytes,
    /// `demand` minus the cheap room: what must move into the compressor and swap.
    pub displaced: Bytes,
    /// The most swap the machine may already use, `ram - displaced`, or 0 when `displaced`
    /// alone exceeds RAM.
    pub swap_ceiling: Bytes,
    pub ram: Bytes,
    pub swap_used: Bytes,
}

impl Shortfall {
    /// How much memory must be freed. Each byte freed, whether a process's resident memory or
    /// its swapped memory, lowers `swap_used + displaced` by one.
    pub fn over_by(&self) -> Bytes {
        Bytes(
            self.swap_used
                .0
                .saturating_add(self.displaced.0)
                .saturating_sub(self.ram.0),
        )
    }
}

/// `Ok` when the machine can hold the session, else how far it is over.
pub fn decide(machine: &Machine, session: &Session) -> Result<(), Shortfall> {
    let demand = Bytes(session.budget.0.saturating_add(session.alloc.0));
    let displaced = Bytes(demand.0.saturating_sub(machine.cheap_room.0));
    let swap_ceiling = Bytes(machine.ram.0.saturating_sub(displaced.0));
    if machine.swap_used.0.saturating_add(displaced.0) > machine.ram.0 {
        Err(Shortfall {
            demand,
            displaced,
            swap_ceiling,
            ram: machine.ram,
            swap_used: machine.swap_used,
        })
    } else {
        Ok(())
    }
}

/// A process and the memory it holds (`ri_phys_footprint`: resident, compressed and swapped).
#[derive(Clone, Debug)]
pub struct Hog {
    pub pid: i32,
    pub name: String,
    pub footprint: Bytes,
}

/// The `n` largest processes this user can inspect.
pub fn top_hogs(n: usize) -> Vec<Hog> {
    let mut hogs: Vec<Hog> = procs::list_pids()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|pid| {
            let footprint = stats::process_footprint(pid).ok()?;
            let path = procs::pid_path(pid).ok()?;
            let name = path.file_name()?.to_string_lossy().into_owned();
            Some(Hog {
                pid,
                name,
                footprint,
            })
        })
        .collect();
    hogs.sort_by_key(|h| std::cmp::Reverse(h.footprint));
    hogs.truncate(n);
    hogs
}

/// The flag that skips the check, named here so the refusal and the CLI agree.
pub const SKIP_FLAG: &str = "--skip-memory-check";

fn mib(b: Bytes) -> u64 {
    b.0 >> 20
}

/// The refusal text: the numbers, what to free, and the override.
pub fn refusal(machine: &Machine, session: &Session, s: &Shortfall, hogs: &[Hog]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "refusing before any work: this machine cannot hold a {}/{} MiB session",
        mib(session.budget),
        mib(session.alloc)
    );
    let _ = writeln!(
        out,
        "  swap in use                  {:>6} MiB of {} MiB allocated",
        mib(s.swap_used),
        mib(machine.swap_total)
    );
    let _ = writeln!(
        out,
        "  session demand               {:>6} MiB (budget {} + alloc {})",
        mib(s.demand),
        mib(session.budget),
        mib(session.alloc)
    );
    let _ = writeln!(
        out,
        "  free + speculative + purgeable {:>4} MiB, so {} MiB would be pushed into the compressor and swap",
        mib(machine.cheap_room),
        mib(s.displaced)
    );
    let _ = writeln!(
        out,
        "  swap in use may be at most   {:>6} MiB (RAM {} - {}), and is {} MiB over",
        mib(s.swap_ceiling),
        mib(machine.ram),
        mib(s.displaced),
        mib(s.over_by())
    );
    let _ = writeln!(
        out,
        "With 10.7-11.5 GB of swap in use, the full-size sessions kept only 2.3-2.8 GiB of the file resident and went void."
    );
    let _ = writeln!(
        out,
        "Free at least {} MiB, then rerun. Quit the largest processes below (that returns the swap they hold), or reboot (that returns all of it).",
        mib(s.over_by())
    );
    if !hogs.is_empty() {
        let _ = writeln!(out, "Largest processes you own, by footprint:");
        for h in hogs {
            let _ = writeln!(
                out,
                "  {:>6} MiB  {} (pid {})",
                mib(h.footprint),
                h.name,
                h.pid
            );
        }
    }
    let _ = write!(
        out,
        "To run anyway, pass {SKIP_FLAG}; expect a void session."
    );
    out
}

/// A refusal as an error. `main` prints errors with `Debug`, so `Debug` prints the text as is.
pub struct Refusal(String);

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::fmt::Debug for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl std::error::Error for Refusal {}

/// Reads the machine and decides. With `skip`, a refusal becomes a warning.
pub fn check(session: &Session, skip: bool) -> Result<(), Refusal> {
    let machine =
        Machine::read().map_err(|e| Refusal(format!("preflight could not read memory: {e}")))?;
    check_machine(&machine, session, skip)
}

fn check_machine(machine: &Machine, session: &Session, skip: bool) -> Result<(), Refusal> {
    match decide(machine, session) {
        Ok(()) => Ok(()),
        Err(s) => {
            let text = refusal(machine, session, &s, &top_hogs(5));
            if skip {
                eprintln!("warning: {SKIP_FLAG} given, running anyway.\n{text}");
                Ok(())
            } else {
                Err(Refusal(text))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const RAM: u64 = 16384;

    fn machine(swap_used: u64, cheap_room: u64) -> Machine {
        Machine {
            ram: Bytes(RAM * MIB),
            swap_used: Bytes(swap_used * MIB),
            swap_total: Bytes((swap_used + 800) * MIB),
            cheap_room: Bytes(cheap_room * MIB),
        }
    }

    fn session(budget: u64, alloc: u64) -> Session {
        Session {
            budget: Bytes(budget * MIB),
            alloc: Bytes(alloc * MIB),
        }
    }

    /// Swap in use and free memory at the start of each recorded session, from `docs/bench`.
    /// `free` is the free-at-open reading, which is all those sessions recorded of cheap room.
    #[test]
    fn recorded_void_sessions_are_refused() {
        let voids = [
            ("resize A", 11470, 61),
            ("pair A", 11257, 60),
            ("pair A, first attempt", 10737, 60),
        ];
        for (name, swap, free) in voids {
            let got = decide(&machine(swap, free), &session(5120, 4096));
            assert!(got.is_err(), "{name} should be refused");
        }
    }

    #[test]
    fn recorded_sessions_that_warmed_their_budget_pass() {
        let passes = [
            ("pair B, 2048/1536", 11201, 60, session(2048, 1536)),
            ("resize B, 2560/2048", 11384, 86, session(2560, 2048)),
        ];
        for (name, swap, free, s) in passes {
            assert_eq!(decide(&machine(swap, free), &s), Ok(()), "{name}");
        }
    }

    /// Inferred: no full-size session has passed. This is the design's arithmetic on a
    /// machine with room: 9216 MiB of demand, 1 GiB cheap, so 8192 MiB displaced and a
    /// ceiling of 8192 MiB of swap.
    #[test]
    fn full_size_passes_with_swap_under_the_ceiling() {
        let s = session(5120, 4096);
        assert_eq!(decide(&machine(2048, 1024), &s), Ok(()));
        assert_eq!(decide(&machine(8192, 1024), &s), Ok(()));
        let over = decide(&machine(8193, 1024), &s).unwrap_err();
        assert_eq!(over.over_by(), Bytes(MIB));
    }

    #[test]
    fn this_machine_at_14_gib_of_swap_is_refused() {
        let got = decide(&machine(14030, 119), &session(5120, 4096)).unwrap_err();
        assert_eq!(got.displaced, Bytes((9216 - 119) * MIB));
        assert_eq!(got.swap_ceiling, Bytes((RAM - 9216 + 119) * MIB));
    }

    /// The CLI accepts sizes up to 2^64 - 2^20 bytes, so `budget + alloc` can pass `u64::MAX`.
    #[test]
    fn a_session_past_u64_max_is_refused() {
        let largest = Bytes(u64::MAX - MIB + 1);
        for alloc in [largest, Bytes(4096 * MIB)] {
            let s = Session {
                budget: largest,
                alloc,
            };
            let got = decide(&machine(2048, 1024), &s).unwrap_err();
            assert_eq!(got.demand, Bytes(u64::MAX));
            assert_eq!(got.over_by(), Bytes(u64::MAX - RAM * MIB));
        }
    }

    /// A session larger than RAM is refused even with no swap in use.
    #[test]
    fn displaced_beyond_ram_is_refused_with_and_without_swap() {
        let s = session(5120, 4096);
        let small = Machine {
            ram: Bytes(8192 * MIB),
            ..machine(0, 512)
        };
        let got = decide(&small, &s).unwrap_err();
        assert_eq!(got.swap_ceiling, Bytes(0));
        assert_eq!(got.over_by(), Bytes((8704 - 8192) * MIB));
        let swapped = Machine {
            swap_used: Bytes(1000 * MIB),
            ..small
        };
        let got = decide(&swapped, &s).unwrap_err();
        assert_eq!(got.over_by(), Bytes((8704 + 1000 - 8192) * MIB));
    }

    #[test]
    fn cheap_room_beyond_the_demand_displaces_nothing() {
        assert_eq!(decide(&machine(RAM, 20000), &session(5120, 4096)), Ok(()));
    }

    #[test]
    fn refusal_names_the_numbers_the_fix_and_the_override() {
        let m = machine(14030, 119);
        let s = session(5120, 4096);
        let short = decide(&m, &s).unwrap_err();
        let hogs = [Hog {
            pid: 42,
            name: "Hungry".into(),
            footprint: Bytes(3000 * MIB),
        }];
        let text = refusal(&m, &s, &short, &hogs);
        for needle in [
            "14030",
            "9216",
            "119",
            &mib(short.over_by()).to_string(),
            "Hungry",
            "reboot",
            SKIP_FLAG,
        ] {
            assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
        }
    }

    #[test]
    fn skip_turns_a_refusal_into_a_warning() {
        let (m, s) = (machine(14030, 119), session(5120, 4096));
        assert!(check_machine(&m, &s, false).is_err());
        assert!(check_machine(&m, &s, true).is_ok());
    }
}
