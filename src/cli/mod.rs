//! Subcommand registry.
//!
//! To add a subcommand `foo-bar`, create `src/cli/foo_bar.rs` with `pub struct Args`
//! (a `clap::Args`) and `pub fn run(Args) -> Result<(), Box<dyn Error>>`, then add one
//! line `FooBar => foo_bar,` to the list below. The macro declares the module, the enum
//! variant and the dispatch arm together.

macro_rules! subcommands {
    ($($variant:ident => $module:ident,)*) => {
        $(mod $module;)*

        #[derive(clap::Subcommand)]
        pub enum Command {
            $($variant($module::Args),)*
        }

        impl Command {
            pub fn run(self) -> Result<(), Box<dyn std::error::Error>> {
                match self {
                    $(Self::$variant(args) => $module::run(args),)*
                }
            }
        }
    };
}

/// Stdout's reader went away, as in `elastic stats --watch 100 | head`. `main` exits 0 on it.
#[derive(Debug)]
pub struct ReaderGone;

impl std::fmt::Display for ReaderGone {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("stdout closed")
    }
}

impl std::error::Error for ReaderGone {}

/// Write `text` and a newline to stdout. A closed reader is [`ReaderGone`], so a loop that
/// prints stops at its `?`.
fn println(text: impl std::fmt::Display) -> Result<(), Box<dyn std::error::Error>> {
    print(format_args!("{text}\n"))
}

/// Write `text` to stdout, as [`println`] does without the newline.
fn print(text: impl std::fmt::Display) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::{ErrorKind, Write};
    match write!(std::io::stdout(), "{text}") {
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Err(ReaderGone.into()),
        other => Ok(other?),
    }
}

/// Open the model at `path` under `budget`, with an error that names the path.
fn open_model(
    path: &std::path::Path,
    budget: elastic::stats::Bytes,
) -> Result<elastic::loader::Loader, String> {
    use elastic::{
        gguf::GgufError,
        loader::{Budget, LoadError, Loader, policy::Lru},
    };
    // SAFETY: model files are immutable inputs; the README tells users to replace one by rename,
    // never in place, while it is loaded.
    unsafe { Loader::open(path, Budget(budget), Box::new(Lru::new())) }.map_err(|err| {
        let path = path.display();
        match err {
            // After the path, an io error reads best without the "io error" prefix.
            LoadError::Io(err) | LoadError::Format(GgufError::Io(err)) => {
                format!("open {path}: {err}")
            }
            err => format!("open {path}: {err}"),
        }
    })
}

/// A size given in MiB on the command line, in bytes. Refuses one that does not fit in a `u64`.
fn mib(text: &str) -> Result<elastic::stats::Bytes, String> {
    let mib: u64 = text.parse().map_err(|e| format!("{e}"))?;
    mib.checked_mul(1024 * 1024)
        .map(elastic::stats::Bytes)
        .ok_or_else(|| format!("{mib} MiB does not fit in 64 bits of bytes"))
}

#[cfg(test)]
mod tests {
    use elastic::stats::Bytes;

    #[test]
    fn mib_takes_every_size_that_fits_in_bytes_and_refuses_the_next() {
        assert_eq!(super::mib("0"), Ok(Bytes(0)));
        // u64::MAX rounded down to a whole MiB.
        assert_eq!(
            super::mib("17592186044415"),
            Ok(Bytes(18_446_744_073_708_503_040))
        );
        assert_eq!(
            super::mib("17592186044416"),
            Err("17592186044416 MiB does not fit in 64 bits of bytes".into())
        );
    }
}

subcommands! {
    Bench => bench,
    Load => load,
    Stats => stats,
    Monitor => monitor,
    WatchLaunches => watch_launches,
    Run => run,
}
