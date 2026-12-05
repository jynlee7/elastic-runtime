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

subcommands! {
    Bench => bench,
    Load => load,
    Stats => stats,
    Monitor => monitor,
    WatchLaunches => watch_launches,
    Run => run,
}
