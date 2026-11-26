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

subcommands! {
    Bench => bench,
    Load => load,
    Stats => stats,
    Monitor => monitor,
    WatchLaunches => watch_launches,
    Run => run,
}
