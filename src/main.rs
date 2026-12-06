mod cli;

use std::process::ExitCode;

use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Elastic local AI runtime")]
struct Elastic {
    #[command(subcommand)]
    command: cli::Command,
}

fn main() -> ExitCode {
    match Elastic::parse().command.run() {
        Ok(()) => ExitCode::SUCCESS,
        // The reader of stdout went away (`| head`); it wanted no more output.
        Err(err) if err.is::<cli::ReaderGone>() => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("elastic: {err}");
            ExitCode::FAILURE
        }
    }
}
