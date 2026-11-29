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
        Err(err) => {
            eprintln!("elastic: {err}");
            ExitCode::FAILURE
        }
    }
}
