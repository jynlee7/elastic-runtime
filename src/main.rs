mod cli;

use clap::Parser;

#[derive(Parser)]
#[command(version, about = "Elastic local AI runtime")]
struct Elastic {
    #[command(subcommand)]
    command: cli::Command,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    Elastic::parse().command.run()
}
