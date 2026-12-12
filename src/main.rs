mod audio;
mod cli;
mod engine;
mod ui;
mod wav;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    if let Err(err) = cli::execute() {
        eprintln!("Error: {:#}", err);
        std::process::exit(1);
    }
}
