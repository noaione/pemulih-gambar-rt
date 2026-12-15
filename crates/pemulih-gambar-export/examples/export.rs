//! The CLI's `export` command without the CUDA runtime, for parity checks:
//! `export export CHECKPOINT -o OUTPUT`.

use std::path::Path;

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let [_, command, checkpoint, flag, output] = args.as_slice() else {
        eprintln!("usage: export export CHECKPOINT -o OUTPUT");
        return std::process::ExitCode::FAILURE;
    };
    if command != "export" || flag != "-o" {
        eprintln!("usage: export export CHECKPOINT -o OUTPUT");
        return std::process::ExitCode::FAILURE;
    }
    match pemulih_gambar_export::export_model(Path::new(checkpoint), Path::new(output), None) {
        Ok(_) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            std::process::ExitCode::FAILURE
        }
    }
}
