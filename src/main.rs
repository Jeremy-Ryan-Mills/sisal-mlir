mod ast;
mod check;
mod diagnostic;

use diagnostic::Diagnostic;
use std::{env, fs, io, path::Path, process::ExitCode};

lalrpop_util::lalrpop_mod!(grammar);

const USAGE: &str = "usage: sisalc --check <source.sis|->";

fn run() -> Result<(), String> {
    let mut args = env::args_os().skip(1);
    let mode = args.next();
    if mode.as_deref() == Some("--help".as_ref()) && args.len() == 0 {
        println!("{USAGE}");
        return Ok(());
    }
    if mode.as_deref() != Some("--check".as_ref()) || args.len() != 1 {
        return Err(USAGE.into());
    }
    let file = args.next().expect("one source path");
    let path = Path::new(&file);
    let source = if path == Path::new("-") {
        io::read_to_string(io::stdin().lock())
    } else {
        fs::read_to_string(path)
    }
    .map_err(|e| format!("{}: {e}", path.display()))?;
    // ASCII case folding preserves byte offsets into the original source.
    let folded = source.to_ascii_lowercase();
    let program = grammar::ProgramParser::new()
        .parse(&folded)
        .map_err(|error| Diagnostic::from_parse(error, &source).render(path, &source))?;
    check::program(&program).map_err(|error| error.render(path, &source))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
