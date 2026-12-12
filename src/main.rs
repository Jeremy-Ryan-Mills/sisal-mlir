mod ast;
mod check;
mod diagnostic;
mod ir;
mod mlir;

use diagnostic::Diagnostic;
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
    process::ExitCode,
};

lalrpop_util::lalrpop_mod!(grammar);

const USAGE: &str = "usage: sisalc <--check|--emit-mlir> <source.sis|->";

fn run() -> Result<(), String> {
    let mut args = env::args_os().skip(1);
    let mode = args.next();
    if mode.as_deref() == Some("--help".as_ref()) && args.len() == 0 {
        println!("{USAGE}");
        return Ok(());
    }
    let mode = mode.as_deref().and_then(|s| s.to_str());
    if !matches!(mode, Some("--check" | "--emit-mlir")) || args.len() != 1 {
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
    let functions = check::program(&program).map_err(|error| error.render(path, &source))?;
    if mode == Some("--emit-mlir") {
        let module = mlir::emit(&functions, path, &source);
        io::stdout()
            .lock()
            .write_all(module.as_bytes())
            .map_err(|e| format!("standard output: {e}"))?;
    }
    Ok(())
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
