# SISAL-MLIR

SISAL-MLIR is an experimental Rust compiler for a numerical subset of SISAL 1.2. It emits MLIR for CPU execution. The [dot product](examples/dot_product.sis) compiles to a single loop that multiplies and sums array elements without allocating a temporary array. GPU code generation is a longer-term goal.

## Try it

Use stable Rust and Cargo to type-check the example and print its MLIR.

```sh
cargo run --locked -- --check examples/dot_product.sis
cargo run --locked -- --emit-mlir examples/dot_product.sis
```

The compiler supports `integer` (i32), `real` (f32), type aliases, rank-one arrays with explicit lower bounds, and inclusive loops with `value of sum`. The CPU backend sums in source order. Out-of-bounds reads and integer overflow abort the native call.

The [squared-distance example](examples/squared_distance.sis) uses `let` and `returns array of` to build a temporary array of differences, then sums their squares in a second loop. Nonempty arrays inherit the range’s lower bound. Functions currently return scalars.

## Development

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

On x86-64 Linux, run `tests/native/run.sh` with LLVM/MLIR **18.1.3** tools `mlir-opt`, `mlir-translate`, and `llc` on `PATH` to compile and run the native kernels. For benchmarks, check the results and report compilation, data transfer, and warmed execution times separately.

## VS Code

The [syntax highlighter](editors/vscode) recognizes `.sis` and `.sisal`. Try it from the repository root.

```sh
code --new-window --extensionDevelopmentPath="$PWD/editors/vscode" examples/dot_product.sis
```

Package and install the extension locally with Node.js 22 or newer.

```sh
cd editors/vscode
npx --yes @vscode/vsce@4.1.1 package --no-dependencies --skip-license
code --install-extension sisal-syntax-0.1.0.vsix
```
