# SISAL-MLIR

An experimental Rust compiler for a numerical subset of SISAL 1.2. Its first kernel, a dot product, lowers to one ordered CPU loop. Each iteration reads two elements and accumulates their product without allocating an intermediate array. The original tutorial uses this same pattern inside matrix multiplication. [SISAL tutorial introduction](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/01.Introduction.html)

## Using the front end

Build with stable Rust and Cargo. Run `cargo run --locked -- --check examples/dot_product.sis` to parse and type-check the example. Use `-` for standard input. Successful checks are silent. Errors include the source path, line, and column.

The current subset supports type aliases in declaration order, single-result functions, integer (i32) and real (f32) literals, rank-one array parameters, indexing, parentheses, and scalar `+`, `-`, and `*`. The range loop supports local bindings in definition order and a scalar sum. Names are ASCII, case-insensitive, and limited to 31 characters. Percent comments run to the end of the line. Function calls, general unary expressions, and other SISAL constructs are future work.

Run `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, and `cargo test --locked` before committing a compiler change.

### VS Code highlighting

The extension in `editors/vscode` recognizes `.sis` and `.sisal`. It highlights SISAL 1.2 syntax, including constructs beyond the compiler's current subset. To try it from the repository root, run `code --new-window --extensionDevelopmentPath="$PWD/editors/vscode" examples/dot_product.sis`.

Build and install the VSIX locally with Node.js 22 or newer.

```sh
cd editors/vscode
npx --yes @vscode/vsce@4.1.1 package --no-dependencies --skip-license
code --install-extension sisal-syntax-0.1.0.vsix
```

Run `npm ci && npm test` in the extension directory to check the grammar with VS Code’s TextMate tokenizer.

## CPU baseline

Run `cargo run --locked -- --emit-mlir examples/dot_product.sis` to emit a module for MLIR 18.1.3. The driver uses standard MLIR dialects directly. Each array parameter becomes a contiguous rank-one memref and a separate i32 logical lower bound. The native C wrapper takes a pointer to each memref descriptor followed by its origin. Scalar parameters and results pass by value. SISAL uses `dot` as a loop-generator keyword, hence the function name. The initial subset needs type aliases, integer and real scalars, rank-one arrays, single-assignment bindings, indexing, an inclusive integer range, and `value of sum`. [SISAL loop generators](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/10.More.loops.html)

One acceptance case uses A indexed from 0 with values [99, 2, 3, 99] and B indexed from 1 with values [4, 5, 99]. For the range 1 through 2, the result must be 2 × 4 + 3 × 5 = **23**. This catches both an incorrect common array origin and a compiler that consumes the entire buffer. An empty numeric sum returns zero. For a nonempty sum, the CPU baseline folds from the left in source order. Range endpoints widen to i64 before conversion to a half-open interval, so a range ending at the largest i32 remains valid. [SISAL 1.2 language reference, §7.4](https://kestrel.nmt.edu/~raymond/software/sisal/SisalManual.pdf#page=59)

Out-of-bounds array reads and i32 arithmetic overflow abort the native call. This is a subset restriction for the CPU baseline. Full SISAL supports typed error values. The host must provide valid descriptors for live contiguous buffers throughout the call.

### Running the native acceptance tests

On x86-64 Linux, put the LLVM/MLIR 18.1.3 tools `mlir-opt`, `mlir-translate`, and `llc` on `PATH` and run `tests/native/run.sh`. The runner compiles the SISAL example to a native object, links it to a Rust host, and checks results and expected runtime traps. On Ubuntu 24.04 the tools are in the `mlir-18-tools` and `llvm-18` packages under `/usr/lib/llvm-18/bin`. Cargo's front-end tests run independently of these tools.

## Compiler architecture and roadmap

| Stage | Proposed responsibility |
| --- | --- |
| Front end | Parse into an AST with source locations. Resolve names and types, check single assignment, and distinguish independent iterations from loop-carried dependencies. Diagnose unsupported constructs at their source location. |
| SISAL MLIR dialect | Keep array origins and extents, the iteration domain, and the reduction visible until lowering can preserve them. Use upstream function and arithmetic operations for ordinary calls and scalar expressions. IF1 is a historical design reference. |
| Structured MLIR | Translate a logical index to an offset for each array. Where shapes and access patterns permit, express maps and reductions with Linalg on tensors. Use SCF for general loops and Affine where the bounds and indexing fit its restrictions. [Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/) |
| CPU | Fuse producers with consumers while their iteration spaces are visible. Bufferize tensors to memrefs, lower loops through the LLVM dialect to LLVM IR, and emit a native object. Start single-threaded, then measure SIMD and multicore scheduling independently. [MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/) |
| GPU | Start with NVIDIA. Map tiled iterations to blocks and threads, choose a reduction strategy, outline kernels, then lower device code through NVVM. The host side owns transfers, launches, and synchronization. An AMD path could reuse the structured IR and target ROCDL. [MLIR GPU compilation](https://mlir.llvm.org/docs/Dialects/GPU/#gpu-compilation) |

Each product can be computed independently, but grouping floating-point additions differently can change the answer. Start with an ordered CPU sum and disable reassociation and multiply-add contraction. Treat faster reduction trees and fused multiply-add as opt-in experiments, with their rounding behavior recorded for each benchmark. [SISAL parallel loops and reduction order](https://kestrel.nmt.edu/~raymond/software/sisal/docs_patmiller/x213876.pdf#page=7)

After the dot product, try two consecutive array maps and inspect whether fusion removes the intermediate allocation. Then try row-wise softmax, where each row's maximum and sum feed the output calculation. SISAL represents matrices as arrays of arrays, and rows can have different bounds. Use a dense matrix path when the compiler can establish compatible shapes and storage. A custom accelerator can branch from structured MLIR once a device or simulator defines its operations, memory, and scheduling constraints. [SISAL array bounds and ragged arrays](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/12.Advanced.arrays.html)

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Rust driver, LALRPOP grammar, semantic analysis, typed operations, and textual MLIR emission. |
| `examples/` | Small SISAL programs accepted by the compiler. |
| `tests/` | Compiler behavior exercised through the command-line driver. |

Add backend passes and benchmarks alongside their first working examples. Generated files belong in Cargo's target directory or the local benchmark results directory.

## Benchmark plan

| Workload | Question | Comparisons on the same device |
| --- | --- | --- |
| Dot product | Does the compiler read each requested element once and eliminate the product array? Report latency and effective input GB/s. | Single-threaded optimized C++ loop, NumPy dot with BLAS threads recorded, JIT-compiled JAX. |
| Two elementwise maps | How much does eliminating one temporary save? Count allocations and compare fusion enabled and disabled. | Fused C++ loop, eager NumPy, JIT-compiled JAX. |
| Row-wise softmax | How do row width, tiling, and reduction order affect time and accuracy? Use the max-subtracted formula throughout. | NumPy and optimized C++ on CPU, JIT-compiled JAX and a Triton kernel on GPU. |

Use seeded inputs and match shapes, dtypes, accumulation precision, math settings, and thread counts where possible. Check results against an independent scalar reference before timing. Publish absolute and relative error tolerances with each workload. Sweep from cache-resident to memory-sized inputs and include odd lengths to exercise vector tails.

Report compilation time, warmed execution time with inputs resident, and end-to-end latency including required transfers. Synchronize GPU work before stopping the timer. Record warmup and sample counts, median and interquartile range, hardware, compiler and library versions, flags, and commit with raw samples under `bench/results/`. Keep those generated files local and attach the relevant results when reporting a performance change. [JAX benchmarking guide](https://docs.jax.dev/en/latest/benchmarking.html)
