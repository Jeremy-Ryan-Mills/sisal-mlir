# SISAL-MLIR

SISAL-MLIR is an experimental C++ compiler for a numerical subset of SISAL 1.2. Its frontend builds the SISAL MLIR dialect in memory, then runs a native lowering pass for CPU execution. The [dot product](examples/dot_product.sis) compiles to a single loop that multiplies and sums array elements without allocating a temporary array. GPU code generation is a longer-term goal.

## Try it

Build with a C++17 compiler, CMake and LLVM/MLIR **18.1.3**. Ubuntu 24.04 provides `llvm-18-dev`, `libmlir-18-dev` and `mlir-18-tools`.

```sh
export PATH="/usr/lib/llvm-18/bin:$PATH"
cmake -S . -B build/compiler -DMLIR_DIR="$(llvm-config --prefix)/lib/cmake/mlir" -DCMAKE_BUILD_TYPE=Release
cmake --build build/compiler --parallel 2
build/compiler/sisalc --check examples/dot_product.sis
build/compiler/sisalc --emit-sisal examples/dot_product.sis
build/compiler/sisalc --emit-mlir examples/dot_product.sis
build/compiler/sisalc -O1 --emit-obj examples/squared_distance.sis > build/squared-distance.o
build/compiler/sisalc --emit-header examples/squared_distance.sis > build/squared-distance.h
cc -std=c11 -I build examples/squared_distance.c build/squared-distance.o -o build/squared-distance
build/squared-distance
```

The compiler supports `integer` (i32), `real` (f32), `boolean`, type aliases, rank-one arrays with explicit lower bounds, and inclusive loops. Out-of-bounds reads and integer overflow abort the native call. Scalar `if`/`elseif`/`else` expressions evaluate only the selected branch. [ReLU sum](examples/relu_sum.sis) demonstrates comparisons and conditional calls. Unary negation, boolean literals, comparisons, and boolean `~` are supported. Boolean arrays and `&`/`|` are not yet implemented.

Numeric loops support `returns value of sum`, `greatest` and `least` in source order. An empty sum returns zero. Empty real extrema use the [SISAL 1.2 identities](https://kestrel.nmt.edu/~raymond/software/sisal/SisalManual.pdf#page=59) of negative infinity for `greatest` and positive infinity for `least`. For i32 the subset uses `INT32_MIN` and `INT32_MAX`, respectively. Real extrema propagate NaNs and order −0.0 below +0.0.

The subset accepts `/` only between two `real` operands. It has the same precedence as `*` and groups left to right. The CPU backend maps [SISAL 1.2 §5.5](https://kestrel.nmt.edu/~raymond/software/sisal/SisalManual.pdf#page=27) division errors to a native abort for either sign of a zero divisor or an f32 quotient that overflows to infinity. Nonzero divisors with NaN or infinite inputs follow IEEE arithmetic.

The [squared-distance example](examples/squared_distance.sis) uses `let` and `returns array of` to build a temporary array of differences, then sums their squares in a second loop. Nonempty arrays inherit the range’s lower bound. Functions return scalars and accept scalar or array arguments. Calls support recursion; declare later functions with `forward function` headers after type aliases, following [SISAL’s declaration rules](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/14.Funcs.progs.html).

Use `sisalc -O1 --emit-mlir` to inline function calls and fuse eligible array producers into ordered real reductions. Squared distance becomes one loop with no temporary array. Fusion preserves checked source reads and floating-point order. The default `-O0` keeps the two-loop baseline.

The [ReLU array example](examples/relu_array_sum.sis) applies a conditional to each element before summing. At `-O1` the compiler fuses both loops while keeping any branch-local reads inside their guards.

## Development

Python 3 runs the CLI tests through CTest. The compiler and standalone `build/compiler/mlir/sisal-opt` share the dialect and lowering library. `--emit-llvm` prints verified LLVM IR. `--emit-obj` writes a position-independent object for the native 64-bit CPU to standard output. Both run in process. `--emit-header` generates C/C++ declarations for the object; numeric arrays use contiguous borrowed descriptors and a separate logical lower bound.

```sh
git ls-files '*.cpp' '*.h' '*.c' | xargs clang-format-18 --dry-run --Werror
ctest --test-dir build/compiler --output-on-failure
tests/native/run.sh
```

The native tests require x86-64 Linux and LLVM tools on `PATH`. They compile and execute the kernels and check runtime traps.

## CPU benchmarks

Compare materialized and fused kernels on 64-bit Linux after building the compiler.

```sh
python3 bench/squared_distance.py > build/squared-distance.json
python3 bench/squared_distance.py --kernel helpers > build/helpers.json
python3 bench/relu_sum.py > build/relu-sum.json
```

The [helper variant](examples/squared_distance_helpers.sis) measures the same squared distance written with function calls. The ReLU workload uses a deterministic mix of negative, zero and positive values. Both benchmarks check bitwise agreement with an ordered f32 reference before timing. The standard-library runner records compilation, input setup and warmed execution separately. Execution samples include Python-to-native call overhead. Use `--sizes` and `--samples` to change the input lengths and sample count.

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
