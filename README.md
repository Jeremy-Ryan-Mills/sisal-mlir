# SISAL-MLIR

A proposed compiler for the numerical core of SISAL 1.2. The first question is whether an ordinary SISAL expression can become one efficient native kernel. A dot product makes a good experiment. Its iterations can compute products independently, the return clause tells us how to combine them, and we can check whether the compiler ever allocates an array of products. The original tutorial uses this same pattern inside matrix multiplication. [SISAL tutorial introduction](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/01.Introduction.html)

## First executable milestone

Compile a SISAL function named `dot_product` into a native CPU object. A small host test will pass two contiguous arrays and an integer and check the returned scalar. Each array argument carries its data pointer, logical lower bound, and length. SISAL uses `dot` as a loop-generator keyword, hence the function name. The initial subset needs type aliases, integer and real scalars, rank-one arrays, single-assignment bindings, indexing, an inclusive integer range, and `value of sum`. [SISAL loop generators](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/10.More.loops.html)

One acceptance case uses A indexed from 0 with values [99, 2, 3, 99] and B indexed from 1 with values [4, 5, 99]. For the range 1 through 2, the result must be 2 × 4 + 3 × 5 = **23**. This catches both an incorrect common array origin and a compiler that consumes the entire buffer. Also check a single iteration, an empty range, and an out-of-bounds access. Define the expected empty-sum result and bounds-error behavior against the language reference before implementing them. [Archived SISAL manuals](https://kestrel.nmt.edu/~raymond/software/sisal/)

## Compiler architecture

| Stage | Proposed responsibility |
| --- | --- |
| Front end | Parse into an AST with source locations. Resolve names and types, check single assignment, and distinguish independent iterations from loop-carried dependencies. Diagnose unsupported constructs at their source location. |
| SISAL MLIR dialect | Keep array origins and extents, the iteration domain, and the reduction visible until lowering can preserve them. Use upstream function and arithmetic operations for ordinary calls and scalar expressions. IF1 is a historical design reference. |
| Structured MLIR | Translate a logical index to an offset for each array. Where shapes and access patterns permit, express maps and reductions with Linalg on tensors. Use SCF for general loops and Affine where the bounds and indexing fit its restrictions. [Linalg](https://mlir.llvm.org/docs/Dialects/Linalg/) |
| CPU | Fuse producers with consumers while their iteration spaces are visible. Bufferize tensors to memrefs, lower loops through the LLVM dialect to LLVM IR, and emit a native object. Start single-threaded, then measure SIMD and multicore scheduling independently. [MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/) |
| GPU | Start with NVIDIA. Map tiled iterations to blocks and threads, choose a reduction strategy, outline kernels, then lower device code through NVVM. The host side owns transfers, launches, and synchronization. An AMD path could reuse the structured IR and target ROCDL. [MLIR GPU compilation](https://mlir.llvm.org/docs/Dialects/GPU/#gpu-compilation) |

Each product can be computed independently, but grouping floating-point additions differently can change the answer. Start with an ordered CPU sum and disable reassociation and multiply-add contraction. Treat faster reduction trees and fused multiply-add as opt-in experiments, with their rounding behavior recorded for each benchmark. [SISAL parallel loops and reduction order](https://kestrel.nmt.edu/~raymond/software/sisal/docs_patmiller/x213876.pdf#page=7)

After the dot product, try two consecutive array maps and inspect whether fusion removes the intermediate allocation. Then try row-wise softmax, where each row's maximum and sum feed the output calculation. SISAL represents matrices as arrays of arrays, and rows can have different bounds. Use a dense matrix path when the compiler can establish compatible shapes and storage. A custom accelerator can branch from structured MLIR once a device or simulator defines its operations, memory, and scheduling constraints. [SISAL array bounds and ragged arrays](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/12.Advanced.arrays.html)

## Proposed repository layout

Create each path with its first consumer. The proposed implementation is an out-of-tree C++/MLIR project using CMake and a pinned LLVM revision.

| Future path | Contents |
| --- | --- |
| `lib/Frontend/`, `lib/Dialect/Sisal/`, `lib/Conversion/` | Parsing and type checking, SISAL operations and verifiers, and lowering passes. |
| `tools/sisalc/` | Compiler driver with a way to inspect IR at each lowering boundary. |
| `test/` | Source diagnostics, focused IR checks with lit/FileCheck, and executable cases such as the offset dot product. |
| `bench/` | Workload definitions, baseline implementations, and a runner. Reuse correctness inputs where practical. |

## Benchmark plan

| Workload | Question | Comparisons on the same device |
| --- | --- | --- |
| Dot product | Does the compiler read each requested element once and eliminate the product array? Report latency and effective input GB/s. | Single-threaded optimized C++ loop, NumPy dot with BLAS threads recorded, JIT-compiled JAX. |
| Two elementwise maps | How much does eliminating one temporary save? Count allocations and compare fusion enabled and disabled. | Fused C++ loop, eager NumPy, JIT-compiled JAX. |
| Row-wise softmax | How do row width, tiling, and reduction order affect time and accuracy? Use the max-subtracted formula throughout. | NumPy and optimized C++ on CPU, JIT-compiled JAX and a Triton kernel on GPU. |

Use seeded inputs and match shapes, dtypes, accumulation precision, math settings, and thread counts where possible. Check results against an independent scalar reference before timing. Publish absolute and relative error tolerances with each workload. Sweep from cache-resident to memory-sized inputs and include odd lengths to exercise vector tails.

Report compilation time, warmed execution time with inputs resident, and end-to-end latency including required transfers. Synchronize GPU work before stopping the timer. Record warmup and sample counts, median and interquartile range, hardware, compiler and library versions, flags, and commit with raw samples under `bench/results/`. Keep those generated files local and attach the relevant results when reporting a performance change. [JAX benchmarking guide](https://docs.jax.dev/en/latest/benchmarking.html)
