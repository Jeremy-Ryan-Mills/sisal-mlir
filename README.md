# SISAL-MLIR

SISAL-MLIR is an experimental C++ compiler for a numerical subset of SISAL 1.2. Its frontend builds the SISAL MLIR dialect in memory. It can produce native CPU objects and standalone GPU kernels for independent array maps. The [dot product](examples/dot_product.sis) compiles to a single CPU loop that multiplies and sums array elements without allocating a temporary array.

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

Unary `exp(x)` (natural exponential) and `sqrt(x)` (square root) are project extensions for `real` values. Visible user definitions and forward declarations take precedence. SISAL 1.2’s two-argument `exp(x, y)` for exponentiation is outside this subset. The extensions lower to MLIR math operations and LLVM f32 intrinsics. Negative square roots yield NaN, and exponentials can overflow to infinity or underflow to zero. Link native objects that use math functions with `-lm` on Linux.

The [squared-distance example](examples/squared_distance.sis) uses `let` and `returns array of` to build a temporary array of differences, then sums their squares in a second loop. A nonempty array inherits the range’s lower bound. An empty range produces an array with origin 1. Functions accept scalar or array arguments and return one scalar or numeric vector. Conditional expressions still require scalar branches. Calls support recursion. Declare later functions with `forward function` headers after type aliases, following [SISAL’s declaration rules](https://kestrel.nmt.edu/~raymond/software/sisal/tutorial/14.Funcs.progs.html).

Use `sisalc -O1 --emit-mlir` to inline function calls and fuse eligible array producers into ordered real sums and into `greatest` or `least` for both numeric types. Squared distance becomes one loop with no temporary array. Fusion preserves checked source reads and floating-point order. Integer sums keep their producer separate because overflow could otherwise mask a later producer error. The default `-O0` keeps the two-loop baseline.

The [ReLU array example](examples/relu_array_sum.sis) applies a conditional to each element before summing. At `-O1` the compiler fuses both loops while keeping any branch-local reads inside their guards.

Consecutive array maps can also fuse. [Scale, bias and ReLU](examples/scale_bias_relu.sis) produces one loop and allocates only its result at `-O1`. The maps must use the same range, and the second must read the first at the current index without any additional trapping work. An intermediate used elsewhere stays materialized. Run `sisal-opt --fuse-sisal-array-maps` to apply this pass independently.

At `-O1`, a direct read of an array produced over the same range and origin needs no bounds check. For unconditional reads at the loop index, the compiler can check all input ranges before iterating when no other operation can trap. It reports the first failing index and breaks ties in source order. Guarded or indirect reads retain their checks. The standalone pass accepts `sisal-opt --lower-sisal-to-scf=hoist-bounds`.

The [vector softmax example](examples/softmax.sis) subtracts the maximum before exponentiating so large finite inputs cannot overflow the exponential. At `-O1` the shift and exponential share a loop. The sum and final division reuse the same weights. An empty range returns an empty vector. With a finite maximum, negative infinities receive zero weight. A NaN, a positive infinity or an all-negative-infinity range yields NaN probabilities.

## Portable parallel maps

Use `--parallel` to expose independent array iterations as MLIR `scf.parallel`. It works at either optimization level. At `-O1`, fusion runs first, so scale, bias and ReLU share one parallel loop.

```sh
build/compiler/sisalc -O1 --parallel --emit-mlir examples/scale_bias_relu.sis
build/compiler/sisalc --emit-sisal examples/relu.sis | build/compiler/mlir/sisal-opt --lower-sisal-to-scf=parallel
```

Each iteration writes one distinct position in a fresh result. The compiler proves direct reads safe or checks their ranges before the loop. Maps with guarded or indirect reads, checked arithmetic or other unproven effects keep `scf.for`. Reductions always run in source order.

The native CPU backend lowers these parallel loops to serial control flow for `--emit-llvm` and `--emit-obj`. The flag exposes parallelism for downstream MLIR passes. It does not launch threads or require an accelerator runtime.

To inspect the host and device portions of a mapped loop, use the mapping and outlining passes in the pinned toolchain. This command stops at `gpu.launch_func` and `gpu.func`.

```sh
build/compiler/sisalc -O1 --parallel --emit-mlir examples/scale_bias_relu.sis | \
  mlir-opt --gpu-map-parallel-loops --convert-parallel-loops-to-gpu --gpu-kernel-outlining
```

### Standalone GPU kernels

`--emit-gpu` produces a device-only MLIR `gpu.module` with one kernel. The file must define one function taking one or more real arrays, optional real scalars and two final integer parameters for the inclusive range. Its result must be a single real array map after optimization. Use `-O1` to fuse eligible maps first.

Reads must use the loop index. Scalar `if` and `elseif` arms can contain nontrapping arithmetic, as in [Leaky ReLU](examples/leaky_relu.sis). The first matching arm determines the result, following [SISAL 1.2 §7.1](https://kestrel.nmt.edu/~raymond/software/sisal/SisalManual.pdf#page=50). Load the element before the conditional. Reductions, checked arithmetic and guarded reads are diagnosed at the source.

```sh
build/compiler/sisalc -O1 --emit-gpu examples/scale_bias_relu.sis | mlir-opt --verify-each
```

The host must validate the requested range against each input and supply contiguous slices starting at the logical lower bound. Pass the slices in declaration order, a separate output buffer, then a buffer of 32-bit words containing the element count followed by the raw f32 bits of each scalar in declaration order. The output inherits the lower bound. For zero elements, skip the launch and use origin 1.

Dispatch `ceil(count / 128)` workgroups of 128 threads along x with y and z set to one. The kernel guards the last partial group. The count must fit a 32-bit unsigned integer and the buffers and dispatch must fit the selected device.

Use `--emit-spirv` to compile the same kernel into a Vulkan 1.1 compute shader. Its entry point is `sisal_<function>`, with storage buffers in descriptor set 0 at consecutive bindings starting at 0 in the order above. The compiler preserves source locations and marks multiply, add and subtract with `NoContraction`. Device handling of subnormal values and rounding of `exp` and `sqrt` can differ from the CPU.

```sh
build/compiler/sisalc -O1 --emit-spirv examples/scale_bias_relu.sis > build/scale-bias-relu.spv
spirv-val --target-env vulkan1.1 build/scale-bias-relu.spv
tests/gpu/spirv.sh
```

Shader validation uses `spirv-val` and `spirv-dis` from `spirv-tools`. Compilation and validation work without a GPU.

### Optional Vulkan execution

The [Vulkan map runner](runtime/vulkan/Map.h) is a separate C++17 build. On Ubuntu 24.04 install `libvulkan-dev`, `spirv-tools` and a Vulkan 1.1 driver. After building the compiler, run the following to compile and execute ReLU, Leaky ReLU, scale/bias/ReLU and [SAXPY](examples/saxpy.sis) on Vulkan device 0.

```sh
tests/gpu/vulkan.sh
```

The test prints the device name. CI uses Mesa's software Vulkan driver from `mesa-vulkan-drivers`. To select it locally, set `VK_DRIVER_FILES` to the path of its `lvp_icd*.json` file.

Construct `sisal::vulkan::Map` with a trusted compiler-generated shader, its matching entry point and argument counts, the slice length and an optional device index. `run` checks input lengths and argument counts, uploads inputs and parameters, dispatches the shader and copies the result back before returning. A map reuses its pipeline and device buffers across calls. The caller selects the logical slices and retains their lower bound.

To reuse inputs on the device, call `upload(inputs, scalars)` once, `dispatch()` as often as needed and `download(output)` when the result is needed on the host. Each call is synchronous. Dispatch reads the uploaded snapshot every time and overwrites the result. A successful upload invalidates any previous result. A rejected argument leaves the previous state intact. Dispatch before upload and download before computation throw `std::logic_error`. Both `run` and `timeDispatchNs` leave their inputs and result available on the device.

For a chain of equal-length maps, pass a nonempty vector of kernels. The preceding result supplies the first array of each subsequent kernel. Supply all remaining arrays and all scalars in kernel order. For example, the following applies SAXPY and then scale, bias and ReLU.

```cpp
using namespace sisal::vulkan;
Kernel saxpy{"saxpy.spv", "sisal_saxpy", 2, 1};
Kernel activation{"scale_bias_relu.spv", "sisal_scale_bias_relu", 1, 2};
Map chain({saxpy, activation}, 3);
std::vector<float> output;
chain.run({{-2, 4, 3}, {1, 2, -4}}, {0.5F, -2, 1}, output);
// output contains 1, 0, 6.
```

One submission runs the entire chain. Intermediate vectors alternate between two device buffers. Only the final result is copied back. The timestamp interval includes all kernels and the barriers between them.

To share a logical device and compute queue, create `Device device(0)` and pass it as the first argument to each map, as in `Map first(device, {saxpy}, 3)` and `Map second(device, {activation}, 3)`. Each map keeps the device alive and has independent buffers. Serialize construction, calls and destruction on that device.

Staging buffers require host-visible, coherent memory. The runner prefers host-cached memory for the result because the CPU reads it after every dispatch. If the device offers no compatible cached type, the first compatible coherent type is used.

## Array results from C and C++

The generated header passes a writable result pointer first for functions such as [vector ReLU](examples/relu.sis). Inputs remain borrowed for the duration of the call. Each result owns contiguous storage and carries its logical lower bound separately. Returning an input copies its storage and preserves its origin. Pass `&result.array` and `result.origin` to reuse the vector in another call.

```c
float values[] = {-1.0f, 2.0f, 3.0f};
sisal_array_f32 input = {values, values, 0, 3, 1};
sisal_result_f32 result;
_mlir_ciface_sisal_relu_vector(&result, &input, -1, -1, 1);
// result.origin is -1 and result.array.aligned[0] is 0.0f.
sisal_release_f32(&result);
```

Release every result exactly once, including empty results. Use `sisal_release_i32` for an integer vector. Copying the C structure shares the same allocation.

The native C wrappers reject null descriptor or result pointers. A borrowed vector must have offset zero, stride one and a nonnegative length whose byte count fits in a signed 64-bit index. For nonempty vectors, supply both storage pointers and align the first element to four bytes. The two pointers may differ. An empty vector may use null storage. The caller remains responsible for providing live storage of the declared size.

## Development

Python 3 runs the CLI tests through CTest. The compiler and standalone `build/compiler/mlir/sisal-opt` share the dialect and lowering library. `--emit-llvm` prints verified LLVM IR. `--emit-obj` writes a position-independent object for the native 64-bit CPU to standard output. Both run in process. `--emit-header` generates C/C++ declarations for the object; numeric arrays use contiguous borrowed descriptors and a separate logical lower bound.

```sh
git ls-files '*.cpp' '*.h' '*.c' | xargs clang-format-18 --dry-run --Werror
ctest --test-dir build/compiler --output-on-failure
tests/native/run.sh
```

The native tests require x86-64 Linux and LLVM tools on `PATH`. They compile and execute the kernels and check runtime traps. Native failures report the SISAL source path, line, column and reason to stderr before aborting. Array bounds errors include the logical index and inclusive range. An upper bound below the lower bound denotes an empty range. Diagnostics use the POSIX `dprintf` function from libc.

## CPU benchmarks

Compare materialized and fused kernels on 64-bit Linux after building the compiler.

```sh
python3 bench/squared_distance.py > build/squared-distance.json
python3 bench/squared_distance.py --kernel helpers > build/helpers.json
python3 bench/relu_sum.py > build/relu-sum.json
python3 bench/softmax.py > build/softmax.json
python3 bench/maps.py --kernel relu_vector > build/relu-vector.json
python3 bench/maps.py --kernel leaky_relu > build/leaky-relu.json
python3 bench/maps.py --kernel scale_bias_relu > build/scale-bias-relu.json
python3 bench/maps.py --kernel saxpy > build/saxpy.json
python3 bench/maps.py --kernel saxpy_leaky_relu > build/saxpy-leaky-relu.json
```

The standard-library runner records compilation, input setup and warmed execution separately. Each mode gets three warmup calls. The runner alternates mode order across 11 samples and reports medians for lengths 1,024, 65,536 and 1,048,576 by default. Use `--sizes` and `--samples` to change these settings. Execution includes Python-to-native call overhead and, for softmax, allocating and releasing each output. The MLIR counts distinguish all allocations from temporaries released inside the kernel.

The [helper variant](examples/squared_distance_helpers.sis) measures the same squared distance written with function calls. The ReLU workload uses a deterministic mix of negative, zero and positive values. Both workloads require bitwise agreement with an ordered f32 reference before timing.

The vector map benchmarks validate every element against a separately rounded f32 reference and require bitwise agreement between modes. Each measurement includes the input and output SHA-256 hashes and the scalar parameters. Timings include allocation and release of the returned vector. The `baseline_over_fused` field compares `-O0` with `-O1` even for single maps with no fusion opportunity.

Softmax uses deterministic logits near 1,000. It requires bitwise agreement between modes and checks every probability against an ordered f32 reference with a relative tolerance of `2e-6` for math library rounding. The report also gives the maximum absolute error against an f64 reference and the absolute deviation of the probability sum from one. Ordered f32 summation can accumulate rounding error on long vectors.

## Vulkan benchmarks

After building the compiler, build the optional runner and use the same map workloads as the CPU benchmarks.

```sh
tests/gpu/vulkan.sh
python3 tests/gpu/benchmarks.py
python3 bench/vulkan.py --kernel relu_vector > build/vulkan-relu.json
python3 bench/vulkan.py --kernel leaky_relu > build/vulkan-leaky-relu.json
python3 bench/vulkan.py --kernel scale_bias_relu > build/vulkan-scale-bias-relu.json
python3 bench/vulkan.py --kernel saxpy > build/vulkan-saxpy.json
python3 bench/vulkan.py --kernel saxpy_leaky_relu > build/vulkan-saxpy-leaky-relu.json
```

Use `--device` to select a Vulkan physical device by index (default 0). The report identifies the device name, type, driver and timestamp resolution. Check the type before interpreting results. Mesa llvmpipe reports `Cpu`. The benchmark requires a compute queue with timestamp support.

The runner compiles each shader once with `-O1 --emit-spirv`, validates it and checks every execution path bitwise against the CPU benchmark's f32 reference. For each size, compare `input_sha256`, `scalars` and `output_sha256` across reports. The sizes, three warmups per path, iterations per sample and 11 alternating samples follow the CPU protocol. Each sample is the mean time per call in nanoseconds.

- `round_trip` measures a synchronous `Map::run` call with the host's steady clock, including staging copies, transfers, queue submission, dispatch, wait and readback.
- `dispatch` uses Vulkan timestamps around the compute dispatch in a separate call. Inputs are already on the device at the first timestamp. The second timestamp precedes readback.
- `resident` measures a synchronous `Map::dispatch` call with the host's steady clock. This includes submission and waiting for completion. Inputs and results stay on the device throughout each timed sample.

The [SAXPY then Leaky ReLU](examples/saxpy_leaky_relu.sis) workload computes `z = 0.75 * x + y` and multiplies negative elements of `z` by 0.125. The three timings above use a single fused shader. The same run also measures two separate shaders on the same logical device and queue.

- `chain_round_trip`, `chain_dispatch` and `chain_resident` use the corresponding timing scopes for one submission with two dispatches. The intermediate stays on the device. The device interval includes the barrier between dispatches.
- `staged_round_trip` measures two synchronous `run` calls, including reading the intermediate into a reusable host vector and uploading it again. Compare this with `chain_round_trip` to measure the cost of the extra submission, wait and transfers together.

The `compilation.stages` entries identify both separate shaders in execution order. All seven paths use the same input vectors, scalars and reference output.

All paths reuse the pipeline, buffers and output vector. Compilation, device setup, validation and Python process overhead are outside the timings. CPU map timings include the native call from Python and result allocation and release. Compare the full round trip when the caller needs results in host memory.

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
