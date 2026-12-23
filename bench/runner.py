"""Compile, check, and time native SISAL kernels over contiguous f32 vectors."""

import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from functools import partial

ROOT = pathlib.Path(__file__).resolve().parents[1]
FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)


class Vector(ctypes.Structure):
    _fields_ = [
        ("allocated", FLOAT_POINTER),
        ("aligned", FLOAT_POINTER),
        ("offset", ctypes.c_int64),
        ("length", ctypes.c_int64),
        ("stride", ctypes.c_int64),
    ]


class VectorResult(ctypes.Structure):
    _fields_ = [("array", Vector), ("origin", ctypes.c_int32)]


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)


def vector_arguments(array_count, scalar_count=0):
    """Pass each vector with its origin, then the real parameters and range."""
    return ([ctypes.POINTER(Vector), ctypes.c_int32] * array_count
            + [ctypes.c_float] * scalar_count + [ctypes.c_int32, ctypes.c_int32])


def prepare_vectors(functions, arrays, arguments, scalars=()):
    """Validate both native vector results and release every owned allocation."""
    length = len(arrays[0])
    result = VectorResult()
    # Native map signatures place real parameters before the two bounds.
    native_args = (ctypes.byref(result), *arguments[:-2], *scalars, *arguments[-2:])
    # Match sisal_release_f32 in the generated C header.
    release = ctypes.CDLL(None).free
    release.argtypes = [ctypes.c_void_p]
    release.restype = None

    def execute(function, *, capture=False):
        function(*native_args)
        try:
            if capture:
                output = result.array
                if (result.origin, output.length, output.offset, output.stride) != (1, length, 0, 1):
                    raise RuntimeError(f"invalid vector result bounds or layout at length {length}")
                if not output.allocated or not output.aligned:
                    raise RuntimeError(f"missing vector result storage at length {length}")
                return ctypes.string_at(output.aligned, ctypes.sizeof(arrays[0]))
        finally:
            release(result.array.allocated)

    calls = {}
    for mode, function in functions.items():
        function.argtypes = [ctypes.POINTER(VectorResult), *vector_arguments(len(arrays), len(scalars))]
        function.restype = None
        calls[mode] = partial(execute, function)
    baseline = calls["O0"](capture=True)
    if calls["O1"](capture=True) != baseline:
        raise RuntimeError(f"vector results differ between O0 and O1 at length {length}")
    return calls, baseline


def compile_kernel(compiler, mode, directory, source, symbol):
    object_path = directory / f"{mode}.o"
    library = directory / f"{mode}.so"
    started = time.perf_counter()
    with object_path.open("wb") as output:
        subprocess.run(
            [str(compiler), f"-{mode}", "--emit-obj",
             str(source)],
            stdout=output, stderr=subprocess.PIPE, check=True, text=True,
        )
    run([os.environ.get("CXX", "c++"), "-shared", str(object_path), "-lm", "-o", str(library)])
    elapsed = time.perf_counter() - started
    # Collect structural metrics outside the timed native compilation.
    module = run([str(compiler), f"-{mode}", "--emit-mlir",
                  str(source)]).stdout
    # Keep each library alive for the lifetime of its callable.
    loaded = ctypes.CDLL(str(library))
    function = getattr(loaded, "_mlir_ciface_sisal_" + symbol)
    return loaded, function, {
        "compile_seconds": elapsed,
        "loops": module.count("scf.for "),
        "allocated_arrays": module.count("memref.alloc("),
        "temporary_arrays": module.count("memref.dealloc "),
        "sisal_calls": module.count("call @sisal_"),
    }


def ordered_sum(terms):
    total = 0.0
    for i, term in enumerate(terms):
        total = term if i == 0 else ctypes.c_float(total + term).value
    return total


def iterations_per_sample(length):
    return max(1, min(1000, 1_000_000 // length))


def timing(samples):
    return {"median_ns": statistics.median(samples), "samples_ns": samples}


def measure(functions, length, samples, inputs, prepare):
    started = time.perf_counter()
    arrays = inputs(length)
    setup_seconds = time.perf_counter() - started
    array_arguments = []
    for values in arrays:
        if len(values) != length:
            raise RuntimeError(f"input length {len(values)} does not match requested length {length}")
        vector = Vector(values, values, 0, length, 1)
        array_arguments.extend((ctypes.byref(vector), 1))
    arguments = (*array_arguments, 1, length)
    calls, validation = prepare(functions, arrays, arguments)
    for call in calls.values():
        for _ in range(3):
            call()

    iterations = iterations_per_sample(length)
    times = {mode: [] for mode in calls}
    modes = list(calls)
    for sample in range(samples):
        # Alternate modes to reduce systematic thermal and scheduling bias.
        order = modes if sample % 2 == 0 else reversed(modes)
        for mode in order:
            call = calls[mode]
            started = time.perf_counter_ns()
            for _ in range(iterations):
                call()
            times[mode].append((time.perf_counter_ns() - started) / iterations)
    results = {mode: timing(values) for mode, values in times.items()}
    return {
        "length": length,
        "input_setup_seconds": setup_seconds,
        "iterations_per_sample": iterations,
        **validation,
        "execution": results,
        "baseline_over_fused": results["O0"]["median_ns"] / results["O1"]["median_ns"],
    }


def positive(value):
    number = int(value)
    if number <= 0 or number > 2**31 - 1:
        raise argparse.ArgumentTypeError("expected an integer between 1 and 2147483647")
    return number


def parse_arguments(description, variants, *, vulkan=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--compiler", type=pathlib.Path, default=ROOT / "build/compiler/sisalc")
    parser.add_argument("--sizes", type=positive, nargs="+", default=[1024, 65536, 1048576])
    parser.add_argument("--samples", type=positive, default=11)
    if vulkan:
        parser.add_argument("--device", type=int, default=0, help="Vulkan physical device index")
    if len(variants) > 1:
        parser.add_argument("--kernel", choices=variants, default=next(iter(variants)))
    else:
        parser.set_defaults(kernel=next(iter(variants)))
    args = parser.parse_args()
    if sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8:
        parser.error("this benchmark requires 64-bit Linux")
    if vulkan and not 0 <= args.device < 2**32:
        parser.error("--device must be a non-negative 32-bit index")
    args.compiler = args.compiler.resolve()
    if not args.compiler.is_file():
        parser.error(f"build the compiler first: {args.compiler}")
    return args


def report_metadata(args, source):
    return {
        "kernel": args.kernel,
        "kernel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_commit": run(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip(),
        "working_tree_dirty": bool(run(["git", "status", "--porcelain"], cwd=ROOT).stdout),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "compiler_version": run([str(args.compiler), "--version"]).stdout.strip(),
        "compiler": str(args.compiler),
        "compiler_sha256": hashlib.sha256(args.compiler.read_bytes()).hexdigest(),
        "cpu_model": next((line.partition(":")[2].strip()
                           for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                           if line.startswith("model name")), None),
    }


def run_benchmark(args, kernel, inputs, prepare, *, timing_scope, correctness):
    """Prepare validates each size and returns zero-argument calls and any error metrics."""
    compiler = args.compiler
    filename, symbol = kernel
    source = ROOT / "examples" / filename
    try:
        with tempfile.TemporaryDirectory(prefix="sisal-bench-") as directory:
            kernels = {
                mode: compile_kernel(compiler, mode, pathlib.Path(directory), source, symbol)
                for mode in ["O0", "O1"]
            }
            functions = {mode: kernel[1] for mode, kernel in kernels.items()}
            measurements = [measure(functions, size, args.samples, inputs, prepare) for size in args.sizes]
        report = {
            **report_metadata(args, source),
            "llvm_codegen_optimization": 3,
            "timing_scope": timing_scope,
            "correctness": correctness,
            "compilation": {mode: kernel[2] for mode, kernel in kernels.items()},
            "measurements": measurements,
        }
        print(json.dumps(report, indent=2))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr, file=sys.stderr)
        sys.exit(1)


def run_reduction_benchmark(description, variants, inputs, reference):
    def prepare(functions, arrays, arguments):
        expected = struct.pack("f", reference(*arrays))
        calls = {}
        for mode, function in functions.items():
            function.argtypes = vector_arguments(len(arrays))
            function.restype = ctypes.c_float
            call = partial(function, *arguments)
            if struct.pack("f", call()) != expected:
                raise RuntimeError(
                    f"{mode} disagrees with the ordered f32 reference at length {len(arrays[0])}"
                )
            calls[mode] = call
        return calls, {}

    args = parse_arguments(description, variants)
    run_benchmark(
        args, variants[args.kernel], inputs, prepare,
        timing_scope="Warmed host execution including ctypes call overhead, excluding setup and compilation",
        correctness="Bitwise agreement with an ordered f32 reference for each input size",
    )
