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


def run(command, **kwargs):
    return subprocess.run(command, check=True, capture_output=True, text=True, **kwargs)


def compile_kernel(compiler, mode, directory, source, symbol, array_count):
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
    # Each descriptor is followed by its logical origin, then the shared range.
    array_arg = [ctypes.POINTER(Vector), ctypes.c_int32]
    function.argtypes = array_arg * array_count + [ctypes.c_int32, ctypes.c_int32]
    function.restype = ctypes.c_float
    return loaded, function, {
        "compile_seconds": elapsed,
        "loops": module.count("scf.for "),
        "temporary_arrays": module.count("memref.alloc("),
        "sisal_calls": module.count("call @sisal_"),
    }


def ordered_sum(terms):
    total = 0.0
    for i, term in enumerate(terms):
        total = term if i == 0 else ctypes.c_float(total + term).value
    return total


def measure(functions, length, samples, inputs, reference):
    started = time.perf_counter()
    arrays = inputs(length)
    setup_seconds = time.perf_counter() - started
    array_arguments = []
    for values in arrays:
        vector = Vector(values, values, 0, length, 1)
        array_arguments.extend((ctypes.byref(vector), 1))
    arguments = (*array_arguments, 1, length)
    expected = struct.pack("f", reference(*arrays))
    for mode, function in functions.items():
        actual = function(*arguments)
        if struct.pack("f", actual) != expected:
            raise RuntimeError(f"{mode} disagrees with the ordered f32 reference at length {length}")
        for _ in range(3):
            function(*arguments)

    iterations = max(1, min(1000, 1_000_000 // length))
    times = {mode: [] for mode in functions}
    modes = list(functions)
    for sample in range(samples):
        # Alternate modes to reduce systematic thermal and scheduling bias.
        order = modes if sample % 2 == 0 else reversed(modes)
        for mode in order:
            function = functions[mode]
            started = time.perf_counter_ns()
            for _ in range(iterations):
                function(*arguments)
            times[mode].append((time.perf_counter_ns() - started) / iterations)
    results = {
        mode: {"median_ns": statistics.median(values), "samples_ns": values}
        for mode, values in times.items()
    }
    return {
        "length": length,
        "input_setup_seconds": setup_seconds,
        "iterations_per_sample": iterations,
        "execution": results,
        "baseline_over_fused": results["O0"]["median_ns"] / results["O1"]["median_ns"],
    }


def positive(value):
    number = int(value)
    if number <= 0 or number > 2**31 - 1:
        raise argparse.ArgumentTypeError("expected an integer between 1 and 2147483647")
    return number


def parse_arguments(description, variants):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--compiler", type=pathlib.Path, default=ROOT / "build/compiler/sisalc")
    parser.add_argument("--sizes", type=positive, nargs="+", default=[1024, 65536, 1048576])
    parser.add_argument("--samples", type=positive, default=11)
    if len(variants) > 1:
        parser.add_argument("--kernel", choices=variants, default=next(iter(variants)))
    else:
        parser.set_defaults(kernel=next(iter(variants)))
    args = parser.parse_args()
    if sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8:
        parser.error("this native benchmark requires 64-bit Linux")
    args.compiler = args.compiler.resolve()
    if not args.compiler.is_file():
        parser.error(f"build the compiler first: {args.compiler}")
    return args


def run_benchmark(description, variants, array_count, inputs, reference):
    """Compare two optimization levels for an ordered f32 reduction."""
    args = parse_arguments(description, variants)
    compiler = args.compiler
    filename, symbol = variants[args.kernel]
    source = ROOT / "examples" / filename
    try:
        with tempfile.TemporaryDirectory(prefix="sisal-bench-") as directory:
            kernels = {
                mode: compile_kernel(compiler, mode, pathlib.Path(directory), source, symbol, array_count)
                for mode in ["O0", "O1"]
            }
            functions = {mode: kernel[1] for mode, kernel in kernels.items()}
            measurements = [measure(functions, size, args.samples, inputs, reference) for size in args.sizes]
        report = {
            "kernel": args.kernel,
            "kernel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_commit": run(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip(),
            "working_tree_dirty": bool(run(["git", "status", "--porcelain"], cwd=ROOT).stdout),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "compiler_version": run([str(compiler), "--version"]).stdout.strip(),
            "compiler": str(compiler),
            "compiler_sha256": hashlib.sha256(compiler.read_bytes()).hexdigest(),
            "cpu_model": next((line.partition(":")[2].strip()
                               for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                               if line.startswith("model name")), None),
            "llvm_codegen_optimization": 3,
            "timing_scope": "Warmed host execution including ctypes call overhead; setup and compilation excluded",
            "correctness": "Bitwise agreement with an ordered f32 reference for each input size",
            "compilation": {mode: kernel[2] for mode, kernel in kernels.items()},
            "measurements": measurements,
        }
        print(json.dumps(report, indent=2))
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr, file=sys.stderr)
        sys.exit(1)
