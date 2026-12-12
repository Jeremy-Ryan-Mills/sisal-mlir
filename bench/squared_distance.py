"""Compare SISAL's materialized and fused squared-distance kernels on host arrays."""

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


def compile_kernel(compiler, mode, directory):
    module = directory / f"{mode}.mlir"
    lowered = directory / f"{mode}-llvm.mlir"
    llvm = directory / f"{mode}.ll"
    obj = directory / f"{mode}.o"
    library = directory / f"{mode}.so"
    started = time.perf_counter()
    result = run([str(compiler), f"-{mode}", "--emit-mlir",
                  str(ROOT / "examples/squared_distance.sis")])
    module.write_text(result.stdout)
    run(["mlir-opt", str(module), "--convert-scf-to-cf", "--convert-arith-to-llvm",
         "--finalize-memref-to-llvm", "--convert-func-to-llvm",
         "--convert-cf-to-llvm", "--reconcile-unrealized-casts", "-o", str(lowered)])
    run(["mlir-translate", "--mlir-to-llvmir", str(lowered), "-o", str(llvm)])
    run(["llc", "-O3", "-filetype=obj", "-relocation-model=pic", str(llvm), "-o", str(obj)])
    run([os.environ.get("CXX", "c++"), "-shared", str(obj), "-o", str(library)])
    elapsed = time.perf_counter() - started
    # Keep each library alive for the lifetime of its callable.
    loaded = ctypes.CDLL(str(library))
    function = loaded._mlir_ciface_sisal_squared_distance
    function.argtypes = [
        ctypes.POINTER(Vector), ctypes.c_int32,
        ctypes.POINTER(Vector), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    function.restype = ctypes.c_float
    return loaded, function, {
        "compile_seconds": elapsed,
        "loops": result.stdout.count("scf.for "),
        "temporary_arrays": result.stdout.count("memref.alloc("),
    }


def inputs(length):
    started = time.perf_counter()
    array_type = ctypes.c_float * length
    left = array_type(*(float(i % 127 - 63) / 16 for i in range(length)))
    right = array_type(*(float(i % 71 - 35) / 8 for i in range(length)))
    return left, right, time.perf_counter() - started


def reference(left, right):
    total = 0.0
    for i in range(len(left)):
        difference = ctypes.c_float(left[i] - right[i]).value
        term = ctypes.c_float(difference * difference).value
        total = term if i == 0 else ctypes.c_float(total + term).value
    return total


def measure(functions, length, samples):
    left, right, setup_seconds = inputs(length)
    lhs = Vector(left, left, 0, length, 1)
    rhs = Vector(right, right, 0, length, 1)
    arguments = (ctypes.byref(lhs), 1, ctypes.byref(rhs), 1, 1, length)
    expected = struct.pack("f", reference(left, right))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=pathlib.Path, default=ROOT / "build/compiler/sisalc")
    parser.add_argument("--sizes", type=positive, nargs="+", default=[1024, 65536, 1048576])
    parser.add_argument("--samples", type=positive, default=11)
    args = parser.parse_args()
    if sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8:
        parser.error("this native benchmark requires 64-bit Linux")
    compiler = args.compiler.resolve()
    if not compiler.is_file():
        parser.error(f"build the compiler first: {compiler}")

    with tempfile.TemporaryDirectory(prefix="sisal-bench-") as directory:
        kernels = {
            mode: compile_kernel(compiler, mode, pathlib.Path(directory))
            for mode in ["O0", "O1"]
        }
        functions = {mode: kernel[1] for mode, kernel in kernels.items()}
        report = {
            "source_commit": run(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip(),
            "working_tree_dirty": bool(run(["git", "status", "--porcelain"], cwd=ROOT).stdout),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "llvm": run(["llc", "--version"]).stdout.splitlines()[0],
            "compiler": str(compiler),
            "compiler_sha256": hashlib.sha256(compiler.read_bytes()).hexdigest(),
            "cpu_model": next((line.partition(":")[2].strip()
                               for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                               if line.startswith("model name")), None),
            "llvm_codegen_optimization": 3,
            "timing_scope": "Warmed host execution including ctypes call overhead; setup and compilation excluded",
            "correctness": "Bitwise agreement with an ordered f32 reference for each input size",
            "compilation": {mode: kernel[2] for mode, kernel in kernels.items()},
            "measurements": [measure(functions, size, args.samples) for size in args.sizes],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"benchmark failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            print(error.stderr, file=sys.stderr)
        sys.exit(1)
