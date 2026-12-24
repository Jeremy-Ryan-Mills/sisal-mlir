"""Measure Vulkan device, resident host and round-trip timings for SISAL maps."""

import hashlib
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import time

from maps import WORKLOADS
from runner import ROOT, iterations_per_sample, parse_arguments, report_metadata, timing

RUNNER = ROOT / "build/vulkan/sisal-vulkan-bench"

# Column order is shared with the native benchmark helper.
MAP_TIMINGS = {
    "round_trip": "Warmed synchronous host call including staging, transfers, dispatch and wait",
    "dispatch": "Vulkan timestamp interval around dispatch, excluding transfers",
    "resident": "Warmed synchronous host call including submission, dispatch and wait, excluding transfers",
}
CHAIN_TIMINGS = {
    "chain_round_trip": "One host call with two device dispatches and only the final result read back",
    "chain_dispatch": "Vulkan timestamp interval around both dispatches and their compute barrier",
    "chain_resident": "One synchronous host call with two dispatches and no transfers",
    "staged_round_trip": "Two synchronous host calls including intermediate readback and re-upload",
}


def read_results(output, samples, scopes):
    name, properties, *rows = output.decode().splitlines()
    kind, vendor, device, api, driver, bits, period = properties.split()
    info = {
        "name": name, "type": kind, "vendor_id": int(vendor), "device_id": int(device),
        "api_version": int(api), "driver_version": int(driver),
        "timestamp_valid_bits": int(bits), "timestamp_period_ns": float(period),
    }
    if len(rows) != samples:
        raise RuntimeError(f"expected {samples} Vulkan samples, got {len(rows)}")
    times = {mode: [] for mode in scopes}
    for row in rows:
        fields = row.split()
        if len(fields) != len(times):
            raise RuntimeError("unexpected timing columns, rebuild the Vulkan runner with tests/gpu/vulkan.sh")
        for mode, ns in zip(times, map(float, fields), strict=True):
            if not math.isfinite(ns) or ns < 0:
                raise RuntimeError(f"invalid Vulkan timing for {mode}: {ns}")
            times[mode].append(ns)
    return info, {mode: timing(values) for mode, values in times.items()}


def measure(args, workload, shader, length, stages, scopes):
    started = time.perf_counter()
    arrays = workload.inputs(length)
    setup_seconds = time.perf_counter() - started
    expected = workload.reference(arrays)
    scalars = struct.pack(f"{len(workload.scalars)}f", *workload.scalars)
    iterations = iterations_per_sample(length)
    # The helper compares every path byte for byte with expected before timing.
    result = subprocess.run(
        [RUNNER, shader, "sisal_" + workload.symbol, str(len(arrays)), str(len(workload.scalars)),
         str(args.device), str(length), str(args.samples), str(iterations), *stages],
        input=b"".join((*arrays, scalars, expected)), stdout=subprocess.PIPE, check=True,
    )
    device, execution = read_results(result.stdout, args.samples, scopes)
    return device, {
        "length": length,
        "input_setup_seconds": setup_seconds,
        "iterations_per_sample": iterations,
        **workload.fingerprints(arrays, expected),
        "execution": execution,
    }


def compile_shader(compiler, source, directory):
    shader = pathlib.Path(directory) / source.with_suffix(".spv").name
    started = time.perf_counter()
    with shader.open("wb") as output:
        subprocess.run([compiler, "-O1", "--emit-spirv", source], stdout=output, check=True)
    compile_seconds = time.perf_counter() - started
    subprocess.run(["spirv-val", "--target-env", "vulkan1.1", shader], check=True)
    return shader, {
        "compile_seconds": compile_seconds,
        "spirv_sha256": hashlib.sha256(shader.read_bytes()).hexdigest(),
    }


def benchmark(args):
    if not RUNNER.is_file():
        raise RuntimeError("build the Vulkan runner first with tests/gpu/vulkan.sh")
    workload = WORKLOADS[args.kernel]
    source = ROOT / "examples" / workload.filename
    measurements = []
    with tempfile.TemporaryDirectory(prefix="sisal-vulkan-") as directory:
        shader, compiled = compile_shader(args.compiler, source, directory)
        compilation = {"O1": compiled}
        scopes = MAP_TIMINGS.copy()
        stages = []
        if args.kernel == "saxpy_leaky_relu":
            scopes.update(CHAIN_TIMINGS)
            compilation["stages"] = []
            for name in ["saxpy", "leaky_relu"]:
                stage = WORKLOADS[name]
                path = ROOT / "examples" / stage.filename
                binary, compiled = compile_shader(args.compiler, path, directory)
                stages.extend([binary, "sisal_" + stage.symbol, str(len(stage.scalars))])
                compilation["stages"].append({
                    "kernel": name, "kernel_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    **compiled,
                })
        device = None
        for length in args.sizes:
            selected, measurement = measure(args, workload, shader, length, stages, scopes)
            if device is not None and device != selected:
                raise RuntimeError("Vulkan device changed between measurements")
            device = selected
            measurements.append(measurement)
    return {
        **report_metadata(args, source),
        "device": {"index": args.device, **device},
        "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "compilation": compilation,
        "timing_scope": scopes,
        "correctness": "Bitwise agreement of all paths with a separately rounded f32 reference",
        "measurements": measurements,
    }


if __name__ == "__main__":
    try:
        args = parse_arguments(__doc__, WORKLOADS, vulkan=True)
        print(json.dumps(benchmark(args), indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"benchmark failed: {error}")
