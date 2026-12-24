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


def read_results(output, samples):
    name, properties, *rows = output.decode().splitlines()
    kind, vendor, device, api, driver, bits, period = properties.split()
    info = {
        "name": name, "type": kind, "vendor_id": int(vendor), "device_id": int(device),
        "api_version": int(api), "driver_version": int(driver),
        "timestamp_valid_bits": int(bits), "timestamp_period_ns": float(period),
    }
    if len(rows) != samples:
        raise RuntimeError(f"expected {samples} Vulkan samples, got {len(rows)}")
    host, dispatch, resident = [], [], []
    for row in rows:
        fields = row.split()
        if len(fields) != 3:
            raise RuntimeError("unexpected timing columns, rebuild the Vulkan runner with tests/gpu/vulkan.sh")
        round_trip_ns, dispatch_ns, resident_ns = map(float, fields)
        if not all(math.isfinite(ns) and ns >= 0 for ns in (round_trip_ns, dispatch_ns, resident_ns)):
            raise RuntimeError(f"invalid Vulkan timing: {row}")
        host.append(round_trip_ns)
        dispatch.append(dispatch_ns)
        resident.append(resident_ns)
    return info, {"round_trip": timing(host), "dispatch": timing(dispatch), "resident": timing(resident)}


def measure(args, workload, shader, length):
    started = time.perf_counter()
    arrays = workload.inputs(length)
    setup_seconds = time.perf_counter() - started
    expected = workload.reference(arrays)
    scalars = struct.pack(f"{len(workload.scalars)}f", *workload.scalars)
    iterations = iterations_per_sample(length)
    # The helper compares every path byte for byte with expected before timing.
    result = subprocess.run(
        [RUNNER, shader, "sisal_" + workload.symbol, str(len(arrays)), str(len(workload.scalars)),
         str(args.device), str(length), str(args.samples), str(iterations)],
        input=b"".join((*arrays, scalars, expected)), stdout=subprocess.PIPE, check=True,
    )
    device, execution = read_results(result.stdout, args.samples)
    return device, {
        "length": length,
        "input_setup_seconds": setup_seconds,
        "iterations_per_sample": iterations,
        **workload.fingerprints(arrays, expected),
        "execution": execution,
    }


def benchmark(args):
    if not RUNNER.is_file():
        raise RuntimeError("build the Vulkan runner first with tests/gpu/vulkan.sh")
    workload = WORKLOADS[args.kernel]
    source = ROOT / "examples" / workload.filename
    measurements = []
    with tempfile.TemporaryDirectory(prefix="sisal-vulkan-") as directory:
        shader = pathlib.Path(directory) / "map.spv"
        started = time.perf_counter()
        with shader.open("wb") as output:
            subprocess.run([args.compiler, "-O1", "--emit-spirv", source], stdout=output, check=True)
        compile_seconds = time.perf_counter() - started
        subprocess.run(["spirv-val", "--target-env", "vulkan1.1", shader], check=True)
        shader_hash = hashlib.sha256(shader.read_bytes()).hexdigest()
        device = None
        for length in args.sizes:
            selected, measurement = measure(args, workload, shader, length)
            if device is not None and device != selected:
                raise RuntimeError("Vulkan device changed between measurements")
            device = selected
            measurements.append(measurement)
    return {
        **report_metadata(args, source),
        "device": {"index": args.device, **device},
        "runner_sha256": hashlib.sha256(RUNNER.read_bytes()).hexdigest(),
        "compilation": {"O1": {"compile_seconds": compile_seconds, "spirv_sha256": shader_hash}},
        "timing_scope": {
            "round_trip": "Warmed synchronous host call including staging, transfers, dispatch and wait",
            "dispatch": "Vulkan timestamp interval around dispatch, excluding transfers",
            "resident": "Warmed synchronous host call including submission, dispatch and wait, excluding transfers",
        },
        "correctness": "Bitwise agreement of all paths with a separately rounded f32 reference",
        "measurements": measurements,
    }


if __name__ == "__main__":
    try:
        args = parse_arguments(__doc__, WORKLOADS, vulkan=True)
        print(json.dumps(benchmark(args), indent=2))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"benchmark failed: {error}")
