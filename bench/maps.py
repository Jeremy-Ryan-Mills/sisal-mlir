"""Benchmark native SISAL array maps against an elementwise f32 reference."""

from __future__ import annotations

import ctypes
import hashlib
from array import array
from collections.abc import Callable
from dataclasses import dataclass

import relu_sum
import squared_distance
from runner import parse_arguments, prepare_vectors, run_benchmark


def relu(value):
    return max(0.0, value)


def leaky_relu(value, slope):
    return ctypes.c_float(slope * value).value if value < 0.0 else value


def saxpy(x, y, alpha):
    product = ctypes.c_float(alpha * x).value
    return ctypes.c_float(product + y).value


def scale_bias_relu(value, scale, bias):
    return relu(saxpy(value, bias, scale))


def saxpy_leaky_relu(x, y, alpha, slope):
    return leaky_relu(saxpy(x, y, alpha), slope)


@dataclass(frozen=True)
class MapWorkload:
    filename: str
    symbol: str
    inputs: Callable[[int], tuple]
    scalars: tuple[float, ...]
    element: Callable[..., float]

    def reference(self, arrays):
        values = (self.element(*row, *self.scalars) for row in zip(*arrays))
        return array("f", values).tobytes()

    def fingerprints(self, arrays, output):
        """Identify the exact vectors and parameters after bitwise validation."""
        return {
            "input_sha256": [hashlib.sha256(values).hexdigest() for values in arrays],
            "scalars": self.scalars,
            "output_sha256": hashlib.sha256(output).hexdigest(),
        }

    def prepare(self, functions, arrays, arguments):
        calls, output = prepare_vectors(functions, arrays, arguments, self.scalars)
        if output != self.reference(arrays):
            raise RuntimeError(f"{self.symbol} disagrees with the f32 reference at length {len(arrays[0])}")
        return calls, self.fingerprints(arrays, output)


WORKLOADS = {
    "scale_bias_relu": MapWorkload(
        "scale_bias_relu.sis", "scale_bias_relu", relu_sum.inputs, (-1.25, 0.375), scale_bias_relu,
    ),
    "relu_vector": MapWorkload("relu.sis", "relu_vector", relu_sum.inputs, (), relu),
    "leaky_relu": MapWorkload("leaky_relu.sis", "leaky_relu", relu_sum.inputs, (0.125,), leaky_relu),
    "saxpy": MapWorkload("saxpy.sis", "saxpy", squared_distance.inputs, (0.75,), saxpy),
    "saxpy_leaky_relu": MapWorkload(
        "saxpy_leaky_relu.sis", "saxpy_leaky_relu", squared_distance.inputs, (0.75, 0.125), saxpy_leaky_relu,
    ),
}


if __name__ == "__main__":
    args = parse_arguments(__doc__, WORKLOADS)
    workload = WORKLOADS[args.kernel]
    run_benchmark(
        args, (workload.filename, workload.symbol), workload.inputs, workload.prepare,
        timing_scope="Warmed host execution including ctypes calls, output allocation and release, "
                     "excluding setup, validation and compilation",
        correctness="Bitwise agreement between O0, O1 and a separately rounded f32 reference",
    )
