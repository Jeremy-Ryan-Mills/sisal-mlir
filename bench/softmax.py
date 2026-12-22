"""Compare materialized and fused max-shifted SISAL softmax on a host vector."""

import ctypes
import math
from array import array
from functools import partial

from runner import Vector, ordered_sum, run_benchmark, vector_arguments

RELATIVE_TOLERANCE = 2e-6


class VectorResult(ctypes.Structure):
    _fields_ = [("array", Vector), ("origin", ctypes.c_int32)]


def inputs(length):
    # An unshifted f32 exponential would overflow. All differences are exact.
    logits = (ctypes.c_float * length)(*(1000 + (37 * i % 127 - 63) / 8 for i in range(length)))
    return (logits,)


def check_probabilities(logits, probabilities):
    if len(logits) != len(probabilities):
        raise RuntimeError(f"expected {len(logits)} probabilities, got {len(probabilities)}")
    peak = max(logits)
    weights = array("d", (math.exp(x - peak) for x in logits))
    total = ordered_sum(ctypes.c_float(w).value for w in weights)
    precise_total = math.fsum(weights)
    max_error = 0.0
    for i, (weight, actual) in enumerate(zip(weights, probabilities)):
        expected = ctypes.c_float(ctypes.c_float(weight).value / total).value
        if not 0.0 <= actual <= 1.0 or not math.isclose(actual, expected, rel_tol=RELATIVE_TOLERANCE):
            raise RuntimeError(
                f"softmax at length {len(logits)}, index {i + 1}: expected {expected}, got {actual}"
            )
        max_error = max(max_error, abs(actual - weight / precise_total))
    return {
        "max_abs_error_vs_f64": max_error,
        "probability_sum_error": abs(math.fsum(probabilities) - 1.0),
    }


def prepare(functions, arrays, arguments):
    (logits,) = arrays
    length = len(logits)
    result = VectorResult()
    native_args = (ctypes.byref(result), *arguments)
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
                    raise RuntimeError(f"invalid softmax result bounds or layout at length {length}")
                if not output.allocated or not output.aligned:
                    raise RuntimeError(f"missing softmax result storage at length {length}")
                return ctypes.string_at(output.aligned, ctypes.sizeof(logits))
        finally:
            release(result.array.allocated)

    calls = {}
    for mode, function in functions.items():
        function.argtypes = [ctypes.POINTER(VectorResult), *vector_arguments(1)]
        function.restype = None
        calls[mode] = partial(execute, function)
    baseline = calls["O0"](capture=True)
    if calls["O1"](capture=True) != baseline:
        raise RuntimeError(f"softmax results differ between O0 and O1 at length {length}")
    return calls, check_probabilities(logits, memoryview(baseline).cast("f"))


if __name__ == "__main__":
    run_benchmark(
        __doc__, {"softmax": ("softmax.sis", "softmax")}, inputs, prepare,
        timing_scope="Warmed host execution including ctypes calls, output allocation and release, "
                     "excluding setup, validation and compilation",
        correctness=f"Bitwise agreement between modes and relative tolerance {RELATIVE_TOLERANCE} "
                    "against ordered f32 softmax",
    )
