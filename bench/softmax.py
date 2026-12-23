"""Compare materialized and fused max-shifted SISAL softmax on a host vector."""

import ctypes
import math
from array import array

from runner import ordered_sum, parse_arguments, prepare_vectors, run_benchmark

RELATIVE_TOLERANCE = 2e-6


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
    calls, baseline = prepare_vectors(functions, arrays, arguments)
    return calls, check_probabilities(logits, memoryview(baseline).cast("f"))


if __name__ == "__main__":
    variants = {"softmax": ("softmax.sis", "softmax")}
    args = parse_arguments(__doc__, variants)
    run_benchmark(
        args, variants[args.kernel], inputs, prepare,
        timing_scope="Warmed host execution including ctypes calls, output allocation and release, "
                     "excluding setup, validation and compilation",
        correctness=f"Bitwise agreement between modes and relative tolerance {RELATIVE_TOLERANCE} "
                    "against ordered f32 softmax",
    )
