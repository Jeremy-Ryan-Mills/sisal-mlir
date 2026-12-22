"""Compare SISAL's materialized and fused squared-distance kernels on host arrays."""

import ctypes

from runner import ordered_sum, run_benchmark


def inputs(length):
    array_type = ctypes.c_float * length
    left = array_type(*(float(i % 127 - 63) / 16 for i in range(length)))
    right = array_type(*(float(i % 71 - 35) / 8 for i in range(length)))
    return left, right


def squared_terms(left, right):
    for x, y in zip(left, right):
        difference = ctypes.c_float(x - y).value
        yield ctypes.c_float(difference * difference).value


def reference(left, right):
    return ordered_sum(squared_terms(left, right))


if __name__ == "__main__":
    variants = {
        "direct": ("squared_distance.sis", "squared_distance"),
        "helpers": ("squared_distance_helpers.sis", "helper_distance"),
    }
    run_benchmark(__doc__, variants, array_count=2, inputs=inputs, reference=reference)
