"""Compare SISAL's materialized and fused ReLU sums on a host vector."""

import ctypes

from runner import ordered_sum, run_benchmark


def inputs(length):
    array_type = ctypes.c_float * length
    # Mix signs even for short inputs and include exact zeros in each period.
    values = array_type(*((37 * i % 127 - 63) / 16 for i in range(length)))
    return (values,)


def reference(values):
    return ordered_sum(max(0.0, x) for x in values)


if __name__ == "__main__":
    variants = {"relu": ("relu_array_sum.sis", "relu_array_sum")}
    run_benchmark(__doc__, variants, array_count=1, inputs=inputs, reference=reference)
