import hashlib
import json
import struct
import subprocess
import sys
import unittest


class MapBenchmarks(unittest.TestCase):
    def test_native_maps(self):
        sizes = [1, 127, 128, 129]
        for name, inputs, scalars, first in [
            ("relu_vector", [-63 / 16], [], 0.0),
            ("leaky_relu", [-63 / 16], [0.125], -63 / 128),
            ("scale_bias_relu", [-63 / 16], [-1.25, 0.375], 5.296875),
            ("saxpy", [-63 / 16, -35 / 8], [0.75], -7.328125),
            ("saxpy_leaky_relu", [-63 / 16, -35 / 8], [0.75, 0.125], -0.916015625),
        ]:
            with self.subTest(kernel=name):
                result = subprocess.run(
                    [sys.executable, "bench/maps.py", "--kernel", name,
                     "--samples", "1", "--sizes", *map(str, sizes)],
                    check=True, capture_output=True, text=True,
                )
                report = json.loads(result.stdout)
                self.assertEqual(report["kernel"], name)
                if name == "saxpy_leaky_relu":
                    for mode, loops in [("O0", 2), ("O1", 1)]:
                        self.assertEqual(report["compilation"][mode]["loops"], loops)
                        self.assertEqual(report["compilation"][mode]["allocated_arrays"], loops)
                measurements = report["measurements"]
                self.assertEqual([m["length"] for m in measurements], sizes)
                for measurement in measurements:
                    self.assertEqual(measurement["scalars"], scalars)
                    for mode in ["O0", "O1"]:
                        timing = measurement["execution"][mode]
                        self.assertEqual(timing["samples_ns"], [timing["median_ns"]])
                self.assertEqual(measurements[0]["input_sha256"], [digest(x) for x in inputs])
                self.assertEqual(measurements[0]["output_sha256"], digest(first))


def digest(value):
    return hashlib.sha256(struct.pack("f", value)).hexdigest()


if __name__ == "__main__":
    unittest.main()
