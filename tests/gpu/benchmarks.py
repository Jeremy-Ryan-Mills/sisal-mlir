import json
import math
import pathlib
import statistics
import struct
import subprocess
import sys
import tempfile
import unittest


def report(script, kernel):
    result = subprocess.run(
        [sys.executable, script, "--kernel", kernel, "--samples", "3", "--sizes", "129", "65537"],
        check=True, stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout)


class VulkanBenchmarks(unittest.TestCase):
    def test_matches_native(self):
        for name in ["relu_vector", "leaky_relu", "scale_bias_relu", "saxpy"]:
            with self.subTest(kernel=name):
                native = report("bench/maps.py", name)
                vulkan = report("bench/vulkan.py", name)
                for field in ["kernel", "kernel_sha256", "compiler_sha256"]:
                    self.assertEqual(vulkan[field], native[field])
                device = vulkan["device"]
                self.assertEqual(device["index"], 0)
                self.assertTrue(device["name"])
                self.assertIn(device["type"], ["Cpu", "DiscreteGpu", "IntegratedGpu", "VirtualGpu", "Other"])
                self.assertGreater(device["timestamp_valid_bits"], 0)
                self.assertGreater(device["timestamp_period_ns"], 0)
                self.assertEqual([m["length"] for m in vulkan["measurements"]], [129, 65537])
                for cpu, vk in zip(native["measurements"], vulkan["measurements"], strict=True):
                    for field in ["length", "input_sha256", "output_sha256", "scalars", "iterations_per_sample"]:
                        self.assertEqual(vk[field], cpu[field])
                    for mode in ["round_trip", "dispatch", "resident"]:
                        timing = vk["execution"][mode]
                        samples = timing["samples_ns"]
                        self.assertEqual(len(samples), 3)
                        self.assertTrue(all(math.isfinite(ns) and ns >= 0 for ns in samples))
                        self.assertEqual(statistics.median(samples), timing["median_ns"])

    def test_unavailable_device(self):
        result = subprocess.run(
            [sys.executable, "bench/vulkan.py", "--device", "4294967295", "--sizes", "1"],
            check=False, capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("device index 4294967295 is unavailable", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_reject_bad_inputs_before_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            shader = pathlib.Path(directory) / "relu.spv"
            with shader.open("wb") as output:
                subprocess.run(
                    ["build/compiler/sisalc", "-O1", "--emit-spirv", "examples/relu.sis"],
                    stdout=output, check=True,
                )
            for values, message in [
                ([-1], b"incomplete f32"),
                ([-1, 0, 1], b"unexpected trailing"),
                ([-1, 1], b"disagrees with the f32 reference"),
                ([-1, -0.0], b"disagrees with the f32 reference"),
            ]:
                with self.subTest(values=values):
                    result = subprocess.run(
                        ["build/vulkan/sisal-vulkan-bench", shader, "sisal_relu_vector",
                         "1", "0", "0", "1", "1", "1"],
                        input=struct.pack(f"{len(values)}f", *values), check=False, capture_output=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
