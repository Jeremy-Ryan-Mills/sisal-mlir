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


def compile_shader(directory, name):
    path = pathlib.Path(directory) / f"{name}.spv"
    with path.open("wb") as output:
        subprocess.run(
            ["build/compiler/sisalc", "-O1", "--emit-spirv", f"examples/{name}.sis"],
            stdout=output, check=True,
        )
    return path


class VulkanBenchmarks(unittest.TestCase):
    def test_matches_native(self):
        reports = {}
        for name in ["relu_vector", "leaky_relu", "scale_bias_relu", "saxpy", "saxpy_leaky_relu"]:
            with self.subTest(kernel=name):
                native = report("bench/maps.py", name)
                vulkan = report("bench/vulkan.py", name)
                reports[name] = vulkan
                for field in ["kernel", "kernel_sha256", "compiler_sha256"]:
                    self.assertEqual(vulkan[field], native[field])
                device = vulkan["device"]
                self.assertEqual(device["index"], 0)
                self.assertTrue(device["name"])
                self.assertIn(device["type"], ["Cpu", "DiscreteGpu", "IntegratedGpu", "VirtualGpu", "Other"])
                self.assertGreater(device["timestamp_valid_bits"], 0)
                self.assertGreater(device["timestamp_period_ns"], 0)
                self.assertEqual([m["length"] for m in vulkan["measurements"]], [129, 65537])
                modes = {"round_trip", "dispatch", "resident"}
                if name == "saxpy_leaky_relu":
                    modes.update({"chain_round_trip", "chain_dispatch", "chain_resident", "staged_round_trip"})
                self.assertEqual(set(vulkan["timing_scope"]), modes)
                for cpu, vk in zip(native["measurements"], vulkan["measurements"], strict=True):
                    for field in ["length", "input_sha256", "output_sha256", "scalars", "iterations_per_sample"]:
                        self.assertEqual(vk[field], cpu[field])
                    self.assertEqual(set(vk["execution"]), modes)
                    for timing in vk["execution"].values():
                        samples = timing["samples_ns"]
                        self.assertEqual(len(samples), 3)
                        self.assertTrue(all(math.isfinite(ns) and ns >= 0 for ns in samples))
                        self.assertEqual(statistics.median(samples), timing["median_ns"])
        stages = reports["saxpy_leaky_relu"]["compilation"]["stages"]
        self.assertEqual([stage["kernel"] for stage in stages], ["saxpy", "leaky_relu"])
        for stage in stages:
            standalone = reports[stage["kernel"]]
            self.assertEqual(stage["kernel_sha256"], standalone["kernel_sha256"])
            self.assertEqual(stage["spirv_sha256"], standalone["compilation"]["O1"]["spirv_sha256"])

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
            shader = compile_shader(directory, "relu")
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

    def test_round_saxpy_before_activation(self):
        with tempfile.TemporaryDirectory() as directory:
            fused = compile_shader(directory, "saxpy_leaky_relu")
            saxpy = compile_shader(directory, "saxpy")
            leaky = compile_shader(directory, "leaky_relu")
            # A contracted multiply-add would leave a positive residual of eps**2.
            eps = 2**-23
            result = subprocess.run(
                ["build/vulkan/sisal-vulkan-bench", fused, "sisal_saxpy_leaky_relu", "2", "2", "0",
                 "1", "1", "1", saxpy, "sisal_saxpy", "1", leaky, "sisal_leaky_relu", "1"],
                input=struct.pack("5f", 1 + eps, -(1 + 2 * eps), 1 + eps, 0.125, 0),
                check=True, stdout=subprocess.PIPE,
            )
            self.assertEqual(len(result.stdout.splitlines()[2].split()), 7)

    def test_reject_bad_stages_before_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            relu = compile_shader(directory, "relu")
            leaky = compile_shader(directory, "leaky_relu")
            # ReLU followed by Leaky ReLU loses the negative input.
            for first, second, message in [
                ("0", "1", b"device chain output disagrees with the f32 reference"),
                ("1", "1", b"stage scalar counts"),
                ("4294967295", "2", b"stage scalar counts"),
            ]:
                with self.subTest(first=first, second=second):
                    result = subprocess.run(
                        ["build/vulkan/sisal-vulkan-bench", leaky, "sisal_leaky_relu", "1", "1", "0",
                         "1", "1", "1", relu, "sisal_relu_vector", first, leaky, "sisal_leaky_relu", second],
                        input=struct.pack("3f", -1, 0.125, -0.125), check=False, capture_output=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)
                    self.assertEqual(result.stdout, b"")


if __name__ == "__main__":
    unittest.main()
