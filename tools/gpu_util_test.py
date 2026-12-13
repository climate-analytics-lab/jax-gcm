"""Unit tests for ``tools/gpu_util.py``."""

from __future__ import annotations

import pathlib
import plistlib
import subprocess
import sys
import unittest
from unittest import mock

TOOLS = pathlib.Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import gpu_util  # noqa: E402


class AppleGpuDevicesTest(unittest.TestCase):
    """Verify IORegistry plist parsing and non-macOS gating."""

    def test_returns_empty_off_darwin(self):
        with mock.patch.object(gpu_util.sys, "platform", "linux"):
            self.assertEqual(gpu_util.apple_gpu_devices(), [])

    def test_parses_ioreg_ioaccelerator_plist_and_sysctl_memsize(self):
        sample_plist = plistlib.dumps([
            {
                "model": "Apple M4",
                "gpu-core-count": 10,
                "PerformanceStatistics": {
                    "In use system memory": 1024 * 1024 * 512,
                    "Alloc system memory": 1024 * 1024 * 768,
                    "Device Utilization %": 87,
                },
            }
        ])

        def fake_run(cmd, **kwargs):
            if cmd[0] == "ioreg":
                return subprocess.CompletedProcess(cmd, 0, stdout=sample_plist)
            if cmd[0] == "sysctl":
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=str(16 * 1024 * 1024 * 1024) + "\n"
                )
            raise AssertionError(f"unexpected command: {cmd}")

        with (
            mock.patch.object(gpu_util.sys, "platform", "darwin"),
            mock.patch.object(gpu_util.subprocess, "run", side_effect=fake_run),
        ):
            devs = gpu_util.apple_gpu_devices()

        self.assertEqual(len(devs), 1)
        dev = devs[0]
        self.assertEqual(dev["index"], 0)
        self.assertEqual(dev["name"], "Apple M4 (10-core GPU)")
        self.assertAlmostEqual(dev["mem_used_mib"], 512.0)
        self.assertAlmostEqual(dev["mem_alloc_mib"], 768.0)
        self.assertAlmostEqual(dev["mem_total_mib"], 16384.0)
        self.assertAlmostEqual(dev["util_pct"], 87.0)
        self.assertTrue(gpu_util.is_free(dev))


if __name__ == "__main__":
    unittest.main()
