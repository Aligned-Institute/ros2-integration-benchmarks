"""Bit-exact parity and latency verification tests for the C++20 SIMD HDC kernel."""

import unittest
import numpy as np

from hdc_robotics import (
    HDCAlgebra,
    PayloadDropSupervisor,
    create_supervisor_backend,
    is_cpp_kernel_available,
)
from hdc_robotics.cpp_kernel import (
    cpp_bind,
    cpp_bundle3,
    cpp_bundle5,
    cpp_hamming_distance,
    cpp_permute,
    simd_backend,
)


@unittest.skipUnless(
    is_cpp_kernel_available(),
    "Native C++20 kernel not built (run: make -C cpp all)",
)
class TestCppKernelParity(unittest.TestCase):
    def setUp(self) -> None:
        self.hdc = HDCAlgebra(dim=10000, seed=2026)

    def test_simd_backend_reported(self) -> None:
        name = simd_backend()
        self.assertIn(name, {"AVX-512", "AVX2", "ARM_NEON", "SCALAR_CPP20"})

    def test_primitives_bit_exact_with_python(self) -> None:
        vecs = [self.hdc.generate_basis_vector() for _ in range(5)]

        # Bind
        np.testing.assert_array_equal(
            cpp_bind(vecs[0], vecs[1]), self.hdc.bind(vecs[0], vecs[1])
        )

        # Permute across zero, sub-byte, byte-aligned, multi-byte, negative, and wrap shifts
        for shift in (0, 1, 3, 7, 8, 9, 13, 64, 127, -1, -13, 9999, 10000, 10005):
            np.testing.assert_array_equal(
                cpp_permute(vecs[0], shift),
                self.hdc.permute(vecs[0], shift),
                err_msg=f"Mismatch at shift={shift}",
            )

        # Bundle N=3 and N=5
        np.testing.assert_array_equal(
            cpp_bundle3(*vecs[:3]), self.hdc.bundle(vecs[:3])
        )
        np.testing.assert_array_equal(
            cpp_bundle5(*vecs), self.hdc.bundle(vecs)
        )

        # Hamming distance
        for a, b in ((vecs[0], vecs[0]), (vecs[0], vecs[1]), (vecs[2], vecs[4])):
            self.assertAlmostEqual(
                cpp_hamming_distance(a, b),
                self.hdc.hamming_distance(a, b),
                places=12,
            )

    def test_supervisor_step_bit_exact_parity_and_sub_20us_latency(self) -> None:
        py_sup = PayloadDropSupervisor(dim=10000, seed=2026, window_size=5)
        cpp_backend = create_supervisor_backend("cpp", dim=10000, seed=2026, window_size=5)

        # Calibrate both identically
        cal_e = [38.0 + (i % 3) * 0.5 for i in range(25)]
        cal_v = [0.45 for _ in range(25)]
        cal_t = [i * 0.001 for i in range(25)]
        py_sup.calibrate_nominal(cal_e, cal_v, cal_t)
        cpp_backend.calibrate_nominal(cal_e, cal_v, cal_t)

        # Run a mixed nominal -> EMI spike -> payload drop trace
        latencies_us = []
        drop_seen = False
        for step in range(200):
            ts = step * 0.001
            if step == 40:
                eff = -28.0  # 1-ms EMI spike
            elif step >= 100:
                eff = -30.0  # sustained payload drop
            else:
                eff = 38.5
            vel = 0.45 if step < 100 else 1.2

            r_py = py_sup.step(eff, vel, ts)
            r_cpp = cpp_backend.step(eff, vel, ts)

            self.assertEqual(r_cpp.ready, r_py.ready)
            self.assertEqual(r_cpp.payload_drop, r_py.payload_drop)
            self.assertEqual(r_cpp.torque_bin, r_py.torque_bin)
            self.assertEqual(r_cpp.accel_bin, r_py.accel_bin)
            self.assertAlmostEqual(r_cpp.hamming_distance, r_py.hamming_distance, places=12)
            self.assertEqual(r_cpp.expected_torque_bin, r_py.expected_torque_bin)
            if r_py.absence_vector is not None:
                self.assertIsNotNone(r_cpp.absence_vector)
                np.testing.assert_array_equal(r_cpp.absence_vector, r_py.absence_vector)
                drop_seen = True
            else:
                self.assertIsNone(r_cpp.absence_vector)

            if r_cpp.ready:
                latencies_us.append(r_cpp.latency_us)

        self.assertTrue(drop_seen)
        p99 = float(np.percentile(latencies_us, 99))
        self.assertLess(p99, 20.0, f"Expected C++20 p99 < 20 us, got {p99:.3f} us")


if __name__ == "__main__":
    unittest.main()
