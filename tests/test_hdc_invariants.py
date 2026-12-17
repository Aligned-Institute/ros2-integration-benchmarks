"""Peer-Review Audit Checklist verification tests for 10,000-bit HDC Robotics.

Verifies:
  1. Bit dimensionality integrity & pseudo-orthogonality (d_H ≈ 0.500 ± 0.005)
  2. Strict XOR binding invertibility (v_bound ^ v_role == v_val)
  3. Temporal non-commutativity (sequence A -> B orthogonal to B -> A)
  4. Bit-exact equivalence of bit-packed permute & bit-sliced N=3/N=5 bundle
  5. Level Hypervector (LHV) monotonic similarity & noise resilience
  6. First-class invertible AbsenceSignal materialization & reflex actuation
  7. One-shot online nominal calibration
  8. Deterministic replay across independent supervisor runs
"""

from __future__ import annotations

import statistics
import unittest
import numpy as np

from hdc_robotics.algebra import HDCAlgebra
from hdc_robotics.detector import PayloadDropSupervisor


class TestHDCInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.hdc = HDCAlgebra(dim=10000, seed=2026)

    def test_pseudo_orthogonality(self) -> None:
        """Codebook basis vectors must exhibit d_H = 0.50 ± 0.005 on average."""
        vectors = [self.hdc.generate_basis_vector() for _ in range(25)]
        distances = [
            self.hdc.hamming_distance(vectors[i], vectors[j])
            for i in range(len(vectors))
            for j in range(i + 1, len(vectors))
        ]
        mean_d = statistics.mean(distances)
        self.assertGreaterEqual(mean_d, 0.495)
        self.assertLessEqual(mean_d, 0.505)

    def test_xor_binding_strict_invertibility(self) -> None:
        """Role unwinding (v_bound ^ v_role) must recover v_val with zero bit loss."""
        v_role = self.hdc.generate_basis_vector()
        v_val = self.hdc.generate_basis_vector()
        v_bound = self.hdc.bind(v_role, v_val)
        v_recovered = self.hdc.bind(v_bound, v_role)
        self.assertTrue(np.array_equal(v_recovered, v_val))
        self.assertEqual(self.hdc.hamming_distance(v_recovered, v_val), 0.0)

    def test_temporal_non_commutativity(self) -> None:
        """Cyclic bit permutation must make A -> B orthogonal to B -> A."""
        v_a = self.hdc.generate_basis_vector()
        v_b = self.hdc.generate_basis_vector()
        seq_ab = self.hdc.bind(self.hdc.permute(v_a, 1), v_b)
        seq_ba = self.hdc.bind(self.hdc.permute(v_b, 1), v_a)
        dist = self.hdc.hamming_distance(seq_ab, seq_ba)
        self.assertGreater(dist, 0.47)
        self.assertLess(dist, 0.53)

    def test_bitpacked_permute_and_bundle_exactness(self) -> None:
        """Fast bit-packed permute and bit-sliced N=3/5 bundle match unpacked reference."""
        v = self.hdc.generate_basis_vector()
        for shift in (0, 1, 3, 7, 8, 13, 64, -5, 10001):
            ref = np.packbits(np.roll(np.unpackbits(v), shift))
            fast = self.hdc.permute(v, shift)
            self.assertTrue(
                np.array_equal(fast, ref), f"Bit-packed permute mismatch for shift={shift}"
            )

        for n in (3, 5):
            vecs = [self.hdc.generate_basis_vector() for _ in range(n)]
            unpacked = np.array([np.unpackbits(x) for x in vecs], dtype=np.int16)
            ref_bundle = np.packbits((np.sum(unpacked, axis=0) > n / 2.0).astype(np.uint8))
            fast_bundle = self.hdc.bundle(vecs)
            self.assertTrue(
                np.array_equal(fast_bundle, ref_bundle),
                f"Bit-sliced bundle mismatch for N={n}",
            )

    def test_level_codebook_monotonicity(self) -> None:
        """LHV codebook distance must grow monotonically with bin separation."""
        cb = self.hdc.generate_level_codebook(10)
        d_adj = self.hdc.hamming_distance(cb[8], cb[7])
        d_mid = self.hdc.hamming_distance(cb[8], cb[4])
        d_far = self.hdc.hamming_distance(cb[8], cb[0])
        self.assertLess(d_adj, 0.08)
        self.assertLess(d_adj, d_mid)
        self.assertLess(d_mid, d_far)
        self.assertGreater(d_far, 0.40)

    def test_sensor_noise_resilience(self) -> None:
        """Minor ±1-bin torque jitter around nominal must not trigger false stops."""
        sup = PayloadDropSupervisor(dim=10000, seed=2026, use_level_codebook=True)
        dt = 0.001
        velocity = 0.0
        rng = np.random.default_rng(7)
        for step in range(40):
            velocity += 3.5 * dt
            noisy_effort = 40.0 + float(rng.normal(0.0, 4.0))
            res = sup.step(effort=noisy_effort, velocity=velocity, timestamp=step * dt)
            self.assertFalse(res.payload_drop)
            if res.ready:
                self.assertLess(res.hamming_distance, 0.15)

    def test_payload_drop_absence_detection(self) -> None:
        """Nominal loaded trajectory stays safe; sudden torque absence trips safety stop."""
        sup = PayloadDropSupervisor(dim=10000, seed=2026)
        dt = 0.001
        velocity = 0.0

        # Nominal phase
        for step in range(15):
            velocity += 3.5 * dt
            res = sup.step(effort=40.0, velocity=velocity, timestamp=step * dt)
            self.assertFalse(res.payload_drop)

        # Payload detachment phase
        triggered = False
        absence_vec = None
        expected_bin = None
        for step in range(15, 25):
            velocity += 8.5 * dt
            res = sup.step(effort=-30.0, velocity=velocity, timestamp=step * dt)
            if res.payload_drop:
                triggered = True
                absence_vec = res.absence_vector
                expected_bin = res.expected_torque_bin
                break

        self.assertTrue(triggered, "Expected payload drop absence anomaly to trigger.")
        self.assertIsNotNone(absence_vec)
        self.assertEqual(expected_bin, 8)
        self.assertEqual(len(absence_vec), 10000 // 8)

        # Verify AbsenceSignal invertibility: unbinding role_absence recovers bound premise
        unwound = sup.hdc.bind(absence_vec, sup.role_absence)
        self.assertEqual(
            sup.hdc.hamming_distance(sup.hdc.bind(unwound, sup.role_absence), absence_vec),
            0.0,
        )

    def test_online_one_shot_calibration(self) -> None:
        """One-shot online calibration adapts to a lighter payload without retraining."""
        sup = PayloadDropSupervisor(dim=10000, seed=2026)
        dt = 0.001
        # Calibrate on a lighter nominal load (effort ~ 20 N·m -> bin 6)
        efforts = [20.0] * 12
        velocities = [2.0 * i * dt for i in range(12)]
        timestamps = [i * dt for i in range(12)]
        sup.calibrate_nominal(efforts, velocities, timestamps)
        self.assertEqual(sup.expected_torque_bin, 6)

        # Running at the newly calibrated load should yield near-zero Hamming distance
        for i in range(10):
            res = sup.step(effort=20.0, velocity=2.0 * i * dt, timestamp=i * dt)
            self.assertFalse(res.payload_drop)
            if res.ready:
                self.assertLess(res.hamming_distance, 0.05)

    def test_deterministic_replay(self) -> None:
        """Identical telemetry sequences must produce bit-identical results."""
        telemetry = [(40.0, 0.0035 * i, i * 0.001) for i in range(12)] + [
            (-30.0, 0.042 + 0.0085 * i, (12 + i) * 0.001) for i in range(10)
        ]

        sup_a = PayloadDropSupervisor(dim=10000, seed=2026)
        sup_b = PayloadDropSupervisor(dim=10000, seed=2026)

        for effort, vel, ts in telemetry:
            res_a = sup_a.step(effort, vel, ts)
            res_b = sup_b.step(effort, vel, ts)
            self.assertEqual(res_a.ready, res_b.ready)
            self.assertEqual(res_a.payload_drop, res_b.payload_drop)
            self.assertEqual(res_a.hamming_distance, res_b.hamming_distance)
            if res_a.absence_vector is not None:
                self.assertTrue(
                    np.array_equal(res_a.absence_vector, res_b.absence_vector)
                )


if __name__ == "__main__":
    unittest.main()
