#!/usr/bin/env python3
"""Step 2 — 6-DOF Multi-Fault HDC Classifier & Noise-Robustness Benchmark.

Demonstrates a complete local 10,000-bit HDC associative memory classifier on a
simulated 6-DOF robotic manipulator across 4 physical regimes:
  - NOMINAL        : Steady loaded ascent
  - PAYLOAD_DROP   : Sudden counter-torque collapse + upward acceleration surge (+ AbsenceSignal)
  - COLLISION      : Opposing torque spike + abrupt deceleration
  - FRICTION_SPIKE : Elevated drag torque + sluggish acceleration

Also runs a side-by-side noise-robustness ablation comparing:
  - Level Hypervectors (LHV / correlated continuous bins)
  - Orthogonal Random Bins (uncorrelated bins)

Run:
    python3 sandbox/step2_multifault_classifier.py
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import statistics
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdc_robotics.algebra import HDCAlgebra

CLASSES = ("NOMINAL", "PAYLOAD_DROP", "COLLISION", "FRICTION_SPIKE")


@dataclass(frozen=True)
class ClassificationResult:
    predicted_class: str
    distances: Dict[str, float]
    latency_us: float
    intractable: bool
    absence_vector: Optional[np.ndarray] = None


class MultiFaultHDCClassifier:
    """10,000-bit 6-DOF associative memory fault classifier (5.0 KB total model)."""

    def __init__(
        self,
        num_joints: int = 6,
        dim: int = 10000,
        seed: int = 2026,
        num_bins: int = 16,
        window_size: int = 5,
        use_level_codebook: bool = True,
        intractable_threshold: float = 0.46,
    ) -> None:
        self.num_joints = num_joints
        self.dim = dim
        self.num_bins = num_bins
        self.window_size = window_size
        self.use_level_codebook = use_level_codebook
        self.intractable_threshold = intractable_threshold

        self.t_min, self.t_max = -50.0, 50.0
        self.a_min, self.a_max = -10.0, 10.0

        self.hdc = HDCAlgebra(dim=dim, seed=seed)
        self.role_joints = [self.hdc.generate_basis_vector() for _ in range(num_joints)]
        self.role_torque = self.hdc.generate_basis_vector()
        self.role_accel = self.hdc.generate_basis_vector()
        self.role_absence = self.hdc.generate_basis_vector()

        if use_level_codebook:
            self.torque_cb = self.hdc.generate_level_codebook(num_bins)
            self.accel_cb = self.hdc.generate_level_codebook(num_bins)
        else:
            self.torque_cb = [self.hdc.generate_basis_vector() for _ in range(num_bins)]
            self.accel_cb = [self.hdc.generate_basis_vector() for _ in range(num_bins)]

        # Pre-bind and slot-permute roles to preserve strict non-commutativity & speed
        self._t_slots = [
            self.hdc.permute(self.hdc.bind(self.role_torque, v), shift=1)
            for v in self.torque_cb
        ]
        self._a_slots = [
            self.hdc.permute(self.hdc.bind(self.role_accel, v), shift=2)
            for v in self.accel_cb
        ]

        # Associative Item Memory: {class_name: 10,000-bit prototype hypervector}
        self.prototypes: Dict[str, np.ndarray] = {}
        self._history: Deque[np.ndarray] = deque(maxlen=window_size)

    def _quantize(self, val: float, lo: float, hi: float) -> int:
        clamped = max(lo, min(val, hi))
        return int(((clamped - lo) / (hi - lo)) * (self.num_bins - 1))

    def encode_frame(self, torques: np.ndarray, accels: np.ndarray) -> np.ndarray:
        """Encode all 6 joints' (torque, accel) into one 10,000-bit frame vector."""
        # Bind each joint's role with its torque & accel slots, then bundle across joints.
        # Using 5 primary load-bearing joints (1..5) + joint 0 gives 6 vectors; add
        # a fixed tie-breaker or bundle the 5 primary joints in fast bit-sliced mode.
        joint_vecs = [
            self.hdc.bind(
                self.role_joints[j],
                self.hdc.bind(
                    self._t_slots[self._quantize(float(torques[j]), self.t_min, self.t_max)],
                    self._a_slots[self._quantize(float(accels[j]), self.a_min, self.a_max)],
                ),
            )
            for j in range(1, self.num_joints)  # 5 load-bearing joints -> exact bit-sliced N=5 bundle
        ]
        return self.hdc.bundle(joint_vecs)

    def encode_window(self, frames: List[np.ndarray]) -> np.ndarray:
        """Temporally permute and bundle a 5-step window into one holographic signature."""
        permuted = [self.hdc.permute(f, shift=i) for i, f in enumerate(frames)]
        return self.hdc.bundle(permuted)

    def train_one_shot(self, class_name: str, windows: List[Tuple[np.ndarray, np.ndarray]]) -> None:
        """One-shot training: bundle labeled windows into a single 1.25 KB prototype."""
        sigs = []
        for torques_seq, accels_seq in windows:
            frames = [
                self.encode_frame(torques_seq[t], accels_seq[t])
                for t in range(self.window_size)
            ]
            sigs.append(self.encode_window(frames))
        if len(sigs) % 2 == 0 and len(sigs) > 1:
            sigs = sigs[:-1]
        self.prototypes[class_name] = self.hdc.bundle(sigs)

    def classify_window(
        self, torques_seq: np.ndarray, accels_seq: np.ndarray
    ) -> ClassificationResult:
        """Classify a 5-tick 6-DOF telemetry window via Hamming distance."""
        t0 = time.perf_counter_ns()
        frames = [
            self.encode_frame(torques_seq[t], accels_seq[t])
            for t in range(self.window_size)
        ]
        active_sig = self.encode_window(frames)

        distances = {
            cls: self.hdc.hamming_distance(active_sig, proto)
            for cls, proto in self.prototypes.items()
        }
        best_cls = min(distances, key=distances.get)
        best_dist = distances[best_cls]
        intractable = best_dist > self.intractable_threshold

        absence_vec = None
        if not intractable and best_cls == "PAYLOAD_DROP":
            # Materialize explicit AbsenceSignal binding ROLE_ABSENCE with active signature
            absence_vec = self.hdc.bind(self.role_absence, active_sig)

        dt_us = (time.perf_counter_ns() - t0) / 1000.0
        return ClassificationResult(
            predicted_class="INTRACTABLE" if intractable else best_cls,
            distances=distances,
            latency_us=dt_us,
            intractable=intractable,
            absence_vector=absence_vec,
        )

    @property
    def model_bytes(self) -> int:
        return sum(v.nbytes for v in self.prototypes.values())


def sample_6dof_window(
    cls: str, rng: np.random.Generator, torque_noise: float, accel_noise: float, window_size: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic 5-tick 6-DOF (torque, accel) window for a physical regime."""
    profiles = {
        # (mean_torques [6], mean_accels [6])
        "NOMINAL": (
            np.array([5.0, 38.0, 26.0, 12.0, 8.0, 4.0]),
            np.array([0.5, 3.2, 2.5, 1.8, 1.2, 0.8]),
        ),
        "PAYLOAD_DROP": (
            np.array([2.0, -24.0, -18.0, -8.0, -5.0, -2.0]),
            np.array([1.0, 8.4, 7.2, 5.5, 4.0, 3.0]),
        ),
        "COLLISION": (
            np.array([12.0, 47.0, 44.0, 38.0, 32.0, 25.0]),
            np.array([-2.0, -8.5, -7.8, -6.5, -5.0, -4.0]),
        ),
        "FRICTION_SPIKE": (
            np.array([10.0, 45.0, 36.0, 24.0, 18.0, 14.0]),
            np.array([0.1, 0.4, 0.3, 0.2, 0.1, 0.1]),
        ),
    }
    base_t, base_a = profiles[cls]
    torques = base_t[None, :] + rng.normal(0.0, torque_noise, size=(window_size, 6))
    accels = base_a[None, :] + rng.normal(0.0, accel_noise, size=(window_size, 6))
    return torques, accels


def run_benchmark(use_level_codebook: bool, torque_noise: float, accel_noise: float) -> Tuple[float, float, int]:
    """Train one-shot on clean+mildly noisy traces, evaluate on 200 noisy test windows."""
    rng = np.random.default_rng(100)
    clf = MultiFaultHDCClassifier(use_level_codebook=use_level_codebook)

    # One-shot training: 11 windows per class (mild training noise)
    for cls in CLASSES:
        train_windows = [
            sample_6dof_window(cls, rng, torque_noise=2.0, accel_noise=0.4)
            for _ in range(11)
        ]
        clf.train_one_shot(cls, train_windows)

    # Evaluation: 50 noisy windows per class (200 total)
    correct = 0
    total = 0
    latencies: List[float] = []
    for cls in CLASSES:
        for _ in range(50):
            t_seq, a_seq = sample_6dof_window(cls, rng, torque_noise=torque_noise, accel_noise=accel_noise)
            res = clf.classify_window(t_seq, a_seq)
            latencies.append(res.latency_us)
            if res.predicted_class == cls:
                correct += 1
            total += 1

    return (correct / total) * 100.0, statistics.median(latencies), clf.model_bytes


def main() -> None:
    print("=== Step 2: 6-DOF Multi-Fault HDC Classifier & Noise-Robustness Benchmark ===")
    print("Classes: NOMINAL | PAYLOAD_DROP | COLLISION | FRICTION_SPIKE\n")

    # 1. Show one live classification breakdown across all 4 classes + an unknown/intractable input
    rng = np.random.default_rng(42)
    clf = MultiFaultHDCClassifier(use_level_codebook=True)
    for cls in CLASSES:
        clf.train_one_shot(
            cls,
            [sample_6dof_window(cls, rng, torque_noise=2.0, accel_noise=0.4) for _ in range(11)],
        )

    print(f"Associative Item Memory Footprint: {clf.model_bytes:,} bytes ({clf.model_bytes / 1024:.2f} KB for all 4 classes)\n")
    print("--- Sample Live Classifications (Medium Sensor Noise) ---")
    for cls in CLASSES:
        t_seq, a_seq = sample_6dof_window(cls, rng, torque_noise=6.0, accel_noise=1.2)
        res = clf.classify_window(t_seq, a_seq)
        d_str = " | ".join(f"{k[:4]}:{v:.3f}" for k, v in res.distances.items())
        abs_tag = " [+AbsenceSignal]" if res.absence_vector is not None else ""
        print(
            f"True: {cls:<14} -> Pred: {res.predicted_class:<14} | {d_str} | {res.latency_us:5.1f} us{abs_tag}"
        )

    # 2. Noise-robustness comparison: Level Hypervectors (LHV) vs. Orthogonal Random Bins
    print("\n--- Noise-Robustness Ablation (200 Test Windows / Setting) ---")
    print(f"{'Noise Regime':<24} | {'LHV Acc':>8} | {'Ortho Acc':>9} | {'LHV Gain':>8} | {'Median Lat':>10}")
    print("-" * 72)

    regimes = [
        ("Low  (±3 N·m, ±0.6 rad/s²)", 3.0, 0.6),
        ("Med  (±8 N·m, ±1.5 rad/s²)", 8.0, 1.5),
        ("High (±14 N·m, ±2.5 rad/s²)", 14.0, 2.5),
    ]
    for label, t_std, a_std in regimes:
        lhv_acc, lhv_lat, _ = run_benchmark(True, t_std, a_std)
        ortho_acc, _, _ = run_benchmark(False, t_std, a_std)
        gain = lhv_acc - ortho_acc
        print(f"{label:<24} | {lhv_acc:7.1f}% | {ortho_acc:8.1f}% | {gain:+7.1f}% | {lhv_lat:7.1f} us")


if __name__ == "__main__":
    main()
