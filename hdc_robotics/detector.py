"""Pure-Python deterministic HDC payload-drop reflex supervisor.

Shared core used by both the standalone simulator demo and the ROS 2 supervisory node.
Runs entirely on standard CPUs with zero GPU or cloud dependencies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Deque, Optional, Sequence
import numpy as np

from .algebra import HDCAlgebra


@dataclass(frozen=True)
class DetectorResult:
    """Structured audit record emitted for each processed telemetry frame."""

    ready: bool
    payload_drop: bool
    hamming_distance: float
    torque_bin: int
    accel_bin: int
    latency_us: float
    absence_vector: Optional[np.ndarray] = None
    expected_torque_bin: Optional[int] = None


class PayloadDropSupervisor:
    """Deterministic 10,000-bit HDC causal telemetry monitor for a robotic joint."""

    def __init__(
        self,
        dim: int = 10000,
        seed: int = 2026,
        window_size: int = 5,
        anomaly_threshold: Optional[float] = None,
        torque_min: float = -50.0,
        torque_max: float = 50.0,
        accel_min: float = -10.0,
        accel_max: float = 10.0,
        num_bins: int = 10,
        nominal_torque_bin: int = 8,
        nominal_accel_bin: int = 6,
        absence_torque_bin_max: int = 2,
        use_level_codebook: bool = True,
    ) -> None:
        self.dim = dim
        self.hdc = HDCAlgebra(dim=dim, seed=seed)
        self.window_size = window_size
        self.use_level_codebook = use_level_codebook
        # Correlated LHV codebooks separate noise (d_H ~ 0.06) from drops (d_H ~ 0.41)
        self.anomaly_threshold = (
            anomaly_threshold
            if anomaly_threshold is not None
            else (0.32 if use_level_codebook else 0.42)
        )
        self.t_min = torque_min
        self.t_max = torque_max
        self.a_min = accel_min
        self.a_max = accel_max
        self.num_bins = num_bins
        self.expected_torque_bin = nominal_torque_bin
        self.absence_torque_bin_max = absence_torque_bin_max

        # Structural role markers
        self.role_torque = self.hdc.generate_basis_vector()
        self.role_accel = self.hdc.generate_basis_vector()
        self.role_absence = self.hdc.generate_basis_vector()

        # Quantization codebooks (LHV by default for noise resilience; orthogonal for ablation)
        if use_level_codebook:
            self.torque_codebook = self.hdc.generate_level_codebook(self.num_bins)
            self.accel_codebook = self.hdc.generate_level_codebook(self.num_bins)
        else:
            self.torque_codebook = [
                self.hdc.generate_basis_vector() for _ in range(self.num_bins)
            ]
            self.accel_codebook = [
                self.hdc.generate_basis_vector() for _ in range(self.num_bins)
            ]

        # Pre-bind role markers to codebook bins for zero-allocation hot-path lookup
        self._bound_torque = [
            self.hdc.bind(self.role_torque, vec) for vec in self.torque_codebook
        ]
        self._bound_accel = [
            self.hdc.bind(self.role_accel, vec) for vec in self.accel_codebook
        ]

        # Calibrate default nominal loaded trajectory signature
        nominal_step = self.hdc.bind(
            self._bound_torque[nominal_torque_bin],
            self._bound_accel[nominal_accel_bin],
        )
        self.nominal_signature = self.hdc.bundle(
            [self.hdc.permute(nominal_step, shift=i) for i in range(self.window_size)]
        )

        # Rolling temporal state (O(1) circular buffer)
        self.telemetry_history: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self.prev_velocity: Optional[float] = None
        self.prev_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Clear rolling telemetry history and derivative state."""
        self.telemetry_history.clear()
        self.prev_velocity = None
        self.prev_timestamp = None

    def quantize(self, value: float, min_val: float, max_val: float) -> int:
        """Discretize a continuous telemetry scalar into a codebook bin index."""
        clamped = max(min_val, min(value, max_val))
        normalized = (clamped - min_val) / (max_val - min_val)
        return int(normalized * (self.num_bins - 1))

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> np.ndarray:
        """One-shot online calibration of the nominal loaded trajectory signature.

        Bundles observed nominal windows directly into Track B hyperspace with
        zero gradient updates or offline retraining.
        """
        if len(efforts) < self.window_size:
            raise ValueError(
                f"Need at least {self.window_size} samples to calibrate nominal signature."
            )
        if not (len(efforts) == len(velocities) == len(timestamps)):
            raise ValueError("efforts, velocities, and timestamps must have equal length.")

        step_vectors = []
        torque_bins = []
        prev_v: Optional[float] = None
        prev_t: Optional[float] = None

        for eff, vel, ts in zip(efforts, velocities, timestamps):
            accel = 0.0
            if prev_v is not None and prev_t is not None and ts > prev_t:
                accel = (vel - prev_v) / (ts - prev_t)
            prev_v, prev_t = vel, ts

            t_bin = self.quantize(eff, self.t_min, self.t_max)
            a_bin = self.quantize(accel, self.a_min, self.a_max)
            torque_bins.append(t_bin)
            step_vectors.append(
                self.hdc.bind(self._bound_torque[t_bin], self._bound_accel[a_bin])
            )

        # Build holographic window signatures across the calibration slice
        window_sigs = []
        for idx in range(self.window_size - 1, len(step_vectors)):
            window = step_vectors[idx - self.window_size + 1 : idx + 1]
            permuted = [self.hdc.permute(vec, shift=i) for i, vec in enumerate(window)]
            window_sigs.append(self.hdc.bundle(permuted))

        # Use odd count for clean majority tie-breaking
        if len(window_sigs) % 2 == 0 and len(window_sigs) > 1:
            window_sigs = window_sigs[:-1]

        self.nominal_signature = self.hdc.bundle(window_sigs)
        self.expected_torque_bin = int(round(sum(torque_bins) / len(torque_bins)))
        self.reset()
        return self.nominal_signature

    def materialize_absence_vector(
        self, expected_torque_bin: int, active_signature: np.ndarray
    ) -> np.ndarray:
        """Materialize a first-class, invertible AbsenceSignal hypervector.

        Binds ROLE_ABSENCE with the expected-but-missing counter-torque vector
        and the active temporal signature so downstream Socratic Critics can
        deterministically unwind the exact missing premise.
        """
        v_expected = self._bound_torque[expected_torque_bin]
        return self.hdc.bind(
            self.role_absence, self.hdc.bind(v_expected, active_signature)
        )

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        """Ingest one telemetry sample and run the Track B deterministic reflex audit.

        If `expected_effort` is provided (e.g., from a gravity-compensation model),
        the expected counter-torque bin is updated dynamically for absence auditing.
        """
        t_start_ns = time.perf_counter_ns()

        # Numerical angular acceleration
        current_accel = 0.0
        if self.prev_velocity is not None and self.prev_timestamp is not None:
            dt = timestamp - self.prev_timestamp
            if dt > 0.0:
                current_accel = (velocity - self.prev_velocity) / dt

        self.prev_velocity = velocity
        self.prev_timestamp = timestamp

        # 1. Quantization & Pre-Bound Role Lookup
        t_bin = self.quantize(effort, self.t_min, self.t_max)
        a_bin = self.quantize(current_accel, self.a_min, self.a_max)
        step_vector = self.hdc.bind(
            self._bound_torque[t_bin], self._bound_accel[a_bin]
        )

        # 2. Rolling Temporal Buffer Update (O(1) deque)
        self.telemetry_history.append(step_vector)
        if len(self.telemetry_history) < self.window_size:
            t_elapsed_us = (time.perf_counter_ns() - t_start_ns) / 1000.0
            return DetectorResult(
                ready=False,
                payload_drop=False,
                hamming_distance=0.0,
                torque_bin=t_bin,
                accel_bin=a_bin,
                latency_us=t_elapsed_us,
            )

        # 3. Holographic Temporal Aggregation (bit-packed permute + bit-sliced bundle)
        permuted_steps = [
            self.hdc.permute(vec, shift=i)
            for i, vec in enumerate(self.telemetry_history)
        ]
        active_signature = self.hdc.bundle(permuted_steps)

        # 4. Hamming Distance Anomaly Audit
        dist = self.hdc.hamming_distance(active_signature, self.nominal_signature)

        # 5. Socratic Absence Verification & First-Class AbsenceSignal Materialization
        exp_t_bin = (
            self.quantize(expected_effort, self.t_min, self.t_max)
            if expected_effort is not None
            else self.expected_torque_bin
        )
        payload_drop = (
            dist > self.anomaly_threshold and t_bin <= self.absence_torque_bin_max
        )
        absence_vec = (
            self.materialize_absence_vector(exp_t_bin, active_signature)
            if payload_drop
            else None
        )

        t_elapsed_us = (time.perf_counter_ns() - t_start_ns) / 1000.0

        return DetectorResult(
            ready=True,
            payload_drop=payload_drop,
            hamming_distance=dist,
            torque_bin=t_bin,
            accel_bin=a_bin,
            latency_us=t_elapsed_us,
            absence_vector=absence_vec,
            expected_torque_bin=exp_t_bin if payload_drop else None,
        )
