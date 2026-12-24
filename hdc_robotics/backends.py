"""Pluggable supervisory backends for ROS 2 and benchmark harnesses.

Provides a vendor-neutral `SupervisorBackend` protocol so the ROS 2 node can
switch cleanly between ALI's open-source local HDC reference prototype and a
remote HTTP/JSON evaluation endpoint (or a future local edge daemon) without
modifying node logic or mixing proprietary engine code into this repository.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Protocol, Sequence, runtime_checkable

from .cpp_kernel import CppPayloadDropSupervisor, is_cpp_kernel_available
from .detector import DetectorResult, PayloadDropSupervisor


@runtime_checkable
class SupervisorBackend(Protocol):
    """Common interface implemented by all deterministic reflex backends."""

    expected_torque_bin: int

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> Any:
        """One-shot online calibration from nominal loaded trajectory samples."""
        ...

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        """Evaluate one telemetry sample and return a structured audit record."""
        ...

    def reset(self) -> None:
        """Clear rolling temporal state between episodes or runs."""
        ...


class LocalHDCSupervisorBackend:
    """Default local backend wrapping ALI's pure-Python 10,000-bit HDC prototype."""

    def __init__(self, **supervisor_kwargs: Any) -> None:
        self._supervisor = PayloadDropSupervisor(**supervisor_kwargs)

    @property
    def expected_torque_bin(self) -> int:
        return self._supervisor.expected_torque_bin

    @expected_torque_bin.setter
    def expected_torque_bin(self, value: int) -> None:
        self._supervisor.expected_torque_bin = value

    @property
    def supervisor(self) -> PayloadDropSupervisor:
        return self._supervisor

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> Any:
        return self._supervisor.calibrate_nominal(efforts, velocities, timestamps)

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        return self._supervisor.step(
            effort=effort,
            velocity=velocity,
            timestamp=timestamp,
            expected_effort=expected_effort,
        )

    def reset(self) -> None:
        self._supervisor.reset()


class HTTPJSONSupervisorBackend:
    """Generic HTTP/JSON backend for remote evaluation APIs or local edge daemons.

    Expects an endpoint accepting JSON POST requests:
      - `POST <endpoint_url>` with `{"effort", "velocity", "timestamp", "expected_effort"}`
      - Optional `POST <calibrate_url>` with `{"efforts", "velocities", "timestamps"}`
    """

    def __init__(
        self,
        endpoint_url: str,
        calibrate_url: Optional[str] = None,
        api_key_env: Optional[str] = None,
        timeout_sec: float = 0.25,
        fail_closed: bool = False,
    ) -> None:
        if not endpoint_url:
            raise ValueError("endpoint_url is required for HTTPJSONSupervisorBackend.")
        self.endpoint_url = endpoint_url
        self.calibrate_url = calibrate_url
        self.api_key_env = api_key_env
        self.timeout_sec = timeout_sec
        self.fail_closed = fail_closed
        self.expected_torque_bin: int = 0

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            token = os.environ.get(self.api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers=self._headers(), method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> Optional[Dict[str, Any]]:
        if not self.calibrate_url:
            return None
        resp = self._post_json(
            self.calibrate_url,
            {
                "efforts": [float(x) for x in efforts],
                "velocities": [float(x) for x in velocities],
                "timestamps": [float(x) for x in timestamps],
            },
        )
        if "expected_torque_bin" in resp:
            self.expected_torque_bin = int(resp["expected_torque_bin"])
        return resp

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter_ns()
        payload: Dict[str, Any] = {
            "effort": float(effort),
            "velocity": float(velocity),
            "timestamp": float(timestamp),
        }
        if expected_effort is not None:
            payload["expected_effort"] = float(expected_effort)

        try:
            resp = self._post_json(self.endpoint_url, payload)
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return DetectorResult(
                ready=bool(resp.get("ready", True)),
                payload_drop=bool(resp.get("payload_drop", False)),
                hamming_distance=float(resp.get("hamming_distance", 0.0)),
                torque_bin=int(resp.get("torque_bin", 0)),
                accel_bin=int(resp.get("accel_bin", 0)),
                latency_us=float(resp.get("latency_us", elapsed_us)),
                absence_vector=None,
                expected_torque_bin=(
                    int(resp["expected_torque_bin"])
                    if resp.get("expected_torque_bin") is not None
                    else None
                ),
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
            return DetectorResult(
                ready=False,
                payload_drop=self.fail_closed,
                hamming_distance=0.0,
                torque_bin=0,
                accel_bin=0,
                latency_us=elapsed_us,
                absence_vector=None,
                expected_torque_bin=None,
            )

    def reset(self) -> None:
        return None


class ActiveInferenceSupervisorBackend:
    """Homeostatic Active Inference / Predictive Coding supervisory backend.

    Models payload detachment as sustained precision-weighted proprioceptive
    prediction error (variational free energy) between sensed joint torque and
    the calibrated homeostatic holding setpoint ``mu_prior``.

    Designed as a pure-Python/stdlib starter comparator for the pluggable
    ``SupervisorBackend`` protocol so Active Inference researchers can evaluate
    and iterate on the exact same frozen 1,000 Hz MuJoCo and ROS 2 traces as
    the deterministic HDC supervisor.
    """

    def __init__(
        self,
        *,
        prior_precision: float = 0.08,
        learning_rate: float = 0.35,
        surprise_threshold: float = 1.65,
        min_obs_std: float = 3.0,
        spike_clip_sigma: float = 2.5,
        min_confirm_steps: int = 3,
    ) -> None:
        self.prior_precision = float(prior_precision)
        self.learning_rate = float(learning_rate)
        self.surprise_threshold = float(surprise_threshold)
        self.min_obs_std = float(min_obs_std)
        self.spike_clip_sigma = float(spike_clip_sigma)
        self.min_confirm_steps = int(min_confirm_steps)

        self.expected_torque_bin: int = 0
        self.mu_prior: float = 0.0
        self.obs_std: float = self.min_obs_std
        self.sensory_precision: float = 1.0 / (self.obs_std ** 2)
        self._mu: float = 0.0
        self._calibrated: bool = False
        self._consec_high_fe: int = 0

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> Dict[str, float]:
        if len(efforts) == 0:
            raise ValueError("calibrate_nominal requires at least one effort sample.")
        vals = [float(x) for x in efforts]
        n = len(vals)
        mean_val = sum(vals) / n
        var_val = sum((x - mean_val) ** 2 for x in vals) / max(1, n - 1)
        std_val = max(self.min_obs_std, math.sqrt(var_val))

        self.mu_prior = mean_val
        self.obs_std = std_val
        self.sensory_precision = 1.0 / (std_val ** 2)
        self._mu = mean_val
        self._calibrated = True
        self._consec_high_fe = 0
        self.expected_torque_bin = int(round(mean_val))
        return {
            "mu_prior": self.mu_prior,
            "obs_std": self.obs_std,
            "sensory_precision": self.sensory_precision,
        }

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        t0 = time.perf_counter_ns()
        y = float(effort)
        prior = float(expected_effort) if expected_effort is not None else self.mu_prior
        if not self._calibrated:
            self.mu_prior = y
            self._mu = y
            self._calibrated = True

        # Precision-weighted prediction error with Huber-style clipping for 1-ms EMI spikes
        raw_err = y - self._mu
        clip_bound = self.spike_clip_sigma * self.obs_std
        clipped_err = max(-clip_bound, min(clip_bound, raw_err))
        kalman_like_gain = self.sensory_precision / (
            self.sensory_precision + self.prior_precision
        )
        # Variational belief update toward sensed torque
        self._mu = self._mu + self.learning_rate * kalman_like_gain * clipped_err

        # Directional homeostatic free energy for unexpected counter-torque absence
        deficit = max(0.0, prior - self._mu)
        z_deficit = deficit / self.obs_std
        free_energy = 0.5 * (z_deficit ** 2)

        if free_energy >= self.surprise_threshold:
            self._consec_high_fe += 1
        else:
            self._consec_high_fe = 0

        is_drop = self._consec_high_fe >= self.min_confirm_steps
        # Map free energy monotonically to [0, 1] for unified DetectorResult audit schema
        normalized_surprise = 1.0 - math.exp(-free_energy / max(1e-6, self.surprise_threshold))
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

        return DetectorResult(
            ready=True,
            payload_drop=is_drop,
            hamming_distance=float(normalized_surprise),
            torque_bin=int(round(y)),
            accel_bin=int(round(float(velocity) * 10.0)),
            latency_us=elapsed_us,
            absence_vector=None,
            expected_torque_bin=self.expected_torque_bin if is_drop else None,
        )

    def reset(self) -> None:
        self._mu = self.mu_prior
        self._consec_high_fe = 0


class CppHDCSupervisorBackend:
    """Native C++20 SIMD (AVX-512 / AVX2 / ARM NEON) 10,000-bit HDC backend.

    Bit-identical to ``LocalHDCSupervisorBackend`` while executing the full
    1,000 Hz reflex hot path in native C++20 at sub-microsecond latency.
    """

    def __init__(self, **supervisor_kwargs: Any) -> None:
        self._supervisor = CppPayloadDropSupervisor(**supervisor_kwargs)

    @property
    def simd_backend(self) -> str:
        return self._supervisor.simd_backend

    @property
    def expected_torque_bin(self) -> int:
        return self._supervisor.expected_torque_bin

    @expected_torque_bin.setter
    def expected_torque_bin(self, value: int) -> None:
        self._supervisor.expected_torque_bin = value

    @property
    def supervisor(self) -> PayloadDropSupervisor:
        return self._supervisor.supervisor

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> Any:
        return self._supervisor.calibrate_nominal(efforts, velocities, timestamps)

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        return self._supervisor.step(
            effort=effort,
            velocity=velocity,
            timestamp=timestamp,
            expected_effort=expected_effort,
        )

    def reset(self) -> None:
        self._supervisor.reset()


def create_supervisor_backend(
    backend: str = "local",
    *,
    endpoint_url: str = "",
    calibrate_url: str = "",
    api_key_env: str = "",
    timeout_sec: float = 0.25,
    fail_closed: bool = False,
    **local_kwargs: Any,
) -> SupervisorBackend:
    """Factory for selecting a local HDC, C++20 SIMD HDC, Active Inference, or HTTP/JSON backend."""
    mode = backend.strip().lower()
    if mode == "local":
        return LocalHDCSupervisorBackend(**local_kwargs)
    if mode == "cpp":
        return CppHDCSupervisorBackend(**local_kwargs)
    if mode == "active_inference":
        return ActiveInferenceSupervisorBackend(**local_kwargs)
    if mode == "http":
        return HTTPJSONSupervisorBackend(
            endpoint_url=endpoint_url,
            calibrate_url=calibrate_url or None,
            api_key_env=api_key_env or None,
            timeout_sec=timeout_sec,
            fail_closed=fail_closed,
        )
    raise ValueError(
        f"Unsupported backend '{backend}'. Expected 'local', 'cpp', 'active_inference', or 'http'."
    )
