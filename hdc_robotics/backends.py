"""Pluggable supervisory backends for ROS 2 and benchmark harnesses.

Provides a vendor-neutral `SupervisorBackend` protocol so the ROS 2 node can
switch cleanly between ALI's open-source local HDC reference prototype and a
remote HTTP/JSON evaluation endpoint (or a future local edge daemon) without
modifying node logic or mixing proprietary engine code into this repository.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Protocol, Sequence, runtime_checkable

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
    """Factory for selecting a local HDC or HTTP/JSON supervisory backend."""
    mode = backend.strip().lower()
    if mode == "local":
        return LocalHDCSupervisorBackend(**local_kwargs)
    if mode == "http":
        return HTTPJSONSupervisorBackend(
            endpoint_url=endpoint_url,
            calibrate_url=calibrate_url or None,
            api_key_env=api_key_env or None,
            timeout_sec=timeout_sec,
            fail_closed=fail_closed,
        )
    raise ValueError(f"Unsupported backend '{backend}'. Expected 'local' or 'http'.")
