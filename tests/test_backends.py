"""Unit tests for pluggable supervisory backends (local HDC & HTTP/JSON)."""

from __future__ import annotations

import io
import json
import unittest
from typing import Any, Dict, List
from unittest.mock import patch
import urllib.error

from hdc_robotics.backends import (
    ActiveInferenceSupervisorBackend,
    HTTPJSONSupervisorBackend,
    LocalHDCSupervisorBackend,
    SupervisorBackend,
    create_supervisor_backend,
)
from hdc_robotics.detector import PayloadDropSupervisor


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class TestSupervisorBackends(unittest.TestCase):
    def test_local_backend_parity_with_supervisor(self) -> None:
        direct = PayloadDropSupervisor(dim=10000, seed=2026)
        backend = create_supervisor_backend("local", dim=10000, seed=2026)
        self.assertIsInstance(backend, LocalHDCSupervisorBackend)
        self.assertIsInstance(backend, SupervisorBackend)

        efforts = [35.0] * 10 + [-35.0] * 10
        velocities = [0.5] * 20
        timestamps = [i * 0.001 for i in range(20)]

        for e, v, t in zip(efforts, velocities, timestamps):
            r1 = direct.step(e, v, t)
            r2 = backend.step(e, v, t)
            self.assertEqual(r1.ready, r2.ready)
            self.assertEqual(r1.payload_drop, r2.payload_drop)
            self.assertAlmostEqual(r1.hamming_distance, r2.hamming_distance, places=12)
            self.assertEqual(r1.torque_bin, r2.torque_bin)

    def test_http_backend_step_and_calibration(self) -> None:
        seen_requests: List[Dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0.25) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            seen_requests.append({"url": req.full_url, "body": body})
            if req.full_url.endswith("/calibrate"):
                resp = {"status": "ok", "expected_torque_bin": 7}
            else:
                is_drop = float(body["effort"]) < 0.0
                resp = {
                    "ready": True,
                    "payload_drop": is_drop,
                    "hamming_distance": 0.42 if is_drop else 0.04,
                    "torque_bin": 1 if is_drop else 8,
                    "accel_bin": 5,
                    "expected_torque_bin": 8 if is_drop else None,
                }
            return _FakeHTTPResponse(json.dumps(resp).encode("utf-8"))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            backend = create_supervisor_backend(
                "http",
                endpoint_url="http://127.0.0.1:8080/step",
                calibrate_url="http://127.0.0.1:8080/calibrate",
                timeout_sec=1.0,
            )
            self.assertIsInstance(backend, HTTPJSONSupervisorBackend)
            self.assertIsInstance(backend, SupervisorBackend)

            backend.calibrate_nominal(
                [35.0] * 5, [0.5] * 5, [i * 0.001 for i in range(5)]
            )
            self.assertEqual(backend.expected_torque_bin, 7)

            nom = backend.step(35.0, 0.5, 0.010)
            self.assertTrue(nom.ready)
            self.assertFalse(nom.payload_drop)

            drop = backend.step(-20.0, 1.2, 0.011, expected_effort=35.0)
            self.assertTrue(drop.ready)
            self.assertTrue(drop.payload_drop)
            self.assertEqual(drop.expected_torque_bin, 8)
            self.assertEqual(len(seen_requests), 3)

    def test_http_backend_unreachable_fails_open_by_default(self) -> None:
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("connection refused"),
        ):
            backend = create_supervisor_backend(
                "http",
                endpoint_url="http://127.0.0.1:1/unreachable",
                timeout_sec=0.1,
                fail_closed=False,
            )
            res = backend.step(35.0, 0.5, 0.010)
            self.assertFalse(res.ready)
            self.assertFalse(res.payload_drop)

    def test_active_inference_backend_rejects_emi_spike_and_detects_drop(self) -> None:
        backend = create_supervisor_backend("active_inference")
        self.assertIsInstance(backend, ActiveInferenceSupervisorBackend)
        self.assertIsInstance(backend, SupervisorBackend)

        # Calibrate on nominal ~65 N·m holding torque with realistic noise
        nom_efforts = [65.0 + ((-1) ** i) * 3.0 for i in range(40)]
        backend.calibrate_nominal(nom_efforts, [0.4] * 40, [i * 0.001 for i in range(40)])

        # Single-tick -28 N·m EMI spike should not trigger a drop
        for step in range(20):
            eff = 37.0 if step == 10 else 65.0
            res = backend.step(eff, 0.4, 0.04 + step * 0.001)
            self.assertFalse(res.payload_drop)

        # Sustained payload drop (~40 N·m) should trigger within a few ticks
        triggered = False
        for step in range(20):
            res = backend.step(40.0, 0.4, 0.06 + step * 0.001)
            if res.payload_drop:
                triggered = True
                break
        self.assertTrue(triggered)

    def test_invalid_backend_raises(self) -> None:
        with self.assertRaises(ValueError):
            create_supervisor_backend("unknown")


if __name__ == "__main__":
    unittest.main()
