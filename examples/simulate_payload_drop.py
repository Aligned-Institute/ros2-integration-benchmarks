#!/usr/bin/env python3
"""Standalone 1,000 Hz 6-DOF Manipulator Payload-Drop Skeleton Demo.

Runs on standard Python + NumPy with zero ROS 2, GPU, or cloud dependencies.
Simulates a loaded shoulder-pitch trajectory followed by a sudden 2.5 kg payload
detachment, demonstrating Track B 10,000-bit HDC absence detection and timing.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

# Allow running directly via `python3 examples/simulate_payload_drop.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdc_robotics.detector import PayloadDropSupervisor


def run_simulation() -> None:
    supervisor = PayloadDropSupervisor(
        dim=10000,
        seed=2026,
        window_size=5,
        use_level_codebook=True,
    )

    dt = 0.001  # 1,000 Hz control loop
    total_steps = 40
    drop_step = 20

    print("=== Deterministic 10,000-bit HDC Robotics Reflex Demo ===")
    print("Simulating 1,000 Hz 6-DOF shoulder-pitch joint telemetry...")
    print(f"Window size: {supervisor.window_size} | Anomaly threshold: {supervisor.anomaly_threshold:.2f}\n")

    latencies_us = []
    velocity = 0.0
    first_alert_step = None

    for step_idx in range(total_steps):
        timestamp = step_idx * dt

        if step_idx < drop_step:
            # Nominal loaded trajectory: steady counter-torque (~40 N·m) and smooth acceleration (~3.5 rad/s^2)
            effort = 40.0
            accel_true = 3.5
            phase = "NOMINAL_LOADED"
        else:
            # Sudden 2.5 kg payload detachment: counter-torque collapses to ~-30 N·m (bin <= 2),
            # unloaded arm surges upward in acceleration (~8.5 rad/s^2)
            effort = -30.0
            accel_true = 8.5
            phase = "PAYLOAD_DROPPED"

        velocity += accel_true * dt
        res = supervisor.step(effort=effort, velocity=velocity, timestamp=timestamp)

        if res.ready:
            latencies_us.append(res.latency_us)

        if res.payload_drop and first_alert_step is None:
            first_alert_step = step_idx

        if step_idx in (0, 5, 10, 19, 20, 21, 22, 23, 24, 25, 39) or (
            res.payload_drop and step_idx == first_alert_step
        ):
            status = "EMERGENCY_STOP [ABSENCE DETECTED]" if res.payload_drop else "OK"
            print(
                f"t={timestamp*1000:5.1f} ms | {phase:<15} | "
                f"effort={effort:6.1f} N·m (bin {res.torque_bin}) | "
                f"d_H={res.hamming_distance:.4f} | "
                f"lat={res.latency_us:6.1f} us | {status}"
            )

    print("\n=== Summary ===")
    if first_alert_step is not None:
        reaction_ticks = first_alert_step - drop_step
        print(
            f"Payload drop injected at step {drop_step} ({drop_step * dt * 1000:.1f} ms); "
            f"confirmed at step {first_alert_step} (+{reaction_ticks} ms)."
        )
    else:
        print("WARNING: Payload drop was not detected.")

    if latencies_us:
        print(
            f"Python/NumPy step latency — median: {statistics.median(latencies_us):.1f} us | "
            f"min: {min(latencies_us):.1f} us | max: {max(latencies_us):.1f} us"
        )
        print(
            "(Note: Pure-Python unpack/pack overhead is ~100-300 us; "
            "Phase 1 C++ AVX-512 bit-packed kernels target <20 us end-to-end.)"
        )


if __name__ == "__main__":
    run_simulation()
