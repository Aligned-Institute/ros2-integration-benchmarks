#!/usr/bin/env python3
"""Step 3 — Real 1,000 Hz MuJoCo 6-DOF Robotic Arm Payload-Drop PoC.

Replaces synthetic data with genuine Newtonian physics (MuJoCo 1,000 Hz):
  - 6-DOF industrial manipulator lifting a 2.5 kg physical payload cube under gravity
  - One-shot online HDC calibration during nominal loaded ascent
  - Mid-lift physical payload detachment (releasing the MuJoCo weld constraint)
  - Real-time Track B 10,000-bit HDC absence detection & emergency-stop actuation
  - Side-by-side joint over-travel comparison: HDC Reflex vs. 100 ms VLA Latency

Run headless (default):
    .venv/bin/python sandbox/step3_mujoco_arm_poc.py
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdc_robotics.detector import PayloadDropSupervisor

# Self-contained 6-DOF manipulator + 2.5 kg physical payload cube (MJCF XML)
ARM_MJCF = """
<mujoco model="hdc_6dof_arm">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="RK4"/>

  <default>
    <joint damping="1.5" armature="0.05"/>
    <geom contype="1" conaffinity="1" friction="0.8 0.1 0.1"/>
  </default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>

    <!-- 6-DOF Industrial Arm Base -->
    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.10 0.05" rgba="0.2 0.25 0.3 1" mass="5.0"/>

      <!-- Joint 0: Base Yaw -->
      <body name="link1" pos="0 0 0.10">
        <joint name="j0_yaw" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.15" size="0.06" mass="3.0" rgba="0.15 0.35 0.55 1"/>

        <!-- Joint 1: Shoulder Pitch (Primary Load-Bearing Joint) -->
        <body name="link2" pos="0 0 0.15">
          <joint name="j1_shoulder" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
          <geom type="capsule" fromto="0 0 0 0.45 0 0" size="0.05" mass="3.5" rgba="0.2 0.45 0.65 1"/>

          <!-- Joint 2: Elbow Pitch -->
          <body name="link3" pos="0.45 0 0">
            <joint name="j2_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4"/>
            <geom type="capsule" fromto="0 0 0 0.38 0 0" size="0.042" mass="2.2" rgba="0.25 0.55 0.75 1"/>

            <!-- Joint 3: Wrist Roll -->
            <body name="link4" pos="0.38 0 0">
              <joint name="j3_wroll" type="hinge" axis="1 0 0" range="-3.14 3.14"/>
              <geom type="capsule" fromto="0 0 0 0.08 0 0" size="0.035" mass="0.8" rgba="0.3 0.35 0.4 1"/>

              <!-- Joint 4: Wrist Pitch -->
              <body name="link5" pos="0.08 0 0">
                <joint name="j4_wpitch" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
                <geom type="capsule" fromto="0 0 0 0.08 0 0" size="0.03" mass="0.6" rgba="0.3 0.35 0.4 1"/>

                <!-- Joint 5: Wrist Yaw / Tool Flange -->
                <body name="ee_flange" pos="0.08 0 0">
                  <joint name="j5_wyaw" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                  <geom type="box" size="0.035 0.045 0.035" mass="0.4" rgba="0.9 0.5 0.1 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Physical 2.5 kg Payload Cube -->
    <body name="payload" pos="1.06 0 0.30">
      <freejoint name="payload_free"/>
      <geom name="payload_geom" type="box" size="0.05 0.05 0.05" mass="2.5" rgba="0.85 0.2 0.2 1"/>
    </body>
  </worldbody>

  <!-- Gripper hold modeled as a releasable weld constraint -->
  <equality>
    <weld name="gripper_weld" body1="ee_flange" body2="payload" relpose="0.07 0 0 1 0 0 0"/>
  </equality>

  <actuator>
    <motor name="m0" joint="j0_yaw" gear="1" ctrllimited="true" ctrlrange="-100 100"/>
    <motor name="m1" joint="j1_shoulder" gear="1" ctrllimited="true" ctrlrange="-120 120"/>
    <motor name="m2" joint="j2_elbow" gear="1" ctrllimited="true" ctrlrange="-80 80"/>
    <motor name="m3" joint="j3_wroll" gear="1" ctrllimited="true" ctrlrange="-40 40"/>
    <motor name="m4" joint="j4_wpitch" gear="1" ctrllimited="true" ctrlrange="-40 40"/>
    <motor name="m5" joint="j5_wyaw" gear="1" ctrllimited="true" ctrlrange="-40 40"/>
  </actuator>
</mujoco>
"""


def run_mujoco_trial(
    enable_hdc_estop: bool,
    vla_delay_ms: int = 100,
    drop_step: int = 450,
    total_steps: int = 750,
) -> Dict[str, object]:
    """Run one 1,000 Hz MuJoCo 6-DOF lift-and-drop trial."""
    model = mujoco.MjModel.from_xml_string(ARM_MJCF)
    data = mujoco.MjData(model)

    # Start arm extended horizontally holding the 2.5 kg payload
    q_init = np.array([0.0, 0.15, -0.10, 0.0, 0.0, 0.0])
    data.qpos[:6] = q_init
    mujoco.mj_forward(model, data)

    # PD controller gains (shoulder carries primary gravitational load)
    kp = np.array([60.0, 420.0, 220.0, 25.0, 25.0, 15.0])
    kd = np.array([8.0, 24.0, 14.0, 2.0, 2.0, 1.5])

    # Supervisor monitors real physical shoulder load torque (arm + payload gravity/constraint)
    # and angular velocity/acceleration at 1,000 Hz.
    supervisor = PayloadDropSupervisor(
        dim=10000,
        seed=2026,
        window_size=5,
        torque_min=0.0,
        torque_max=100.0,
        accel_min=-20.0,
        accel_max=20.0,
        num_bins=16,
        anomaly_threshold=0.18,
        absence_torque_bin_max=7,
        use_level_codebook=True,
    )

    cal_start, cal_end = 250, 300
    cal_efforts: List[float] = []
    cal_vels: List[float] = []
    cal_times: List[float] = []
    calibrated = False

    estop_active = False
    estop_step = None
    estop_q_hold = None
    latencies_us: List[float] = []
    shoulder_angle_at_drop = None
    max_overshoot_deg = 0.0
    trace_rows: List[Tuple[int, str, float, float, float, float, str]] = []

    for step in range(total_steps):
        t_sec = step * model.opt.timestep

        # Smooth upward lift target on shoulder pitch (negative q1 lifts arm up)
        q_target = q_init.copy()
        q_target[1] = q_init[1] - 0.45 * min(1.0, t_sec / 0.8)

        # Inject physical 2.5 kg payload detachment at drop_step
        if step == drop_step:
            data.eq_active[0] = 0  # Release gripper weld -> cube falls under gravity!
            shoulder_angle_at_drop = float(data.qpos[1])

        # Compute actuator torques
        if estop_active and estop_q_hold is not None:
            # High-damping safety brake holding current joint configuration
            tau = 450.0 * (estop_q_hold - data.qpos[:6]) - 55.0 * data.qvel[:6]
            tau[1] -= 36.0  # Unloaded arm gravity hold
            tau[2] -= 10.0
        else:
            # Standard PD + loaded-arm feedforward torque (holding arm + 2.5 kg load)
            tau = kp * (q_target - data.qpos[:6]) - kd * data.qvel[:6]
            tau[1] -= 63.0  # Arm (~38 N·m) + 2.5 kg payload (~25 N·m)
            tau[2] -= 22.0

        data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)

        # Measure real physical load torque on Joint 1 (arm gravity + welded payload load).
        # In MuJoCo EOM: M*qacc + qfrc_bias = qfrc_actuator + qfrc_constraint.
        # So total gravitational + payload load resisted by Joint 1 is (-qfrc_bias + qfrc_constraint):
        # ~62 N·m while lifting the 2.5 kg payload, collapsing instantaneously to ~37 N·m upon drop.
        shoulder_load_torque = float(-data.qfrc_bias[1] + data.qfrc_constraint[1])
        shoulder_vel = float(-data.qvel[1])  # Positive = upward lift velocity

        # Track uncontrolled upward whip / joint travel after payload detachment
        if shoulder_angle_at_drop is not None:
            overshoot_rad = max(0.0, shoulder_angle_at_drop - float(data.qpos[1]))
            max_overshoot_deg = max(max_overshoot_deg, float(np.degrees(overshoot_rad)))

        # Phase 1: One-shot online HDC calibration from real MuJoCo loaded ascent
        if cal_start <= step < cal_end:
            cal_efforts.append(shoulder_load_torque)
            cal_vels.append(shoulder_vel)
            cal_times.append(t_sec)
            if step == cal_end - 1:
                supervisor.calibrate_nominal(cal_efforts, cal_vels, cal_times)
                # Set absence threshold strictly below calibrated loaded torque bin
                supervisor.absence_torque_bin_max = max(0, supervisor.expected_torque_bin - 3)
                calibrated = True
            continue

        if not calibrated:
            continue

        # Phase 2: Real-time 1,000 Hz HDC monitoring
        res = supervisor.step(
            effort=shoulder_load_torque,
            velocity=shoulder_vel,
            timestamp=t_sec,
        )
        if res.ready:
            latencies_us.append(res.latency_us)

        # Actuate E-stop depending on mode
        if enable_hdc_estop:
            if res.payload_drop and not estop_active:
                estop_active = True
                estop_step = step
                estop_q_hold = data.qpos[:6].copy()
        else:
            # Simulated 100 ms VLA latency before stopping
            if step >= drop_step + vla_delay_ms and not estop_active:
                estop_active = True
                estop_step = step
                estop_q_hold = data.qpos[:6].copy()

        phase = "NOMINAL_LOADED" if step < drop_step else "PAYLOAD_DROPPED"
        status = "E-STOP [ABSENCE]" if estop_active else "OK"
        if step in (310, 400, 449, 450, 451, 452, 453, 454, 455, 460, 550, 749) or step == estop_step:
            trace_rows.append(
                (step, phase, shoulder_load_torque, res.hamming_distance, res.latency_us, float(data.qpos[8]), status)
            )

    return {
        "estop_step": estop_step,
        "reaction_ms": (estop_step - drop_step) if estop_step is not None else None,
        "median_lat_us": statistics.median(latencies_us) if latencies_us else 0.0,
        "max_overshoot_deg": max_overshoot_deg,
        "expected_bin": supervisor.expected_torque_bin,
        "absence_max_bin": supervisor.absence_torque_bin_max,
        "trace_rows": trace_rows,
    }


def main() -> None:
    print("=== Step 3: Real 1,000 Hz MuJoCo 6-DOF Arm Payload-Drop PoC ===")
    print("Physics: MuJoCo 4.0 (RK4, dt=1 ms, g=-9.81 m/s^2, 2.5 kg physical payload)\n")

    hdc_run = run_mujoco_trial(enable_hdc_estop=True)
    vla_run = run_mujoco_trial(enable_hdc_estop=False, vla_delay_ms=100)

    print(
        f"One-Shot Online Calibration (t=250..300 ms): "
        f"Nominal shoulder load bin = {hdc_run['expected_bin']} | "
        f"Absence trigger <= bin {hdc_run['absence_max_bin']}\n"
    )

    print("--- Live 1,000 Hz MuJoCo Telemetry Trace (HDC Reflex Active) ---")
    print(f"{'Time':>8} | {'Phase':<15} | {'Load τ (N·m)':>12} | {'d_H':>6} | {'HDC Lat':>8} | {'Cube Z':>7} | Status")
    print("-" * 86)
    seen = set()
    for step, phase, load_t, dh, lat, cube_z, status in hdc_run["trace_rows"]:
        if step in seen:
            continue
        seen.add(step)
        print(
            f"{step:5d} ms | {phase:<15} | {load_t:12.2f} | {dh:6.4f} | {lat:5.1f} us | {cube_z:6.3f}m | {status}"
        )

    print("\n=== Head-to-Head Safety Outcome (Identical MuJoCo 2.5 kg Payload Drop) ===")
    print(f"{'Controller':<28} | {'Reaction Time':>14} | {'Joint Overshoot':>16} | {'Compute Latency':>15}")
    print("-" * 82)
    print(
        f"{'HDC Reflex Supervisor (CPU)':<28} | "
        f"{str(hdc_run['reaction_ms']) + ' ms':>14} | "
        f"{hdc_run['max_overshoot_deg']:13.2f} deg | "
        f"{hdc_run['median_lat_us']:12.1f} us"
    )
    print(
        f"{'Baseline VLA (100 ms lag)':<28} | "
        f"{str(vla_run['reaction_ms']) + ' ms':>14} | "
        f"{vla_run['max_overshoot_deg']:13.2f} deg | "
        f"{'100,000.0 us':>15}"
    )


if __name__ == "__main__":
    main()
