# ROS 2 Integration & Benchmarks (`ros2-integration-benchmarks`)

**Open-Source ROS 2 Integration Layer, 1,000 Hz Simulation Testbed & Deterministic Reflex Benchmarks**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![ROS 2 Humble / Jazzy](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-0d9488.svg)](ros2/hdc_payload_drop_detector.py)

> **Part of the [Aligned Sovereign Intelligence Institute](https://aligned-institute.com/neuroai/) NeuroAI & Robotics Research Program — Powered by [o-machine](https://o-machine.com).**
>
> **Scope & IP Notice:** This open-source repository contains ALI's ROS 2 integration layer, 1,000 Hz simulation & fault-injection benchmarking harness, and a standalone pure-Python reference HDC prototype for reproducible testing. It does **not** include the proprietary **o-machine** engine. The **15 µs** reflex latency and **10,000-bit** production engine figures are **[o-machine](https://o-machine.com)** engine metrics.

---

## Overview

Modern robotic manipulation increasingly relies on end-to-end Vision-Language-Action (VLA) models and deep neural policies. While effective for high-level semantic planning, autoregressive neural models suffer from **50–500 ms inference latency**, **catastrophic forgetting**, **15–30W+ GPU power envelopes**, and **probabilistic failure modes** that cannot be formally verified.

In contact-rich physical manipulation — precision grasping, sudden payload detachment, slip recovery, and mechanical disturbance rejection — a 100 ms delay is fatal.

**`ros2-integration-benchmarks`** provides the open-source ROS 2 integration and benchmarking harness for evaluating a bio-inspired, **deterministic Track B reflex layer** alongside the proprietary **[o-machine](https://o-machine.com)** Neuro-Semiotic Reasoning engine:

- **Decouples deliberation from reflexes:** High-level language/vision planners remain off the real-time control loop.
- **Pure bitwise algebra on standard CPUs:** Runs on commodity x86/ARM edge cores (`<1W`–`15W`) with **zero GPUs and zero cloud dependencies**.
- **First-class absence detection:** Inspired by Martin Trajkow's *"Absence as a First-Class Signal"* research behind [o-machine](https://o-machine.com) ([SSRN 6705699](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6705699)), when expected counter-torque fails to materialize during a commanded trajectory, the supervisor emits an explicit `AbsenceSignal` hypervector and fires `/safety/emergency_stop`.
- **Formally auditable & bit-deterministic:** Identical telemetry produces identical bit-packed signatures and Hamming distances across runs.

---

## Architecture

```
Raw 6-DOF Joint Telemetry (/joint_states: effort, velocity, timestamp)
   │
   ▼
Tier 1 — Quantization & Structural Role Binding (XOR)
   │  v_step = (v_role_torque ⊕ v_torque_bin) ⊕ (v_role_accel ⊕ v_accel_bin)
   ▼
Tier 2 — Temporal Permutation (Π^k) & Holographic Bundling (β)
   │  Rolling 5-step cyclic bit-shift buffer aggregated via bitwise majority rule
   ▼
Tier 3 — Hardware POPCNT Hamming Audit & Absence Gate
   │  d_H(v_active, v_nominal) > threshold  AND  torque_bin <= absence_max
   ▼
Committal Gate → /safety/emergency_stop (Bool) & /safety/threat_classification (String)
```

### Track B Mathematical Primitives (`D = 10,000` bits)

1. **Structural Role Binding (`⊕` / Invertible XOR):** `v_bound = v_role ⊕ v_val` — strictly invertible (`v_bound ⊕ v_role = v_val`), preserving directional structure.
2. **Temporal Permutation (`Π^k` / Cyclic Bit Roll):** `Π^k(v) = roll(v, k)` — encodes causal chronology so sequence `A → B` is orthogonal to `B → A`.
3. **Holographic Bundling (`β` / Majority Rule):** Aggregates a rolling window into a single 10,000-bit content-addressable signature.
4. **Distance Verification (Hardware POPCNT):** Evaluates normalized Hamming distance `d_H(v_1, v_2)` over bit-packed integers.

---

## Quickstart (Zero-ROS Standalone Demo)

Run the 1,000 Hz 6-DOF payload-drop simulation and mathematical invariant audit immediately on macOS, Linux, or Windows with Python 3.10+ and NumPy:

```bash
git clone https://github.com/Aligned-Institute/ros2-integration-benchmarks.git
cd ros2-integration-benchmarks
pip install -e ".[dev]"

# 1. Run the standalone 1,000 Hz payload-drop skeleton demo
python3 examples/simulate_payload_drop.py

# 2. Verify the Peer-Review Audit Checklist mathematical invariants
python3 -m unittest discover -s tests -v
```

### Running the ROS 2 Supervisory Node

On Ubuntu 22.04 / 24.04 with **ROS 2 Humble** or **Jazzy** (`rclpy`, `sensor_msgs`, `std_msgs`):

```bash
source /opt/ros/jazzy/setup.bash
python3 ros2/hdc_payload_drop_detector.py
```

- **Subscribes:** `/joint_states` (`sensor_msgs/msg/JointState`)
- **Publishes:** `/safety/emergency_stop` (`std_msgs/msg/Bool`), `/safety/threat_classification` (`std_msgs/msg/String`)

---

## Repository Structure

```text
ros2-integration-benchmarks/
├── hdc_robotics/
│   ├── __init__.py
│   ├── algebra.py                 # Reference 10,000-bit HDCAlgebra (XOR bind, roll permute, majority bundle, POPCNT)
│   └── detector.py                # Reference deterministic PayloadDropSupervisor (CPU-only, zero cloud)
├── ros2/
│   └── hdc_payload_drop_detector.py  # ROS 2 Node wrapping PayloadDropSupervisor
├── examples/
│   └── simulate_payload_drop.py   # Standalone 1,000 Hz 6-DOF payload-detachment skeleton demo
├── tests/
│   └── test_hdc_invariants.py     # Peer-Review Audit Checklist unit tests
├── pyproject.toml
├── LICENSE                        # MIT
└── README.md
```

---

## Comparative Baseline Matrix

| Evaluation Metric | Classical Threshold / EKF | Lightweight Neural Net (VLA) | o-machine Engine (Proprietary) |
| :--- | :--- | :--- | :--- |
| **Inference Latency** | 50 – 150 µs | 25,000 – 100,000 µs (25–100 ms) | **~15 µs** *(o-machine engine metric)* |
| **Compute Requirements** | Single CPU Core (<1 W) | Embedded GPU / Jetson (15–30 W) | **Single CPU Core (<1 W)** |
| **Absence Modeling** | None (Static thresholding) | Implicit / Non-computable | **Explicit (`AbsenceSignal` vector)** |
| **Hallucination / Drift** | Bound by measurement noise | Susceptible to latent drift | **0% (Deterministic algebra)** |
| **Model Verification** | Manual analytic equations | Black-box approximation | **Bitwise auditable proof chain** |
| **Online Adaptation** | Manual parameter tuning | Costly fine-tuning / retraining | **Instantaneous (One-shot binding)** |

*Note: The 15 µs reaction latency and 10,000-bit production engine figures above are [o-machine](https://o-machine.com) engine metrics. The standalone pure-Python reference harness in this repository is provided for open-source ROS 2 integration and reproducible baseline testing.*

---

## Hardware Bill of Materials (Edge Testbed)

| Hardware Layer | Component Specification | Primary Purpose | Power Envelope |
| :--- | :--- | :--- | :--- |
| **Edge Compute** | Raspberry Pi 5 (8GB) or Intel N100 Mini-PC | Executes ROS 2 middleware & supervisory node | 5W – 15W |
| **Robotic Manipulator** | 6-DOF Arm (UR5e, Franka Panda, or xArm) | Physical testbed for disturbance & trajectory execution | 150W – 300W |
| **Sensory Feedback** | Integrated Joint Current & 6-Axis Wrist F/T | High-frequency effort, position, and torque telemetry | Included in arm |
| **Offline Workstation** | Standard x86 PC (8-core CPU, 16GB RAM) | Offline simulation (PyBullet / MuJoCo) & synthesis | 65W – 120W |

---

## 90-Day Execution Roadmap

- **Phase 1 — Simulation Testbed & o-machine Integration (Days 1–30):** 6-DOF PyBullet/MuJoCo environment, 1,000 Hz ROS 2 `/joint_states` bridge, integrating **[o-machine](https://o-machine.com)** with the ROS 2 / MuJoCo testbed, and deterministic baseline verification.
- **Phase 2 — Disturbance Injection & Absence Detection (Days 31–60):** Fault injection suites (2.5 kg sudden payload detachment, mechanical collision, frictional bearing wear), cross-dimensional absence detection, and empirical baseline benchmarking.
- **Phase 3 — Hardware Validation & Peer-Review Packaging (Days 61–90):** Targeted for Phase 3 deployment on physical 6-DOF arm hardware, public synchronized `rosbag2` disturbance dataset, comparative EKF/VLA ablations, and containerized Docker reproducibility suite.

---

## Peer-Review Audit Checklist

- [x] **Bit Dimensionality Integrity:** 10,000-bit basis vectors preserve pseudo-orthogonality (`d_H = 0.50 ± 0.005`).
- [x] **Strict XOR Invertibility:** Role unwinding (`v_bound ⊕ v_role`) recovers constituent feature vectors with zero loss.
- [x] **Temporal Non-Commutativity:** Cyclic permutation ensures sequence `A → B` is orthogonal to `B → A`.
- [x] **Absence as a Primary Vector:** Missing counter-torque materializes an explicit `AbsenceSignal` hypervector.
- [x] **Deterministic Replay:** Identical telemetry arrays yield bit-identical signatures and Hamming distances.
- [x] **Phase 1 o-machine Integration & MuJoCo Benchmarks:** Empirical evaluation completed against 1,000 Hz ROS 2 / MuJoCo testbed.
- [ ] **Phase 3 Containerized Benchmark & `rosbag2` Dataset:** Sealed prospective logs and Docker reproducibility harness (targeted for Phase 3).

---

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Aligned Sovereign Intelligence Institute.
