# ROS 2 Integration & Benchmarks (`neuro-robotics`)

**Open-Source ROS 2 Integration Layer, 1,000 Hz MuJoCo Simulation Testbed & Deterministic HDC Reflex Benchmarks**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![ROS 2 Humble / Jazzy](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-0d9488.svg)](ros2/hdc_payload_drop_detector.py)
[![CI](https://github.com/Aligned-Institute/ros2-integration-benchmarks/actions/workflows/ci.yml/badge.svg)](https://github.com/Aligned-Institute/ros2-integration-benchmarks/actions/workflows/ci.yml)

> **Part of the [Aligned Sovereign Intelligence Institute](https://aligned-institute.com/neuroai/) NeuroAI & Robotics Research Program — Powered by [o-machine](https://o-machine.com).**
>
> **Scope & IP Notice:** This open-source repository provides ALI's ROS 2 integration layer, 1,000 Hz MuJoCo 4.0 simulation harness, fault-injection benchmarks, and an independent pure-Python reference HDC prototype for reproducible testing. It does **not** contain the proprietary **o-machine** engine. The **15 µs** latency and **10,000-bit** production engine figures are **[o-machine](https://o-machine.com)** engine metrics.

---

## Overview

Modern robotic manipulation increasingly relies on end-to-end Vision-Language-Action (VLA) models and deep neural policies. While effective for high-level semantic planning, autoregressive neural models suffer from **50–500 ms inference latency**, **catastrophic forgetting**, **15–30W+ GPU power envelopes**, and **probabilistic failure modes** that cannot be formally verified.

In contact-rich physical manipulation — precision grasping, sudden payload detachment, slip recovery, and mechanical disturbance rejection — a 100 ms delay is fatal.

This repository provides the open-source ROS 2 integration and benchmarking harness for evaluating a bio-inspired, **deterministic Track B reflex layer** alongside the proprietary **[o-machine](https://o-machine.com)** Neuro-Semiotic Reasoning engine:

- **Decouples deliberation from reflexes:** High-level language/vision planners remain off the real-time control loop.
- **Pure bitwise algebra on standard CPUs:** Runs on commodity x86/ARM edge cores (`<1W`–`15W`) with **zero GPUs and zero cloud dependencies**.
- **First-class absence detection:** When expected counter-torque fails to materialize during a commanded trajectory, the supervisor emits an explicit `AbsenceSignal` hypervector and fires `/safety/emergency_stop`.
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
Tier 3 — Hardware POPCNT Hamming Audit & Socratic Absence Gate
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

## Quickstart (Zero-ROS Standalone & MuJoCo Demos)

Run the 1,000 Hz 6-DOF payload-drop simulation, unit tests, and local MuJoCo physics benchmarks on macOS or Linux:

```bash
git clone https://github.com/Aligned-Institute/ros2-integration-benchmarks.git
cd ros2-integration-benchmarks
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev,sim]"

# 1. Build the C++20 SIMD kernel (AVX-512 / AVX2 / ARM NEON) & verify all 17 tests
make -C cpp all bench
.venv/bin/python -m unittest discover -s tests -v

# 2. Run the standalone 1,000 Hz payload-drop skeleton demo (~32 us/step in pure Python)
.venv/bin/python examples/simulate_payload_drop.py

# 3. Run the Sandbox progression (Primitives -> Multi-Fault -> MuJoCo Physics -> 200-Ep Frozen Suite)
.venv/bin/python sandbox/step1_hdc_playground.py
.venv/bin/python sandbox/step2_multifault_classifier.py
.venv/bin/python sandbox/step3_mujoco_arm_poc.py
.venv/bin/python sandbox/step4_benchmark_baselines.py
.venv/bin/python sandbox/step5_frozen_benchmark_suite.py --episodes 200 --seed 42 --mode multifault

# 4. Optional Physical AI baselines (PyTorch TCN + closed-loop PPO & Diffusion Policy)
#    Requires optional extras: uv pip install --python .venv/bin/python -e ".[dev,sim,rl]"
.venv/bin/python sandbox/step6_physical_ai_baselines.py
```

### Running the ROS 2 Supervisory Node

On Ubuntu 22.04 / 24.04 with **ROS 2 Humble** or **Jazzy** (`rclpy`, `sensor_msgs`, `std_msgs`):

```bash
source /opt/ros/jazzy/setup.bash
# Default: local pure-Python reference HDC backend (or -p backend:=cpp for <2 us C++20 SIMD)
python3 ros2/hdc_payload_drop_detector.py

# Pluggable HTTP/JSON backend (remote evaluation API or local edge daemon)
python3 ros2/hdc_payload_drop_detector.py --ros-args \
  -p backend:=http \
  -p endpoint_url:=http://127.0.0.1:8080/step \
  -p api_key_env:=SUPERVISOR_API_KEY
```

- **Subscribes:** `/joint_states` (`sensor_msgs/msg/JointState`)
- **Publishes:** `/safety/emergency_stop` (`std_msgs/msg/Bool`), `/safety/threat_classification` (`std_msgs/msg/String`)

### One-Command Docker Reproducibility Harness

Run the native C++20 SIMD microbenchmark, full unit test suite (17 tests), and the 20-episode 1,000 Hz MuJoCo 4.0 comparative baseline benchmark (including dual-channel Shoulder Torque + Wrist F/T fusion) in a pinned container:

```bash
docker build -t ros2-integration-benchmarks .
docker run --rm ros2-integration-benchmarks
```

---

## Repository Structure

```text
ros2-integration-benchmarks/
├── cpp/
│   ├── include/hdc_kernel.hpp     # C++20 SIMD C ABI (AVX-512 / AVX2 / ARM NEON)
│   ├── src/hdc_kernel.cpp         # Sub-microsecond 10k-bit bind/permute/bundle5/POPCNT + stateful step()
│   ├── tests/bench_kernel.cpp     # Native 10,000-step microbenchmark (~0.33 us p50)
│   ├── Makefile & CMakeLists.txt
├── hdc_robotics/
│   ├── __init__.py
│   ├── algebra.py                 # 10,000-bit HDCAlgebra (bit-packed permute, bit-sliced N=3/5 bundle, LHV, POPCNT)
│   ├── backends.py                # Pluggable SupervisorBackend protocol (Local, C++20 SIMD, Active Inference, HTTP)
│   ├── cpp_kernel.py              # Zero-dependency ctypes bridge to libhdc_kernel.{dylib,so}
│   └── detector.py                # PayloadDropSupervisor (LHV codebooks, one-shot calibration, invertible AbsenceSignal)
├── ros2/
│   └── hdc_payload_drop_detector.py  # ROS 2 Node (BEST_EFFORT SensorData QoS + pluggable backend & online calibration)
├── examples/
│   └── simulate_payload_drop.py   # Standalone 1,000 Hz 6-DOF payload-detachment skeleton demo
├── sandbox/
│   ├── step1_hdc_playground.py    # Interactive 10k-bit primitives, capacity curve & absence unwinding
│   ├── step2_multifault_classifier.py # 6-DOF 4-class associative memory (5 KB) + LHV vs. Orthogonal noise ablation
│   ├── step3_mujoco_arm_poc.py    # Real 1,000 Hz MuJoCo 4.0 6-DOF arm lifting & dropping a 2.5 kg cube
│   ├── step4_benchmark_baselines.py   # 20-episode MuJoCo smoke test: Threshold vs. Kalman vs. GRU vs. HDC (+Wrist F/T)
│   ├── step5_frozen_benchmark_suite.py # 200+ episode frozen (.npz + SHA-256) multi-fault suite + C++20 & Active Inference replay
│   └── step6_physical_ai_baselines.py  # PyTorch TCN + closed-loop PPO (50 Hz) & Diffusion Policy (20 Hz) vs. +1kHz HDC
├── tests/
│   ├── test_hdc_invariants.py     # 9 Peer-Review Audit Checklist unit tests
│   ├── test_backends.py           # 5 pluggable backend parity, Active Inference & HTTP/JSON adapter unit tests
│   └── test_cpp_kernel.py         # 3 bit-exact C++20 SIMD parity & <20 us p99 latency verification tests
├── .github/workflows/ci.yml       # GitHub Actions CI (Python 3.10 & 3.12)
├── Dockerfile                     # Pinned reproducibility container (tests + MuJoCo benchmark)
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

*Note: The 15 µs reaction latency and 10,000-bit production substrate figures above are [o-machine](https://o-machine.com) engine metrics. The standalone open-source Python reference harness included in this repository runs at ~32–38 µs/step for local simulation and baseline comparison.*

---

## Hardware Bill of Materials (Edge Testbed)

| Hardware Layer | Component Specification | Primary Purpose | Power Envelope |
| :--- | :--- | :--- | :--- |
| **Edge Compute** | Raspberry Pi 5 (8GB) or Intel N100 Mini-PC | Executes HDC supervisory node & ROS 2 middleware | 5W – 15W |
| **Robotic Manipulator** | 6-DOF Arm (UR5e, Franka Panda, or xArm) | Physical testbed for disturbance & trajectory execution | 150W – 300W |
| **Sensory Feedback** | Integrated Joint Current & 6-Axis Wrist F/T | High-frequency effort, position, and torque telemetry | Included in arm |
| **Offline Workstation** | Standard x86 PC (8-core CPU, 16GB RAM) | Offline simulation (PyBullet / MuJoCo) & synthesis | 65W – 120W |

---

## 90-Day Execution Roadmap

- **Phase 1 — Simulation Testbed & o-machine Integration (Days 1–30):** 6-DOF PyBullet/MuJoCo environment, 1,000 Hz ROS 2 `/joint_states` bridge, integrating **o-machine** with the ROS 2 / MuJoCo testbed, and deterministic baseline verification.
- **Phase 2 — Disturbance Injection & Absence Detection (Days 31–60):** Fault injection suites (2.5 kg sudden payload detachment, mechanical collision, frictional bearing wear), cross-dimensional absence detection, and empirical baseline benchmarking.
- **Phase 3 — Hardware Validation & Peer-Review Packaging (Days 61–90):** Targeted for Phase 3 deployment on physical 6-DOF arm hardware, public synchronized `rosbag2` disturbance dataset, comparative EKF/VLA ablations, and containerized Docker reproducibility suite.

---

## Peer-Review Audit Checklist

- [x] **Bit Dimensionality Integrity:** 10,000-bit basis vectors preserve pseudo-orthogonality (`d_H = 0.50 ± 0.005`).
- [x] **Strict XOR Invertibility:** Role unwinding (`v_bound ⊕ v_role`) recovers constituent feature vectors with zero loss.
- [x] **Temporal Non-Commutativity:** Cyclic permutation ensures sequence `A → B` is orthogonal to `B → A`.
- [x] **Absence as a Primary Vector:** Missing counter-torque materializes an explicit `AbsenceSignal` hypervector.
- [x] **Deterministic Replay:** Identical telemetry arrays yield bit-identical signatures and Hamming distances.
- [x] **C++20 AVX-512 / AVX2 / ARM NEON Kernel (`cpp/`):** Sub-microsecond single-channel (`0.33 µs` p50 / `0.42 µs` p99) and dual-channel +Wrist F/T (`0.8 µs` p50 / `1.9 µs` p99) bit-exact execution on CPU (`make -C cpp all bench`).
- [ ] **Phase 3 Containerized Benchmark & `rosbag2` Dataset:** Sealed prospective logs and Docker reproducibility harness.

---

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Aligned Sovereign Intelligence Institute.
