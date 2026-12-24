#!/usr/bin/env python3
"""Step 5 — Scaled 200+ Episode Frozen MuJoCo 4.0 Benchmark & Pluggable Replay Suite.

Addresses peer-review benchmark rigor requirements:
  1. Scales from 20-episode smoke test to N=200–500+ randomized 1,000 Hz MuJoCo episodes
     with wider unseen payload masses (0.5–5.0 kg), varied lift velocities, Gaussian
     sensor noise, and 1-ms EMI spikes.
  2. Supports both binary payload-drop evaluation and 4-class MuJoCo-native fault
     injection (NOMINAL, PAYLOAD_DROP, COLLISION, FRICTION_SPIKE) to test fault
     specificity (payload-drop supervisors must not false-alarm on collisions/friction).
  3. Exports a deterministic frozen dataset (.npz + SHA-256 JSON manifest) so all
     comparators—including external Active Inference models and proprietary engines—
     are scored on byte-identical telemetry traces.
  4. Reports publication-grade statistics: F1 with 95% bootstrap CIs, Precision,
     Recall, FPR, median detection delay (ms), and p50/p95/p99 per-step latency (us).

Usage:
    # Generate 200 frozen episodes (0.5-5.0 kg, multi-fault) and run all comparators:
    .venv/bin/python sandbox/step5_frozen_benchmark_suite.py --episodes 200 --seed 42

    # Replay an already-frozen dataset with a specific pluggable SupervisorBackend:
    .venv/bin/python sandbox/step5_frozen_benchmark_suite.py \
        --replay sandbox/datasets/mujoco_200ep_multifault_seed42.npz \
        --backend active_inference
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdc_robotics.backends import (
    ActiveInferenceSupervisorBackend,
    LocalHDCSupervisorBackend,
    SupervisorBackend,
    create_supervisor_backend,
    is_cpp_kernel_available,
)
from hdc_robotics.cpp_kernel import CppPayloadDropSupervisor, simd_backend
from sandbox.step3_mujoco_arm_poc import ARM_MJCF
from sandbox.step4_benchmark_baselines import (
    Episode,
    HDCReflexBenchmarkWrapper,
    HDCReflexWristFTWrapper,
    KalmanInnovationDetector,
    LightweightGRUDetector,
    StaticThresholdDetector,
    _with_wrist_ft_sensor,
)


FAULT_LABELS = ("NOMINAL", "PAYLOAD_DROP", "COLLISION", "FRICTION_SPIKE")


@dataclass
class FrozenEpisode:
    fault_type: str  # One of FAULT_LABELS
    payload_mass_kg: float
    lift_duration_sec: float
    fault_step: Optional[int]
    timestamps: np.ndarray
    torques: np.ndarray
    velocities: np.ndarray
    wrist_force_n: np.ndarray

    def to_step4_episode(self) -> Episode:
        is_drop = self.fault_type == "PAYLOAD_DROP"
        return Episode(
            has_drop=is_drop,
            payload_mass_kg=self.payload_mass_kg,
            drop_step=self.fault_step if is_drop else None,
            timestamps=self.timestamps,
            torques=self.torques,
            velocities=self.velocities,
            wrist_force_n=self.wrist_force_n,
        )


def record_multifault_mujoco_episode(
    fault_type: str,
    payload_mass_kg: float,
    lift_duration_sec: float,
    fault_step: Optional[int],
    rng: np.random.Generator,
    torque_noise_std: float = 5.5,
    wrist_force_noise_std: float = 0.8,
    total_steps: int = 700,
) -> FrozenEpisode:
    """Record one 1,000 Hz MuJoCo episode with native physical fault injection."""
    xml = _with_wrist_ft_sensor(
        ARM_MJCF.replace('mass="2.5"', f'mass="{payload_mass_kg:.3f}"')
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    q_init = np.array([0.0, 0.15, -0.10, 0.0, 0.0, 0.0])
    data.qpos[:6] = q_init
    mujoco.mj_forward(model, data)

    kp = np.array([60.0, 420.0, 220.0, 25.0, 25.0, 15.0])
    kd = np.array([8.0, 24.0, 14.0, 2.0, 2.0, 1.5])
    base_damping_1 = float(model.dof_damping[1])
    ee_body_id = model.nbody - 2  # End-effector flange body (payload cube is last)

    timestamps = np.zeros(total_steps, dtype=np.float64)
    torques = np.zeros(total_steps, dtype=np.float64)
    velocities = np.zeros(total_steps, dtype=np.float64)
    wrist_force_n = np.zeros(total_steps, dtype=np.float64)

    # Inject 2 brief 1-ms negative EMI glitches during nominal phase
    glitch_steps = set(rng.integers(310, 415, size=2).tolist())

    for step in range(total_steps):
        t_sec = step * model.opt.timestep
        q_target = q_init.copy()
        q_target[1] = q_init[1] - 0.45 * min(1.0, t_sec / lift_duration_sec)

        # Native MuJoCo fault injection
        data.xfrc_applied[ee_body_id, :] = 0.0
        if fault_step is not None and step >= fault_step:
            if fault_type == "PAYLOAD_DROP" and step == fault_step:
                data.eq_active[0] = 0
            elif fault_type == "COLLISION" and step < fault_step + 18:
                # Downward obstacle impact force (increases counter-torque, opposes lift)
                data.xfrc_applied[ee_body_id, 2] = -65.0
            elif fault_type == "FRICTION_SPIKE" and step == fault_step:
                # Sudden bearing seizure / 4x viscous damping increase on shoulder joint
                model.dof_damping[1] = max(base_damping_1 * 4.0, 25.0)

        tau = kp * (q_target - data.qpos[:6]) - kd * data.qvel[:6]
        tau[1] -= 38.0 + 10.0 * payload_mass_kg
        tau[2] -= 10.0 + 4.5 * payload_mass_kg
        data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)

        raw_load = float(-data.qfrc_bias[1] + data.qfrc_constraint[1])
        # Include joint passive damping load so friction spikes visibly elevate torque
        if fault_type == "FRICTION_SPIKE" and fault_step is not None and step >= fault_step:
            raw_load += float(abs(data.qfrc_passive[1]))
        noisy_load = raw_load + float(rng.normal(0.0, torque_noise_std))
        raw_wrist_f = float(np.linalg.norm(data.sensordata[:3]))
        noisy_wrist_f = raw_wrist_f + float(rng.normal(0.0, wrist_force_noise_std))

        if step in glitch_steps:
            noisy_load -= 28.0
            noisy_wrist_f = max(0.0, noisy_wrist_f - 14.0)

        timestamps[step] = t_sec
        torques[step] = noisy_load
        velocities[step] = float(-data.qvel[1]) + float(rng.normal(0.0, 0.05))
        wrist_force_n[step] = max(0.0, noisy_wrist_f)

    return FrozenEpisode(
        fault_type=fault_type,
        payload_mass_kg=payload_mass_kg,
        lift_duration_sec=lift_duration_sec,
        fault_step=fault_step,
        timestamps=timestamps,
        torques=torques,
        velocities=velocities,
        wrist_force_n=wrist_force_n,
    )


def generate_frozen_dataset(
    num_episodes: int = 200,
    seed: int = 42,
    mode: str = "multifault",
    mass_range: Tuple[float, float] = (0.5, 5.0),
) -> List[FrozenEpisode]:
    """Generate a deterministic suite of randomized 1,000 Hz MuJoCo episodes."""
    rng = np.random.default_rng(seed)
    episodes: List[FrozenEpisode] = []

    for i in range(num_episodes):
        mass = float(rng.uniform(mass_range[0], mass_range[1]))
        lift_dur = float(rng.uniform(0.65, 1.05))
        if mode == "payload_drop":
            fault_type = "PAYLOAD_DROP" if (i % 2 == 1) else "NOMINAL"
        else:
            # 50% NOMINAL, 25% PAYLOAD_DROP, 12.5% COLLISION, 12.5% FRICTION_SPIKE
            r = i % 8
            if r < 4:
                fault_type = "NOMINAL"
            elif r < 6:
                fault_type = "PAYLOAD_DROP"
            elif r == 6:
                fault_type = "COLLISION"
            else:
                fault_type = "FRICTION_SPIKE"

        fault_step = None if fault_type == "NOMINAL" else int(rng.integers(430, 520))
        episodes.append(
            record_multifault_mujoco_episode(
                fault_type=fault_type,
                payload_mass_kg=mass,
                lift_duration_sec=lift_dur,
                fault_step=fault_step,
                rng=rng,
            )
        )
    return episodes


def save_frozen_dataset(
    episodes: Sequence[FrozenEpisode],
    out_path: Path,
    *,
    seed: int,
    mode: str,
    mass_range: Tuple[float, float],
) -> Tuple[Path, Path, str]:
    """Persist frozen episodes to .npz and write a SHA-256 verified JSON manifest."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        fault_types=np.array([ep.fault_type for ep in episodes]),
        payload_masses_kg=np.array([ep.payload_mass_kg for ep in episodes], dtype=np.float64),
        lift_durations_sec=np.array([ep.lift_duration_sec for ep in episodes], dtype=np.float64),
        fault_steps=np.array(
            [-1 if ep.fault_step is None else ep.fault_step for ep in episodes], dtype=np.int32
        ),
        timestamps=np.stack([ep.timestamps for ep in episodes], axis=0),
        torques=np.stack([ep.torques for ep in episodes], axis=0),
        velocities=np.stack([ep.velocities for ep in episodes], axis=0),
        wrist_force_n=np.stack([ep.wrist_force_n for ep in episodes], axis=0),
    )

    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()
    counts: Dict[str, int] = {}
    for ep in episodes:
        counts[ep.fault_type] = counts.get(ep.fault_type, 0) + 1

    manifest = {
        "dataset_file": out_path.name,
        "sha256": sha256,
        "num_episodes": len(episodes),
        "seed": seed,
        "mode": mode,
        "mass_range_kg": list(mass_range),
        "sampling_hz": 1000,
        "fault_counts": counts,
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out_path, manifest_path, sha256


def load_frozen_dataset(npz_path: Path) -> Tuple[List[FrozenEpisode], str]:
    """Load frozen .npz dataset and return episodes + SHA-256 digest."""
    sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    data = np.load(npz_path, allow_pickle=False)
    episodes: List[FrozenEpisode] = []
    n = len(data["fault_types"])
    for i in range(n):
        fstep = int(data["fault_steps"][i])
        episodes.append(
            FrozenEpisode(
                fault_type=str(data["fault_types"][i]),
                payload_mass_kg=float(data["payload_masses_kg"][i]),
                lift_duration_sec=float(data["lift_durations_sec"][i]),
                fault_step=None if fstep < 0 else fstep,
                timestamps=data["timestamps"][i],
                torques=data["torques"][i],
                velocities=data["velocities"][i],
                wrist_force_n=data["wrist_force_n"][i],
            )
        )
    return episodes, sha256


# ---------------------------------------------------------------------------
# Pluggable SupervisorBackend Runner + Active Inference Comparator
# ---------------------------------------------------------------------------
class ActiveInferenceBenchmarkWrapper:
    """Evaluates ActiveInferenceSupervisorBackend on frozen 1,000 Hz episodes."""

    name = "Active Inference (Joint)"
    model_bytes = 64  # Prior mean, precision, belief state, hyperparameters
    online_adapt = "One-Shot"

    def run_episode(self, ep: Episode, start_step: int = 300) -> Tuple[Optional[int], List[float]]:
        backend = ActiveInferenceSupervisorBackend(
            prior_precision=0.04,
            learning_rate=0.45,
            surprise_threshold=2.2,
            min_obs_std=5.0,
            spike_clip_sigma=2.2,
            min_confirm_steps=4,
        )
        backend.calibrate_nominal(
            ep.torques[250:300], ep.velocities[250:300], ep.timestamps[250:300]
        )
        latencies: List[float] = []
        trigger_step = None
        for step in range(start_step, len(ep.torques)):
            res = backend.step(
                effort=float(ep.torques[step]),
                velocity=float(ep.velocities[step]),
                timestamp=float(ep.timestamps[step]),
            )
            latencies.append(res.latency_us)
            if res.payload_drop and trigger_step is None:
                trigger_step = step
        return trigger_step, latencies


class ActiveInferenceWristFTWrapper:
    """Dual-channel Homeostatic Active Inference (Shoulder Torque + Wrist F/T)."""

    name = "Active Inference (+Wrist FT)"
    model_bytes = 128
    online_adapt = "One-Shot"

    def run_episode(self, ep: Episode, start_step: int = 300) -> Tuple[Optional[int], List[float]]:
        joint_ai = ActiveInferenceSupervisorBackend(
            prior_precision=0.04,
            learning_rate=0.45,
            surprise_threshold=1.1,
            min_obs_std=5.0,
            spike_clip_sigma=2.2,
            min_confirm_steps=3,
        )
        wrist_ai = ActiveInferenceSupervisorBackend(
            prior_precision=0.04,
            learning_rate=0.45,
            surprise_threshold=3.5,
            min_obs_std=2.5,
            spike_clip_sigma=2.2,
            min_confirm_steps=4,
        )
        joint_ai.calibrate_nominal(
            ep.torques[250:300], ep.velocities[250:300], ep.timestamps[250:300]
        )
        wrist_ai.calibrate_nominal(
            ep.wrist_force_n[250:300], ep.velocities[250:300], ep.timestamps[250:300]
        )
        latencies: List[float] = []
        trigger_step = None
        for step in range(start_step, len(ep.torques)):
            r_j = joint_ai.step(
                effort=float(ep.torques[step]),
                velocity=float(ep.velocities[step]),
                timestamp=float(ep.timestamps[step]),
            )
            r_w = wrist_ai.step(
                effort=float(ep.wrist_force_n[step]),
                velocity=float(ep.velocities[step]),
                timestamp=float(ep.timestamps[step]),
            )
            latencies.append(r_j.latency_us + r_w.latency_us)
            # Require wrist F/T free-energy spike corroborated by joint deficit
            if (r_w.payload_drop and r_j.hamming_distance > 0.35) and trigger_step is None:
                trigger_step = step
        return trigger_step, latencies


class CppHDCReflexWristFTWrapper:
    """Native C++20 SIMD Dual-Channel 10,000-Bit HDC Supervisor (+Wrist F/T)."""

    model_bytes = 2500
    online_adapt = "One-Shot"

    def __init__(self) -> None:
        self.name = f"HDC C++20 ({simd_backend()} +FT)"

    def run_episode(self, ep: Episode, start_step: int = 300) -> Tuple[Optional[int], List[float]]:
        from collections import deque

        joint_sup = CppPayloadDropSupervisor(
            dim=10000,
            seed=2026,
            window_size=5,
            torque_min=20.0,
            torque_max=100.0,
            accel_min=-20.0,
            accel_max=20.0,
            num_bins=16,
            anomaly_threshold=0.06,
            use_level_codebook=True,
        )
        joint_sup.calibrate_nominal(
            ep.torques[250:300], ep.velocities[250:300], ep.timestamps[250:300]
        )
        joint_sup.absence_torque_bin_max = max(0, joint_sup.expected_torque_bin - 1)

        wrist_sup = CppPayloadDropSupervisor(
            dim=10000,
            seed=2027,
            window_size=5,
            torque_min=0.0,
            torque_max=50.0,
            accel_min=-20.0,
            accel_max=20.0,
            num_bins=16,
            anomaly_threshold=0.08,
            use_level_codebook=True,
        )
        wrist_sup.calibrate_nominal(
            ep.wrist_force_n[250:300], ep.velocities[250:300], ep.timestamps[250:300]
        )
        wrist_sup.absence_torque_bin_max = max(0, wrist_sup.expected_torque_bin - 2)

        joint_hits = deque(maxlen=12)
        wrist_hits = deque(maxlen=12)
        wrist_sustained = 0
        latencies: List[float] = []
        trigger_step = None
        for step in range(start_step, len(ep.torques)):
            r_joint = joint_sup.step(
                effort=float(ep.torques[step]),
                velocity=float(ep.velocities[step]),
                timestamp=float(ep.timestamps[step]),
            )
            r_wrist = wrist_sup.step(
                effort=float(ep.wrist_force_n[step]),
                velocity=float(ep.velocities[step]),
                timestamp=float(ep.timestamps[step]),
            )
            if r_joint.ready and r_wrist.ready:
                latencies.append(r_joint.latency_us + r_wrist.latency_us)
            joint_hits.append(1 if r_joint.payload_drop else 0)
            wrist_hits.append(1 if r_wrist.payload_drop else 0)
            if r_wrist.ready and r_wrist.torque_bin <= 2:
                wrist_sustained += 1
            else:
                wrist_sustained = 0
            dual_confirmed = sum(joint_hits) >= 2 and sum(wrist_hits) >= 3
            if (dual_confirmed or wrist_sustained >= 35) and trigger_step is None:
                trigger_step = step
        return trigger_step, latencies


def _compute_metrics_from_outcomes(
    outcomes: Sequence[Tuple[bool, bool]],
) -> Tuple[float, float, float, float]:
    """Return (precision, recall, f1, fpr) from (is_positive_gt, predicted_positive) pairs."""
    tp = sum(1 for gt, pred in outcomes if gt and pred)
    fn = sum(1 for gt, pred in outcomes if gt and not pred)
    fp = sum(1 for gt, pred in outcomes if not gt and pred)
    tn = sum(1 for gt, pred in outcomes if not gt and not pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return prec, rec, f1, fpr


def bootstrap_f1_ci(
    outcomes: Sequence[Tuple[bool, bool]],
    n_boot: int = 1000,
    seed: int = 2026,
) -> Tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for F1."""
    rng = np.random.default_rng(seed)
    n = len(outcomes)
    f1s = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = [outcomes[int(i)] for i in idx]
        _, _, f1s[b], _ = _compute_metrics_from_outcomes(sample)
    lo, hi = np.percentile(f1s, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_detector(
    detector: object,
    episodes: Sequence[FrozenEpisode],
) -> Dict[str, object]:
    """Evaluate a detector on frozen episodes with bootstrap CIs & latency percentiles."""
    outcomes: List[Tuple[bool, bool]] = []
    delays_ms: List[float] = []
    all_latencies: List[float] = []
    non_drop_fault_fp = 0
    non_drop_fault_total = 0

    for fep in episodes:
        ep = fep.to_step4_episode()
        trig, lats = detector.run_episode(ep)  # type: ignore[attr-defined]
        all_latencies.extend(lats)

        if ep.has_drop and ep.drop_step is not None:
            if trig is not None and trig >= ep.drop_step:
                outcomes.append((True, True))
                delays_ms.append(float(trig - ep.drop_step))
            elif trig is not None and trig < ep.drop_step:
                # Early false alarm before actual drop
                outcomes.append((False, True))
                outcomes.append((True, False))
            else:
                outcomes.append((True, False))
        else:
            pred = trig is not None
            outcomes.append((False, pred))
            if fep.fault_type in ("COLLISION", "FRICTION_SPIKE"):
                non_drop_fault_total += 1
                if pred:
                    non_drop_fault_fp += 1

    prec, rec, f1, fpr = _compute_metrics_from_outcomes(outcomes)
    ci_lo, ci_hi = bootstrap_f1_ci(outcomes)
    lat_arr = np.asarray(all_latencies, dtype=np.float64)
    p50, p95, p99 = (
        (float(np.percentile(lat_arr, 50)), float(np.percentile(lat_arr, 95)), float(np.percentile(lat_arr, 99)))
        if len(lat_arr)
        else (0.0, 0.0, 0.0)
    )
    med_delay = float(np.median(delays_ms)) if delays_ms else float("nan")
    spec_non_drop = (
        100.0 * (1.0 - non_drop_fault_fp / non_drop_fault_total)
        if non_drop_fault_total
        else float("nan")
    )

    return {
        "name": getattr(detector, "name", detector.__class__.__name__),
        "f1": f1 * 100.0,
        "f1_ci_lo": ci_lo * 100.0,
        "f1_ci_hi": ci_hi * 100.0,
        "precision": prec * 100.0,
        "recall": rec * 100.0,
        "fpr": fpr * 100.0,
        "non_drop_fault_spec": spec_non_drop,
        "delay_ms": med_delay,
        "lat_p50_us": p50,
        "lat_p95_us": p95,
        "lat_p99_us": p99,
        "model_bytes": getattr(detector, "model_bytes", 0),
        "online_adapt": getattr(detector, "online_adapt", "N/A"),
    }


def _fmt_bytes(n: int) -> str:
    return f"{n / 1024:.1f} KB" if n >= 1024 else f"{n} B"


def print_summary_table(results: Sequence[Dict[str, object]], n_episodes: int, sha256: str) -> None:
    print("\n" + "=" * 116)
    print(f"FROZEN MUJOCO 4.0 BENCHMARK SUITE (N={n_episodes} episodes | SHA-256: {sha256[:16]}...)")
    print("=" * 116)
    print(
        f"{'Detector':<28} | {'F1 (95% CI)':>20} | {'Prec':>6} | {'Rec':>6} | "
        f"{'FPR':>6} | {'Delay':>7} | {'p50/p95/p99 us':>19} | {'Mem':>7}"
    )
    print("-" * 116)
    for r in results:
        delay_s = f"{r['delay_ms']:.1f}ms" if not np.isnan(r["delay_ms"]) else "N/A"
        f1_ci = f"{r['f1']:5.1f}% [{r['f1_ci_lo']:4.1f},{r['f1_ci_hi']:5.1f}]"
        lat_s = f"{r['lat_p50_us']:4.1f}/{r['lat_p95_us']:4.1f}/{r['lat_p99_us']:5.1f}"
        print(
            f"{str(r['name']):<28} | {f1_ci:>20} | {r['precision']:5.1f}% | {r['recall']:5.1f}% | "
            f"{r['fpr']:5.1f}% | {delay_s:>7} | {lat_s:>19} | {_fmt_bytes(int(r['model_bytes'])):>7}"
        )
    print("-" * 116)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scaled 200+ Episode Frozen MuJoCo 4.0 Benchmark Suite")
    parser.add_argument("--episodes", type=int, default=200, help="Number of MuJoCo episodes to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic dataset generation")
    parser.add_argument(
        "--mode",
        choices=("multifault", "payload_drop"),
        default="multifault",
        help="Fault distribution mode",
    )
    parser.add_argument("--min-mass", type=float, default=0.5, help="Minimum payload mass (kg)")
    parser.add_argument("--max-mass", type=float, default=5.0, help="Maximum payload mass (kg)")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=ROOT / "sandbox" / "datasets",
        help="Directory to write frozen .npz + manifest",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Replay an existing frozen .npz dataset instead of generating new episodes",
    )
    parser.add_argument(
        "--backend",
        choices=("all", "local", "cpp", "active_inference"),
        default="all",
        help="Which comparator(s) to evaluate",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.replay is not None:
        print(f"Loading frozen dataset: {args.replay}")
        episodes, sha256 = load_frozen_dataset(args.replay)
    else:
        print(
            f"Generating {args.episodes} randomized 1,000 Hz MuJoCo episodes "
            f"(mode={args.mode}, mass={args.min_mass:.1f}-{args.max_mass:.1f} kg, seed={args.seed})..."
        )
        episodes = generate_frozen_dataset(
            num_episodes=args.episodes,
            seed=args.seed,
            mode=args.mode,
            mass_range=(args.min_mass, args.max_mass),
        )
        out_file = args.export_dir / f"mujoco_{args.episodes}ep_{args.mode}_seed{args.seed}.npz"
        _, manifest_path, sha256 = save_frozen_dataset(
            episodes,
            out_file,
            seed=args.seed,
            mode=args.mode,
            mass_range=(args.min_mass, args.max_mass),
        )
        print(f"Saved frozen dataset -> {out_file.name} (SHA-256: {sha256[:16]}...)")
        print(f"Saved manifest       -> {manifest_path.name}")

    detectors: List[object] = []
    if args.backend == "all":
        # Train GRU offline on 10 nominal-mass (2.5 kg) training episodes
        train_rng = np.random.default_rng(101)
        train_eps = [
            record_multifault_mujoco_episode(
                fault_type="PAYLOAD_DROP" if i >= 5 else "NOMINAL",
                payload_mass_kg=2.5,
                lift_duration_sec=0.8,
                fault_step=460 if i >= 5 else None,
                rng=train_rng,
            ).to_step4_episode()
            for i in range(10)
        ]
        gru = LightweightGRUDetector(hidden_dim=64)
        gru.fit_offline(train_eps)
        detectors = [
            StaticThresholdDetector(threshold_nm=54.0),
            KalmanInnovationDetector(q_var=0.25, r_var=35.0, drop_delta=14.0),
            gru,
            ActiveInferenceBenchmarkWrapper(),
            ActiveInferenceWristFTWrapper(),
            HDCReflexBenchmarkWrapper(),
            HDCReflexWristFTWrapper(),
        ]
        if is_cpp_kernel_available():
            detectors.append(CppHDCReflexWristFTWrapper())
    elif args.backend == "local":
        detectors = [HDCReflexBenchmarkWrapper(), HDCReflexWristFTWrapper()]
    elif args.backend == "cpp":
        detectors = [CppHDCReflexWristFTWrapper()]
    elif args.backend == "active_inference":
        detectors = [ActiveInferenceBenchmarkWrapper(), ActiveInferenceWristFTWrapper()]

    results = [evaluate_detector(det, episodes) for det in detectors]
    print_summary_table(results, len(episodes), sha256)
    print(f"Total runtime: {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
