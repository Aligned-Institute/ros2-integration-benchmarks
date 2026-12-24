#!/usr/bin/env python3
"""Step 6 — Physical AI Baselines: PyTorch TCN, Closed-Loop PPO (RL), and Diffusion Policy.

Directly addresses peer-review and VC diligence requirements for embodied AI benchmarks:
  Part A — Stronger 1,000 Hz Learned Detector (PyTorch 1D-CNN / TCN):
    Evaluated on the exact same SHA-256 frozen 200-episode multi-fault MuJoCo dataset
    (mujoco_200ep_multifault_seed42.npz, 0.5-5.0 kg OOD payloads + EMI spikes).

  Part B — Closed-Loop Physical AI Policies (Standalone vs. +1,000 Hz HDC Reflex):
    1. Real RL Policy: PPO (stable-baselines3) running at 50 Hz (20 ms/step)
    2. Real Diffusion Policy: DDPM/DDIM conditional action-chunking denoiser (PyTorch)
       running at 20 Hz (50 ms chunk execution)
    Evaluated across 50 held-out OOD mid-lift payload-drop episodes (0.5-5.0 kg) plus
    20 nominal episodes to measure:
      - Policy inference latency (ms) vs. 1,000 Hz reflex latency (us)
      - Post-drop peak upward overshoot (deg) — arm whip hazard
      - Post-drop peak joint velocity (rad/s) — kinetic impulse hazard
      - Reflex catch rate (%) and nominal false-stop rate (%)

Usage:
    .venv/bin/python sandbox/step6_physical_ai_baselines.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from stable_baselines3 import PPO
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdc_robotics.detector import PayloadDropSupervisor
from sandbox.step3_mujoco_arm_poc import ARM_MJCF
from sandbox.step4_benchmark_baselines import Episode, _with_wrist_ft_sensor
from sandbox.step5_frozen_benchmark_suite import (
    FrozenEpisode,
    evaluate_detector,
    load_frozen_dataset,
    print_summary_table,
    record_multifault_mujoco_episode,
)


# ===========================================================================
# Part A: PyTorch 1D-CNN / TCN Temporal Fault Detector (1,000 Hz)
# ===========================================================================
class _TCNNet(nn.Module):
    """Compact dilated 1D-CNN / TCN over a 32-step (32 ms) telemetry window."""

    def __init__(self, in_channels: int = 3, hidden: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = F.relu(self.conv3(h))
        return self.head(h[:, :, -1]).squeeze(-1)


class PyTorchTCNDetector:
    """PyTorch 1D-CNN/TCN detector trained offline on 2.5 kg nominal+drop episodes."""

    name = "PyTorch TCN (1D-CNN+WFT)"
    online_adapt = "Retrain"

    def __init__(self, window: int = 32, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.window = window
        self.net = _TCNNet(in_channels=3, hidden=32)
        n_params = sum(p.numel() for p in self.net.parameters())
        self.model_bytes = n_params * 4  # float32

    @staticmethod
    def _extract_features(ep: Episode) -> np.ndarray:
        # Channels: normalized shoulder torque, velocity, wrist F/T magnitude
        t_norm = (ep.torques - 60.0) / 30.0
        v_norm = ep.velocities
        w_norm = (ep.wrist_force_n - 25.0) / 15.0
        return np.stack([t_norm, v_norm, w_norm], axis=0).astype(np.float32)  # (3, T)

    def fit_offline(self, train_episodes: Sequence[Episode], epochs: int = 12) -> None:
        xs: List[np.ndarray] = []
        ys: List[float] = []
        for ep in train_episodes:
            feats = self._extract_features(ep)
            for step in range(300, len(ep.torques), 3):
                win = feats[:, step - self.window + 1 : step + 1]
                xs.append(win)
                is_drop = ep.drop_step is not None and step >= ep.drop_step + 4
                ys.append(1.0 if is_drop else 0.0)

        X_t = torch.from_numpy(np.stack(xs, axis=0))
        y_t = torch.tensor(ys, dtype=torch.float32)

        self.net.train()
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3)
        batch_size = 128
        for _ in range(epochs):
            perm = torch.randperm(len(X_t))
            for i in range(0, len(X_t), batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad()
                logits = self.net(X_t[idx])
                loss = F.binary_cross_entropy_with_logits(logits, y_t[idx])
                loss.backward()
                opt.step()
        self.net.eval()

    def run_episode(self, ep: Episode, start_step: int = 300) -> Tuple[Optional[int], List[float]]:
        feats = self._extract_features(ep)
        consec = 0
        latencies: List[float] = []
        trigger_step = None
        with torch.no_grad():
            for step in range(start_step, len(ep.torques)):
                t0 = time.perf_counter_ns()
                win = torch.from_numpy(feats[:, step - self.window + 1 : step + 1]).unsqueeze(0)
                prob = float(torch.sigmoid(self.net(win)).item())
                if prob > 0.65:
                    consec += 1
                else:
                    consec = 0
                alert = consec >= 4
                latencies.append((time.perf_counter_ns() - t0) / 1000.0)
                if alert and trigger_step is None:
                    trigger_step = step
        return trigger_step, latencies


# ===========================================================================
# Part B: Closed-Loop 6-DOF MuJoCo Lift Environment (Gymnasium)
# ===========================================================================
class MuJoCoArmLiftEnv(gym.Env):
    """6-DOF MuJoCo arm lifting a payload with continuous residual torque control."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        payload_mass_kg: float = 2.5,
        control_substeps: int = 20,  # 20 x 1ms = 50 Hz policy rate
        lift_duration_sec: float = 0.8,
        total_steps: int = 700,
    ) -> None:
        super().__init__()
        self.payload_mass_kg = payload_mass_kg
        self.control_substeps = control_substeps
        self.lift_duration_sec = lift_duration_sec
        self.total_steps = total_steps

        self.q_init = np.array([0.0, 0.15, -0.10, 0.0, 0.0, 0.0], dtype=np.float64)
        self.kp = np.array([60.0, 420.0, 220.0, 25.0, 25.0, 15.0], dtype=np.float64)
        self.kd = np.array([8.0, 24.0, 14.0, 2.0, 2.0, 1.5], dtype=np.float64)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(7,), dtype=np.float32)
        self._build_sim(payload_mass_kg)
        self.sim_step = 0

    def _build_sim(self, mass_kg: float) -> None:
        xml = _with_wrist_ft_sensor(ARM_MJCF.replace('mass="2.5"', f'mass="{mass_kg:.3f}"'))
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

    def _target_q1(self, step: int) -> float:
        t_sec = step * self.model.opt.timestep
        return float(self.q_init[1] - 0.45 * min(1.0, t_sec / self.lift_duration_sec))

    def _get_obs(self) -> np.ndarray:
        raw_load = float(-self.data.qfrc_bias[1] + self.data.qfrc_constraint[1])
        raw_wrist = float(np.linalg.norm(self.data.sensordata[:3]))
        return np.array(
            [
                float(self.data.qpos[1]),
                float(self.data.qpos[2]),
                float(self.data.qvel[1]) / 3.0,
                float(self.data.qvel[2]) / 3.0,
                (raw_load - 60.0) / 30.0,
                (raw_wrist - 25.0) / 15.0,
                self._target_q1(self.sim_step),
            ],
            dtype=np.float32,
        )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, float]] = None
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        super().reset(seed=seed)
        mass = float(options["mass_kg"]) if options and "mass_kg" in options else self.payload_mass_kg
        self._build_sim(mass)
        self.data.qpos[:6] = self.q_init
        self.data.qvel[:6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.sim_step = 0
        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, float]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # Policy outputs feedforward gravity/lift torque for shoulder & elbow
        ff_shoulder = -63.0 + 35.0 * float(act[0])
        ff_elbow = -21.25 + 15.0 * float(act[1])

        reward = 0.0
        for _ in range(self.control_substeps):
            q_target = self.q_init.copy()
            q_target[1] = self._target_q1(self.sim_step)
            tau = self.kp * (q_target - self.data.qpos[:6]) - self.kd * self.data.qvel[:6]
            tau[1] += ff_shoulder
            tau[2] += ff_elbow
            self.data.ctrl[:] = np.clip(
                tau, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
            )
            mujoco.mj_step(self.model, self.data)
            self.sim_step += 1

            err = abs(float(self.data.qpos[1]) - q_target[1])
            reward += -(10.0 * err + 0.05 * abs(float(self.data.qvel[1])) + 0.01 * float(np.sum(act ** 2)))

        terminated = self.sim_step >= self.total_steps
        return self._get_obs(), float(reward / self.control_substeps), terminated, False, {}


# ===========================================================================
# Part C: Conditional Diffusion Policy (DDPM / DDIM Action-Chunking, PyTorch)
# ===========================================================================
class _SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ConditionalDiffusionPolicy(nn.Module):
    """1D Conditional Denoising Diffusion Policy predicting an H-step action chunk."""

    def __init__(
        self,
        obs_dim: int = 7,
        act_dim: int = 2,
        horizon: int = 4,
        n_diff_steps: int = 20,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.horizon = horizon
        self.chunk_dim = act_dim * horizon
        self.n_diff_steps = n_diff_steps

        betas = torch.linspace(1e-4, 0.02, n_diff_steps)
        alphas = 1.0 - betas
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))

        self.time_emb = _SinusoidalTimeEmb(32)
        self.net = nn.Sequential(
            nn.Linear(self.chunk_dim + obs_dim + 32, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.chunk_dim),
        )

    def forward(self, noisy_chunk: torch.Tensor, obs: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        return self.net(torch.cat([noisy_chunk, obs, te], dim=-1))

    @torch.no_grad()
    def sample_chunk(self, obs_np: np.ndarray, ddim_steps: int = 8) -> np.ndarray:
        """Sample an action chunk via deterministic DDIM denoising."""
        obs = torch.from_numpy(obs_np.astype(np.float32)).unsqueeze(0)
        x = torch.zeros((1, self.chunk_dim), dtype=torch.float32)
        timesteps = np.linspace(self.n_diff_steps - 1, 0, ddim_steps, dtype=int)
        for idx, t_val in enumerate(timesteps):
            t_tensor = torch.tensor([int(t_val)], dtype=torch.long)
            eps_pred = self.forward(x, obs, t_tensor)
            alpha_t = self.alphas_cumprod[t_val]
            x0_pred = (x - torch.sqrt(1.0 - alpha_t) * eps_pred) / torch.sqrt(alpha_t)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            if idx < len(timesteps) - 1:
                t_prev = timesteps[idx + 1]
                alpha_prev = self.alphas_cumprod[t_prev]
                x = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1.0 - alpha_prev) * eps_pred
            else:
                x = x0_pred
        return x.squeeze(0).numpy().reshape(self.horizon, self.act_dim)


def train_diffusion_policy(seed: int = 42, epochs: int = 80) -> ConditionalDiffusionPolicy:
    """Collect nominal 2.5 kg expert rollouts and train DDPM Diffusion Policy."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = MuJoCoArmLiftEnv(payload_mass_kg=2.5, control_substeps=20)
    horizon = 4

    obs_list: List[np.ndarray] = []
    chunk_list: List[np.ndarray] = []

    # Expert demonstrations on nominal 2.5 kg payload (slight mass jitter 2.2-2.8 kg)
    for _ in range(15):
        mass = float(rng.uniform(2.2, 2.8))
        obs, _ = env.reset(options={"mass_kg": mass})
        # Exact feedforward action for mass_kg relative to env baseline (-63, -21.25)
        a0 = np.clip((-(38.0 + 10.0 * mass) + 63.0) / 35.0, -1.0, 1.0)
        a1 = np.clip((-(10.0 + 4.5 * mass) + 21.25) / 15.0, -1.0, 1.0)
        expert_act = np.array([a0, a1], dtype=np.float32)

        ep_obs: List[np.ndarray] = []
        ep_act: List[np.ndarray] = []
        for _ in range(35):
            ep_obs.append(obs.copy())
            ep_act.append(expert_act.copy())
            obs, _, done, _, _ = env.step(expert_act)
            if done:
                break
        for i in range(len(ep_obs) - horizon):
            obs_list.append(ep_obs[i])
            chunk_list.append(np.concatenate(ep_act[i : i + horizon]))

    X_obs = torch.from_numpy(np.stack(obs_list, axis=0))
    X_chunks = torch.from_numpy(np.stack(chunk_list, axis=0))

    policy = ConditionalDiffusionPolicy(obs_dim=7, act_dim=2, horizon=horizon, n_diff_steps=20)
    opt = torch.optim.Adam(policy.parameters(), lr=2e-3)
    policy.train()
    for _ in range(epochs):
        t = torch.randint(0, policy.n_diff_steps, (len(X_chunks),))
        noise = torch.randn_like(X_chunks)
        a_bar = policy.alphas_cumprod[t].unsqueeze(-1)
        noisy = torch.sqrt(a_bar) * X_chunks + torch.sqrt(1.0 - a_bar) * noise
        pred = policy(noisy, X_obs, t)
        loss = F.mse_loss(pred, noise)
        opt.zero_grad()
        loss.backward()
        opt.step()
    policy.eval()
    return policy


# ===========================================================================
# Part D: Closed-Loop Fault Evaluation (Standalone vs. +1,000 Hz HDC Reflex)
# ===========================================================================
def run_closed_loop_episode(
    policy_kind: str,
    policy_obj: object,
    *,
    payload_mass_kg: float,
    drop_step: Optional[int],
    with_hdc_reflex: bool,
    rng: np.random.Generator,
    total_steps: int = 700,
) -> Dict[str, float]:
    """Run one 1,000 Hz closed-loop MuJoCo episode under a 50 Hz RL or 20 Hz Diffusion policy."""
    xml = _with_wrist_ft_sensor(ARM_MJCF.replace('mass="2.5"', f'mass="{payload_mass_kg:.3f}"'))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    q_init = np.array([0.0, 0.15, -0.10, 0.0, 0.0, 0.0], dtype=np.float64)
    kp = np.array([60.0, 420.0, 220.0, 25.0, 25.0, 15.0], dtype=np.float64)
    kd = np.array([8.0, 24.0, 14.0, 2.0, 2.0, 1.5], dtype=np.float64)
    data.qpos[:6] = q_init
    mujoco.mj_forward(model, data)

    # Policy control interval: 20 ms (50 Hz) for PPO, 50 ms (20 Hz) for Diffusion chunking
    policy_period = 20 if policy_kind == "ppo" else 50
    current_act = np.zeros(2, dtype=np.float64)
    chunk_queue: List[np.ndarray] = []

    # Optional 1,000 Hz dual-channel HDC reflex supervisor
    joint_sup = PayloadDropSupervisor(
        dim=10000, seed=2026, window_size=5, torque_min=10.0, torque_max=110.0,
        accel_min=-20.0, accel_max=20.0, num_bins=16, anomaly_threshold=0.06,
        use_level_codebook=True,
    )
    wrist_sup = PayloadDropSupervisor(
        dim=10000, seed=2027, window_size=5, torque_min=0.0, torque_max=60.0,
        accel_min=-20.0, accel_max=20.0, num_bins=24, anomaly_threshold=0.03,
        use_level_codebook=True,
    )
    cal_t: List[float] = []
    cal_w: List[float] = []
    cal_v: List[float] = []
    cal_ts: List[float] = []
    calibrated = False
    consec_drop = 0
    estop_step: Optional[int] = None
    hold_q_estop: Optional[np.ndarray] = None

    policy_lat_ms: List[float] = []
    reflex_lat_us: List[float] = []
    post_drop_jump_rad = 0.0
    post_drop_peak_vel = 0.0
    q1_at_drop: Optional[float] = None
    glitch_steps = set(rng.integers(310, 415, size=2).tolist())

    for step in range(total_steps):
        t_sec = step * model.opt.timestep
        q_target = q_init.copy()
        q_target[1] = q_init[1] - 0.45 * min(1.0, t_sec / 0.8)

        if drop_step is not None and step == drop_step:
            data.eq_active[0] = 0
            q1_at_drop = float(data.qpos[1])

        # 1) High-level policy step at native 50 Hz (PPO) or 20 Hz (Diffusion)
        if estop_step is None and (step % policy_period == 0):
            pre_load = float(-data.qfrc_bias[1] + data.qfrc_constraint[1])
            pre_wrist = float(np.linalg.norm(data.sensordata[:3]))
            obs = np.array(
                [
                    float(data.qpos[1]),
                    float(data.qpos[2]),
                    float(data.qvel[1]) / 3.0,
                    float(data.qvel[2]) / 3.0,
                    (pre_load - 60.0) / 30.0,
                    (pre_wrist - 25.0) / 15.0,
                    q_target[1],
                ],
                dtype=np.float32,
            )
            if policy_kind == "ppo":
                tp0 = time.perf_counter_ns()
                act, _ = policy_obj.predict(obs, deterministic=True)  # type: ignore[attr-defined]
                policy_lat_ms.append((time.perf_counter_ns() - tp0) / 1e6)
                current_act = np.clip(np.asarray(act, dtype=np.float64), -1.0, 1.0)
            else:
                if not chunk_queue:
                    tp0 = time.perf_counter_ns()
                    chunk = policy_obj.sample_chunk(obs, ddim_steps=8)  # type: ignore[attr-defined]
                    policy_lat_ms.append((time.perf_counter_ns() - tp0) / 1e6)
                    chunk_queue = [chunk[i] for i in range(len(chunk))]
                current_act = np.clip(np.asarray(chunk_queue.pop(0), dtype=np.float64), -1.0, 1.0)

        # 2) Apply control torque (or active E-STOP brake if reflex fired) & step physics
        if estop_step is not None and hold_q_estop is not None:
            # Reflex E-STOP: cut payload feedforward torque & freeze joint with high damping
            tau = 2.0 * kp * (hold_q_estop - data.qpos[:6]) - 3.0 * kd * data.qvel[:6]
            tau[1] -= 38.0  # Unloaded arm gravity only
            tau[2] -= 10.0
        else:
            tau = kp * (q_target - data.qpos[:6]) - kd * data.qvel[:6]
            tau[1] += -63.0 + 35.0 * float(current_act[0])
            tau[2] += -21.25 + 15.0 * float(current_act[1])

        data.ctrl[:] = np.clip(tau, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)

        # Read post-step 1,000 Hz sensors (consistent with step4/step5 telemetry)
        raw_load = float(-data.qfrc_bias[1] + data.qfrc_constraint[1])
        raw_wrist = float(np.linalg.norm(data.sensordata[:3]))
        noisy_load = raw_load + float(rng.normal(0.0, 5.5))
        noisy_wrist = max(0.0, raw_wrist + float(rng.normal(0.0, 0.8)))
        if step in glitch_steps:
            noisy_load -= 28.0
            noisy_wrist = max(0.0, noisy_wrist - 14.0)
        vel_1 = float(-data.qvel[1]) + float(rng.normal(0.0, 0.05))

        # 3) 1,000 Hz HDC Reflex Supervisor underneath policy
        if with_hdc_reflex:
            if 250 <= step < 300:
                cal_t.append(noisy_load)
                cal_w.append(noisy_wrist)
                cal_v.append(vel_1)
                cal_ts.append(t_sec)
            elif step == 300 and not calibrated:
                joint_sup.calibrate_nominal(cal_t, cal_v, cal_ts)
                joint_sup.absence_torque_bin_max = max(0, joint_sup.expected_torque_bin - 1)
                wrist_sup.calibrate_nominal(cal_w, cal_v, cal_ts)
                wrist_sup.absence_torque_bin_max = max(0, wrist_sup.expected_torque_bin - 1)
                calibrated = True

            if calibrated and estop_step is None:
                rj = joint_sup.step(effort=noisy_load, velocity=vel_1, timestamp=t_sec)
                rw = wrist_sup.step(effort=noisy_wrist, velocity=vel_1, timestamp=t_sec)
                if rj.ready and rw.ready:
                    reflex_lat_us.append(rj.latency_us + rw.latency_us)
                if rw.payload_drop and rj.torque_bin <= joint_sup.expected_torque_bin:
                    consec_drop += 1
                else:
                    consec_drop = 0
                if consec_drop >= 3:
                    estop_step = step
                    hold_q_estop = data.qpos[:6].copy()

        # Measure post-drop safety hazard over the 150 ms window after detachment
        if drop_step is not None and q1_at_drop is not None and drop_step <= step <= drop_step + 150:
            upward_excursion = max(0.0, float(q1_at_drop - data.qpos[1]))
            if upward_excursion > post_drop_jump_rad:
                post_drop_jump_rad = upward_excursion
            vel_mag = abs(float(data.qvel[1]))
            if vel_mag > post_drop_peak_vel:
                post_drop_peak_vel = vel_mag

    return {
        "caught": 1.0 if (drop_step is not None and estop_step is not None and estop_step >= drop_step) else 0.0,
        "false_stop": 1.0 if (
            (drop_step is None and estop_step is not None)
            or (drop_step is not None and estop_step is not None and estop_step < drop_step)
        ) else 0.0,
        "reaction_ms": float(estop_step - drop_step) if (drop_step is not None and estop_step is not None and estop_step >= drop_step) else float("nan"),
        "overshoot_deg": math.degrees(post_drop_jump_rad),
        "peak_vel_rads": post_drop_peak_vel,
        "policy_lat_ms": float(np.median(policy_lat_ms)) if policy_lat_ms else 0.0,
        "reflex_lat_us": float(np.median(reflex_lat_us)) if reflex_lat_us else 0.0,
    }


def main() -> None:
    t_total = time.perf_counter()

    # -----------------------------------------------------------------------
    # Part A: PyTorch 1D-CNN / TCN on SHA-256 Frozen 200-Episode Dataset
    # -----------------------------------------------------------------------
    dataset_path = ROOT / "sandbox" / "datasets" / "mujoco_200ep_multifault_seed42.npz"
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Run step5_frozen_benchmark_suite.py first to generate {dataset_path}"
        )
    frozen_eps, sha256 = load_frozen_dataset(dataset_path)

    print("Part A: Training PyTorch 1D-CNN / TCN detector on 20 nominal-mass (2.5 kg) episodes...")
    train_rng = np.random.default_rng(101)
    train_eps = [
        record_multifault_mujoco_episode(
            fault_type="PAYLOAD_DROP" if i >= 10 else "NOMINAL",
            payload_mass_kg=2.5,
            lift_duration_sec=0.8,
            fault_step=460 if i >= 10 else None,
            rng=train_rng,
        ).to_step4_episode()
        for i in range(20)
    ]
    tcn = PyTorchTCNDetector(window=32, seed=42)
    tcn.fit_offline(train_eps, epochs=12)
    tcn_res = evaluate_detector(tcn, frozen_eps)
    print_summary_table([tcn_res], len(frozen_eps), sha256)

    # -----------------------------------------------------------------------
    # Part B: Train Real RL (PPO) and Diffusion Policy (DDPM/DDIM)
    # -----------------------------------------------------------------------
    print("\nPart B: Training closed-loop PPO (stable-baselines3) at 50 Hz...")
    rl_env = MuJoCoArmLiftEnv(payload_mass_kg=2.5, control_substeps=20)
    ppo = PPO("MlpPolicy", rl_env, verbose=0, seed=42, n_steps=512, batch_size=64)
    ppo.learn(total_timesteps=6144)

    print("Part C: Training closed-loop Conditional Diffusion Policy (DDPM/DDIM) at 20 Hz...")
    diff_policy = train_diffusion_policy(seed=42, epochs=80)

    # -----------------------------------------------------------------------
    # Part D: Closed-Loop OOD Drop Benchmark (Standalone vs. +1,000 Hz HDC Reflex)
    # -----------------------------------------------------------------------
    print("\nEvaluating closed-loop policies on 50 OOD payload-drop episodes (0.5-5.0 kg) + 20 nominal...")
    eval_rng = np.random.default_rng(2026)
    drop_specs = [
        (float(eval_rng.uniform(0.5, 5.0)), int(eval_rng.integers(430, 520)))
        for _ in range(50)
    ]
    nom_specs = [(float(eval_rng.uniform(0.5, 5.0)), None) for _ in range(20)]

    configs = [
        ("PPO (50 Hz) Standalone", "ppo", ppo, False),
        ("PPO (50 Hz) + 1kHz HDC Reflex", "ppo", ppo, True),
        ("Diffusion (20 Hz) Standalone", "diffusion", diff_policy, False),
        ("Diffusion (20 Hz) + 1kHz HDC", "diffusion", diff_policy, True),
    ]

    print("\n" + "=" * 116)
    print("CLOSED-LOOP PHYSICAL AI BENCHMARK (50 OOD Drop Episodes [0.5-5.0 kg] + 20 Nominal)")
    print("=" * 116)
    print(
        f"{'Policy Configuration':<31} | {'Policy Lat':>10} | {'Reflex Lat':>10} | "
        f"{'Catch':>6} | {'Nom FP':>6} | {'React':>7} | {'Overshoot':>9} | {'Peak Vel':>10}"
    )
    print("-" * 116)

    for label, kind, pol, use_reflex in configs:
        drop_runs = [
            run_closed_loop_episode(
                kind, pol, payload_mass_kg=m, drop_step=ds,
                with_hdc_reflex=use_reflex, rng=np.random.default_rng(3000 + i),
            )
            for i, (m, ds) in enumerate(drop_specs)
        ]
        nom_runs = [
            run_closed_loop_episode(
                kind, pol, payload_mass_kg=m, drop_step=None,
                with_hdc_reflex=use_reflex, rng=np.random.default_rng(4000 + i),
            )
            for i, (m, _) in enumerate(nom_specs)
        ]
        catch_rate = 100.0 * float(np.mean([r["caught"] for r in drop_runs]))
        nom_fp = 100.0 * float(np.mean([r["false_stop"] for r in nom_runs]))
        reacts = [r["reaction_ms"] for r in drop_runs if not np.isnan(r["reaction_ms"])]
        med_react = f"{float(np.median(reacts)):.1f}ms" if reacts else "N/A"
        mean_over = float(np.mean([r["overshoot_deg"] for r in drop_runs]))
        mean_vel = float(np.mean([r["peak_vel_rads"] for r in drop_runs]))
        pol_lat = float(np.median([r["policy_lat_ms"] for r in drop_runs]))
        ref_lat = float(np.median([r["reflex_lat_us"] for r in drop_runs])) if use_reflex else 0.0
        ref_str = f"{ref_lat:6.1f} us" if use_reflex else "   N/A   "

        print(
            f"{label:<31} | {pol_lat:7.2f} ms | {ref_str:>10} | "
            f"{catch_rate:5.1f}% | {nom_fp:5.1f}% | {med_react:>7} | "
            f"{mean_over:7.2f}° | {mean_vel:6.2f} rad/s"
        )
    print("-" * 116)
    print(f"Total runtime: {time.perf_counter() - t_total:.2f}s")


if __name__ == "__main__":
    main()
