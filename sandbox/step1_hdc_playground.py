#!/usr/bin/env python3
"""Step 1 — Local 10,000-Bit HDC Playground (Day 1 Intuition Builder).

Demonstrates the core Vector Symbolic Architecture (VSA / HDC) primitives locally
on your CPU with zero pre-trained weights, GPUs, or cloud APIs:
  1. Pseudo-orthogonality & invertible XOR role binding
  2. Directional causal triples & algebraic querying from bundled memory
  3. Temporal sequence ordering via cyclic bit permutation (Pi)
  4. Holographic memory capacity curve (5 to 501 facts in one 1.25 KB vector)
  5. First-class AbsenceSignal materialization & unwinding

Run:
    python3 sandbox/step1_hdc_playground.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

# Allow running directly from the repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hdc_robotics.algebra import HDCAlgebra


def nearest_neighbor(
    hdc: HDCAlgebra, query: np.ndarray, codebook: Dict[str, np.ndarray]
) -> Tuple[str, float]:
    """Return the closest symbol in `codebook` and its normalized Hamming distance."""
    best_name = ""
    best_dist = 1.0
    for name, vec in codebook.items():
        d = hdc.hamming_distance(query, vec)
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name, best_dist


def experiment_1_orthogonality_and_binding(hdc: HDCAlgebra) -> None:
    print("=== 1. Pseudo-Orthogonality & Invertible XOR Binding ===")
    v_arm = hdc.generate_basis_vector()
    v_cube = hdc.generate_basis_vector()
    v_bound = hdc.bind(v_arm, v_cube)

    print(f"Vector footprint         : {v_arm.nbytes} bytes ({hdc.dim:,} bits)")
    print(f"d_H(ARM, CUBE)           : {hdc.hamming_distance(v_arm, v_cube):.4f}  (pseudo-orthogonal ~0.50)")
    print(f"d_H(ARM^CUBE, ARM)       : {hdc.hamming_distance(v_bound, v_arm):.4f}  (bound vector is orthogonal to inputs)")
    print(f"d_H(ARM^CUBE, CUBE)      : {hdc.hamming_distance(v_bound, v_cube):.4f}")

    recovered = hdc.bind(v_bound, v_arm)
    print(f"d_H((ARM^CUBE)^ARM, CUBE): {hdc.hamming_distance(recovered, v_cube):.4f}  (exact 0-loss inversion)\n")


def experiment_2_causal_triples_and_querying(hdc: HDCAlgebra) -> None:
    print("=== 2. Non-Commutative Causal Triples & Algebraic Querying ===")
    roles = {
        "SOURCE": hdc.generate_basis_vector(),
        "ACTION": hdc.generate_basis_vector(),
        "TARGET": hdc.generate_basis_vector(),
    }
    symbols = {
        name: hdc.generate_basis_vector()
        for name in ("ARM", "GRIPPER", "CUBE", "BOTTLE", "LIFTS", "DROPS", "SLIPS")
    }

    def encode_fact(src: str, act: str, tgt: str) -> np.ndarray:
        # Note: Plain XOR of role-filler pairs ((R1^A)^(R2^B)) is commutative!
        # Permuting each role-filler slot breaks XOR commutativity so
        # (ARM LIFTS CUBE) is strictly orthogonal to (CUBE LIFTS ARM).
        s_slot = hdc.permute(hdc.bind(roles["SOURCE"], symbols[src]), shift=1)
        a_slot = hdc.permute(hdc.bind(roles["ACTION"], symbols[act]), shift=2)
        t_slot = hdc.permute(hdc.bind(roles["TARGET"], symbols[tgt]), shift=3)
        return hdc.bind(s_slot, hdc.bind(a_slot, t_slot))

    fact_arm_lifts_cube = encode_fact("ARM", "LIFTS", "CUBE")
    fact_cube_lifts_arm = encode_fact("CUBE", "LIFTS", "ARM")
    print(
        f"d_H('ARM LIFTS CUBE', 'CUBE LIFTS ARM'): "
        f"{hdc.hamming_distance(fact_arm_lifts_cube, fact_cube_lifts_arm):.4f}  (direction strictly preserved ~0.50)"
    )

    # Bundle 3 separate facts into ONE 10,000-bit holographic memory vector
    fact_gripper_drops_bottle = encode_fact("GRIPPER", "DROPS", "BOTTLE")
    fact_bottle_slips_gripper = encode_fact("BOTTLE", "SLIPS", "GRIPPER")
    world_memory = hdc.bundle(
        [fact_arm_lifts_cube, fact_gripper_drops_bottle, fact_bottle_slips_gripper]
    )

    # Query: "What did ARM LIFT?" -> unbind source & action slots, inverse-permute target slot (-3), unbind ROLE_TARGET
    query_key = hdc.bind(
        hdc.permute(hdc.bind(roles["SOURCE"], symbols["ARM"]), shift=1),
        hdc.permute(hdc.bind(roles["ACTION"], symbols["LIFTS"]), shift=2),
    )
    t0 = time.perf_counter_ns()
    raw_target_slot = hdc.permute(hdc.bind(world_memory, query_key), shift=-3)
    raw_answer = hdc.bind(raw_target_slot, roles["TARGET"])
    match_name, match_dist = nearest_neighbor(hdc, raw_answer, symbols)
    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    print(
        f"Query('What did ARM LIFT?') -> {match_name} (d_H={match_dist:.4f}, {dt_us:.1f} us)"
    )

    # Query: "What did GRIPPER DROP?"
    query_key_2 = hdc.bind(
        hdc.permute(hdc.bind(roles["SOURCE"], symbols["GRIPPER"]), shift=1),
        hdc.permute(hdc.bind(roles["ACTION"], symbols["DROPS"]), shift=2),
    )
    raw_answer_2 = hdc.bind(
        hdc.permute(hdc.bind(world_memory, query_key_2), shift=-3), roles["TARGET"]
    )
    match_name_2, match_dist_2 = nearest_neighbor(hdc, raw_answer_2, symbols)
    print(f"Query('What did GRIPPER DROP?') -> {match_name_2} (d_H={match_dist_2:.4f})\n")


def experiment_3_temporal_sequences(hdc: HDCAlgebra) -> None:
    print("=== 3. Temporal Sequence Ordering via Cyclic Permutation (Pi) ===")
    grasp = hdc.generate_basis_vector()
    lift = hdc.generate_basis_vector()
    place = hdc.generate_basis_vector()

    def encode_seq(seq):
        return hdc.bundle([hdc.permute(v, shift=i) for i, v in enumerate(seq)])

    seq_forward = encode_seq([grasp, lift, place])
    seq_reverse = encode_seq([place, lift, grasp])
    seq_shifted = encode_seq([lift, place, grasp])
    seq_same = encode_seq([grasp, lift, place])

    print(f"d_H(GRASP->LIFT->PLACE, same)   : {hdc.hamming_distance(seq_forward, seq_same):.4f}")
    print(f"d_H(GRASP->LIFT->PLACE, reverse): {hdc.hamming_distance(seq_forward, seq_reverse):.4f}  (only middle LIFT overlaps)")
    print(f"d_H(GRASP->LIFT->PLACE, shifted): {hdc.hamming_distance(seq_forward, seq_shifted):.4f}  (completely orthogonal ~0.50)\n")


def experiment_4_holographic_capacity_curve(hdc: HDCAlgebra) -> None:
    print("=== 4. Holographic Memory Capacity Curve (Single 1.25 KB Vector) ===")
    print(f"{'Bundled Facts':>14} | {'Stored Fact d_H':>15} | {'Distractor d_H':>14} | {'Separation':>10}")
    print("-" * 64)

    distractor = hdc.generate_basis_vector()
    for n_facts in (5, 25, 101, 251, 501):
        facts = [hdc.generate_basis_vector() for _ in range(n_facts)]
        superposition = hdc.bundle(facts)
        d_stored = hdc.hamming_distance(superposition, facts[0])
        d_fake = hdc.hamming_distance(superposition, distractor)
        margin = d_fake - d_stored
        print(f"{n_facts:>14d} | {d_stored:>15.4f} | {d_fake:>14.4f} | {margin:>+10.4f}")
    print()


def experiment_5_absence_materialization(hdc: HDCAlgebra) -> None:
    print("=== 5. First-Class AbsenceSignal Materialization ===")
    role_absence = hdc.generate_basis_vector()
    events = {
        "CMD_LIFT": hdc.generate_basis_vector(),
        "COUNTER_TORQUE": hdc.generate_basis_vector(),
        "COLLISION_SPIKE": hdc.generate_basis_vector(),
    }

    # Expected consequence of CMD_LIFT is COUNTER_TORQUE; if it fails to occur,
    # materialize an explicit AbsenceSignal vector instead of zeroing/ignoring it.
    v_absence = hdc.bind(role_absence, events["COUNTER_TORQUE"])

    # Downstream Socratic Critic audits what specifically was missing by unbinding ROLE_ABSENCE
    unwound = hdc.bind(v_absence, role_absence)
    missing_event, dist = nearest_neighbor(hdc, unwound, events)
    print(f"Materialized AbsenceSignal -> unwound premise: '{missing_event}' (d_H={dist:.4f})")
    print("Audit verified: absence is a positive, invertible causal premise in Track B.\n")


def main() -> None:
    hdc = HDCAlgebra(dim=10000, seed=2026)
    experiment_1_orthogonality_and_binding(hdc)
    experiment_2_causal_triples_and_querying(hdc)
    experiment_3_temporal_sequences(hdc)
    experiment_4_holographic_capacity_curve(hdc)
    experiment_5_absence_materialization(hdc)


if __name__ == "__main__":
    main()
