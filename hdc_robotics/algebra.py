"""10,000-bit Hyperdimensional Computing (HDC) algebra primitives.

Implements the invariant-preserving Track B vector substrate:
  1. Structural Role Binding (invertible XOR)
  2. Temporal Permutation (bit-packed cyclic bit roll)
  3. Holographic Bundling (bit-sliced majority rule for N=3/5, general fallback)
  4. Level Hypervector (LHV) Codebooks for noise-resilient continuous encoding
  5. Distance Verification (hardware-accelerated POPCNT Hamming distance)
"""

from __future__ import annotations

from typing import List, Sequence
import numpy as np


class HDCAlgebra:
    """Discrete, deterministic Track B binary vector-symbolic algebra."""

    def __init__(self, dim: int = 10000, seed: int = 42) -> None:
        if dim <= 0 or dim % 8 != 0:
            raise ValueError("Dimensionality `dim` must be a positive multiple of 8.")
        self.dim = dim
        self.byte_dim = dim // 8
        self.rng = np.random.default_rng(seed)

    def generate_basis_vector(self) -> np.ndarray:
        """Generate a pseudo-orthogonal binary hypervector bit-packed as uint8."""
        return self.rng.integers(0, 256, size=self.byte_dim, dtype=np.uint8)

    def generate_level_codebook(self, num_levels: int) -> List[np.ndarray]:
        """Generate correlated Level Hypervectors (LHV) for continuous scalars.

        Adjacent levels share high similarity (Hamming distance scales linearly
        with |i - j|), while opposite extremes are pseudo-orthogonal (d_H ~ 0.50).
        This prevents minor sensor jitter from triggering false anomalies.
        """
        if num_levels < 2:
            raise ValueError("`num_levels` must be at least 2.")

        base_bits = self.rng.integers(0, 2, size=self.dim, dtype=np.uint8)
        # Flip half the dimensions across the full range so endpoints are orthogonal
        flip_order = self.rng.permutation(self.dim)[: self.dim // 2]
        flips_per_step = len(flip_order) // (num_levels - 1)

        codebook: List[np.ndarray] = []
        current = base_bits.copy()
        codebook.append(np.packbits(current))

        for level in range(1, num_levels):
            start = (level - 1) * flips_per_step
            end = level * flips_per_step if level < num_levels - 1 else len(flip_order)
            current[flip_order[start:end]] ^= 1
            codebook.append(np.packbits(current))

        return codebook

    @staticmethod
    def bind(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """Invertible bitwise XOR role binding: v_bound = v_role ^ v_val."""
        return np.bitwise_xor(v1, v2)

    @staticmethod
    def permute(v: np.ndarray, shift: int = 1) -> np.ndarray:
        """Bit-packed cyclic temporal bit permutation: Pi^k(v) = roll(v, k).

        Executes directly on packed uint8 arrays without unpackbits/packbits
        overhead, matching big-endian bit order of np.packbits.
        """
        total_bits = v.size * 8
        shift %= total_bits
        if shift == 0:
            return v.copy()

        byte_shift, bit_shift = divmod(shift, 8)
        rolled = np.roll(v, byte_shift) if byte_shift else v
        if bit_shift == 0:
            return rolled.copy() if byte_shift == 0 else rolled

        # In big-endian packbits order, rolling right by k shifts toward LSB
        # and brings the previous byte's low k bits into the high k bits.
        prev_bytes = np.roll(rolled, 1)
        return np.bitwise_or(
            np.right_shift(rolled, bit_shift),
            np.left_shift(prev_bytes, 8 - bit_shift),
        )

    @staticmethod
    def bundle(vectors: Sequence[np.ndarray]) -> np.ndarray:
        """Holographic bitwise majority-rule bundling over a sequence of vectors.

        Uses exact bit-sliced Boolean majority circuits for N=3 and N=5
        (avoiding unpackbits/packbits overhead), with a general fallback.
        """
        n = len(vectors)
        if n == 0:
            raise ValueError("Vector bundle set cannot be empty.")
        if n == 1:
            return vectors[0].copy()
        if n == 3:
            a, b, c = vectors[0], vectors[1], vectors[2]
            return (a & b) | (a & c) | (b & c)
        if n == 5:
            v0, v1, v2, v3, v4 = (
                vectors[0],
                vectors[1],
                vectors[2],
                vectors[3],
                vectors[4],
            )
            # Full adder on (v0, v1, v2) -> sum s1, carry c1
            x01 = v0 ^ v1
            s1 = x01 ^ v2
            c1 = (v0 & v1) | (v2 & x01)
            # Half adder on (v3, v4) -> sum s2, carry c2
            s2 = v3 ^ v4
            c2 = v3 & v4
            # Majority (>= 3 of 5) iff (c1 & c2) or ((c1 | c2) & (s1 | s2))
            return (c1 & c2) | ((c1 | c2) & (s1 | s2))

        unpacked = np.array([np.unpackbits(v) for v in vectors], dtype=np.int16)
        summed = np.sum(unpacked, axis=0)
        threshold = n / 2.0
        bundled_bits = (summed > threshold).astype(np.uint8)
        return np.packbits(bundled_bits)

    @staticmethod
    def hamming_distance(v1: np.ndarray, v2: np.ndarray) -> float:
        """Normalized Hamming distance via native bitwise POPCNT."""
        diff = np.bitwise_xor(v1, v2)
        set_bits = int(np.bitwise_count(diff).sum())
        return float(set_bits) / (v1.size * 8)
