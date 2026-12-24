"""Zero-dependency ctypes bridge to the native C++20 SIMD HDC kernel.

Loads ``cpp/build/libhdc_kernel.{dylib,so}`` (or the path specified in
``HDC_KERNEL_LIB``) and exposes both bit-exact primitives (bind, permute,
bundle3, bundle5, hamming_distance) and a drop-in ``CppPayloadDropSupervisor``
that executes the full 10,000-bit reflex step in native C++20 (AVX-512 / AVX2 /
ARM NEON) at sub-microsecond latency.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence
import numpy as np

from .detector import DetectorResult, PayloadDropSupervisor


class _HDCStepResult(ctypes.Structure):
    _fields_ = [
        ("ready", ctypes.c_int32),
        ("payload_drop", ctypes.c_int32),
        ("hamming_distance", ctypes.c_double),
        ("torque_bin", ctypes.c_int32),
        ("accel_bin", ctypes.c_int32),
        ("latency_us", ctypes.c_double),
        ("expected_torque_bin", ctypes.c_int32),
        ("has_absence_vector", ctypes.c_int32),
    ]


_U8_PTR = ctypes.POINTER(ctypes.c_uint8)


def _find_library_path() -> Path:
    env_path = os.environ.get("HDC_KERNEL_LIB", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"HDC_KERNEL_LIB does not exist: {p}")

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "cpp" / "build" / f"libhdc_kernel{ext}",
        Path(__file__).resolve().parent / f"libhdc_kernel{ext}",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Native C++20 HDC kernel not found (checked {[str(c) for c in candidates]}). "
        "Build it with: make -C cpp all"
    )


_LIB_CACHE: Optional[ctypes.CDLL] = None


def load_cpp_kernel() -> ctypes.CDLL:
    """Load and bind the native C++20 shared library (cached)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    lib = ctypes.CDLL(str(_find_library_path()))

    lib.hdc_simd_backend.argtypes = []
    lib.hdc_simd_backend.restype = ctypes.c_char_p

    lib.hdc_bind.argtypes = [_U8_PTR, _U8_PTR, _U8_PTR, ctypes.c_size_t]
    lib.hdc_bind.restype = None

    lib.hdc_permute.argtypes = [_U8_PTR, _U8_PTR, ctypes.c_size_t, ctypes.c_int64]
    lib.hdc_permute.restype = None

    lib.hdc_bundle3.argtypes = [_U8_PTR, _U8_PTR, _U8_PTR, _U8_PTR, ctypes.c_size_t]
    lib.hdc_bundle3.restype = None

    lib.hdc_bundle5.argtypes = [
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
        ctypes.c_size_t,
    ]
    lib.hdc_bundle5.restype = None

    lib.hdc_hamming_distance.argtypes = [_U8_PTR, _U8_PTR, ctypes.c_size_t]
    lib.hdc_hamming_distance.restype = ctypes.c_double

    lib.hdc_supervisor_create.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
    ]
    lib.hdc_supervisor_create.restype = ctypes.c_void_p

    lib.hdc_supervisor_destroy.argtypes = [ctypes.c_void_p]
    lib.hdc_supervisor_destroy.restype = None

    lib.hdc_supervisor_reset.argtypes = [ctypes.c_void_p]
    lib.hdc_supervisor_reset.restype = None

    lib.hdc_supervisor_set_nominal.argtypes = [
        ctypes.c_void_p,
        _U8_PTR,
        ctypes.c_int32,
    ]
    lib.hdc_supervisor_set_nominal.restype = None

    lib.hdc_supervisor_set_absence_max.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.hdc_supervisor_set_absence_max.restype = None

    lib.hdc_supervisor_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        _U8_PTR,
    ]
    lib.hdc_supervisor_step.restype = _HDCStepResult

    _LIB_CACHE = lib
    return lib


def is_cpp_kernel_available() -> bool:
    """Return True if the compiled native C++20 kernel library is loadable."""
    try:
        load_cpp_kernel()
        return True
    except (FileNotFoundError, OSError):
        return False


def simd_backend() -> str:
    """Return the active compile-time SIMD backend name (e.g., AVX-512, AVX2, ARM_NEON)."""
    lib = load_cpp_kernel()
    return lib.hdc_simd_backend().decode("utf-8")


def _as_u8_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint8):
    return arr.ctypes.data_as(_U8_PTR)


def cpp_bind(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(v1, dtype=np.uint8)
    b = np.ascontiguousarray(v2, dtype=np.uint8)
    out = np.empty_like(a)
    load_cpp_kernel().hdc_bind(_as_u8_ptr(a), _as_u8_ptr(b), _as_u8_ptr(out), a.size)
    return out


def cpp_permute(v: np.ndarray, shift: int = 1) -> np.ndarray:
    a = np.ascontiguousarray(v, dtype=np.uint8)
    out = np.empty_like(a)
    load_cpp_kernel().hdc_permute(_as_u8_ptr(a), _as_u8_ptr(out), a.size, int(shift))
    return out


def cpp_bundle3(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    a0 = np.ascontiguousarray(v0, dtype=np.uint8)
    a1 = np.ascontiguousarray(v1, dtype=np.uint8)
    a2 = np.ascontiguousarray(v2, dtype=np.uint8)
    out = np.empty_like(a0)
    load_cpp_kernel().hdc_bundle3(
        _as_u8_ptr(a0), _as_u8_ptr(a1), _as_u8_ptr(a2), _as_u8_ptr(out), a0.size
    )
    return out


def cpp_bundle5(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    v4: np.ndarray,
) -> np.ndarray:
    a0 = np.ascontiguousarray(v0, dtype=np.uint8)
    a1 = np.ascontiguousarray(v1, dtype=np.uint8)
    a2 = np.ascontiguousarray(v2, dtype=np.uint8)
    a3 = np.ascontiguousarray(v3, dtype=np.uint8)
    a4 = np.ascontiguousarray(v4, dtype=np.uint8)
    out = np.empty_like(a0)
    load_cpp_kernel().hdc_bundle5(
        _as_u8_ptr(a0),
        _as_u8_ptr(a1),
        _as_u8_ptr(a2),
        _as_u8_ptr(a3),
        _as_u8_ptr(a4),
        _as_u8_ptr(out),
        a0.size,
    )
    return out


def cpp_hamming_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    a = np.ascontiguousarray(v1, dtype=np.uint8)
    b = np.ascontiguousarray(v2, dtype=np.uint8)
    return float(
        load_cpp_kernel().hdc_hamming_distance(_as_u8_ptr(a), _as_u8_ptr(b), a.size)
    )


class CppPayloadDropSupervisor:
    """Bit-exact C++20 SIMD supervisor mirroring PayloadDropSupervisor.

    Generates identical deterministic LHV codebooks via PayloadDropSupervisor
    at init/calibration time and executes the entire 1,000 Hz reflex step
    inside the native C++20 SIMD kernel (zero Python allocations in hot path).
    """

    def __init__(self, **supervisor_kwargs: Any) -> None:
        self._lib = load_cpp_kernel()
        self._py = PayloadDropSupervisor(**supervisor_kwargs)
        if self._py.window_size not in (3, 5):
            raise ValueError(
                "CppPayloadDropSupervisor currently supports window_size in (3, 5)."
            )

        self._nbytes = self._py.hdc.byte_dim
        self._bound_torque = np.ascontiguousarray(
            np.vstack(self._py._bound_torque), dtype=np.uint8
        )
        self._bound_accel = np.ascontiguousarray(
            np.vstack(self._py._bound_accel), dtype=np.uint8
        )
        self._role_absence = np.ascontiguousarray(self._py.role_absence, dtype=np.uint8)
        self._nominal_sig = np.ascontiguousarray(
            self._py.nominal_signature, dtype=np.uint8
        )
        self._absence_buf = np.empty(self._nbytes, dtype=np.uint8)

        self._handle = self._lib.hdc_supervisor_create(
            self._nbytes,
            self._py.window_size,
            self._py.num_bins,
            float(self._py.anomaly_threshold),
            float(self._py.t_min),
            float(self._py.t_max),
            float(self._py.a_min),
            float(self._py.a_max),
            int(self._py.expected_torque_bin),
            int(self._py.absence_torque_bin_max),
            _as_u8_ptr(self._bound_torque),
            _as_u8_ptr(self._bound_accel),
            _as_u8_ptr(self._role_absence),
            _as_u8_ptr(self._nominal_sig),
        )
        if not self._handle:
            raise RuntimeError("Failed to initialize native C++20 HDCSupervisorHandle.")

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib:
            lib.hdc_supervisor_destroy(handle)
            self._handle = None

    @property
    def simd_backend(self) -> str:
        return self._lib.hdc_simd_backend().decode("utf-8")

    @property
    def expected_torque_bin(self) -> int:
        return self._py.expected_torque_bin

    @expected_torque_bin.setter
    def expected_torque_bin(self, value: int) -> None:
        self._py.expected_torque_bin = int(value)
        self._lib.hdc_supervisor_set_nominal(
            self._handle, _as_u8_ptr(self._nominal_sig), int(value)
        )

    @property
    def absence_torque_bin_max(self) -> int:
        return self._py.absence_torque_bin_max

    @absence_torque_bin_max.setter
    def absence_torque_bin_max(self, value: int) -> None:
        self._py.absence_torque_bin_max = int(value)
        self._lib.hdc_supervisor_set_absence_max(self._handle, int(value))

    @property
    def supervisor(self) -> PayloadDropSupervisor:
        return self._py

    def reset(self) -> None:
        self._py.reset()
        self._lib.hdc_supervisor_reset(self._handle)

    def calibrate_nominal(
        self,
        efforts: Sequence[float],
        velocities: Sequence[float],
        timestamps: Sequence[float],
    ) -> np.ndarray:
        sig = self._py.calibrate_nominal(efforts, velocities, timestamps)
        self._nominal_sig = np.ascontiguousarray(sig, dtype=np.uint8)
        self._lib.hdc_supervisor_set_nominal(
            self._handle,
            _as_u8_ptr(self._nominal_sig),
            int(self._py.expected_torque_bin),
        )
        return self._nominal_sig

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
        expected_effort: Optional[float] = None,
    ) -> DetectorResult:
        has_exp = 1 if expected_effort is not None else 0
        exp_val = float(expected_effort) if expected_effort is not None else 0.0
        res = self._lib.hdc_supervisor_step(
            self._handle,
            float(effort),
            float(velocity),
            float(timestamp),
            has_exp,
            exp_val,
            _as_u8_ptr(self._absence_buf),
        )
        absence_vec = self._absence_buf.copy() if res.has_absence_vector else None
        return DetectorResult(
            ready=bool(res.ready),
            payload_drop=bool(res.payload_drop),
            hamming_distance=float(res.hamming_distance),
            torque_bin=int(res.torque_bin),
            accel_bin=int(res.accel_bin),
            latency_us=float(res.latency_us),
            absence_vector=absence_vec,
            expected_torque_bin=int(res.expected_torque_bin) if res.payload_drop else None,
        )
