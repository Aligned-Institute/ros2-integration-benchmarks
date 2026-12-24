"""Deterministic 10,000-bit Hyperdimensional Computing (HDC) primitives for robotics safety."""

from .algebra import HDCAlgebra
from .backends import (
    ActiveInferenceSupervisorBackend,
    CppHDCSupervisorBackend,
    HTTPJSONSupervisorBackend,
    LocalHDCSupervisorBackend,
    SupervisorBackend,
    create_supervisor_backend,
)
from .cpp_kernel import CppPayloadDropSupervisor, is_cpp_kernel_available, simd_backend
from .detector import DetectorResult, PayloadDropSupervisor

__all__ = [
    "HDCAlgebra",
    "DetectorResult",
    "PayloadDropSupervisor",
    "CppPayloadDropSupervisor",
    "SupervisorBackend",
    "LocalHDCSupervisorBackend",
    "CppHDCSupervisorBackend",
    "ActiveInferenceSupervisorBackend",
    "HTTPJSONSupervisorBackend",
    "create_supervisor_backend",
    "is_cpp_kernel_available",
    "simd_backend",
]
