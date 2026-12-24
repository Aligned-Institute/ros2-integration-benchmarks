"""Deterministic 10,000-bit Hyperdimensional Computing (HDC) primitives for robotics safety."""

from .algebra import HDCAlgebra
from .backends import (
    ActiveInferenceSupervisorBackend,
    HTTPJSONSupervisorBackend,
    LocalHDCSupervisorBackend,
    SupervisorBackend,
    create_supervisor_backend,
)
from .detector import DetectorResult, PayloadDropSupervisor

__all__ = [
    "HDCAlgebra",
    "DetectorResult",
    "PayloadDropSupervisor",
    "SupervisorBackend",
    "LocalHDCSupervisorBackend",
    "ActiveInferenceSupervisorBackend",
    "HTTPJSONSupervisorBackend",
    "create_supervisor_backend",
]
