"""Ouroboros-Evo v3.3 — Zero-copy Apache Arrow C Data Interface & AVX-512F+DQ Micro-JIT Engine."""

from ._abi import (
    ArrowArray,
    ArrowSchema,
    OuroError,
    V3AggResult,
    V3ExprSpec,
    V3GroupRow,
    V3TableStats,
    load_lib,
)
from .table import OuroborosTable, pack

__version__ = "3.0.0"


def version() -> str:
    return load_lib().ouro_v3_version().decode("utf-8")


def has_avx512f() -> bool:
    return bool(load_lib().ouro_v3_has_avx512f())


def last_seals() -> int:
    return int(load_lib().ouro_v3_last_seals())


def last_compile_us() -> float:
    return float(load_lib().ouro_v3_last_compile_us())


__all__ = [
    "__version__",
    "ArrowArray",
    "ArrowSchema",
    "OuroError",
    "OuroborosTable",
    "V3AggResult",
    "V3ExprSpec",
    "V3GroupRow",
    "V3TableStats",
    "has_avx512f",
    "last_compile_us",
    "last_seals",
    "pack",
    "version",
]
