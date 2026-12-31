"""Ouroboros-Evo v2.3: Zero-Copy Apache Arrow & AVX-512F JIT Execution Engine."""

from ._lib import has_avx512f, hash_join, topk, tpch_q6, version

__version__ = "2.3.0"
__all__ = [
    "version",
    "has_avx512f",
    "tpch_q6",
    "hash_join",
    "topk",
    "__version__",
]
