"""Zero-dependency ctypes bindings for libouroboros_v3.so + Apache Arrow C Data Interface."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

OURO_V3_OK = 0
OURO_V3_MAX_COLS = 16
OURO_V3_MAX_PREDS = 16
OURO_V3_MAX_DAG_NODES = 32
OURO_V3_MAX_STR_IN_SET = 16
OURO_V3_MAX_LITERAL_LEN = 256
OURO_V3_MAX_TOPK = 1024

OURO_V3_OP_EQ = 0
OURO_V3_OP_NE = 1
OURO_V3_OP_LT = 2
OURO_V3_OP_LE = 3
OURO_V3_OP_GT = 4
OURO_V3_OP_GE = 5
OURO_V3_OP_BETWEEN = 6
OURO_V3_OP_IS_NULL = 7
OURO_V3_OP_IS_NOT_NULL = 8
OURO_V3_OP_STR_EQ = 9
OURO_V3_OP_STR_NE = 10
OURO_V3_OP_STR_IN_SET = 11
OURO_V3_OP_STR_PREFIX = 12

OURO_V3_NODE_LEAF = 0
OURO_V3_NODE_AND = 1
OURO_V3_NODE_OR = 2
OURO_V3_NODE_NOT = 3
OURO_V3_NODE_XOR = 4
OURO_V3_NODE_TRUE = 5
OURO_V3_NODE_FALSE = 6

OURO_V3_MODE_AGG = 1
OURO_V3_MODE_EMIT_BITSET = 2

OURO_V3_AGG_COUNT = 1
OURO_V3_AGG_SUM = 2
OURO_V3_AGG_MIN = 4
OURO_V3_AGG_MAX = 8
OURO_V3_AGG_SUM_PROD = 16

ERR_MESSAGES = {
    -1: "INVALID_ARG",
    -2: "MMAP_FAIL",
    -3: "SEAL_FAIL",
    -4: "RNG_FAIL",
    -5: "GADGET_DETECTED",
    -6: "TOO_LARGE_CODE",
    -7: "BAD_PLAN_HASH",
    -8: "UNSUPPORTED_W",
    -9: "BAD_DAG",
    -10: "OOM",
    -11: "DICT_OVERFLOW",
    -12: "TOO_MANY_GROUPS",
    -13: "ARROW_FORMAT",
    -14: "ROW_MISMATCH",
    -15: "COL_LIMIT",
    -16: "BAD_SCHEMA",
}


class ArrowSchema(ctypes.Structure):
    pass


ArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
    ("dictionary", ctypes.POINTER(ArrowSchema)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))),
    ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
    pass


ArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
    ("dictionary", ctypes.POINTER(ArrowArray)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))),
    ("private_data", ctypes.c_void_p),
]


class V3PredStrArg(ctypes.Structure):
    _fields_ = [
        ("num_literals", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("lit_lens", ctypes.c_uint16 * OURO_V3_MAX_STR_IN_SET),
        ("lits", (ctypes.c_uint8 * OURO_V3_MAX_LITERAL_LEN) * OURO_V3_MAX_STR_IN_SET),
    ]


class V3DagNode(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("lhs", ctypes.c_uint8),
        ("rhs", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


class V3ExprSpec(ctypes.Structure):
    _fields_ = [
        ("num_preds", ctypes.c_uint8),
        ("num_nodes", ctypes.c_uint8),
        ("root_node", ctypes.c_uint8),
        ("mode_flags", ctypes.c_uint8),
        ("agg_flags", ctypes.c_uint8),
        ("sum_col", ctypes.c_uint8),
        ("minmax_col", ctypes.c_uint8),
        ("prod_col_a", ctypes.c_uint8),
        ("prod_col_b", ctypes.c_uint8),
        ("enable_zm", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 6),
        ("pred_col", ctypes.c_uint8 * OURO_V3_MAX_PREDS),
        ("pred_op", ctypes.c_uint8 * OURO_V3_MAX_PREDS),
        ("pred_lo_i64", ctypes.c_int64 * OURO_V3_MAX_PREDS),
        ("pred_hi_i64", ctypes.c_int64 * OURO_V3_MAX_PREDS),
        ("pred_lo_f64", ctypes.c_double * OURO_V3_MAX_PREDS),
        ("pred_hi_f64", ctypes.c_double * OURO_V3_MAX_PREDS),
        ("pred_str", V3PredStrArg * OURO_V3_MAX_PREDS),
        ("nodes", V3DagNode * OURO_V3_MAX_DAG_NODES),
    ]


class V3AggResult(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint64),
        ("sum_i64", ctypes.c_int64),
        ("min_i64", ctypes.c_int64),
        ("max_i64", ctypes.c_int64),
        ("sum_prod_i64", ctypes.c_int64),
        ("sum_f64", ctypes.c_double),
        ("min_f64", ctypes.c_double),
        ("max_f64", ctypes.c_double),
        ("sum_prod_f64", ctypes.c_double),
        ("zm_skipped_blocks", ctypes.c_uint64),
        ("exc_blocks_run", ctypes.c_uint64),
        ("fast_skip_vecs", ctypes.c_uint64),
        ("has_minmax", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 31),
    ]


class V3GroupRow(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_int32),
        ("occupied", ctypes.c_uint32),
        ("count", ctypes.c_uint64),
        ("sum_i64", ctypes.c_int64),
        ("min_i32", ctypes.c_int32),
        ("max_i32", ctypes.c_int32),
    ]


class V3TableStats(ctypes.Structure):
    _fields_ = [
        ("num_cols", ctypes.c_size_t),
        ("num_rows", ctypes.c_size_t),
        ("num_blocks", ctypes.c_size_t),
        ("raw_bytes", ctypes.c_size_t),
        ("compressed_bytes", ctypes.c_size_t),
        ("compression_ratio", ctypes.c_double),
    ]


class OuroError(RuntimeError):
    def __init__(self, code: int, context: str = "") -> None:
        name = ERR_MESSAGES.get(code, f"ERR_{code}")
        msg = f"Ouroboros-Evo v3 error {name} ({code})"
        if context:
            msg = f"{msg}: {context}"
        super().__init__(msg)
        self.code = code


def check_rc(rc: int, context: str = "") -> None:
    if rc != OURO_V3_OK:
        raise OuroError(rc, context)


_LIB_CACHE: Optional[ctypes.CDLL] = None


def _candidate_paths() -> list[Path]:
    env_p = os.environ.get("OURO_V3_LIB")
    here = Path(__file__).resolve()
    cands = []
    if env_p:
        cands.append(Path(env_p))
    cands.extend([
        here.parent / "libouroboros_v3.so",
        here.parents[2] / "build" / "libouroboros_v3.so",
        Path.cwd() / "build" / "libouroboros_v3.so",
        Path.cwd() / "libouroboros_v3.so",
    ])
    return cands


def load_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    tried = []
    for p in _candidate_paths():
        tried.append(str(p))
        if p.is_file():
            lib = ctypes.CDLL(str(p))
            _bind_signatures(lib)
            _LIB_CACHE = lib
            return lib
    raise FileNotFoundError(
        "Could not locate libouroboros_v3.so. Set OURO_V3_LIB or run `make lib`. Tried: "
        + ", ".join(tried)
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.ouro_v3_version.restype = ctypes.c_char_p
    lib.ouro_v3_version.argtypes = []

    lib.ouro_v3_has_avx512f.restype = ctypes.c_int32
    lib.ouro_v3_has_avx512f.argtypes = []

    lib.ouro_v3_table_create.restype = ctypes.c_void_p
    lib.ouro_v3_table_create.argtypes = []

    lib.ouro_v3_table_destroy.restype = None
    lib.ouro_v3_table_destroy.argtypes = [ctypes.c_void_p]

    for fn_name in (
        "ouro_v3_table_add_i32_arrow",
        "ouro_v3_table_add_f64_arrow",
        "ouro_v3_table_add_str_arrow",
    ):
        fn = getattr(lib, fn_name)
        fn.restype = ctypes.c_int32
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ArrowSchema),
            ctypes.POINTER(ArrowArray),
            ctypes.POINTER(ctypes.c_uint8),
        ]

    lib.ouro_v3_table_stats.restype = ctypes.c_int32
    lib.ouro_v3_table_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(V3TableStats)]

    lib.ouro_v3_exec_query.restype = ctypes.c_int32
    lib.ouro_v3_exec_query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(V3ExprSpec),
        ctypes.c_uint32,
        ctypes.POINTER(V3AggResult),
    ]

    lib.ouro_v3_exec_bitset.restype = ctypes.c_int32
    lib.ouro_v3_exec_bitset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(V3ExprSpec),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint64),
    ]

    lib.ouro_v3_exec_groupby.restype = ctypes.c_int32
    lib.ouro_v3_exec_groupby.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(V3ExprSpec),
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.POINTER(V3GroupRow),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]

    lib.ouro_v3_exec_topk.restype = ctypes.c_int32
    lib.ouro_v3_exec_topk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(V3ExprSpec),
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_size_t),
    ]

    lib.ouro_v3_last_seals.restype = ctypes.c_int32
    lib.ouro_v3_last_seals.argtypes = []

    lib.ouro_v3_last_compile_us.restype = ctypes.c_double
    lib.ouro_v3_last_compile_us.argtypes = []

    lib.ouro_v3_self_check_gadgets.restype = ctypes.c_int32
    lib.ouro_v3_self_check_gadgets.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
