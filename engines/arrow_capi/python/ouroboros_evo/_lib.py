"""ctypes bindings & zero-copy buffer/NumPy/Arrow validators for libouroboros_evo.so."""

from __future__ import annotations

import array
import ctypes
import os
from contextlib import ExitStack
from pathlib import Path
from typing import Any, List, Optional, Tuple

from ._arrow import ArrowArray, ArrowSchema, export_arrow_c, is_pyarrow_array

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None

OURO_OK = 0
OURO_ERR_ARROW_FORMAT = 21
OURO_ERR_ARROW_NULL_COUNT = 22
OURO_ERR_ARROW_LENGTH = 25
OURO_TOPK_MAX_K = 1024


class OuroQ6Out(ctypes.Structure):
    _fields_ = [
        ("revenue", ctypes.c_int64),
        ("matched_rows", ctypes.c_uint64),
        ("morsels_all_pass", ctypes.c_uint64),
        ("morsels_filtered", ctypes.c_uint64),
        ("morsels_pruned", ctypes.c_uint64),
        ("fast_skip_vecs", ctypes.c_uint64),
    ]


class OuroHJOut(ctypes.Structure):
    _fields_ = [
        ("promo_rev", ctypes.c_int64),
        ("total_rev", ctypes.c_int64),
        ("matched_rows", ctypes.c_uint64),
        ("morsels_all_pass", ctypes.c_uint64),
        ("morsels_filtered", ctypes.c_uint64),
        ("morsels_pruned", ctypes.c_uint64),
        ("fast_skip_vecs", ctypes.c_uint64),
        ("collisions", ctypes.c_uint64),
        ("plan_mode", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
    ]


class OuroTopKOut(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_uint64),
        ("morsels_total", ctypes.c_uint64),
        ("morsels_pruned", ctypes.c_uint64),
        ("skipped_vecs", ctypes.c_uint64),
    ]


_LIB: Optional[ctypes.CDLL] = None


def _find_library() -> Path:
    env_path = os.environ.get("OUROBOROS_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"OUROBOROS_LIB_PATH does not exist: {p}")

    here = Path(__file__).resolve().parent
    candidates = [
        here / "libouroboros_evo.so",
        here.parent.parent / "build" / "libouroboros_evo.so",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not locate libouroboros_evo.so. Run `make lib` or set OUROBOROS_LIB_PATH."
    )


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    lib = ctypes.CDLL(str(_find_library()))

    lib.ouro_version.argtypes = []
    lib.ouro_version.restype = ctypes.c_char_p

    lib.ouro_has_avx512f.argtypes = []
    lib.ouro_has_avx512f.restype = ctypes.c_int32

    lib.ouro_err_str.argtypes = [ctypes.c_int32]
    lib.ouro_err_str.restype = ctypes.c_char_p

    lib.ouro_q6_exec.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(OuroQ6Out),
    ]
    lib.ouro_q6_exec.restype = ctypes.c_int32

    lib.ouro_q6_arrow.argtypes = [
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(OuroQ6Out),
    ]
    lib.ouro_q6_arrow.restype = ctypes.c_int32

    lib.ouro_hj_exec.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.POINTER(OuroHJOut),
    ]
    lib.ouro_hj_exec.restype = ctypes.c_int32

    lib.ouro_hj_arrow.argtypes = [
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32,
        ctypes.POINTER(OuroHJOut),
    ]
    lib.ouro_hj_arrow.restype = ctypes.c_int32

    lib.ouro_topk_exec.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(OuroTopKOut),
    ]
    lib.ouro_topk_exec.restype = ctypes.c_int32

    lib.ouro_topk_arrow.argtypes = [
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.POINTER(ArrowArray), ctypes.POINTER(ArrowSchema),
        ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(OuroTopKOut),
    ]
    lib.ouro_topk_arrow.restype = ctypes.c_int32

    _LIB = lib
    return lib


def _check_rc(lib: ctypes.CDLL, rc: int) -> None:
    if rc == OURO_OK:
        return
    msg = lib.ouro_err_str(rc).decode("utf-8", errors="replace")
    if rc == OURO_ERR_ARROW_FORMAT:
        raise TypeError(f"Ouroboros error {rc}: {msg}")
    raise ValueError(f"Ouroboros error {rc}: {msg}")


def _extract_raw_buffer(obj: Any, expected_dtype: str, name: str) -> Tuple[int, int]:
    """Validate a contiguous 1D NumPy ndarray or array.array and return (ptr, length)."""
    if _np is not None and isinstance(obj, _np.ndarray):
        if obj.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {obj.shape}")
        target = _np.dtype(expected_dtype)
        if obj.dtype != target:
            raise TypeError(f"{name} must have dtype {target}, got {obj.dtype}")
        if not obj.flags["C_CONTIGUOUS"]:
            raise ValueError(f"{name} must be C-contiguous (zero-copy requirement)")
        return int(obj.ctypes.data), int(obj.shape[0])

    if isinstance(obj, array.array):
        expected_tc = "i" if expected_dtype == "int32" else "B"
        expected_sz = 4 if expected_dtype == "int32" else 1
        if obj.typecode != expected_tc or obj.itemsize != expected_sz:
            raise TypeError(
                f"{name} array.array must have typecode {expected_tc!r} ({expected_sz}B), "
                f"got {obj.typecode!r} ({obj.itemsize}B)"
            )
        ptr, length = obj.buffer_info()
        return int(ptr), int(length)

    raise TypeError(
        f"{name} must be a 1D C-contiguous numpy.ndarray ({expected_dtype}), "
        f"PyArrow Array, or array.array, got {type(obj).__name__}"
    )


def _all_arrow(objs: List[Any]) -> bool:
    flags = [is_pyarrow_array(o) for o in objs]
    if all(flags):
        return True
    if any(flags):
        raise TypeError("Cannot mix PyArrow arrays and raw NumPy/buffer arrays in the same call")
    return False


def version() -> str:
    return get_lib().ouro_version().decode("utf-8")


def has_avx512f() -> bool:
    return bool(get_lib().ouro_has_avx512f())


def tpch_q6(
    shipdate: Any,
    discount: Any,
    quantity: Any,
    price: Any,
    *,
    date_lo: int = 19940101,
    date_hi: int = 19950101,
    disc_lo: int = 5,
    disc_hi: int = 7,
    qty_hi: int = 24,
    enable_zonemap: bool = True,
    threads: int = 4,
) -> dict:
    lib = get_lib()
    out = OuroQ6Out()
    if _all_arrow([shipdate, discount, quantity, price]):
        with ExitStack() as st:
            a0, s0 = st.enter_context(export_arrow_c(shipdate, "i"))
            a1, s1 = st.enter_context(export_arrow_c(discount, "i"))
            a2, s2 = st.enter_context(export_arrow_c(quantity, "i"))
            a3, s3 = st.enter_context(export_arrow_c(price, "i"))
            if not (a0.length == a1.length == a2.length == a3.length):
                raise ValueError("All Q6 input columns must have identical length")
            rc = lib.ouro_q6_arrow(
                ctypes.byref(a0), ctypes.byref(s0),
                ctypes.byref(a1), ctypes.byref(s1),
                ctypes.byref(a2), ctypes.byref(s2),
                ctypes.byref(a3), ctypes.byref(s3),
                int(date_lo), int(date_hi), int(disc_lo), int(disc_hi), int(qty_hi),
                1 if enable_zonemap else 0, max(1, int(threads)), ctypes.byref(out),
            )
            _check_rc(lib, rc)
    else:
        p0, n0 = _extract_raw_buffer(shipdate, "int32", "shipdate")
        p1, n1 = _extract_raw_buffer(discount, "int32", "discount")
        p2, n2 = _extract_raw_buffer(quantity, "int32", "quantity")
        p3, n3 = _extract_raw_buffer(price, "int32", "price")
        if not (n0 == n1 == n2 == n3):
            raise ValueError(f"Q6 column length mismatch: {(n0, n1, n2, n3)}")
        rc = lib.ouro_q6_exec(
            ctypes.c_void_p(p0), ctypes.c_void_p(p1), ctypes.c_void_p(p2), ctypes.c_void_p(p3),
            n0, int(date_lo), int(date_hi), int(disc_lo), int(disc_hi), int(qty_hi),
            1 if enable_zonemap else 0, max(1, int(threads)), ctypes.byref(out),
        )
        _check_rc(lib, rc)

    return {
        "revenue": int(out.revenue),
        "matched_rows": int(out.matched_rows),
        "morsels_all_pass": int(out.morsels_all_pass),
        "morsels_filtered": int(out.morsels_filtered),
        "morsels_pruned": int(out.morsels_pruned),
        "fast_skip_vecs": int(out.fast_skip_vecs),
    }


def hash_join(
    build_key: Any,
    build_promo: Any,
    probe_key: Any,
    probe_date: Any,
    probe_price: Any,
    probe_disc: Any,
    *,
    date_lo: int = 0,
    date_hi: int = 99999999,
    apply_date_filter: bool = True,
    threads: int = 4,
) -> dict:
    lib = get_lib()
    out = OuroHJOut()
    if _all_arrow([build_key, build_promo, probe_key, probe_date, probe_price, probe_disc]):
        with ExitStack() as st:
            abk, sbk = st.enter_context(export_arrow_c(build_key, "i"))
            abp, sbp = st.enter_context(export_arrow_c(build_promo, "C"))
            apk, spk = st.enter_context(export_arrow_c(probe_key, "i"))
            apd, spd = st.enter_context(export_arrow_c(probe_date, "i"))
            app, spp = st.enter_context(export_arrow_c(probe_price, "i"))
            apc, spc = st.enter_context(export_arrow_c(probe_disc, "i"))
            if abk.length != abp.length:
                raise ValueError("build_key and build_promo must have identical length")
            if not (apk.length == apd.length == app.length == apc.length):
                raise ValueError("All probe columns must have identical length")
            rc = lib.ouro_hj_arrow(
                ctypes.byref(abk), ctypes.byref(sbk),
                ctypes.byref(abp), ctypes.byref(sbp),
                ctypes.byref(apk), ctypes.byref(spk),
                ctypes.byref(apd), ctypes.byref(spd),
                ctypes.byref(app), ctypes.byref(spp),
                ctypes.byref(apc), ctypes.byref(spc),
                int(date_lo), int(date_hi), 1 if apply_date_filter else 0,
                max(1, int(threads)), ctypes.byref(out),
            )
            _check_rc(lib, rc)
    else:
        pbk, nbk = _extract_raw_buffer(build_key, "int32", "build_key")
        pbp, nbp = _extract_raw_buffer(build_promo, "uint8", "build_promo")
        if nbk != nbp:
            raise ValueError(f"Build column length mismatch: {nbk} != {nbp}")
        ppk, npk = _extract_raw_buffer(probe_key, "int32", "probe_key")
        ppd, npd = _extract_raw_buffer(probe_date, "int32", "probe_date")
        ppp, npp = _extract_raw_buffer(probe_price, "int32", "probe_price")
        ppc, npc = _extract_raw_buffer(probe_disc, "int32", "probe_disc")
        if not (npk == npd == npp == npc):
            raise ValueError(f"Probe column length mismatch: {(npk, npd, npp, npc)}")
        rc = lib.ouro_hj_exec(
            ctypes.c_void_p(pbk), ctypes.c_void_p(pbp), nbk,
            ctypes.c_void_p(ppk), ctypes.c_void_p(ppd),
            ctypes.c_void_p(ppp), ctypes.c_void_p(ppc), npk,
            int(date_lo), int(date_hi), 1 if apply_date_filter else 0,
            max(1, int(threads)), ctypes.byref(out),
        )
        _check_rc(lib, rc)

    mode_names = {0: "DENSE_PERFECT", 1: "DIRECT_OA", 2: "RADIX_OA"}
    return {
        "promo_rev": int(out.promo_rev),
        "total_rev": int(out.total_rev),
        "matched_rows": int(out.matched_rows),
        "morsels_all_pass": int(out.morsels_all_pass),
        "morsels_filtered": int(out.morsels_filtered),
        "morsels_pruned": int(out.morsels_pruned),
        "fast_skip_vecs": int(out.fast_skip_vecs),
        "collisions": int(out.collisions),
        "plan_mode": mode_names.get(int(out.plan_mode), str(out.plan_mode)),
    }


def topk(
    keys: Any,
    payloads: Any,
    k: int = 10,
    threads: int = 4,
    use_zonemap: bool = True,
) -> Tuple[Any, Any]:
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer")
    if k <= 0 or k > OURO_TOPK_MAX_K:
        raise ValueError(f"k must be in 1..{OURO_TOPK_MAX_K}, got {k}")

    lib = get_lib()
    stats = OuroTopKOut()

    if _np is not None:
        out_k = _np.empty(k, dtype=_np.int32)
        out_p = _np.empty(k, dtype=_np.int32)
        ptr_k = ctypes.c_void_p(int(out_k.ctypes.data))
        ptr_p = ctypes.c_void_p(int(out_p.ctypes.data))
    else:
        out_k = array.array("i", [0] * k)
        out_p = array.array("i", [0] * k)
        ptr_k = ctypes.c_void_p(out_k.buffer_info()[0])
        ptr_p = ctypes.c_void_p(out_p.buffer_info()[0])

    if _all_arrow([keys, payloads]):
        with ExitStack() as st:
            ak, sk = st.enter_context(export_arrow_c(keys, "i"))
            ap, sp = st.enter_context(export_arrow_c(payloads, "i"))
            if ak.length != ap.length:
                raise ValueError(f"Top-K length mismatch: {ak.length} != {ap.length}")
            rc = lib.ouro_topk_arrow(
                ctypes.byref(ak), ctypes.byref(sk),
                ctypes.byref(ap), ctypes.byref(sp),
                k, max(1, int(threads)), 1 if use_zonemap else 0,
                ptr_k, ptr_p, ctypes.byref(stats),
            )
            _check_rc(lib, rc)
    else:
        pk, nk = _extract_raw_buffer(keys, "int32", "keys")
        pp, np_ = _extract_raw_buffer(payloads, "int32", "payloads")
        if nk != np_:
            raise ValueError(f"Top-K length mismatch: {nk} != {np_}")
        rc = lib.ouro_topk_exec(
            ctypes.c_void_p(pk), ctypes.c_void_p(pp), nk, k,
            max(1, int(threads)), 1 if use_zonemap else 0,
            None, 0, ptr_k, ptr_p, ctypes.byref(stats),
        )
        _check_rc(lib, rc)

    cnt = int(stats.count)
    return out_k[:cnt], out_p[:cnt]
