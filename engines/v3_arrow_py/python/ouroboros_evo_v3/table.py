"""High-level OuroborosTable wrapper with zero-copy Apache Arrow C Data Interface ingestion."""

from __future__ import annotations

import ctypes
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ._abi import (
    OURO_V3_AGG_COUNT,
    OURO_V3_AGG_MAX,
    OURO_V3_AGG_MIN,
    OURO_V3_AGG_SUM,
    OURO_V3_AGG_SUM_PROD,
    OURO_V3_MAX_TOPK,
    OURO_V3_MODE_AGG,
    OURO_V3_MODE_EMIT_BITSET,
    ArrowArray,
    ArrowSchema,
    V3AggResult,
    V3ExprSpec,
    V3GroupRow,
    V3TableStats,
    check_rc,
    load_lib,
)
from ._parser import compile_where_into_spec

_FREE_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))
_FREE_SC_TYPE = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))


def _make_noop_release_schema() -> Any:
    def _rel(ptr: Any) -> None:
        if ptr:
            ptr.contents.release = ctypes.cast(None, _FREE_SC_TYPE)

    return _FREE_SC_TYPE(_rel)


def _make_noop_release_array() -> Any:
    def _rel(ptr: Any) -> None:
        if ptr:
            ptr.contents.release = ctypes.cast(None, _FREE_CB_TYPE)

    return _FREE_CB_TYPE(_rel)


def _build_arrow_from_sequence(seq: Sequence[Any], hint: Optional[str] = None) -> Tuple[ArrowSchema, ArrowArray, str, List[Any]]:
    """Build zero-dep ArrowSchema/ArrowArray from a Python sequence (supports None NULLs)."""
    n = len(seq)
    has_null = any(x is None for x in seq)
    non_null = [x for x in seq if x is not None]

    if hint is None:
        if not non_null:
            hint = "i"
        elif isinstance(non_null[0], str):
            hint = "str"
        elif isinstance(non_null[0], float):
            hint = "f64"
        else:
            hint = "i32"

    keepalive: List[Any] = []
    null_count = 0
    bm_ptr: Any = None
    if has_null:
        nb = (n + 7) // 8
        bm_buf = (ctypes.c_uint8 * max(nb, 1))()
        for i, v in enumerate(seq):
            if v is not None:
                bm_buf[i >> 3] |= 1 << (i & 7)
            else:
                null_count += 1
        keepalive.append(bm_buf)
        bm_ptr = ctypes.cast(bm_buf, ctypes.c_void_p)

    schema = ArrowSchema()
    arr = ArrowArray()
    arr.length = n
    arr.null_count = null_count
    arr.offset = 0
    rel_s = _make_noop_release_schema()
    rel_a = _make_noop_release_array()
    keepalive.extend([rel_s, rel_a])
    schema.release = rel_s
    arr.release = rel_a

    if hint in ("i32", "i"):
        vals = (ctypes.c_int32 * max(n, 1))()
        for i, v in enumerate(seq):
            vals[i] = 0 if v is None else int(v)
        bufs = (ctypes.c_void_p * 2)(bm_ptr, ctypes.cast(vals, ctypes.c_void_p))
        keepalive.extend([vals, bufs])
        schema.format = b"i"
        arr.n_buffers = 2
        arr.buffers = ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p))
        return schema, arr, "i32", keepalive

    if hint in ("f64", "g"):
        vals = (ctypes.c_double * max(n, 1))()
        for i, v in enumerate(seq):
            vals[i] = 0.0 if v is None else float(v)
        bufs = (ctypes.c_void_p * 2)(bm_ptr, ctypes.cast(vals, ctypes.c_void_p))
        keepalive.extend([vals, bufs])
        schema.format = b"g"
        arr.n_buffers = 2
        arr.buffers = ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p))
        return schema, arr, "f64", keepalive

    if hint in ("str", "u", "U"):
        offs = (ctypes.c_int32 * (n + 1))()
        chunks: List[bytes] = []
        cursor = 0
        for i, v in enumerate(seq):
            offs[i] = cursor
            if v is not None:
                enc = v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")
                chunks.append(bytes(enc))
                cursor += len(enc)
        offs[n] = cursor
        payload = b"".join(chunks)
        pay_buf = ctypes.create_string_buffer(payload, max(len(payload), 1))
        bufs = (ctypes.c_void_p * 3)(
            bm_ptr,
            ctypes.cast(offs, ctypes.c_void_p),
            ctypes.cast(pay_buf, ctypes.c_void_p),
        )
        keepalive.extend([offs, pay_buf, bufs])
        schema.format = b"u"
        arr.n_buffers = 3
        arr.buffers = ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p))
        return schema, arr, "str", keepalive

    raise ValueError(f"Unsupported column hint: {hint!r}")


def _build_arrow_from_numpy(arr_np: Any) -> Tuple[ArrowSchema, ArrowArray, str, List[Any]]:
    import numpy as np  # type: ignore

    dt = arr_np.dtype
    keepalive: List[Any] = []
    if dt == np.int32:
        contig = np.ascontiguousarray(arr_np, dtype=np.int32)
        fmt, kind = b"i", "i32"
    elif dt == np.float64:
        contig = np.ascontiguousarray(arr_np, dtype=np.float64)
        fmt, kind = b"g", "f64"
    elif dt.kind in ("U", "S", "O"):
        return _build_arrow_from_sequence(arr_np.tolist(), hint="str")
    else:
        raise TypeError(f"Unsupported NumPy dtype {dt}; expected int32, float64, or string")

    keepalive.append(contig)
    bufs = (ctypes.c_void_p * 2)(None, ctypes.c_void_p(contig.ctypes.data))
    rel_s = _make_noop_release_schema()
    rel_a = _make_noop_release_array()
    keepalive.extend([bufs, rel_s, rel_a])
    schema = ArrowSchema(format=fmt, release=rel_s)
    arr = ArrowArray(
        length=int(contig.shape[0]),
        null_count=0,
        offset=0,
        n_buffers=2,
        buffers=ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p)),
        release=rel_a,
    )
    return schema, arr, kind, keepalive


def _classify_format(fmt_bytes: Optional[bytes]) -> str:
    if fmt_bytes == b"i":
        return "i32"
    if fmt_bytes == b"g":
        return "f64"
    if fmt_bytes in (b"u", b"U"):
        return "str"
    raise ValueError(f"Unsupported Arrow format string: {fmt_bytes!r}")


class OuroborosTable:
    """Managed wrapper around opaque OuroV3Table* with deterministic cleanup."""

    def __init__(self) -> None:
        self._lib = load_lib()
        handle = self._lib.ouro_v3_table_create()
        if not handle:
            raise MemoryError("ouro_v3_table_create returned NULL")
        self._handle: Optional[int] = handle
        self._col_map: Dict[str, Tuple[int, str]] = {}
        self._col_names: List[str] = []

    def close(self) -> None:
        if self._handle is not None:
            self._lib.ouro_v3_table_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "OuroborosTable":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_open(self) -> int:
        if self._handle is None:
            raise RuntimeError("OuroborosTable is closed")
        return self._handle

    def add_arrow_c(self, name: str, schema: ArrowSchema, array: ArrowArray) -> int:
        handle = self._ensure_open()
        kind = _classify_format(schema.format)
        out_idx = ctypes.c_uint8(0)
        if kind == "i32":
            rc = self._lib.ouro_v3_table_add_i32_arrow(handle, ctypes.byref(schema), ctypes.byref(array), ctypes.byref(out_idx))
        elif kind == "f64":
            rc = self._lib.ouro_v3_table_add_f64_arrow(handle, ctypes.byref(schema), ctypes.byref(array), ctypes.byref(out_idx))
        else:
            rc = self._lib.ouro_v3_table_add_str_arrow(handle, ctypes.byref(schema), ctypes.byref(array), ctypes.byref(out_idx))
        check_rc(rc, f"add_arrow_c({name!r})")
        idx = int(out_idx.value)
        self._col_map[name] = (idx, kind)
        self._col_names.append(name)
        return idx

    def add_pyarrow_array(self, name: str, pa_array: Any) -> int:
        # Handle ChunkedArray by combining zero-copy slices if needed
        if hasattr(pa_array, "combine_chunks"):
            pa_array = pa_array.combine_chunks()
        schema = ArrowSchema()
        array = ArrowArray()
        pa_array._export_to_c(ctypes.addressof(array), ctypes.addressof(schema))
        try:
            return self.add_arrow_c(name, schema, array)
        finally:
            if array.release:
                array.release(ctypes.byref(array))
            if schema.release:
                schema.release(ctypes.byref(schema))

    def stats(self) -> Dict[str, Any]:
        handle = self._ensure_open()
        st = V3TableStats()
        check_rc(self._lib.ouro_v3_table_stats(handle, ctypes.byref(st)), "table_stats")
        return {
            "num_cols": int(st.num_cols),
            "num_rows": int(st.num_rows),
            "num_blocks": int(st.num_blocks),
            "raw_bytes": int(st.raw_bytes),
            "compressed_bytes": int(st.compressed_bytes),
            "compression_ratio": float(st.compression_ratio),
            "columns": {k: v[1] for k, v in self._col_map.items()},
        }

    def query(
        self,
        where: Optional[str] = None,
        aggs: Optional[Sequence[str]] = None,
        threads: int = 1,
        use_zonemap: bool = True,
    ) -> Dict[str, Any]:
        handle = self._ensure_open()
        spec = V3ExprSpec()
        spec.mode_flags = OURO_V3_MODE_AGG
        spec.enable_zm = 1 if use_zonemap else 0
        compile_where_into_spec(where, self._col_map, spec)

        req_aggs = list(aggs) if aggs else ["COUNT"]
        agg_flags = 0
        for expr in req_aggs:
            e = expr.strip()
            up = e.upper()
            if up in ("COUNT", "COUNT(*)"):
                agg_flags |= OURO_V3_AGG_COUNT
            elif up.startswith("SUM_PROD(") and e.endswith(")"):
                inner = e[len("SUM_PROD(") : -1]
                parts = [p.strip() for p in inner.split(",")]
                if len(parts) != 2:
                    raise ValueError(f"SUM_PROD expects 2 columns, got {expr!r}")
                spec.prod_col_a = self._col_map[parts[0]][0]
                spec.prod_col_b = self._col_map[parts[1]][0]
                agg_flags |= OURO_V3_AGG_SUM_PROD
            elif up.startswith("SUM(") and e.endswith(")"):
                col = e[4:-1].strip()
                spec.sum_col = self._col_map[col][0]
                agg_flags |= OURO_V3_AGG_SUM
            elif up.startswith("MIN(") and e.endswith(")"):
                col = e[4:-1].strip()
                spec.minmax_col = self._col_map[col][0]
                agg_flags |= OURO_V3_AGG_MIN
            elif up.startswith("MAX(") and e.endswith(")"):
                col = e[4:-1].strip()
                spec.minmax_col = self._col_map[col][0]
                agg_flags |= OURO_V3_AGG_MAX
            else:
                raise ValueError(f"Unsupported aggregate expression: {expr!r}")
        spec.agg_flags = agg_flags

        res = V3AggResult()
        check_rc(self._lib.ouro_v3_exec_query(handle, ctypes.byref(spec), int(threads), ctypes.byref(res)), "exec_query")
        out: Dict[str, Any] = {
            "count": int(res.count),
            "zm_skipped_blocks": int(res.zm_skipped_blocks),
            "exc_blocks_run": int(res.exc_blocks_run),
            "fast_skip_vecs": int(res.fast_skip_vecs),
        }
        if agg_flags & OURO_V3_AGG_SUM:
            out["sum"] = float(res.sum_f64)
            out["sum_i64"] = int(res.sum_i64)
        if agg_flags & (OURO_V3_AGG_MIN | OURO_V3_AGG_MAX):
            if res.has_minmax:
                mc_name = self._col_names[spec.minmax_col]
                is_f = self._col_map[mc_name][1] == "f64"
                out["min"] = float(res.min_f64) if is_f else int(res.min_i64)
                out["max"] = float(res.max_f64) if is_f else int(res.max_i64)
            else:
                out["min"] = None
                out["max"] = None
        if agg_flags & OURO_V3_AGG_SUM_PROD:
            out["sum_prod"] = float(res.sum_prod_f64)
            out["sum_prod_i64"] = int(res.sum_prod_i64)
        return out

    def filter_bitset(self, where: Optional[str] = None, threads: int = 1) -> Tuple[List[int], int]:
        handle = self._ensure_open()
        st = self.stats()
        nwords = (st["num_rows"] + 63) // 64
        buf = (ctypes.c_uint64 * max(nwords, 1))()
        spec = V3ExprSpec()
        spec.mode_flags = OURO_V3_MODE_EMIT_BITSET
        spec.agg_flags = OURO_V3_AGG_COUNT
        compile_where_into_spec(where, self._col_map, spec)
        matched = ctypes.c_uint64(0)
        check_rc(
            self._lib.ouro_v3_exec_bitset(
                handle, ctypes.byref(spec), int(threads), buf, nwords, ctypes.byref(matched)
            ),
            "exec_bitset",
        )
        return [int(buf[i]) for i in range(nwords)], int(matched.value)

    def groupby(
        self,
        group_col: str,
        value: str,
        where: Optional[str] = None,
        threads: int = 1,
        max_groups: int = 65536,
    ) -> List[Dict[str, Any]]:
        handle = self._ensure_open()
        g_idx = self._col_map[group_col][0]
        v_idx = self._col_map[value][0]
        spec = V3ExprSpec()
        spec.mode_flags = OURO_V3_MODE_EMIT_BITSET
        spec.agg_flags = OURO_V3_AGG_COUNT
        compile_where_into_spec(where, self._col_map, spec)

        out_buf = (V3GroupRow * max_groups)()
        out_n = ctypes.c_size_t(0)
        check_rc(
            self._lib.ouro_v3_exec_groupby(
                handle, ctypes.byref(spec), g_idx, v_idx, int(threads), out_buf, max_groups, ctypes.byref(out_n)
            ),
            "exec_groupby",
        )
        rows: List[Dict[str, Any]] = []
        for i in range(int(out_n.value)):
            r = out_buf[i]
            rows.append({
                "key": int(r.key),
                "occupied": int(r.occupied),
                "count": int(r.count),
                "sum": int(r.sum_i64),
                "min": int(r.min_i32) if r.occupied == 2 else None,
                "max": int(r.max_i32) if r.occupied == 2 else None,
            })
        return rows

    def topk(
        self,
        key_col: str,
        k: int = 100,
        where: Optional[str] = None,
        threads: int = 1,
        use_zonemap: bool = True,
    ) -> List[Tuple[int, int]]:
        handle = self._ensure_open()
        if k <= 0 or k > OURO_V3_MAX_TOPK:
            raise ValueError(f"k must be in 1..{OURO_V3_MAX_TOPK}")
        k_idx = self._col_map[key_col][0]
        spec = V3ExprSpec()
        spec.mode_flags = OURO_V3_MODE_EMIT_BITSET
        spec.agg_flags = OURO_V3_AGG_COUNT
        compile_where_into_spec(where, self._col_map, spec)

        keys = (ctypes.c_int32 * k)()
        rids = (ctypes.c_uint64 * k)()
        out_n = ctypes.c_size_t(0)
        check_rc(
            self._lib.ouro_v3_exec_topk(
                handle, ctypes.byref(spec), k_idx, int(k), 1 if use_zonemap else 0, int(threads),
                keys, rids, ctypes.byref(out_n),
            ),
            "exec_topk",
        )
        return [(int(keys[i]), int(rids[i])) for i in range(int(out_n.value))]


def pack(data: Union[Any, Mapping[str, Any]]) -> OuroborosTable:
    """Pack a pyarrow.Table, dict of pyarrow.Array / np.ndarray / lists / Arrow structs into OuroborosTable."""
    tbl = OuroborosTable()
    try:
        # Case 1: pyarrow.Table duck-typing
        if hasattr(data, "column_names") and hasattr(data, "column"):
            for name in data.column_names:
                tbl.add_pyarrow_array(str(name), data.column(name))
            return tbl

        # Case 2: Mapping[str, column]
        if isinstance(data, Mapping):
            for name, col in data.items():
                if isinstance(col, tuple) and len(col) == 2 and isinstance(col[0], ArrowSchema) and isinstance(col[1], ArrowArray):
                    tbl.add_arrow_c(str(name), col[0], col[1])
                elif hasattr(col, "_export_to_c"):
                    tbl.add_pyarrow_array(str(name), col)
                elif hasattr(col, "ctypes") and hasattr(col, "dtype"):
                    sc, ar, _, keep = _build_arrow_from_numpy(col)
                    try:
                        tbl.add_arrow_c(str(name), sc, ar)
                    finally:
                        del keep
                elif isinstance(col, Sequence) and not isinstance(col, (str, bytes)):
                    sc, ar, _, keep = _build_arrow_from_sequence(col)
                    try:
                        tbl.add_arrow_c(str(name), sc, ar)
                    finally:
                        del keep
                else:
                    raise TypeError(f"Unsupported column type for {name!r}: {type(col)!r}")
            return tbl

        raise TypeError(f"oe.pack expected pyarrow.Table or dict, got {type(data)!r}")
    except Exception:
        tbl.close()
        raise
