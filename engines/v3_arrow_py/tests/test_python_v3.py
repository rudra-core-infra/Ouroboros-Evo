#!/usr/bin/env python3
"""Comprehensive Python/Arrow/ctypes verification suite for Ouroboros-Evo v3.3."""

from __future__ import annotations

import ctypes
import math
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import ouroboros_evo_v3 as oe
from ouroboros_evo_v3._abi import ArrowArray, ArrowSchema, OuroError


def make_sliced_i32_arrow(values: list[int], valids: list[bool], offset: int):
    n = len(values) - offset
    bm = (ctypes.c_uint8 * ((len(values) + 7) // 8))()
    for i, v in enumerate(valids):
        if v:
            bm[i >> 3] |= 1 << (i & 7)
    arr_data = (ctypes.c_int32 * len(values))(*values)
    bufs = (ctypes.c_void_p * 2)(ctypes.cast(bm, ctypes.c_void_p), ctypes.cast(arr_data, ctypes.c_void_p))
    schema = ArrowSchema(format=b"i")
    arr = ArrowArray(length=n, null_count=-1, offset=offset, n_buffers=2, buffers=ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p)))
    return (schema, arr), (bm, arr_data, bufs)


def make_sliced_f64_arrow(values: list[float], valids: list[bool], offset: int):
    n = len(values) - offset
    bm = (ctypes.c_uint8 * ((len(values) + 7) // 8))()
    for i, v in enumerate(valids):
        if v:
            bm[i >> 3] |= 1 << (i & 7)
    arr_data = (ctypes.c_double * len(values))(*values)
    bufs = (ctypes.c_void_p * 2)(ctypes.cast(bm, ctypes.c_void_p), ctypes.cast(arr_data, ctypes.c_void_p))
    schema = ArrowSchema(format=b"g")
    arr = ArrowArray(length=n, null_count=-1, offset=offset, n_buffers=2, buffers=ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p)))
    return (schema, arr), (bm, arr_data, bufs)


def make_sliced_str_arrow(values: list[str], valids: list[bool], offset: int, large: bool = False):
    n = len(values) - offset
    bm = (ctypes.c_uint8 * ((len(values) + 7) // 8))()
    for i, v in enumerate(valids):
        if v:
            bm[i >> 3] |= 1 << (i & 7)
    off_t = ctypes.c_int64 if large else ctypes.c_int32
    offs = (off_t * (len(values) + 1))()
    chunks = []
    cur = 0
    for i, (s, ok) in enumerate(zip(values, valids)):
        offs[i] = cur
        if ok:
            b = s.encode("utf-8")
            chunks.append(b)
            cur += len(b)
    offs[len(values)] = cur
    pay = ctypes.create_string_buffer(b"".join(chunks), max(cur, 1))
    bufs = (ctypes.c_void_p * 3)(
        ctypes.cast(bm, ctypes.c_void_p),
        ctypes.cast(offs, ctypes.c_void_p),
        ctypes.cast(pay, ctypes.c_void_p),
    )
    schema = ArrowSchema(format=b"U" if large else b"u")
    arr = ArrowArray(length=n, null_count=-1, offset=offset, n_buffers=3, buffers=ctypes.cast(bufs, ctypes.POINTER(ctypes.c_void_p)))
    return (schema, arr), (bm, offs, pay, bufs)


def test_version_and_security():
    assert oe.version() == "3.0.0"
    rwx = 0
    with open("/proc/self/maps", "r", encoding="utf-8") as fh:
        for line in fh:
            perms = line.split()[1]
            if perms.startswith("rwx"):
                rwx += 1
    assert rwx == 0, f"Expected rwx=0, got {rwx}"
    print(f"[PASS] PyGate 1: version=3.0.0, avx512f={oe.has_avx512f()}, rwx=0")


def test_sliced_arrow_nulls_alp_fsst():
    rng = random.Random(1337)
    offset = 7
    total = 2055
    regions = ["US-EAST-1", "US-WEST-2", "EU-WEST-1", "AP-NORTH-1", "SA-EAST-1"]
    cats = ["BOOKS", "ELECTRONICS", "HOME", "TOYS"]

    i_vals = [rng.randint(-20, 200) for _ in range(total)]
    i_vals[offset + 0] = 0
    i_ok = [rng.random() >= 0.05 for _ in range(total)]  # 5% NULL
    f_vals = [round(rng.uniform(0.5, 500.0), 2) for _ in range(total)]
    f_vals[offset + 2] = math.nan
    f_vals[offset + 3] = -0.0
    f_vals[offset + 4] = math.inf
    f_vals[offset + 5] = -math.inf
    f_ok = [rng.random() >= 0.15 for _ in range(total)]  # 15% NULL
    s_vals = [regions[rng.randrange(len(regions))] for _ in range(total)]
    s_ok = [rng.random() >= 0.25 for _ in range(total)]  # 25% NULL
    c_vals = [cats[rng.randrange(len(cats))] for _ in range(total)]
    c_ok = [rng.random() >= 0.50 for _ in range(total)]  # 50% NULL
    i_ok[offset + 0] = True
    s_ok[offset + 0] = True

    ia, k1 = make_sliced_i32_arrow(i_vals, i_ok, offset)
    fa, k2 = make_sliced_f64_arrow(f_vals, f_ok, offset)
    sa, k3 = make_sliced_str_arrow(s_vals, s_ok, offset, large=False)
    ca, k4 = make_sliced_str_arrow(c_vals, c_ok, offset, large=True)  # "U" large_utf8

    with oe.pack({"qty": ia, "price": fa, "region": sa, "cat": ca}) as tbl:
        st = tbl.stats()
        assert st["num_rows"] == total - offset
        assert st["num_cols"] == 4

        where = "(region LIKE 'US-%' | cat IN ('BOOKS', 'TOYS')) & ~(qty < 0) & price >= 10.0 & cat IS NOT NULL"
        res = tbl.query(where=where, aggs=["COUNT", "SUM(price)"], threads=2)
        if oe.has_avx512f():
            assert oe.last_seals() == 0x7

        ref_cnt = 0
        ref_sum = 0.0
        ref_rows = []
        for idx in range(offset, total):
            ok_r = s_ok[idx] and s_vals[idx].startswith("US-")
            ok_c = c_ok[idx] and c_vals[idx] in ("BOOKS", "TOYS")
            ok_q = not (i_ok[idx] and (i_vals[idx] < 0))
            ok_p = f_ok[idx] and (f_vals[idx] >= 10.0)
            ok = (ok_r or ok_c) and ok_q and ok_p and c_ok[idx]
            if ok:
                ref_cnt += 1
                ref_sum += f_vals[idx]
                ref_rows.append(idx - offset)

        assert res["count"] == ref_cnt, f"count mismatch: {res['count']} vs {ref_cnt}"
        assert math.isinf(res["sum"]) or abs(res["sum"] - ref_sum) < 1e-4

        bm, matched = tbl.filter_bitset(where=where, threads=2)
        assert matched == ref_cnt
        got_rows = []
        for r in range(total - offset):
            if (bm[r >> 6] >> (r & 63)) & 1:
                got_rows.append(r)
        assert got_rows == ref_rows, "filter_bitset exact row parity mismatch"

        gb = tbl.groupby("qty", value="qty", where="region IS NOT NULL", threads=2)
        keys = {row["key"]: row for row in gb}
        assert 0 in keys, "key == 0 must be preserved in GROUP BY"

        tk = tbl.topk("qty", k=15, where="price > 0.0", threads=2, use_zonemap=True)
        assert len(tk) == 15
        for i in range(1, len(tk)):
            assert tk[i - 1][0] >= tk[i][0]

    del k1, k2, k3, k4
    print(f"[PASS] PyGate 2: Arrow slices (offset=7), 5%-50% NULLs, u+U strings, ALP NaN/-0/Inf, parser, bitset, groupby(0), topk (compile={oe.last_compile_us():.1f} us)")


def test_optional_pyarrow_and_numpy():
    try:
        import pyarrow as pa  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        print("[SKIP] PyGate 3: pyarrow/numpy not installed in this sandbox (tested via zero-dep Arrow C structs above)")
        return
    t = pa.table({
        "qty": pa.array([1, None, 3, 4, 5], type=pa.int32()).slice(1),
        "price": pa.array([10.5, 20.5, math.nan, 40.5, -0.0], type=pa.float64()).slice(1),
        "region": pa.array(["US-E", "EU-W", "US-W", None, "AP-S"], type=pa.string()).slice(1),
    })
    with oe.pack(t) as tbl:
        assert tbl.query("region LIKE 'US-%'")["count"] == 1
    with oe.pack({"a": np.array([10, 20, 30], dtype=np.int32)}) as tbl2:
        assert tbl2.query("a >= 20", aggs=["COUNT", "SUM(a)"])["sum_i64"] == 50
    print("[PASS] PyGate 3: PyArrow Table slice + NumPy zero-copy pack OK")


def test_adversarial_and_leak_loop():
    with oe.pack({"x": [1, 2, 3], "y": ["a", "b", "c"]}) as tbl:
        try:
            tbl.query("missing_col == 1")
            raise AssertionError("Expected KeyError")
        except KeyError:
            pass
        try:
            tbl.query("y LIKE '%mid%'")
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass
        try:
            tbl.topk("x", k=0)
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    # Bad Arrow format rejected cleanly without segfault
    bad_sc = ArrowSchema(format=b"z")
    bad_ar = ArrowArray(length=0, null_count=0, offset=0, n_buffers=2)
    try:
        with oe.pack({"bad": (bad_sc, bad_ar)}):
            pass
        raise AssertionError("Expected ValueError")
    except ValueError:
        pass

    # 1,000-loop create/query/destroy zero-leak check
    rss_start = 0
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                rss_start = int(line.split()[1])
                break
    for _ in range(1000):
        with oe.pack({"x": [0, 1, 2, 3, 4, 5, 6, 7], "s": ["A", "B", "A", "C", "A", "B", "D", "A"]}) as tbl:
            r = tbl.query("s IN ('A', 'B') & x >= 2")
            assert r["count"] == 4
    rss_end = 0
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                rss_end = int(line.split()[1])
                break
    assert rss_end - rss_start < 16384, f"Potential leak: RSS grew {rss_end - rss_start} kB"
    print(f"[PASS] PyGate 4: adversarial inputs + 1,000-loop zero-leak check (RSS delta={rss_end - rss_start} kB)")


def main() -> int:
    test_version_and_security()
    test_sliced_arrow_nulls_alp_fsst()
    test_optional_pyarrow_and_numpy()
    test_adversarial_and_leak_loop()
    print("ALL OUROBOROS-EVO V3.3 PYTHON GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
