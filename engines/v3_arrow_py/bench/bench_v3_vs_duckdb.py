#!/usr/bin/env python3
"""Benchmark Ouroboros-Evo v3.3 vs DuckDB 2.0.1 & PyArrow Compute on mixed-type columnar data."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import ouroboros_evo_v3 as oe
from ouroboros_evo_v3._abi import ArrowArray, ArrowSchema


def build_synthetic_arrow(rows: int):
    """Pure-ctypes fast synthetic dataset generator when PyArrow/NumPy are absent."""
    regions = [b"US-EAST-1", b"US-WEST-2", b"EU-CENTRAL-1", b"AP-SOUTH-1", b"CA-CENTRAL-1"]
    cats = [b"ELECTRONICS", b"BOOKS", b"HOME-GARDEN", b"AUTOMOTIVE", b"APPAREL", b"SPORTS"]
    n_blocks = max(1, (rows + 4095) // 4096)

    # Generate via fast chunk pattern repeated in ctypes (deterministic, low Python overhead)
    qty = (ctypes.c_int32 * rows)()
    disc = (ctypes.c_int32 * rows)()
    grp = (ctypes.c_int32 * rows)()
    price = (ctypes.c_double * rows)()
    reg_offs = (ctypes.c_int32 * (rows + 1))()
    cat_offs = (ctypes.c_int32 * (rows + 1))()

    # Build 960-row pattern (multiple of lcm(5, 6) = 30) then memcpy-fill
    pat = min(rows, 960)
    r_chunks, c_chunks = [], []
    ro, co = 0, 0
    for i in range(pat):
        qty[i] = (i * 17) % 100
        disc[i] = (i * 7) % 10
        grp[i] = (i * 31) % 1024
        price[i] = float(((i * 13) % 5000) + 100) / 100.0
        rb = regions[i % len(regions)]
        cb = cats[i % len(cats)]
        reg_offs[i] = ro; ro += len(rb); r_chunks.append(rb)
        cat_offs[i] = co; co += len(cb); c_chunks.append(cb)
    reg_offs[pat] = ro
    cat_offs[pat] = co

    # Replicate pattern across rows
    for base in range(pat, rows, pat):
        cnt = min(pat, rows - base)
        ctypes.memmove(ctypes.byref(qty, base * 4), qty, cnt * 4)
        ctypes.memmove(ctypes.byref(disc, base * 4), disc, cnt * 4)
        ctypes.memmove(ctypes.byref(grp, base * 4), grp, cnt * 4)
        ctypes.memmove(ctypes.byref(price, base * 8), price, cnt * 8)

    r_pat = b"".join(r_chunks)
    c_pat = b"".join(c_chunks)
    reg_bytes = (r_pat * ((rows + pat - 1) // pat))
    cat_bytes = (c_pat * ((rows + pat - 1) // pat))
    reg_pay = ctypes.create_string_buffer(reg_bytes, len(reg_bytes))
    cat_pay = ctypes.create_string_buffer(cat_bytes, len(cat_bytes))
    ro, co = 0, 0
    for i in range(rows):
        reg_offs[i] = ro; ro += len(regions[i % len(regions)])
        cat_offs[i] = co; co += len(cats[i % len(cats)])
    reg_offs[rows] = ro
    cat_offs[rows] = co

    # Inject a guaranteed high-score row for Top-K ZoneMap test
    qty[rows // 2] = 999999

    def wrap_i32(buf):
        b = (ctypes.c_void_p * 2)(None, ctypes.cast(buf, ctypes.c_void_p))
        return (ArrowSchema(format=b"i"), ArrowArray(length=rows, null_count=0, offset=0, n_buffers=2, buffers=ctypes.cast(b, ctypes.POINTER(ctypes.c_void_p)))), b

    def wrap_f64(buf):
        b = (ctypes.c_void_p * 2)(None, ctypes.cast(buf, ctypes.c_void_p))
        return (ArrowSchema(format=b"g"), ArrowArray(length=rows, null_count=0, offset=0, n_buffers=2, buffers=ctypes.cast(b, ctypes.POINTER(ctypes.c_void_p)))), b

    def wrap_str(offs, pay):
        b = (ctypes.c_void_p * 3)(None, ctypes.cast(offs, ctypes.c_void_p), ctypes.cast(pay, ctypes.c_void_p))
        return (ArrowSchema(format=b"u"), ArrowArray(length=rows, null_count=0, offset=0, n_buffers=3, buffers=ctypes.cast(b, ctypes.POINTER(ctypes.c_void_p)))), b

    iq, b1 = wrap_i32(qty)
    id_, b2 = wrap_i32(disc)
    ig, b3 = wrap_i32(grp)
    fp, b4 = wrap_f64(price)
    sr, b5 = wrap_str(reg_offs, reg_pay)
    sc, b6 = wrap_str(cat_offs, cat_pay)
    return {"qty": iq, "disc": id_, "grp": ig, "price": fp, "region": sr, "cat": sc}, (qty, disc, grp, price, reg_offs, cat_offs, reg_pay, cat_pay, b1, b2, b3, b4, b5, b6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=10_000_000)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    try:
        import pyarrow as pa  # type: ignore
        import numpy as np  # type: ignore
        has_pa = True
    except ImportError:
        has_pa = False
    try:
        import duckdb  # type: ignore
        has_duck = True
    except ImportError:
        has_duck = False

    print(f"Ouroboros-Evo v{oe.version()} Python Benchmark | rows={args.rows:,} | threads={args.threads} | avx512f={oe.has_avx512f()} | pyarrow={has_pa} | duckdb={has_duck}")

    if has_pa:
        rng = np.random.default_rng(7)
        regions = np.array(["US-EAST-1", "US-WEST-2", "EU-CENTRAL-1", "AP-SOUTH-1", "CA-CENTRAL-1"])
        cats = np.array(["ELECTRONICS", "BOOKS", "HOME-GARDEN", "AUTOMOTIVE", "APPAREL", "SPORTS"])
        pa_tbl = pa.table({
            "qty": pa.array(rng.integers(0, 100, size=args.rows, dtype=np.int32)),
            "disc": pa.array(rng.integers(0, 10, size=args.rows, dtype=np.int32)),
            "grp": pa.array(rng.integers(0, 1024, size=args.rows, dtype=np.int32)),
            "price": pa.array(np.round(rng.uniform(1.0, 50.0, size=args.rows), 2).astype(np.float64)),
            "region": pa.array(regions[rng.integers(0, len(regions), size=args.rows)]),
            "cat": pa.array(cats[rng.integers(0, len(cats), size=args.rows)]),
        })
        t_pack0 = time.perf_counter()
        tbl = oe.pack(pa_tbl)
        pack_ms = (time.perf_counter() - t_pack0) * 1e3
    else:
        data, keep = build_synthetic_arrow(args.rows)
        t_pack0 = time.perf_counter()
        tbl = oe.pack(data)
        pack_ms = (time.perf_counter() - t_pack0) * 1e3

    try:
        st = tbl.stats()
        print(f"Pack: {pack_ms:.1f} ms | raw={st['raw_bytes']/1e6:.2f} MB -> compressed={st['compressed_bytes']/1e6:.2f} MB ({st['compression_ratio']:.2f}x)")

        q_where = "region LIKE 'US-%' & cat IN ('ELECTRONICS', 'BOOKS') & qty >= 20"
        # Warmup
        _ = tbl.query(q_where, aggs=["COUNT", "SUM_PROD(qty, disc)"], threads=args.threads)
        c_us = oe.last_compile_us()

        def bench(fn, iters=5):
            best = 1e18
            res = None
            for _ in range(iters):
                t0 = time.perf_counter()
                res = fn()
                dt = (time.perf_counter() - t0) * 1e3
                if dt < best:
                    best = dt
            return best, res

        ms_q1, rq1 = bench(lambda: tbl.query(q_where, aggs=["COUNT", "SUM_PROD(qty, disc)"], threads=1))
        ms_qt, rqt = bench(lambda: tbl.query(q_where, aggs=["COUNT", "SUM_PROD(qty, disc)"], threads=args.threads))
        assert rq1["count"] == rqt["count"] and rq1["sum_prod_i64"] == rqt["sum_prod_i64"]

        ms_bm1, rbm1 = bench(lambda: tbl.filter_bitset(q_where, threads=1))
        ms_bmt, rbmt = bench(lambda: tbl.filter_bitset(q_where, threads=args.threads))
        assert rbm1[1] == rq1["count"] and rbmt[1] == rq1["count"]

        ms_gb1, rgb1 = bench(lambda: tbl.groupby("grp", value="qty", where=q_where, threads=1))
        ms_gbt, rgbt = bench(lambda: tbl.groupby("grp", value="qty", where=q_where, threads=args.threads))
        assert len(rgb1) == len(rgbt)

        ms_tk1, rtk1 = bench(lambda: tbl.topk("qty", k=100, where=q_where, threads=1, use_zonemap=True))
        ms_tkt, rtkt = bench(lambda: tbl.topk("qty", k=100, where=q_where, threads=args.threads, use_zonemap=True))
        assert rtk1 == rtkt

        raw_gb = st["raw_bytes"] / 1e9
        print(f"JIT warm compile: {c_us:.1f} us | seals=0x{oe.last_seals():x}")
        print(f"1. Filter+SUM_PROD+COUNT : 1T={ms_q1:.2f} ms ({raw_gb/(ms_q1/1e3):.2f} GB/s) | {args.threads}T={ms_qt:.2f} ms ({raw_gb/(ms_qt/1e3):.2f} GB/s) | count={rq1['count']:,} sum_prod={rq1['sum_prod_i64']:,}")
        print(f"2. EMIT_BITSET           : 1T={ms_bm1:.2f} ms ({raw_gb/(ms_bm1/1e3):.2f} GB/s) | {args.threads}T={ms_bmt:.2f} ms ({raw_gb/(ms_bmt/1e3):.2f} GB/s)")
        print(f"3. String LIKE+IN+GB 1K  : 1T={ms_gb1:.2f} ms ({raw_gb/(ms_gb1/1e3):.2f} GB/s) | {args.threads}T={ms_gbt:.2f} ms ({raw_gb/(ms_gbt/1e3):.2f} GB/s) | groups={len(rgb1)}")
        print(f"4. Filtered Top-K 100 ZM : 1T={ms_tk1:.2f} ms ({raw_gb/(ms_tk1/1e3):.2f} GB/s) | {args.threads}T={ms_tkt:.2f} ms ({raw_gb/(ms_tkt/1e3):.2f} GB/s) | top={rtk1[0][0]}")

        if has_duck and has_pa:
            con = duckdb.connect()
            con.register("t", pa_tbl)
            sql_q = "SELECT count(*), sum(CAST(qty AS BIGINT)*CAST(disc AS BIGINT)) FROM t WHERE region LIKE 'US-%' AND cat IN ('ELECTRONICS', 'BOOKS') AND qty >= 20"
            d_ms, d_res = bench(lambda: con.execute(sql_q).fetchone())
            assert d_res[0] == rq1["count"] and d_res[1] == rq1["sum_prod_i64"], f"DuckDB mismatch: {d_res} vs {rq1}"
            print(f"DuckDB Filter+SUM_PROD   : {d_ms:.2f} ms | Speedup={d_ms/ms_qt:.2f}x | 0 mismatches")
        else:
            print("NOTE: DuckDB/PyArrow not installed in this environment; run on Zen 4 workstation for head-to-head DuckDB 2.0.1 comparison.")
    finally:
        tbl.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
