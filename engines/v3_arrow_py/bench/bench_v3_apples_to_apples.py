import math
import statistics
import time

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import ouroboros_evo_v3 as evo


def bench_median_ms(fn, warmup: int = 2, iters: int = 7):
    out = None
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), out


def build_dataset(n: int = 10_000_000):
    rng = np.random.default_rng(20270101)
    null5 = rng.random(n) < 0.05

    qty = rng.integers(1, 51, size=n, dtype=np.int32)
    group_id = rng.integers(0, 1024, size=n, dtype=np.int32)
    score = rng.integers(0, 1_000_000, size=n, dtype=np.int32)
    price = np.round(rng.uniform(10.0, 500.0, size=n), 2).astype(np.float64)
    disc = np.round(rng.uniform(0.01, 0.25, size=n), 2).astype(np.float64)

    url_vocab = np.array(
        [
            f"https://api.prod/v{i % 4}/svc{i % 25}/item{i}"
            if i < 60
            else f"https://cdn.static/assets/b{i % 50}/obj{i}"
            for i in range(500)
        ],
        dtype=object,
    )
    reg_vocab = np.array(
        ["us-east", "eu-west", "ap-south"] + [f"reg-{i:02d}" for i in range(3, 64)],
        dtype=object,
    )
    url_idx = rng.integers(0, len(url_vocab), size=n)
    reg_idx = rng.integers(0, len(reg_vocab), size=n)

    def with_nulls(np_arr, arrow_type):
        return pa.array(np_arr, mask=null5, type=arrow_type)

    pa_tbl = pa.table(
        {
            "qty": with_nulls(qty, pa.int32()),
            "group_id": pa.array(group_id, type=pa.int32()),
            "score": with_nulls(score, pa.int32()),
            "price": with_nulls(price, pa.float64()),
            "disc": with_nulls(disc, pa.float64()),
            "url": pa.array(url_vocab[url_idx], mask=null5, type=pa.string()),
            "region": pa.array(reg_vocab[reg_idx], mask=null5, type=pa.string()),
        }
    )
    return pa_tbl


def main():
    n = 10_000_000
    print(f"Building {n:,}-row mixed Arrow table (int32 + ALP f64 + FSST strings + 5% NULLs)...")
    t0 = time.perf_counter()
    pa_tbl = build_dataset(n)
    gen_s = time.perf_counter() - t0
    raw_mb = pa_tbl.nbytes / (1024 * 1024)
    print(f"Generated in {gen_s:.2f}s | Arrow raw footprint: {raw_mb:.2f} MB")

    # 1) Pack into Ouroboros-Evo v3.0
    tp0 = time.perf_counter()
    evo_tbl = evo.pack(pa_tbl)
    pack_ms = (time.perf_counter() - tp0) * 1000.0
    st = evo_tbl.stats()
    comp_mb = st["compressed_bytes"] / (1024 * 1024)
    ratio = st["compression_ratio"]
    print(f"Ouroboros-Evo v3.0 pack: {pack_ms:.1f} ms | {comp_mb:.2f} MB ({ratio:.2f}x compression)")

    # 2) Materialize into DuckDB 2.0.1 native in-memory table (fair native-vs-native!)
    con = duckdb.connect(":memory:")
    con.register("pa_tbl", pa_tbl)
    con.execute("PRAGMA threads=4")
    td0 = time.perf_counter()
    con.execute("CREATE TABLE t_native AS SELECT * FROM pa_tbl")
    duck_load_ms = (time.perf_counter() - td0) * 1000.0
    print(f"DuckDB {duckdb.__version__} native CREATE TABLE (4T): {duck_load_ms:.1f} ms\n")

    q1_where = "qty >= 20 AND qty <= 40 AND disc >= 0.05 AND disc <= 0.15"
    q1_sql_native = f"SELECT COUNT(*), SUM(price * disc) FROM t_native WHERE {q1_where}"
    q1_sql_arrow = f"SELECT COUNT(*), SUM(price * disc) FROM pa_tbl WHERE {q1_where}"

    q3_where = "url LIKE 'https://api.prod/%' AND region IN ('us-east', 'eu-west', 'ap-south')"
    q3_sql_native = (
        f"SELECT group_id, COUNT(*), SUM(qty) FROM t_native WHERE {q3_where} GROUP BY group_id"
    )
    q3_sql_arrow = (
        f"SELECT group_id, COUNT(*), SUM(qty) FROM pa_tbl WHERE {q3_where} GROUP BY group_id"
    )

    q4_where = "url LIKE 'https://api.prod/%'"
    q4_sql_native = (
        f"SELECT score FROM t_native WHERE {q4_where} AND score IS NOT NULL ORDER BY score DESC LIMIT 100"
    )
    q4_sql_arrow = (
        f"SELECT score FROM pa_tbl WHERE {q4_where} AND score IS NOT NULL ORDER BY score DESC LIMIT 100"
    )

    rows_md = []
    for threads in (1, 4):
        con.execute(f"PRAGMA threads={threads}")
        print(f"================ THREADS = {threads} ================")

        # --- Q1: Filter + SUM(price * disc) + COUNT ---
        evo_q1_ms, evo_q1 = bench_median_ms(
            lambda: evo_tbl.query(where=q1_where, aggs=["COUNT", "SUM_PROD(price, disc)"], threads=threads, use_zonemap=False)
        )
        dn_q1_ms, dn_q1 = bench_median_ms(lambda: con.execute(q1_sql_native).fetchone())
        da_q1_ms, da_q1 = bench_median_ms(lambda: con.execute(q1_sql_arrow).fetchone())
        assert evo_q1["count"] == dn_q1[0] == da_q1[0], f"Q1 count mismatch: {evo_q1['count']} vs {dn_q1[0]}"
        assert math.isclose(evo_q1["sum_prod"], dn_q1[1], rel_tol=1e-5), f"Q1 sum mismatch: {evo_q1['sum_prod']} vs {dn_q1[1]}"
        sp_dn = dn_q1_ms / evo_q1_ms
        sp_da = da_q1_ms / evo_q1_ms
        print(f"[Q1 Filter+SUM_PROD+COUNT] Evo={evo_q1_ms:6.2f} ms ({raw_mb/1024/(evo_q1_ms/1000):6.1f} GB/s) | "
              f"DuckDB-Native={dn_q1_ms:6.2f} ms ({sp_dn:5.2f}x) | DuckDB-Arrow={da_q1_ms:6.2f} ms ({sp_da:5.2f}x) | mm=0")
        rows_md.append((f"Q1: Filter + `SUM(price*disc)` + `COUNT` ({threads}T)", evo_q1_ms, dn_q1_ms, da_q1_ms, sp_dn, sp_da))

        # --- Q2: EMIT_BITSET vs PyArrow SIMD Compute ---
        evo_q2_ms, (bs_words, bs_cnt) = bench_median_ms(
            lambda: evo_tbl.filter_bitset(where=q1_where, threads=threads)
        )
        assert bs_cnt == dn_q1[0], f"Q2 bitset count mismatch: {bs_cnt} vs {dn_q1[0]}"
        if threads == 1:
            pa.set_cpu_count(1)
        else:
            pa.set_cpu_count(4)

        def pa_mask_fn():
            c_qty = pa_tbl.column("qty")
            c_disc = pa_tbl.column("disc")
            m = pc.and_kleene(
                pc.and_kleene(pc.greater_equal(c_qty, 20), pc.less_equal(c_qty, 40)),
                pc.and_kleene(pc.greater_equal(c_disc, 0.05), pc.less_equal(c_disc, 0.15)),
            )
            return int(pc.sum(pc.fill_null(m, False)).as_py())

        pa_q2_ms, pa_cnt = bench_median_ms(pa_mask_fn)
        assert pa_cnt == bs_cnt, f"Q2 PyArrow mismatch: {pa_cnt} vs {bs_cnt}"
        print(f"[Q2 EMIT_BITSET (1b/row) ] Evo={evo_q2_ms:6.2f} ms ({raw_mb/1024/(evo_q2_ms/1000):6.1f} GB/s) | "
              f"PyArrow-SIMD ={pa_q2_ms:6.2f} ms ({pa_q2_ms/evo_q2_ms:5.2f}x) | mm=0")
        rows_md.append((f"Q2: `EMIT_BITSET` 10M->1.25MB ({threads}T)", evo_q2_ms, pa_q2_ms, float("nan"), pa_q2_ms / evo_q2_ms, float("nan")))

        # --- Q3: String LIKE + IN + GROUP BY 1,024 ---
        evo_q3_ms, evo_q3 = bench_median_ms(
            lambda: evo_tbl.groupby("group_id", "qty", where=q3_where, threads=threads, max_groups=2048)
        )
        dn_q3_ms, dn_q3 = bench_median_ms(lambda: con.execute(q3_sql_native).fetchall())
        da_q3_ms, da_q3 = bench_median_ms(lambda: con.execute(q3_sql_arrow).fetchall())
        evo_gmap = {r["key"]: (r["count"], r["sum"]) for r in evo_q3 if r["count"] > 0}
        dn_gmap = {int(k): (int(c), int(s or 0)) for k, c, s in dn_q3}
        assert evo_gmap == dn_gmap, f"Q3 GROUP BY mismatch! evo={len(evo_gmap)} dn={len(dn_gmap)}"
        sp_dn = dn_q3_ms / evo_q3_ms
        sp_da = da_q3_ms / evo_q3_ms
        print(f"[Q3 FSST LIKE+IN GROUP BY] Evo={evo_q3_ms:6.2f} ms ({raw_mb/1024/(evo_q3_ms/1000):6.1f} GB/s) | "
              f"DuckDB-Native={dn_q3_ms:6.2f} ms ({sp_dn:5.2f}x) | DuckDB-Arrow={da_q3_ms:6.2f} ms ({sp_da:5.2f}x) | mm=0")
        rows_md.append((f"Q3: FSST `LIKE`+`IN` `GROUP BY 1024` ({threads}T)", evo_q3_ms, dn_q3_ms, da_q3_ms, sp_dn, sp_da))

        # --- Q4: Filtered Top-K LIMIT 100 (ZM=OFF and ZM=ON) ---
        evo_q4_nozm_ms, evo_q4_nozm = bench_median_ms(
            lambda: evo_tbl.topk("score", k=100, where=q4_where, threads=threads, use_zonemap=False)
        )
        evo_q4_zm_ms, evo_q4_zm = bench_median_ms(
            lambda: evo_tbl.topk("score", k=100, where=q4_where, threads=threads, use_zonemap=True)
        )
        dn_q4_ms, dn_q4 = bench_median_ms(lambda: con.execute(q4_sql_native).fetchall())
        da_q4_ms, da_q4 = bench_median_ms(lambda: con.execute(q4_sql_arrow).fetchall())
        exp_top = [int(r[0]) for r in dn_q4]
        assert [k for k, _ in evo_q4_nozm] == exp_top, "Q4 ZM=OFF Top-K mismatch!"
        assert [k for k, _ in evo_q4_zm] == exp_top, "Q4 ZM=ON Top-K mismatch!"
        print(f"[Q4 Top-K 100 (ZM=OFF)   ] Evo={evo_q4_nozm_ms:6.2f} ms | "
              f"DuckDB-Native={dn_q4_ms:6.2f} ms ({dn_q4_ms/evo_q4_nozm_ms:5.2f}x) | DuckDB-Arrow={da_q4_ms:6.2f} ms ({da_q4_ms/evo_q4_nozm_ms:5.2f}x) | mm=0")
        print(f"[Q4 Top-K 100 (ZM=ON)    ] Evo={evo_q4_zm_ms:6.2f} ms | "
              f"DuckDB-Native={dn_q4_ms:6.2f} ms ({dn_q4_ms/evo_q4_zm_ms:5.2f}x) | DuckDB-Arrow={da_q4_ms:6.2f} ms ({da_q4_ms/evo_q4_zm_ms:5.2f}x) | mm=0")
        rows_md.append((f"Q4: Filtered `Top-K 100` `ZM=OFF` ({threads}T)", evo_q4_nozm_ms, dn_q4_ms, da_q4_ms, dn_q4_ms / evo_q4_nozm_ms, da_q4_ms / evo_q4_nozm_ms))
        rows_md.append((f"Q4: Filtered `Top-K 100` `ZM=ON` ({threads}T)", evo_q4_zm_ms, dn_q4_ms, da_q4_ms, dn_q4_ms / evo_q4_zm_ms, da_q4_ms / evo_q4_zm_ms))
        print()

    evo_tbl.close()
    con.close()


if __name__ == "__main__":
    main()
