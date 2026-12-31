#!/usr/bin/env python3
"""Reproducible 100M-row DuckDB head-to-head benchmark for Ouroboros-Evo v2.0 OLAP Pillars (Q6, Q1, Hash Join)."""
import statistics, time, duckdb

def bench(con, sql, nt, reps=3):
    con.execute(f"SET threads={nt};")
    res = con.execute(sql).fetchall()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = con.execute(sql).fetchall()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), res

def main():
    con = duckdb.connect(":memory:")
    print(f"DuckDB version: {duckdb.__version__} (100M-row in-memory tables, median of 3 after warmup)")
    con.execute("SET threads=4;")

    # --- Pillar 1: TPC-H Q6 ---
    con.execute("""
    CREATE TABLE q6_u AS
    SELECT (19920101 + (hash(i) % 2556))::INT AS l_shipdate,
           (hash(i+1) % 11)::INT AS l_discount,
           (1 + (hash(i+2) % 50))::INT AS l_quantity,
           (10000 + (hash(i+3) % 990001))::INT AS l_extendedprice
    FROM range(100000000) t(i);
    """)
    con.execute("""
    CREATE TABLE q6_s AS
    SELECT (19920101 + (i // 39124))::INT AS l_shipdate,
           (hash(i+1) % 11)::INT AS l_discount,
           (1 + (hash(i+2) % 50))::INT AS l_quantity,
           (10000 + (hash(i+3) % 990001))::INT AS l_extendedprice
    FROM range(100000000) t(i);
    """)
    q6_sql = "SELECT SUM(CAST(l_extendedprice AS BIGINT) * l_discount), COUNT(*) FROM {t} WHERE l_shipdate >= 19940101 AND l_shipdate < 19950101 AND l_discount BETWEEN 5 AND 7 AND l_quantity < 24;"
    for lbl, tbl in [("Q6-Uniform", "q6_u"), ("Q6-DateSorted", "q6_s")]:
        for nt in (1, 4):
            ms, _ = bench(con, q6_sql.format(t=tbl), nt)
            print(f"{lbl:<22} {nt}T | {ms:8.2f} ms | {1.60/(ms/1000.0):6.2f} GB/s")
    con.execute("DROP TABLE q6_u; DROP TABLE q6_s;")

    # --- Pillar 2: TPC-H Q1 ---
    con.execute("""
    CREATE TABLE q1_u AS
    SELECT CASE WHEN (hash(i) % 100) < 97 THEN 19940101::INT ELSE 19981001::INT END AS l_shipdate,
           (CASE (hash(i+1) % 4) WHEN 0 THEN 0 WHEN 1 THEN 1 WHEN 2 THEN 1 ELSE 2 END)::UTINYINT AS l_returnflag,
           (CASE (hash(i+1) % 4) WHEN 0 THEN 0 WHEN 1 THEN 0 WHEN 2 THEN 1 ELSE 1 END)::UTINYINT AS l_linestatus,
           (1 + (hash(i+2) % 50))::INT AS l_quantity,
           (10000 + (hash(i+3) % 990001))::INT AS l_extendedprice,
           (hash(i+4) % 11)::INT AS l_discount,
           (hash(i+5) % 9)::INT AS l_tax
    FROM range(100000000) t(i);
    """)
    q1_sql = """
    SELECT l_returnflag, l_linestatus, SUM(l_quantity), SUM(l_extendedprice),
           SUM(CAST(l_extendedprice AS BIGINT) * (100 - l_discount)),
           SUM(CAST(l_extendedprice AS HUGEINT) * (100 - l_discount) * (100 + l_tax)), COUNT(*)
    FROM q1_u WHERE l_shipdate <= 19980902 GROUP BY l_returnflag, l_linestatus;
    """
    for nt in (1, 4):
        ms, _ = bench(con, q1_sql, nt)
        print(f"{'Q1-Unsorted97%':<22} {nt}T | {ms:8.2f} ms | {2.20/(ms/1000.0):6.2f} GB/s")
    con.execute("DROP TABLE q1_u;")

    # --- Pillar 3: Hash Join (4M Build x 100M Probe) ---
    con.execute("CREATE TABLE p4m AS SELECT (i+1)::INT AS p_partkey, (CASE WHEN (hash(i)%100)<15 THEN 1 ELSE 0 END)::UTINYINT AS p_promo FROM range(4000000) t(i);")
    con.execute("""
    CREATE TABLE l4m AS
    SELECT (1 + (hash(i) % 4000000))::INT AS l_partkey,
           (CASE WHEN i >= 45000000 AND i < 50000000 THEN 19950915 ELSE 19940101 + (i // 5000000) END)::INT AS l_shipdate,
           (10000 + (hash(i+1) % 990001))::INT AS l_extendedprice,
           (hash(i+2) % 11)::INT AS l_discount
    FROM range(100000000) t(i);
    """)
    hj_full = "SELECT SUM(CASE WHEN p.p_promo=1 THEN CAST(l.l_extendedprice AS BIGINT)*(100-l.l_discount) ELSE 0 END), SUM(CAST(l.l_extendedprice AS BIGINT)*(100-l.l_discount)), COUNT(*) FROM l4m l JOIN p4m p ON l.l_partkey = p.p_partkey;"
    hj_q14  = hj_full[:-1] + " WHERE l.l_shipdate >= 19950901 AND l.l_shipdate < 19951001;"
    for lbl, sql in [("HJ-4M-FullProbe", hj_full), ("HJ-4M-Q14DateFilter", hj_q14)]:
        for nt in (1, 4):
            ms, _ = bench(con, sql, nt)
            print(f"{lbl:<22} {nt}T | {ms:8.2f} ms | {1.60/(ms/1000.0):6.2f} GB/s")

if __name__ == "__main__":
    main()
