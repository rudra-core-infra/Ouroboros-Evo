import concurrent.futures
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pyarrow as pa

import ouroboros_evo_v3 as evo

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def check_no_rwx() -> None:
    with open("/proc/self/maps", "r", encoding="utf-8") as f:
        rwx = [ln.strip() for ln in f if "rwx" in ln.split()[1]]
    assert len(rwx) == 0, f"SECURITY VIOLATION: found RWX pages: {rwx}"


def get_rss_kb() -> int:
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1])
    return 0


def raid1_int32_all_widths_and_extremes() -> None:
    rng = np.random.default_rng(1337)
    n = 2049  # odd non-multiple of 16/64/1024
    # Test all bit-widths W=1..31 + signed extremes W=32 + constant columns
    for w in list(range(1, 32)) + [32]:
        if w < 31:
            hi = (1 << w) - 1
            vals = rng.integers(0, hi + 1, size=n, dtype=np.int32)
            vals[0] = 0
            vals[-1] = hi
            thresh = hi // 2
        elif w == 31:
            vals = rng.integers(0, INT32_MAX, size=n, dtype=np.int32)
            vals[0] = 0
            vals[-1] = INT32_MAX
            thresh = 1 << 29
        else:
            vals = rng.integers(INT32_MIN, INT32_MAX, size=n, dtype=np.int32)
            vals[0] = INT32_MIN
            vals[1] = INT32_MAX
            vals[2] = -1
            vals[3] = 0
            vals[4] = 1
            thresh = 0

        tbl = evo.pack(pa.table({"x": pa.array(vals, type=pa.int32())}))
        try:
            mask = vals >= thresh
            exp_cnt = int(mask.sum())
            exp_sum = int(vals[mask].astype(np.int64).sum())
            exp_min = int(vals[mask].min()) if exp_cnt else None
            exp_max = int(vals[mask].max()) if exp_cnt else None

            for zm in (False, True):
                for th in (1, 4):
                    r = tbl.query(
                        where=f"x >= {thresh}",
                        aggs=["COUNT", "SUM(x)", "MIN(x)", "MAX(x)"],
                        threads=th,
                        use_zonemap=zm,
                    )
                    assert r["count"] == exp_cnt, f"W={w} zm={zm} th={th} cnt {r['count']} != {exp_cnt}"
                    assert r["sum_i64"] == exp_sum, f"W={w} zm={zm} th={th} sum {r['sum_i64']} != {exp_sum}"
                    assert r["min"] == exp_min, f"W={w} zm={zm} th={th} min {r['min']} != {exp_min}"
                    assert r["max"] == exp_max, f"W={w} zm={zm} th={th} max {r['max']} != {exp_max}"
        finally:
            tbl.close()

    # Constant columns (W=0): all 0, all 42, all INT32_MIN, all INT32_MAX
    for const_val in (0, 42, INT32_MIN, INT32_MAX):
        vals = np.full(1031, const_val, dtype=np.int32)
        tbl = evo.pack(pa.table({"c": pa.array(vals, type=pa.int32())}))
        try:
            r_eq = tbl.query(where=f"c == {const_val}", aggs=["COUNT", "SUM(c)", "MIN(c)", "MAX(c)"], threads=4)
            assert r_eq["count"] == 1031 and r_eq["sum_i64"] == const_val * 1031
            assert r_eq["min"] == const_val and r_eq["max"] == const_val
            r_ne = tbl.query(where=f"c != {const_val}", aggs=["COUNT", "MIN(c)"], threads=4)
            assert r_ne["count"] == 0 and r_ne["min"] is None
        finally:
            tbl.close()
    print("[PASS] Raid 1: INT32 all 32 bit-widths (W=1..32) + INT32_MIN/MAX + constant W=0")


def raid2_alp_ieee754_torture() -> None:
    rng = np.random.default_rng(2027)
    n = 4099
    # Mix ALP-friendly decimals, high-entropy uncompressible floats, subnormals, -0.0, +0.0, ±Inf, NaN, NULLs
    x_list = []
    p_list = []
    d_list = []
    for i in range(n):
        if i % 19 == 0:
            x_list.append(None)
            p_list.append(10.5)
            d_list.append(0.2)
        elif i % 37 == 0:
            x_list.append(float("nan"))
            p_list.append(10.5)
            d_list.append(0.2)
        elif i % 41 == 0:
            x_list.append(-0.0)
            p_list.append(5.25)
            d_list.append(2.0)
        elif i % 43 == 0:
            x_list.append(0.0)
            p_list.append(5.25)
            d_list.append(2.0)
        elif i % 53 == 0:
            x_list.append(float("inf"))
            p_list.append(1.0)
            d_list.append(1.0)
        elif i % 59 == 0:
            x_list.append(float("-inf"))
            p_list.append(1.0)
            d_list.append(1.0)
        elif i % 61 == 0:
            x_list.append(5e-324)  # min positive subnormal
            p_list.append(1.5)
            d_list.append(2.0)
        elif i < 1024:
            # 100% high-entropy exception block
            x_list.append(float(rng.standard_normal() * 1e7 + rng.random()))
            p_list.append(float(round(rng.uniform(1.0, 100.0), 4)))
            d_list.append(None if i % 17 == 0 else float(round(rng.uniform(0.01, 0.5), 4)))
        else:
            x_list.append(round(float(rng.uniform(-50.0, 50.0)), 2))
            p_list.append(round(float(rng.uniform(1.0, 200.0)), 2))
            d_list.append(None if i % 23 == 0 else round(float(rng.uniform(0.05, 0.95)), 2))

    tbl = evo.pack(
        pa.table(
            {
                "x": pa.array(x_list, type=pa.float64()),
                "p": pa.array(p_list, type=pa.float64()),
                "d": pa.array(d_list, type=pa.float64()),
            }
        )
    )
    try:
        # 1) x > 0.0 must exclude NULL, NaN, -0.0, +0.0, -Inf; include +Inf and 5e-324
        exp_gt0 = sum(1 for v in x_list if v is not None and not math.isnan(v) and v > 0.0)
        for zm in (False, True):
            r = tbl.query(where="x > 0.0", aggs=["COUNT"], threads=4, use_zonemap=zm)
            assert r["count"] == exp_gt0, f"ALP x>0 zm={zm}: {r['count']} != {exp_gt0}"

        # 2) x == 0.0 must match BOTH -0.0 and +0.0, never NaN or NULL
        exp_eq0 = sum(1 for v in x_list if v is not None and not math.isnan(v) and v == 0.0)
        for zm in (False, True):
            r = tbl.query(where="x == 0.0", aggs=["COUNT"], threads=4, use_zonemap=zm)
            assert r["count"] == exp_eq0, f"ALP x=0 zm={zm}: {r['count']} != {exp_eq0}"

        # 3) SUM_PROD on finite filtered subset with NULLs in d and exception blocks in x
        exp_cnt = 0
        exp_sp = 0.0
        for x, p, d in zip(x_list, p_list, d_list):
            if x is not None and not math.isnan(x) and -10.0 <= x <= 25.0:
                exp_cnt += 1
                if p is not None and d is not None:
                    exp_sp += p * d
        r = tbl.query(where="x >= -10.0 AND x <= 25.0", aggs=["COUNT", "SUM_PROD(p, d)"], threads=4)
        assert r["count"] == exp_cnt, f"ALP range cnt {r['count']} != {exp_cnt}"
        assert math.isclose(r["sum_prod"], exp_sp, rel_tol=1e-6, abs_tol=1e-6), (
            f"ALP sum_prod {r['sum_prod']} != {exp_sp}"
        )
    finally:
        tbl.close()
    print("[PASS] Raid 2: ALP float64 IEEE-754 torture (NaN/-0/+0/±Inf/subnormal/100%-exc/NULL)")


def raid3_fsst_strings_torture() -> None:
    vocab = [
        "",
        "a",
        "https://api.prod/v1/orders",
        "https://api.prod/v2/users",
        "https://staging.internal/health",
        "🚀🔥नमस्ते_utf8_suffix",
        "X" * 280 + "_tail",
        None,
    ]
    n = 3073
    urls = [vocab[i % len(vocab)] for i in range(n)]
    regions = [None if i % 11 == 0 else ("", "us-east", "eu-west", "ap-south")[i % 4] for i in range(n)]
    scores = np.arange(n, dtype=np.int32)

    for str_type in (pa.string(), pa.large_string()):
        tbl = evo.pack(
            pa.table(
                {
                    "url": pa.array(urls, type=str_type),
                    "reg": pa.array(regions, type=str_type),
                    "score": pa.array(scores, type=pa.int32()),
                }
            )
        )
        try:
            # Empty string != NULL!
            exp_empty = sum(1 for u in urls if u == "")
            r_empty = tbl.query(where="url == ''", aggs=["COUNT"], threads=4)
            assert r_empty["count"] == exp_empty, f"{str_type} url='': {r_empty['count']} != {exp_empty}"

            # Prefix LIKE + IN including empty string
            exp_like_in = sum(
                1
                for u, g in zip(urls, regions)
                if (u is not None and u.startswith("https://api.prod/")) and (g in ("us-east", ""))
            )
            r_li = tbl.query(
                where="url LIKE 'https://api.prod/%' AND reg IN ('us-east', '')",
                aggs=["COUNT"],
                threads=4,
            )
            assert r_li["count"] == exp_like_in, f"{str_type} LIKE+IN: {r_li['count']} != {exp_like_in}"

            # Prefix LIKE on 280-byte string
            exp_long = sum(1 for u in urls if u is not None and u.startswith("XXXXXXXX"))
            r_long = tbl.query(where="url LIKE 'XXXXXXXX%'", aggs=["COUNT"], threads=4)
            assert r_long["count"] == exp_long, f"{str_type} 280B prefix LIKE: {r_long['count']} != {exp_long}"

            # UTF-8 multi-byte prefix LIKE
            exp_utf8 = sum(1 for u in urls if u is not None and u.startswith("🚀🔥नमस्ते"))
            r_u8 = tbl.query(where="url LIKE '🚀🔥नमस्ते%'", aggs=["COUNT"], threads=4)
            assert r_u8["count"] == exp_utf8, f"{str_type} utf8 prefix LIKE: {r_u8['count']} != {exp_utf8}"

            # Unsupported suffix LIKE must cleanly raise ValueError (never silent mismatch)
            try:
                tbl.query(where="url LIKE '%_tail'", aggs=["COUNT"], threads=4)
                raise AssertionError("Expected ValueError for suffix LIKE")
            except ValueError:
                pass
        finally:
            tbl.close()
    print("[PASS] Raid 3: Dict+FSST strings (empty!=NULL, 280B, UTF-8, pa.string & pa.large_string)")


def raid4_unaligned_arrow_slices_and_null_extremes() -> None:
    rng = np.random.default_rng(4242)
    base_n = 70000
    raw_v = rng.integers(-1000, 1000, size=base_n, dtype=np.int32)
    raw_null = rng.random(base_n) < 0.30
    arr_base = pa.array([None if raw_null[i] else int(raw_v[i]) for i in range(base_n)], type=pa.int32())
    base_tbl = pa.table({"v": arr_base})

    # Unaligned bit offsets + odd lengths
    slice_cases = [
        (0, 0), (1, 1), (7, 2), (15, 15), (16, 16), (17, 17),
        (63, 63), (64, 64), (65, 65), (127, 513), (3, 1025), (9, 65537),
    ]
    for off, length in slice_cases:
        sl = base_tbl.slice(off, length)
        py_vals = sl.column("v").to_pylist()
        exp_mask = [v is not None and v > 100 for v in py_vals]
        exp_cnt = sum(exp_mask)
        exp_sum = sum(v for v, m in zip(py_vals, exp_mask) if m)

        tbl = evo.pack(sl)
        try:
            for th in (1, 4):
                r = tbl.query(where="v > 100", aggs=["COUNT", "SUM(v)"], threads=th)
                assert r["count"] == exp_cnt, f"slice({off},{length}) th={th} cnt {r['count']} != {exp_cnt}"
                assert r["sum_i64"] == exp_sum, f"slice({off},{length}) th={th} sum {r['sum_i64']} != {exp_sum}"
        finally:
            tbl.close()

    # Extreme NULL patterns: 100% NULL, 0% NULL, alternating, only-last-row non-NULL
    for label, py_vals in [
        ("100%_NULL", [None] * 1029),
        ("0%_NULL", [i for i in range(1029)]),
        ("alternating", [None if i % 2 == 0 else i for i in range(1029)]),
        ("only_last", [None] * 1028 + [777]),
    ]:
        tbl = evo.pack(pa.table({"v": pa.array(py_vals, type=pa.int32())}))
        try:
            exp_cnt = sum(1 for v in py_vals if v is not None and v >= 500)
            exp_sum = sum(v for v in py_vals if v is not None and v >= 500)
            r = tbl.query(where="v >= 500", aggs=["COUNT", "SUM(v)"], threads=4)
            assert r["count"] == exp_cnt and r["sum_i64"] == exp_sum, f"{label}: {r} != ({exp_cnt},{exp_sum})"
        finally:
            tbl.close()
    print("[PASS] Raid 4: Unaligned Arrow slices (offset=1..127, len=0..65537) + NULL extremes")


def raid5_emit_bitset_exact_and_tail_zeroing() -> None:
    rng = np.random.default_rng(999)
    for n in (1, 7, 8, 15, 16, 17, 63, 64, 65, 511, 512, 513, 65537):
        vals = rng.integers(0, 100, size=n, dtype=np.int32)
        nulls = rng.random(n) < 0.25
        py_vals = [None if nulls[i] else int(vals[i]) for i in range(n)]
        exp = [1 if (v is not None and v >= 40) else 0 for v in py_vals]
        tbl = evo.pack(pa.table({"v": pa.array(py_vals, type=pa.int32())}))
        try:
            for th in (1, 4):
                words, matched = tbl.filter_bitset(where="v >= 40", threads=th)
                assert matched == sum(exp), f"bitset n={n} th={th} matched {matched} != {sum(exp)}"
                nwords = (n + 63) // 64
                assert len(words) == nwords
                for i in range(n):
                    bit = (words[i >> 6] >> (i & 63)) & 1
                    assert bit == exp[i], f"bitset n={n} th={th} bit[{i}]={bit} != {exp[i]}"
                # Check tail padding bits beyond n are strictly 0!
                rem = n & 63
                if rem != 0:
                    tail_bits = words[-1] >> rem
                    assert tail_bits == 0, f"bitset n={n} th={th} DIRTY TAIL BITS: {hex(tail_bits)}"
        finally:
            tbl.close()
    print("[PASS] Raid 5: EMIT_BITSET bit-exact parity + zero tail-padding (len=1..65537)")


def raid6_groupby_torture() -> None:
    rng = np.random.default_rng(777)
    n = 25003
    # Include key==0, negative keys, high cardinality (4096 groups), NULL group keys, NULL values
    g_raw = rng.integers(-500, 3596, size=n, dtype=np.int32)
    g_raw[0] = 0
    g_raw[1] = 0
    g_raw[2] = -500
    v_raw = rng.integers(-10000, 10000, size=n, dtype=np.int32)
    f_raw = rng.integers(0, 10, size=n, dtype=np.int32)

    g_list = [None if i % 13 == 0 else int(g_raw[i]) for i in range(n)]
    v_list = [None if i % 17 == 0 else int(v_raw[i]) for i in range(n)]
    f_list = [int(f_raw[i]) for i in range(n)]

    tbl = evo.pack(
        pa.table(
            {
                "g": pa.array(g_list, type=pa.int32()),
                "v": pa.array(v_list, type=pa.int32()),
                "f": pa.array(f_list, type=pa.int32()),
            }
        )
    )
    try:
        # Oracle
        oracle = {}
        for g, v, f in zip(g_list, v_list, f_list):
            if f >= 3 and g is not None:
                if g not in oracle:
                    oracle[g] = [0, 0, None, None]
                oracle[g][0] += 1
                if v is not None:
                    oracle[g][1] += v
                    oracle[g][2] = v if oracle[g][2] is None else min(oracle[g][2], v)
                    oracle[g][3] = v if oracle[g][3] is None else max(oracle[g][3], v)

        for th in (1, 4):
            rows = tbl.groupby("g", "v", where="f >= 3", threads=th, max_groups=8192)
            got = {r["key"]: r for r in rows if r["count"] > 0}
            assert 0 in got, "P0 REGRESSION: group key == 0 dropped!"
            assert len(got) == len(oracle), f"groupby th={th} groups {len(got)} != {len(oracle)}"
            for k, (cnt, s, mn, mx) in oracle.items():
                r = got[k]
                assert r["count"] == cnt, f"groupby k={k} cnt {r['count']} != {cnt}"
                assert r["sum"] == s, f"groupby k={k} sum {r['sum']} != {s}"
                assert r["min"] == mn, f"groupby k={k} min {r['min']} != {mn}"
                assert r["max"] == mx, f"groupby k={k} max {r['max']} != {mx}"

        # 0-match GROUP BY
        empty_rows = tbl.groupby("g", "v", where="f > 999", threads=4)
        assert len([r for r in empty_rows if r["count"] > 0]) == 0
    finally:
        tbl.close()
    print("[PASS] Raid 6: GROUP BY torture (key==0, negative keys, NULL g/v, 4096 groups, 0-match)")


def raid7_topk_torture() -> None:
    rng = np.random.default_rng(888)
    n = 30011
    scores = rng.integers(-50000, 50000, size=n, dtype=np.int32)
    # Inject tied maximums and NULL scores
    scores[10] = 50000
    scores[5000] = 50000
    scores[29999] = 50000
    flags = rng.integers(0, 10, size=n, dtype=np.int32)
    flags[10] = 9
    flags[5000] = 9
    flags[29999] = 9

    s_list = [None if (i % 7 == 0 and i not in (10, 5000, 29999)) else int(scores[i]) for i in range(n)]
    tbl = evo.pack(
        pa.table(
            {
                "score": pa.array(s_list, type=pa.int32()),
                "flag": pa.array(flags, type=pa.int32()),
            }
        )
    )
    try:
        qual = [(s, i) for i, (s, f) in enumerate(zip(s_list, flags)) if f >= 7 and s is not None]
        qual_sorted_keys = sorted((s for s, _ in qual), reverse=True)

        for k in (1, 10, 100):
            for zm in (False, True):
                for th in (1, 4):
                    got = tbl.topk("score", k=k, where="flag >= 7", threads=th, use_zonemap=zm)
                    assert len(got) == min(k, len(qual_sorted_keys))
                    got_keys = [kv[0] for kv in got]
                    assert got_keys == qual_sorted_keys[:k], f"topk k={k} zm={zm} th={th} mismatch"
                    for val, rid in got:
                        assert s_list[rid] == val and flags[rid] >= 7, f"topk invalid rid={rid}"

        # K > matched and 0-match
        got_zero = tbl.topk("score", k=50, where="flag > 99", threads=4, use_zonemap=True)
        assert got_zero == []
    finally:
        tbl.close()
    print("[PASS] Raid 7: Filtered Top-K torture (K=1/10/100, ties, NULL scores, 0-match, ZM=OFF/ON)")


def raid8_security_and_adversarial_errors() -> None:
    check_no_rwx()
    tbl = evo.pack(pa.table({"a": pa.array([1, 2, 3], type=pa.int32())}))
    for bad_fn in [
        lambda: tbl.query(where="nonexistent_col > 1"),
        lambda: tbl.query(where="a >>> 1"),
        lambda: tbl.query(aggs=["MEDIAN(a)"]),
        lambda: tbl.topk("a", k=0),
        lambda: tbl.topk("a", k=999999),
    ]:
        raised = False
        try:
            bad_fn()
        except Exception:
            raised = True
        assert raised, "Adversarial call should have raised cleanly!"
    tbl.close()
    tbl.close()  # double-close must be idempotent
    raised_uaf = False
    try:
        tbl.query(where="a > 0")
    except Exception:
        raised_uaf = True
    assert raised_uaf, "Use-after-close must raise cleanly!"
    check_no_rwx()
    print("[PASS] Raid 8: Security (rwxp=0) + adversarial inputs + double-close/UAF protection")


def raid9_8thread_concurrent_storm() -> None:
    rng = np.random.default_rng(31415)
    n = 16384
    a = rng.integers(0, 1000, size=n, dtype=np.int32)
    g = rng.integers(0, 64, size=n, dtype=np.int32)
    tbl = evo.pack(pa.table({"a": pa.array(a), "g": pa.array(g)}))
    exp_cnt = int((a >= 500).sum())
    exp_sum = int(a[a >= 500].astype(np.int64).sum())

    def worker(tid: int) -> None:
        for it in range(50):
            r = tbl.query(where="a >= 500", aggs=["COUNT", "SUM(a)"], threads=1)
            assert r["count"] == exp_cnt and r["sum_i64"] == exp_sum
            if it % 5 == 0:
                _, m = tbl.filter_bitset(where="a >= 500", threads=1)
                assert m == exp_cnt
            if it % 10 == 0:
                tk = tbl.topk("a", k=10, where="a >= 500", threads=1)
                assert len(tk) == 10

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(worker, t) for t in range(8)]
            for f in futs:
                f.result()
    finally:
        tbl.close()
    check_no_rwx()
    print("[PASS] Raid 9: 8-thread concurrent Python storm (400 queries + bitsets + topk, 0 races)")


def raid10_rss_leak_check() -> None:
    arr_a = pa.array(np.arange(1024, dtype=np.int32()))
    pa_t = pa.table({"a": arr_a})
    # Warmup
    for _ in range(50):
        t = evo.pack(pa_t)
        t.query(where="a >= 500", aggs=["COUNT", "SUM(a)"], threads=1)
        t.close()
    rss0 = get_rss_kb()
    for _ in range(1500):
        t = evo.pack(pa_t)
        r = t.query(where="a >= 500", aggs=["COUNT", "SUM(a)"], threads=1)
        assert r["count"] == 524
        t.filter_bitset(where="a >= 500", threads=1)
        t.close()
    rss1 = get_rss_kb()
    delta_mb = (rss1 - rss0) / 1024.0
    assert delta_mb < 8.0, f"MEMORY LEAK DETECTED: RSS grew by {delta_mb:.2f} MB"
    check_no_rwx()
    print(f"[PASS] Raid 10: 1,500-cycle pack/query/bitset/close RSS delta = {delta_mb:+.2f} MB (< 8 MB)")


def main() -> None:
    t0 = time.perf_counter()
    raid1_int32_all_widths_and_extremes()
    raid2_alp_ieee754_torture()
    raid3_fsst_strings_torture()
    raid4_unaligned_arrow_slices_and_null_extremes()
    raid5_emit_bitset_exact_and_tail_zeroing()
    raid6_groupby_torture()
    raid7_topk_torture()
    raid8_security_and_adversarial_errors()
    raid9_8thread_concurrent_storm()
    raid10_rss_leak_check()
    dt = time.perf_counter() - t0
    print(f"\nALL 10/10 MONSTER BRUTAL RAIDS PASSED in {dt:.2f}s (rwxp=0, 0 mismatches)")


if __name__ == "__main__":
    main()
