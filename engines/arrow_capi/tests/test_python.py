"""End-to-end Python test suite for ouroboros_evo (NumPy + optional PyArrow + stdlib array)."""

from __future__ import annotations

import array
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import ouroboros_evo as oe  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

try:
    import pyarrow as pa  # type: ignore
except ImportError:
    pa = None


def oracle_q6(sd, di, qt, pr, date_lo=19940101, date_hi=19950101, disc_lo=5, disc_hi=7, qty_hi=24):
    rev = 0
    cnt = 0
    for d, c, q, p in zip(sd, di, qt, pr):
        if date_lo <= d < date_hi and disc_lo <= c <= disc_hi and q < qty_hi:
            rev += p * c
            cnt += 1
    return rev, cnt


def oracle_hj(bk, bp, pk, pd, pp, pc, date_lo=19950901, date_hi=19951001):
    mp = {k: v for k, v in zip(bk, bp)}
    promo = 0
    total = 0
    cnt = 0
    for k, d, p, c in zip(pk, pd, pp, pc):
        if date_lo <= d < date_hi and k in mp:
            r = p * (100 - c)
            total += r
            if mp[k] == 1:
                promo += r
            cnt += 1
    return promo, total, cnt


def oracle_topk(keys, payloads, k):
    pairs = sorted(zip(keys, payloads), key=lambda x: (-x[0], x[1]))[:k]
    return [x[0] for x in pairs], [x[1] for x in pairs]


def assert_raises(exc_type, fn, label):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def main() -> int:
    ver = oe.version()
    avx = oe.has_avx512f()
    assert ver == "2.3.0", f"unexpected version: {ver}"
    print(f"[PY] ouroboros_evo v{ver} loaded (avx512f={avx}, numpy={np is not None}, pyarrow={pa is not None})")

    rng = random.Random(1337)
    N = 70000
    sd_l = [19930101 + rng.randint(0, 40000) for _ in range(N)]
    di_l = [rng.randint(1, 10) for _ in range(N)]
    qt_l = [rng.randint(1, 50) for _ in range(N)]
    pr_l = [rng.randint(100, 5000) for _ in range(N)]
    exp_q6_rev, exp_q6_cnt = oracle_q6(sd_l, di_l, qt_l, pr_l)

    B = 1000
    bk_l = list(range(1, B + 1))
    bp_l = [rng.randint(0, 1) for _ in range(B)]
    pk_l = [rng.randint(1, B + 200) for _ in range(N)]
    pd_l = [19950901 + rng.randint(0, 50) for _ in range(N)]
    pp_l = [rng.randint(500, 3000) for _ in range(N)]
    pc_l = [rng.randint(0, 10) for _ in range(N)]
    exp_hp, exp_ht, exp_hc = oracle_hj(bk_l, bp_l, pk_l, pd_l, pp_l, pc_l)

    tk_k_l = [rng.randint(-50000, 50000) for _ in range(N)]
    tk_p_l = [rng.randint(0, 1000000) for _ in range(N)]
    exp_tk, exp_tp = oracle_topk(tk_k_l, tk_p_l, 17)

    # 1. Stdlib array.array zero-copy check (always runs, zero external deps!)
    sd_a, di_a, qt_a, pr_a = (array.array("i", x) for x in (sd_l, di_l, qt_l, pr_l))
    r_q6 = oe.tpch_q6(sd_a, di_a, qt_a, pr_a, threads=2)
    assert r_q6["revenue"] == exp_q6_rev and r_q6["matched_rows"] == exp_q6_cnt

    r_hj = oe.hash_join(
        array.array("i", bk_l), array.array("B", bp_l),
        array.array("i", pk_l), array.array("i", pd_l),
        array.array("i", pp_l), array.array("i", pc_l),
        date_lo=19950901, date_hi=19951001, threads=2,
    )
    assert r_hj["promo_rev"] == exp_hp and r_hj["total_rev"] == exp_ht
    assert r_hj["matched_rows"] == exp_hc and r_hj["plan_mode"] == "DENSE_PERFECT"

    ok, op = oe.topk(array.array("i", tk_k_l), array.array("i", tk_p_l), k=17, threads=2, use_zonemap=True)
    assert list(ok) == exp_tk and list(op) == exp_tp
    print("[PY TEST 1/3] stdlib array.array zero-copy parity (Q6 + Dense HJ + TopK): PASS")

    # 2. Adversarial checks (always run)
    assert_raises(ValueError, lambda: oe.topk(array.array("i", tk_k_l), array.array("i", tk_p_l), k=0), "k=0")
    assert_raises(ValueError, lambda: oe.topk(array.array("i", tk_k_l), array.array("i", tk_p_l), k=2000), "k=2000")
    assert_raises(ValueError, lambda: oe.topk(array.array("i", tk_k_l[:10]), array.array("i", tk_p_l[:9]), k=5), "len mismatch")
    assert_raises(TypeError, lambda: oe.topk(array.array("d", [1.0, float("nan")]), array.array("i", [1, 2]), k=1), "float/nan")
    assert_raises(ValueError, lambda: oe.tpch_q6(sd_a, di_a, qt_a, array.array("i", pr_l[:10])), "q6 len mismatch")
    print("[PY TEST 2/3] adversarial validation (k=0, k=2000, mismatch, float/nan): PASS")

    # 3. NumPy & PyArrow zero-copy checks (run when installed)
    if np is not None:
        sd_n = np.array(sd_l, dtype=np.int32)
        di_n = np.array(di_l, dtype=np.int32)
        qt_n = np.array(qt_l, dtype=np.int32)
        pr_n = np.array(pr_l, dtype=np.int32)
        assert oe.tpch_q6(sd_n, di_n, qt_n, pr_n)["revenue"] == exp_q6_rev
        ok_n, op_n = oe.topk(np.array(tk_k_l, dtype=np.int32), np.array(tk_p_l, dtype=np.int32), k=17)
        assert ok_n.tolist() == exp_tk and op_n.tolist() == exp_tp
        # Non-contiguous slice must be rejected
        assert_raises(ValueError, lambda: oe.topk(sd_n[::2], di_n[::2], k=5), "non-contiguous")
        assert_raises(TypeError, lambda: oe.topk(sd_n.astype(np.float32), di_n, k=5), "float32")
        print("[PY TEST 3a/3] NumPy zero-copy + non-contiguous/float32 rejection: PASS")
    else:
        print("[PY TEST 3a/3] NumPy not installed in sandbox (skipped; runs on Zen 4 host)")

    if pa is not None:
        r_pa = oe.tpch_q6(
            pa.array(sd_l, type=pa.int32()),
            pa.array(di_l, type=pa.int32()),
            pa.array(qt_l, type=pa.int32()),
            pa.array(pr_l, type=pa.int32()),
        )
        assert r_pa["revenue"] == exp_q6_rev and r_pa["matched_rows"] == exp_q6_cnt
        ok_pa, op_pa = oe.topk(pa.array(tk_k_l, type=pa.int32()), pa.array(tk_p_l, type=pa.int32()), k=17)
        assert list(ok_pa) == exp_tk and list(op_pa) == exp_tp
        null_arr = pa.array([1, None, 3], type=pa.int32())
        assert_raises(ValueError, lambda: oe.topk(null_arr, pa.array([1, 2, 3], type=pa.int32()), k=1), "arrow nulls")
        print("[PY TEST 3b/3] PyArrow _export_to_c zero-copy + null rejection: PASS")
    else:
        print("[PY TEST 3b/3] PyArrow not installed in sandbox (skipped; runs on Zen 4 host)")

    print("ALL PYTHON TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
