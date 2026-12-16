"""Pure-Python exact evaluation statistics (zero external dependencies)."""
from __future__ import annotations

import math
from typing import Any, Sequence


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for binomial proportion `k / n`."""
    if n <= 0:
        return 0.0, 0.0
    p = float(k) / float(n)
    den = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / den
    rad = (p * (1.0 - p) / float(n)) + ((z * z) / (4.0 * float(n * n)))
    half = (z * math.sqrt(max(0.0, rad))) / den
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value, overflow-free for arbitrarily large `n10 + n01`."""
    m = int(n10) + int(n01)
    if m <= 0:
        return 1.0
    k = min(int(n10), int(n01))
    if k < 0:
        return 1.0
    if 2 * k >= m:
        return 1.0
    if m <= 2000:
        s = sum(math.comb(m, i) for i in range(k + 1))
        if s <= 0:
            return 0.0
        shift = s.bit_length() - 60
        if shift > 0:
            mant = float(s >> shift)
            exp = shift - m + 1
        else:
            mant = float(s)
            exp = 1 - m
        if exp < -1075:
            return 0.0
        return min(1.0, math.ldexp(mant, exp))
    lg_m1 = math.lgamma(m + 1)
    m_log2 = m * math.log(2.0)
    log_ps = [
        lg_m1 - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m_log2
        for i in range(k + 1)
    ]
    max_lp = max(log_ps)
    if max_lp < -745.0:
        return 0.0
    tail = math.exp(max_lp) * sum(math.exp(lp - max_lp) for lp in log_ps)
    return min(1.0, 2.0 * tail)


def paired_record_stats(
    rec_a: Sequence[dict[str, Any]],
    rec_b: Sequence[dict[str, Any]],
    *,
    id_key: str = "id",
    ok_key: str = "ok",
) -> dict[str, Any]:
    """Compute paired accuracy delta (pp) and exact two-sided McNemar p-value over shared record IDs."""
    map_a = {str(r.get(id_key)): bool(r.get(ok_key)) for r in rec_a}
    map_b = {str(r.get(id_key)): bool(r.get(ok_key)) for r in rec_b}
    shared = sorted(set(map_a.keys()) & set(map_b.keys()))
    n = len(shared)
    n11 = n10 = n01 = n00 = 0
    for sid in shared:
        a_ok = map_a[sid]
        b_ok = map_b[sid]
        if a_ok and b_ok:
            n11 += 1
        elif a_ok and not b_ok:
            n10 += 1
        elif not a_ok and b_ok:
            n01 += 1
        else:
            n00 += 1
    acc_a = (n11 + n10) / n if n else 0.0
    acc_b = (n11 + n01) / n if n else 0.0
    return {
        "n_paired": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "acc_a": acc_a,
        "acc_b": acc_b,
        "delta_pp": 100.0 * (acc_a - acc_b),
        "mcnemar_p": exact_mcnemar_two_sided(n10, n01),
    }
