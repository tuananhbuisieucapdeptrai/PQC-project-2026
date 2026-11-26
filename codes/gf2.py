
from __future__ import annotations

import numpy as np


def _as_gf2(M) -> np.ndarray:
    A = np.array(M, dtype=np.uint8) % 2
    if A.ndim == 1:
        A = A.reshape(1, -1)
    return A


def rref(M) -> tuple[np.ndarray, list[int]]:

    R = _as_gf2(M).copy()
    rows, cols = R.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(R[r:, c])[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            R[[r, p]] = R[[p, r]]
        others = np.nonzero(R[:, c])[0]
        others = others[others != r]
        R[others] ^= R[r]
        pivots.append(c)
        r += 1
    return R, pivots


def rank(M) -> int:
    A = _as_gf2(M)
    if A.size == 0:
        return 0
    return len(rref(A)[1])


def nullspace(M) -> np.ndarray:

    A = _as_gf2(M)
    n = A.shape[1]
    R, piv = rref(A)
    free = [c for c in range(n) if c not in set(piv)]
    basis = []
    for f in free:
        v = np.zeros(n, dtype=np.uint8)
        v[f] = 1
        for i, pc in enumerate(piv):
            v[pc] = R[i, f]
        basis.append(v)
    return np.array(basis, dtype=np.uint8).reshape(len(basis), n)


def _extend_independent(base: np.ndarray, candidates: np.ndarray) -> np.ndarray:

    chosen = []
    cur = base.copy()
    r = rank(cur) if cur.size else 0
    for v in candidates:
        trial = np.vstack([cur, v]) if cur.size else v.reshape(1, -1)
        rt = rank(trial)
        if rt > r:
            cur, r = trial, rt
            chosen.append(v)
    n = candidates.shape[1] if candidates.size else base.shape[1]
    return np.array(chosen, dtype=np.uint8).reshape(len(chosen), n)


def css_logicals(hx, hz) -> tuple[np.ndarray, np.ndarray]:

    hx, hz = _as_gf2(hx), _as_gf2(hz)
    lz = _extend_independent(hz, nullspace(hx))
    lx = _extend_independent(hx, nullspace(hz))
    assert len(lx) == len(lz), "k mismatch between X and Z logicals"
    return lx, lz
