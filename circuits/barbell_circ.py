
from __future__ import annotations

import stim

from circuits.builder import CircuitBuilder, NoiseModel
from codes.barbell import BarbellLayout


def anc_A(layout: BarbellLayout, i: int) -> int:
    return len(layout.data) + 2 * i


def anc_B(layout: BarbellLayout, i: int) -> int:
    return len(layout.data) + 2 * i + 1


def qubit_coords(layout: BarbellLayout) -> dict[int, tuple[float, float]]:

    c: dict[int, tuple[float, float]] = {}
    for q, (t, x, y) in enumerate(layout.data):
        c[q] = (x + 0.5, y) if t == "h" else (x, y + 0.5)
    for i, bb in enumerate(layout.barbells):
        c[anc_A(layout, i)] = (float(bb.u[0]), float(bb.u[1]))
        c[anc_B(layout, i)] = (bb.u[0] + 0.25, bb.u[1] + 0.25)
    return c


def barbell_memory(
    layout: BarbellLayout,
    rounds: int,
    basis: str = "Z",
    superdense: bool = True,
    noise: NoiseModel = NoiseModel(),
    frame: list[list[int]] | None = None,
) -> stim.Circuit:

    assert basis in ("Z", "X")
    if superdense:
        assert frame is not None, "pass frame=frame_sets(layout)"

    b = CircuitBuilder(noise)
    b.add_qubits(qubit_coords(layout))
    data_ids = list(range(len(layout.data)))
    if basis == "Z":
        b.reset_layer(Z=data_ids)
    else:
        b.reset_layer(X=data_ids)

    for r in range(1, rounds + 1):
        if superdense:
            _round_superdense(b, layout, r)
        else:
            _round_baseline_a(b, layout, r)
        _round_detectors(b, layout, r, basis, superdense, frame)

    _final(b, layout, rounds, basis, superdense, frame)
    return b.circuit



def _round_superdense(b: CircuitBuilder, layout: BarbellLayout, r: int) -> None:

    idx = {q: n for n, q in enumerate(layout.data)}            # label -> qubit id
    nb = range(len(layout.barbells))
    A = [anc_A(layout, i) for i in nb]
    B = [anc_B(layout, i) for i in nb]
    bell = [(A[i], B[i]) for i in nb]

    # layer 1: A in |+>, B in |0>
    b.reset_layer(X=A, Z=B)
    # layer 2: Bell pair CX(A -> B)
    b.cx_layer(bell)
    # layers 3-6: X couplings, ancilla -> data
    for t in range(4):
        pairs = []
        for i, bb in enumerate(layout.barbells):
            if bb.S_A[t] is not None:
                pairs.append((A[i], idx[bb.S_A[t]]))
            if bb.S_B[t] is not None:
                pairs.append((B[i], idx[bb.S_B[t]]))
        b.cx_layer(pairs)
    # layers 7-10: Z couplings, data -> ancilla
    for t in range(4):
        pairs = []
        for i, bb in enumerate(layout.barbells):
            if bb.T_A[t] is not None:
                pairs.append((idx[bb.T_A[t]], A[i]))
            if bb.T_B[t] is not None:
                pairs.append((idx[bb.T_B[t]], B[i]))
        b.cx_layer(pairs)
    # layer 11: undo the Bell pair
    b.cx_layer(bell)
    # layer 12: MX A -> a_i, M B -> b_i
    b.measure_layer(
        X=[(A[i], ("X", i, r)) for i in nb],
        Z=[(B[i], ("Z", i, r)) for i in nb],
    )



def _round_baseline_a(b: CircuitBuilder, layout: BarbellLayout, r: int) -> None:
    idx = {q: n for n, q in enumerate(layout.data)}            # label -> qubit id
    nb = range(len(layout.barbells))
    A = [anc_A(layout, i) for i in nb]
    B = [anc_B(layout, i) for i in nb]
    cat = [(A[i], B[i]) for i in nb]

    # ---- X sub-round: A and B form a cat pair and measure X_S together ----
    b.reset_layer(X=A, Z=B)
    b.cx_layer(cat)
    for t in range(4):
        pairs = []
        for i, bb in enumerate(layout.barbells):
            if bb.S_A[t] is not None:
                pairs.append((A[i], idx[bb.S_A[t]]))
            if bb.S_B[t] is not None:
                pairs.append((B[i], idx[bb.S_B[t]]))
        b.cx_layer(pairs)
    b.cx_layer(cat)
    b.measure_layer(X=[(A[i], ("X", i, r)) for i in nb])
  
    b.reset_layer(X=A, Z=B)
    b.cx_layer(cat)
    for t in range(4):
        pairs = []
        for i, bb in enumerate(layout.barbells):
            if bb.T_A[t] is not None:
                pairs.append((idx[bb.T_A[t]], A[i]))
            if bb.T_B[t] is not None:
                pairs.append((idx[bb.T_B[t]], B[i]))
        b.cx_layer(pairs)
    b.cx_layer(cat)
    b.measure_layer(Z=[(B[i], ("Z", i, r)) for i in nb])   # B = Z_{T_A} Z_{T_B} = b_i
    # (A is left in |+>; the next round resets it anyway)

def _round_detectors(
    b: CircuitBuilder,
    layout: BarbellLayout,
    r: int,
    basis: str,
    superdense: bool,
    frame: list[list[int]] | None,
) -> None:
  
    def z_keys(k: int, rr: int) -> list:
        # b_k = M on B, in both the superdense and the baseline round
        return [("Z", k, rr)]

    for k, bb in enumerate(layout.barbells):
        x, y = float(bb.u[0]), float(bb.u[1])

        if r == 1:
            # only the checks of the memory basis are deterministic in round 1
            if basis == "Z":
                b.detector(z_keys(k, 1), coords=(x, y, 1))
            else:
                b.detector([("X", k, 1)], coords=(x, y, 1))
            continue

        # Z check k: compare with the previous round
        b.detector(z_keys(k, r) + z_keys(k, r - 1), coords=(x + 0.25, y + 0.25, r))

        # X check k: compare with the previous round (+ frame terms if superdense)
        keys = [("X", k, r), ("X", k, r - 1)]
        if superdense:
            keys += [("X", i, r - 1) for i in frame[k]]
        b.detector(keys, coords=(x, y, r))


def _final(
    b: CircuitBuilder,
    layout: BarbellLayout,
    rounds: int,
    basis: str,
    superdense: bool,
    frame: list[list[int]] | None,
) -> None:
  
    idx = {q: n for n, q in enumerate(layout.data)}            # label -> qubit id

    # 1. measure every data qubit in the memory basis
    data_meas = [(q, ("data", q)) for q in range(len(layout.data))]
    if basis == "Z":
        b.measure_layer(Z=data_meas)
    else:
        b.measure_layer(X=data_meas)

    # 2. final detectors: last check result vs. parity of the measured data
    for k, bb in enumerate(layout.barbells):
        x, y = float(bb.u[0]), float(bb.u[1])
        if basis == "Z":
            keys = [("data", idx[q]) for q in sorted(bb.T)] + [("Z", k, rounds)]
            b.detector(keys, coords=(x + 0.25, y + 0.25, rounds + 1))
        else:
            keys = [("data", idx[q]) for q in sorted(bb.S)] + [("X", k, rounds)]
            if superdense:
                keys += [("X", i, rounds) for i in frame[k]]  # frame of the last round
            b.detector(keys, coords=(x, y, rounds + 1))

    # 3. one observable per logical operator
    lx, lz = layout.css().logicals()
    logicals = lz if basis == "Z" else lx
    TA = [frozenset(idx[q] for q in bb.T_A if q is not None) for bb in layout.barbells]
    for j, row in enumerate(logicals):
        support = frozenset(int(q) for q in row.nonzero()[0])
        keys = [("data", q) for q in sorted(support)]
        if basis == "X" and superdense:
            # the Z frame of every round flips this X logical when it overlaps T_A oddly
            flips = [i for i, T in enumerate(TA) if len(support & T) % 2 == 1]
            keys += [("X", i, r) for r in range(1, rounds + 1) for i in flips]
        b.observable(keys, j)



def expected_detectors(layout: BarbellLayout, rounds: int, basis: str = "Z") -> int:
    
    n = len(layout.barbells)
    return n + (rounds - 1) * 2 * n + n
