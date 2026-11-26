

from __future__ import annotations

import stim

from circuits.builder import CircuitBuilder, NoiseModel
from codes.surface import SurfaceLayout


def surface_memory(
    layout: SurfaceLayout,
    rounds: int,
    basis: str = "Z",
    superdense: bool = False,
    noise: NoiseModel = NoiseModel(),
) -> stim.Circuit:

    assert basis in ("Z", "X")
    if superdense:
        assert layout.pairs, "call pair_checks() and store layout.pairs first"

    b = CircuitBuilder(noise)
    b.add_qubits(layout.coords)

    # Logical state preparation: all data in |0> (Z memory) or |+> (X memory)
    if basis == "Z":
        b.reset_layer(Z=layout.data)
    else:
        b.reset_layer(X=layout.data)

    for r in range(1, rounds + 1):
        if superdense:
            _round_superdense(b, layout, r)
        else:
            _round_baseline(b, layout, r)
        if r == 1:
            _first_round_detectors(b, layout, basis)
        else:
            _later_round_detectors(b, layout, r)

    _final_detectors_and_observable(b, layout, rounds, basis)
    return b.circuit



def _round_baseline(b: CircuitBuilder, layout: SurfaceLayout, r: int) -> None:
 
    x_ancillas = [check.ancilla for check in layout.x_checks]
    z_ancillas = [check.ancilla for check in layout.z_checks]

    # 1. reset: X ancillas in |+>, Z ancillas in |0>
    b.reset_layer(X=x_ancillas, Z=z_ancillas)

    # 2. four CX layers; ONE cx_layer call per time step t
    for t in range(4):
        pairs = []
        for check in layout.x_checks:
            q = check.order[t]
            if q is not None:
                pairs.append((check.ancilla, q))  # CX(X ancilla -> data)
        for check in layout.z_checks:
            q = check.order[t]
            if q is not None:
                pairs.append((q, check.ancilla))  # CX(data -> Z ancilla)
        b.cx_layer(pairs)

    # 3. measure every ancilla once; key index = position in the check list
    b.measure_layer(
        X=[(check.ancilla, ("X", i, r)) for i, check in enumerate(layout.x_checks)],
        Z=[(check.ancilla, ("Z", j, r)) for j, check in enumerate(layout.z_checks)],
    )


def _round_superdense(b: CircuitBuilder, layout: SurfaceLayout, r: int) -> None:

    x_ancillas = [check.ancilla for check in layout.x_checks]
    z_ancillas = [check.ancilla for check in layout.z_checks]
    pairs_AB = []
    for (i, j) in layout.pairs:
        A = layout.x_checks[i].ancilla
        B = layout.z_checks[j].ancilla
        pairs_AB.append((A,B))   
    # 1. reset: X ancillas in |+>, Z ancillas in |0>
    b.reset_layer(X=x_ancillas, Z=z_ancillas)
         
    
    b.cx_layer(pairs_AB)
    # 2. four CX layers; ONE cx_layer call per time step t
    for t in range(4):
        pairs = []
        for check in layout.x_checks:
            q = check.order[t]
            if q is not None:
                pairs.append((check.ancilla, q))  # CX(X ancilla -> data)
        for check in layout.z_checks:
            q = check.order[t]
            if q is not None:
                pairs.append((q, check.ancilla))  # CX(data -> Z ancilla)
        b.cx_layer(pairs)

    b.cx_layer(pairs_AB)
    # 3. measure every ancilla once; key index = position in the check list
    b.measure_layer(
        X=[(check.ancilla, ("X", i, r)) for i, check in enumerate(layout.x_checks)],
        Z=[(check.ancilla, ("Z", j, r)) for j, check in enumerate(layout.z_checks)],
    )



def _first_round_detectors(b: CircuitBuilder, layout: SurfaceLayout, basis: str) -> None:
  
    checks = layout.z_checks if basis == "Z" else layout.x_checks
    for j, check in enumerate(checks):
        x, y = layout.coords[check.ancilla]
        b.detector([(basis, j, 1)], coords=(x, y, 1))


def _later_round_detectors(b: CircuitBuilder, layout: SurfaceLayout, r: int) -> None:

    for kind, checks in (("X", layout.x_checks), ("Z", layout.z_checks)):
        for i, check in enumerate(checks):
            x, y = layout.coords[check.ancilla]
            b.detector([(kind, i, r), (kind, i, r - 1)], coords=(x, y, r))


def _final_detectors_and_observable(
    b: CircuitBuilder, layout: SurfaceLayout, rounds: int, basis: str
) -> None:

    # 1. measure every DATA qubit in the memory basis (the ancillas were already
    #    measured at the end of the last round)
    data_meas = [(q, ("data", q)) for q in layout.data]
    if basis == "Z":
        b.measure_layer(Z=data_meas)
    else:
        b.measure_layer(X=data_meas)

    # 2. one detector per check of type `basis`: data parity vs last-round outcome
    checks = layout.z_checks if basis == "Z" else layout.x_checks
    for j, check in enumerate(checks):
        x, y = layout.coords[check.ancilla]
        keys = [("data", q) for q in sorted(check.support)] + [(basis, j, rounds)]
        b.detector(keys, coords=(x, y, rounds + 1))

    # 3. logical observable: Z-bar = bottom row (min y), X-bar = left column (min x)
    axis = 1 if basis == "Z" else 0
    edge = min(layout.coords[q][axis] for q in layout.data)
    logical = [q for q in layout.data if layout.coords[q][axis] == edge]
    assert len(logical) == layout.d
    b.observable([("data", q) for q in logical], 0)



def expected_detectors(layout: SurfaceLayout, rounds: int) -> int:

    nx, nz = len(layout.x_checks), len(layout.z_checks)
    assert nx == nz
    return nz + (rounds - 1) * (nx + nz) + nz


def stim_reference(d: int, rounds: int, p: float, basis: str = "Z") -> stim.Circuit:

    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis.lower()}",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=0,
    )
