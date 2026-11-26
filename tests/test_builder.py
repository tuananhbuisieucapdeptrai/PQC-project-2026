
import numpy as np
import pytest

from circuits.builder import CircuitBuilder, NoiseModel
from circuits.validate import validate
from codes import gf2
from codes.css import CSSCode


def repetition_memory(rounds: int, noise: NoiseModel, break_it: bool = False):

    checks = {1: (0, 2), 3: (2, 4)}
    b = CircuitBuilder(noise)
    b.add_qubits({q: (q, 0) for q in range(5)})
    b.reset_layer(Z=[0, 2, 4])
    for r in range(1, rounds + 1):
        b.reset_layer(Z=[1, 3])
        b.cx_layer([(0, 1), (2, 3)])
        b.cx_layer([(2, 1), (4, 3)])
        b.measure_layer(Z=[(a, ("Z", a, r)) for a in checks])
        for a in checks:
            if r == 1:
                b.detector([("Z", a, r)], coords=(a, 0, r))
            else:
                b.detector([("Z", a, r), ("Z", a, r - 1)], coords=(a, 0, r))
    if break_it:  # a deliberately random detector: X measurement of a Z eigenstate
        b.measure_layer(X=[(0, ("bad",))])
        b.detector([("bad",)])
    b.measure_layer(Z=[(q, ("data", q)) for q in (0, 2, 4)])
    for a, (q1, q2) in checks.items():
        b.detector([("data", q1), ("data", q2), ("Z", a, rounds)], coords=(a, 0, rounds + 1))
    b.observable([("data", 0)], 0)
    return b.circuit


def test_repetition_code_validates():
    circ = repetition_memory(3, NoiseModel(p=1e-3))
    rep = validate("rep3", circ, expected_detectors=2 + 2 * 2 + 2, distance_search=True)
    print(rep.row())
    assert rep.ok
    assert rep.circuit_distance is not None and rep.circuit_distance >= 2


def test_validation_catches_random_detector():
    circ = repetition_memory(2, NoiseModel(p=1e-3), break_it=True)
    rep = validate("rep3-broken", circ)
    assert not rep.deterministic_ok


def test_builder_rejects_qubit_used_twice():
    b = CircuitBuilder(NoiseModel())
    b.add_qubits({0: (0, 0), 1: (1, 0), 2: (2, 0)})
    with pytest.raises(ValueError):
        b.cx_layer([(0, 1), (1, 2)])


def test_gf2_on_task_A_surface_code():
    # Task A labelling, qubits 1..9 -> 0..8
    X = [{1, 2, 4, 5}, {5, 6, 8, 9}, {3, 6}, {4, 7}]
    Z = [{2, 3, 5, 6}, {4, 5, 7, 8}, {1, 2}, {8, 9}]
    code = CSSCode(9, [frozenset(q - 1 for q in s) for s in X], [frozenset(q - 1 for q in t) for t in Z])
    assert code.anticommuting_pairs() == []
    assert code.k() == 1
    lx, lz = code.logicals()
    assert lx.shape == (1, 9) and lz.shape == (1, 9)
    assert (code.hz() @ lx.T % 2 == 0).all() and (code.hx() @ lz.T % 2 == 0).all()
    assert int(lx[0] @ lz[0]) % 2 == 1


def test_gf2_rank_basics():
    assert gf2.rank(np.eye(4, dtype=np.uint8)) == 4
    assert gf2.rank([[1, 1], [1, 1]]) == 1
    ns = gf2.nullspace([[1, 1, 0], [0, 1, 1]])
    assert ns.shape == (1, 3) and (np.array([[1, 1, 0], [0, 1, 1]]) @ ns.T % 2 == 0).all()
