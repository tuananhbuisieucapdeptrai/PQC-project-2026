
import pytest

from circuits.builder import NoiseModel
from circuits.validate import validate
from codes import surface


def _need(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        pytest.skip(str(e))


def test_stim_reference_loads():
    ref = surface.load_stim_reference(3)
    assert len(ref["data"]) == 9
    assert len(ref["x_anc"]) == len(ref["z_anc"]) == 4
    assert len(ref["cx_layers"]) == 4


@pytest.mark.parametrize("d", [3, 5, 7])
def test_layout(d):
    lay = _need(surface.build_surface_code, d)
    assert len(lay.data) == d * d
    assert len(lay.x_checks) == len(lay.z_checks) == (d * d - 1) // 2
    assert all(len(c.order) == 4 for c in lay.x_checks + lay.z_checks)
    code = lay.css()
    assert code.anticommuting_pairs() == []
    assert code.k() == 1


@pytest.mark.parametrize("d", [3, 5, 7])
def test_pairing(d):
    lay = _need(surface.build_surface_code, d)
    pairs = _need(surface.pair_checks, lay)
    assert len(pairs) == len(lay.x_checks)
    assert len({i for i, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
    for i, j in pairs:
        assert lay.x_checks[i].support & lay.z_checks[j].support


@pytest.mark.parametrize("superdense", [False, True])
@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("d", [3, 5])
def test_memory_circuit_valid(d, basis, superdense):
    from circuits.surface_circ import expected_detectors, surface_memory

    lay = _need(surface.build_surface_code, d)
    if superdense:
        lay.pairs = _need(surface.pair_checks, lay)
    circ = _need(surface_memory, lay, d, basis, superdense, NoiseModel(p=1e-3))
    rep = validate(f"surface d={d} {basis} sd={superdense}", circ,
                   expected_detectors=expected_detectors(lay, d), distance_search=(d == 3))
    print(rep.row())
    assert rep.ok, rep.error
    if rep.circuit_distance is not None:
        assert rep.circuit_distance == d
