
import pytest

from codes import barbell


def _need(fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        pytest.skip(str(e))


def test_constants_match_task_A():
    NA, NB = barbell.neighbourhoods((0, 0))
    S, T = set(barbell.X_TILE), set(barbell.Z_TILE)
    assert not (NA & NB)
    assert S | T <= NA | NB
    assert [len(S & NA), len(S & NB), len(T & NA), len(T & NB)] == [4, 4, 4, 4]
    assert len(S & T) == 6
    assert len(barbell.data_qubits()) == 242


def test_check_positions():
    UX, UZ = _need(barbell.check_positions)
    assert len(UX) == 113 and len(UZ) == 113


def test_code_parameters():
    code = _need(barbell.build_code)
    print(code.summary())
    assert code.n == 242
    assert code.anticommuting_pairs() == []
    assert code.k() == 16


def test_layout_split():
    lay = _need(barbell.build_layout)
    for bb in lay.barbells:
        NA, NB = barbell.neighbourhoods(bb.u)
        assert set(q for q in bb.S_A + bb.T_A if q) <= NA
        assert set(q for q in bb.S_B + bb.T_B if q) <= NB
    assert lay.css().k() == 16


def test_frame_sets():
    lay = _need(barbell.build_layout)
    F = _need(barbell.frame_sets, lay)
    assert max(len(f) for f in F) == 6
