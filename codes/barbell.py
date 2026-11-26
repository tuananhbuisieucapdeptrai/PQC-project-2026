
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

from codes.css import CSSCode

Qubit = tuple[str, int, int]


L = 11  # eq. (6): U_h = U_v = {0..L-1} x {0..M-1}; 2*L*M = 242 data qubits
M = 11
D = 3


X_TILE: frozenset[Qubit] = frozenset({
    ("h", 0, 1), ("h", 3, 0), ("h", 3, 1), ("h", 2, 3),
    ("v", 1, 0), ("v", 0, 3), ("v", 1, 3), ("v", 3, 2),
})
Z_TILE: frozenset[Qubit] = frozenset({
    ("h", 2, 3), ("h", 3, 0), ("h", 2, 0), ("h", 0, 1),
    ("v", 3, 2), ("v", 0, 3), ("v", 0, 2), ("v", 1, 0),
})

# Local neighbours, eqs. (28)-(31)
N_X_H = {(-1, -1), (-1, 0), (0, 0), (0, 1)}
N_X_V = {(-1, -1), (0, -1), (0, 0), (1, 1)}
N_Z_H = {(-1, -1), (0, 0), (0, 1), (1, 1)}
N_Z_V = {(0, -1), (0, 0), (1, 0), (1, 1)}

# Translations, Table 3 (D = 3 row)
V_XZ = (0, 0)
V_Z = (-2, 2)
V_H = (-3, 0)
V_V = (-2, -1)

# Corner checks, Table 3
X_CORNER = {(L - D, -D)}
Z_CORNER = {(-D, M - D)}


@dataclass
class Barbell:
    """One X/Z pair sharing a Bell pair. Either check may be a dummy (empty)."""

    u: tuple[int, int]                      # anchor of the X check (tile coords)
    S_A: list[Qubit] = field(default_factory=list)  # X support wired to A, in layer order
    S_B: list[Qubit] = field(default_factory=list)
    T_A: list[Qubit] = field(default_factory=list)  # Z support wired to A, in layer order
    T_B: list[Qubit] = field(default_factory=list)
    x_dummy: bool = False
    z_dummy: bool = False

    @property
    def S(self) -> frozenset[Qubit]:
        return frozenset(q for q in self.S_A + self.S_B if q is not None)  # None = idle slot

    @property
    def T(self) -> frozenset[Qubit]:
        return frozenset(q for q in self.T_A + self.T_B if q is not None)


@dataclass
class BarbellLayout:
    data: list[Qubit]
    barbells: list[Barbell]

    def css(self) -> CSSCode:
        lab = {q: i for i, q in enumerate(self.data)}
        return CSSCode(
            n=len(self.data),
            x_checks=[frozenset(lab[q] for q in b.S) for b in self.barbells if not b.x_dummy],
            z_checks=[frozenset(lab[q] for q in b.T) for b in self.barbells if not b.z_dummy],
        )



def shift(tile: frozenset[Qubit], u: tuple[int, int]) -> set[Qubit]:
    return {(t, x + u[0], y + u[1]) for t, x, y in tile}


def data_qubits() -> list[Qubit]:
    """All 242 data qubits, eqs. (6)-(8)."""
    return [(t, x, y) for t in ("h", "v") for x in range(L) for y in range(M)]


def neighbourhoods(u: tuple[int, int]) -> tuple[set[Qubit], set[Qubit]]:
 
    ub = (u[0] + V_XZ[0] + V_Z[0], u[1] + V_XZ[1] + V_Z[1])  # B's hardware position
    NA = {("h", u[0] + a - V_H[0], u[1] + b - V_H[1]) for a, b in N_X_H} | {
        ("v", u[0] + a - V_V[0], u[1] + b - V_V[1]) for a, b in N_X_V
    }
    NB = {("h", ub[0] + a - V_H[0], ub[1] + b - V_H[1]) for a, b in N_Z_H} | {
        ("v", ub[0] + a - V_V[0], ub[1] + b - V_V[1]) for a, b in N_Z_V
    }
    return NA, NB


def check_positions() -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
  
    
    UX = {(u1, u2) for u1 in range(0, L - D) for u2 in range(-D, M)}
   
    UZ = {(u1, u2) for u1 in range(-D, L) for u2 in range(0, M - D)}
  
    UX |= X_CORNER
    UZ |= Z_CORNER
    return UX, UZ


def build_code() -> CSSCode:

    data = data_qubits()
    exists = set(data)
    lab = {q: i for i, q in enumerate(data)}  # ('h', x, y) -> 0..241
    UX, UZ = check_positions()

    def supports(tile: frozenset[Qubit], anchors: set[tuple[int, int]]) -> list[frozenset[int]]:
        out = []
        for u in sorted(anchors):
            supp = shift(tile, u) & exists  # translate, then cut to the L x M region
            if supp:  # an empty support is not a check (none occur for [[242,16,8]])
                out.append(frozenset(lab[q] for q in supp))
        return out

    return CSSCode(
        n=len(data),
        x_checks=supports(X_TILE, UX),
        z_checks=supports(Z_TILE, UZ),
    )


def build_layout() -> BarbellLayout:
 
    data = data_qubits()
    exists = set(data)
    UX, UZ = check_positions()

    UZ_as_x = {(u[0] - V_XZ[0], u[1] - V_XZ[1]) for u in UZ}
    positions = sorted(UX | UZ_as_x)

    barbells = []
    for u in positions:
        uz = (u[0] + V_XZ[0], u[1] + V_XZ[1])
        # 1. supports (cut to the L x M region); empty set = dummy
        S = shift(X_TILE, u) & exists if u in UX else set()
        T = shift(Z_TILE, uz) & exists if uz in UZ else set()
        # 2-3. hardware neighbourhoods of A and B, and the barbell condition
        NA, NB = neighbourhoods(u)
        assert not (NA & NB), f"N(A) and N(B) overlap at u={u}"
        assert S | T <= NA | NB, f"barbell condition fails at u={u}"
        # 4. A/B split; sorted for now, choose_layer_order fixes the layer order
        barbells.append(Barbell(
            u=u,
            S_A=sorted(S & NA), S_B=sorted(S & NB),
            T_A=sorted(T & NA), T_B=sorted(T & NB),
            x_dummy=not S, z_dummy=not T,
        ))

    return BarbellLayout(data, barbells)


def choose_layer_order(layout: BarbellLayout) -> BarbellLayout:

    slot_x = _bulk_slots(X_TILE, (0, 0))
    slot_z = _bulk_slots(Z_TILE, (-V_XZ[0], -V_XZ[1]))  # Z tile sits at u + V_XZ

    def place(qubits: list[Qubit], anchor: tuple[int, int], slot: dict) -> list[Qubit | None]:
        out: list[Qubit | None] = [None] * 4
        for q in qubits:
            offset = (q[0], q[1] - anchor[0], q[2] - anchor[1])  # back to tile coords
            out[slot[offset]] = q
        return out

    for bb in layout.barbells:
        uz = (bb.u[0] + V_XZ[0], bb.u[1] + V_XZ[1])
        bb.S_A = place(bb.S_A, bb.u, slot_x)
        bb.S_B = place(bb.S_B, bb.u, slot_x)
        bb.T_A = place(bb.T_A, uz, slot_z)
        bb.T_B = place(bb.T_B, uz, slot_z)

    for lists in (("S_A", "S_B"), ("T_A", "T_B")):
        for t in range(4):
            used = [getattr(bb, name)[t] for bb in layout.barbells for name in lists]
            used = [q for q in used if q is not None]
            assert len(used) == len(set(used)), f"collision in {lists} layer {t}"
    return layout


def _bulk_slots(tile: frozenset[Qubit], u: tuple[int, int]) -> dict[Qubit, int]:

    NA, NB = neighbourhoods(u)
    A, B = sorted(tile & NA), sorted(tile & NB)
    assert len(A) == len(B) == 4
    for pa in permutations(range(4)):
        for pb in permutations(range(4)):
            slot = {q: pa[i] for i, q in enumerate(A)} | {q: pb[i] for i, q in enumerate(B)}
            if all(len({slot[q] for q in tile if q[0] == kind}) == 4 for kind in "hv"):
                return slot
    raise AssertionError("no collision-free slot assignment for this tile")


def frame_sets(layout: BarbellLayout) -> list[list[int]]:

    TA = [frozenset(q for q in bb.T_A if q is not None) for bb in layout.barbells]

    F: list[list[int]] = []
    for bb in layout.barbells:
        S_k = bb.S  # X support of barbell k (empty for a dummy X check -> F(k) = [])
        F.append([i for i, T in enumerate(TA) if len(S_k & T) % 2 == 1])
    return F
