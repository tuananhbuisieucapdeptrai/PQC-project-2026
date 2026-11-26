
from __future__ import annotations

from dataclasses import dataclass, field

import stim
import networkx as nx
from codes.css import CSSCode


@dataclass
class Check:
    ancilla: int
    order: list[int | None] 

    @property
    def support(self) -> frozenset[int]:
        return frozenset(q for q in self.order if q is not None)


@dataclass
class SurfaceLayout:
    d: int
    coords: dict[int, tuple[float, float]]
    data: list[int]
    x_checks: list[Check]
    z_checks: list[Check]
    pairs: list[tuple[int, int]] = field(default_factory=list)  # (x idx, z idx)

    def css(self) -> CSSCode:
      
        lab = {q: i for i, q in enumerate(self.data)}
        return CSSCode(
            n=len(self.data),
            x_checks=[frozenset(lab[q] for q in c.support) for c in self.x_checks],
            z_checks=[frozenset(lab[q] for q in c.support) for c in self.z_checks],
        )


def load_stim_reference(d: int) -> dict:
  
    ref = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=1
    ).flattened()
    coords = {q: tuple(xy) for q, xy in ref.get_final_qubit_coordinates().items()}
    data = sorted(q for q, (x, y) in coords.items() if x % 2 == 1 and y % 2 == 1)
    anc = sorted(set(coords) - set(data))

    x_anc: list[int] = []
    cx_layers: list[list[tuple[int, int]]] = []
    for inst in ref:
        if inst.name == "H" and not x_anc:
            x_anc = sorted(t.value for t in inst.targets_copy())
        elif inst.name == "CX":
            ts = [t.value for t in inst.targets_copy()]
            cx_layers.append(list(zip(ts[0::2], ts[1::2])))
        elif inst.name in ("MR", "M") and cx_layers:
            break
    z_anc = [q for q in anc if q not in set(x_anc)]
    assert len(cx_layers) == 4, f"expected 4 CX layers, got {len(cx_layers)}"
    return {"coords": coords, "data": data, "x_anc": x_anc, "z_anc": z_anc, "cx_layers": cx_layers}



def build_surface_code(d: int) -> SurfaceLayout:
  
    ref = load_stim_reference(d)
    coords = ref["coords"]
    data = ref["data"]
    x_anc = ref["x_anc"]
    z_anc = ref["z_anc"]
    cx_layers = ref["cx_layers"]
    x_checks = []
    z_checks = []
    for ancilla in x_anc:
        order_x = []
        for layer_index, layer in enumerate(cx_layers):
            found = None
            for c, tg in layer:
                if c == ancilla:
                    found = tg
            order_x.append(found)        
        x_checks.append(Check(ancilla, order_x))
    for ancilla in z_anc:
        order_z = []
        for layer_index, layer in enumerate(cx_layers):
            found = None
            for c, tg in layer:
                if tg == ancilla:
                    found = c
            order_z.append(found)  
        z_checks.append(Check(ancilla, order_z))
    return SurfaceLayout(d, coords, data, x_checks, z_checks)


def pair_checks(layout: SurfaceLayout) -> list[tuple[int, int]]:
 
    G = nx.Graph()
    x_checks = layout.x_checks
    z_checks = layout.z_checks

    G.add_nodes_from(("X", i) for i in range(len(x_checks)))
    G.add_nodes_from(("Z", j) for j in range(len(z_checks)))


    for i, x_check in enumerate(x_checks):
        for j, z_check in enumerate(z_checks):
            if x_check.support & z_check.support:
                G.add_edge(("X", i), ("Z", j))

    
    M = nx.bipartite.maximum_matching(G, top_nodes=[("X", i) for i in range(len(x_checks))])

    pairs = sorted((i, M[("X", i)][1]) for i in range(len(x_checks)) if ("X", i) in M)

    
    assert len(pairs) == len(x_checks) == len(z_checks), "no perfect X/Z matching"
    assert len({j for _, j in pairs}) == len(z_checks)
    return pairs
