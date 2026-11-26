
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from codes import gf2


@dataclass
class CSSCode:
 

    n: int
    x_checks: list[frozenset[int]]
    z_checks: list[frozenset[int]]
    meta: dict = field(default_factory=dict)  # coords, names, anything else

    def hx(self) -> np.ndarray:
        H = np.zeros((len(self.x_checks), self.n), dtype=np.uint8)
        for i, s in enumerate(self.x_checks):
            H[i, list(s)] = 1
        return H

    def hz(self) -> np.ndarray:
        H = np.zeros((len(self.z_checks), self.n), dtype=np.uint8)
        for i, t in enumerate(self.z_checks):
            H[i, list(t)] = 1
        return H

    def anticommuting_pairs(self) -> list[tuple[int, int]]:
  
        return [
            (i, j)
            for i, s in enumerate(self.x_checks)
            for j, t in enumerate(self.z_checks)
            if len(s & t) % 2
        ]

    def k(self) -> int:
        return self.n - gf2.rank(self.hx()) - gf2.rank(self.hz())

    def logicals(self) -> tuple[np.ndarray, np.ndarray]:
        return gf2.css_logicals(self.hx(), self.hz())

    def summary(self) -> str:
        wx = sorted({len(s) for s in self.x_checks})
        wz = sorted({len(t) for t in self.z_checks})
        return (
            f"n={self.n}, k={self.k()}, #X={len(self.x_checks)}, #Z={len(self.z_checks)}, "
            f"X weights={wx}, Z weights={wz}, anticommuting={len(self.anticommuting_pairs())}"
        )
