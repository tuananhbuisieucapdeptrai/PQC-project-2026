
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Sequence

import stim


@dataclass(frozen=True)
class NoiseModel:
  

    p: float = 0.0
    idle: bool = True  # DEPOLARIZE1(p) on qubits not used in a layer

    @property
    def noiseless(self) -> bool:
        return self.p == 0


class Meas:
  

    def __init__(self) -> None:
        self.n = 0
        self.idx: dict[Hashable, int] = {}

    def record(self, keys: Iterable[Hashable]) -> None:
        for k in keys:
            if k in self.idx:
                raise KeyError(f"measurement key used twice: {k!r}")
            self.idx[k] = self.n
            self.n += 1

    def rec(self, key: Hashable) -> stim.GateTarget:
        return stim.target_rec(self.idx[key] - self.n)


class CircuitBuilder:
    def __init__(self, noise: NoiseModel) -> None:
        self.noise = noise
        self.circuit = stim.Circuit()
        self.meas = Meas()
        self.qubits: set[int] = set()

    # ------------------------------------------------------------------ setup
    def add_qubits(self, coords: dict[int, Sequence[float]]) -> None:
        for q, xy in sorted(coords.items()):
            self.circuit.append("QUBIT_COORDS", [q], list(xy))
            self.qubits.add(q)

    # ---------------------------------------------------------------- helpers
    def _check_disjoint(self, groups: Iterable[Iterable[int]]) -> set[int]:
        touched: set[int] = set()
        for g in groups:
            for q in g:
                if q in touched:
                    raise ValueError(f"qubit {q} used twice in one layer")
                if q not in self.qubits:
                    raise ValueError(f"qubit {q} was never added with add_qubits")
                touched.add(q)
        return touched

    def _idle(self, touched: set[int]) -> None:
        if self.noise.noiseless or not self.noise.idle:
            return
        idle = sorted(self.qubits - touched)
        if idle:
            self.circuit.append("DEPOLARIZE1", idle, self.noise.p)

    def _tick(self) -> None:
        self.circuit.append("TICK")

    # ----------------------------------------------------------------- layers
    def reset_layer(self, Z: Sequence[int] = (), X: Sequence[int] = ()) -> None:
 
        touched = self._check_disjoint([Z, X])
        p = self.noise.p
        if Z:
            self.circuit.append("R", list(Z))
            if p:
                self.circuit.append("X_ERROR", list(Z), p)
        if X:
            self.circuit.append("RX", list(X))
            if p:
                self.circuit.append("Z_ERROR", list(X), p)
        self._idle(touched)
        self._tick()

    def gate1_layer(self, gate: str, qubits: Sequence[int]) -> None:
      
        touched = self._check_disjoint([qubits])
        self.circuit.append(gate, list(qubits))
        if self.noise.p:
            self.circuit.append("DEPOLARIZE1", list(qubits), self.noise.p)
        self._idle(touched)
        self._tick()

    def cx_layer(self, pairs: Sequence[tuple[int, int]]) -> None:
    
        touched = self._check_disjoint([[c, t] for c, t in pairs])
        flat = [q for pr in pairs for q in pr]
        if flat:
            self.circuit.append("CX", flat)
            if self.noise.p:
                self.circuit.append("DEPOLARIZE2", flat, self.noise.p)
        self._idle(touched)
        self._tick()

    def measure_layer(
        self,
        Z: Sequence[tuple[int, Hashable]] = (),
        X: Sequence[tuple[int, Hashable]] = (),
    ) -> None:
     
        zq = [q for q, _ in Z]
        xq = [q for q, _ in X]
        touched = self._check_disjoint([zq, xq])
        p = self.noise.p
        if zq:
            if p:
                self.circuit.append("X_ERROR", zq, p)
            self.circuit.append("M", zq)
            self.meas.record(k for _, k in Z)
        if xq:
            if p:
                self.circuit.append("Z_ERROR", xq, p)
            self.circuit.append("MX", xq)
            self.meas.record(k for _, k in X)
        self._idle(touched)
        self._tick()

    # ------------------------------------------------------ detectors / logicals
    def detector(self, keys: Iterable[Hashable], coords: Sequence[float] = ()) -> None:

        targets = [self.meas.rec(k) for k in keys]
        self.circuit.append("DETECTOR", targets, list(coords))

    def observable(self, keys: Iterable[Hashable], index: int) -> None:
        targets = [self.meas.rec(k) for k in keys]
        self.circuit.append("OBSERVABLE_INCLUDE", targets, index)
