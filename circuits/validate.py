
from __future__ import annotations

from dataclasses import dataclass

import stim


@dataclass
class Report:
    name: str
    qubits: int
    detectors: int
    observables: int
    ticks: int
    noiseless_ok: bool
    deterministic_ok: bool
    expected_detectors: int | None = None
    circuit_distance: int | None = None
    error: str = ""

    @property
    def ok(self) -> bool:
        count_ok = self.expected_detectors is None or self.expected_detectors == self.detectors
        return self.noiseless_ok and self.deterministic_ok and count_ok

    def row(self) -> str:
        exp = "" if self.expected_detectors is None else f"/{self.expected_detectors}"
        dist = "-" if self.circuit_distance is None else str(self.circuit_distance)
        status = "PASS" if self.ok else "FAIL"
        return (
            f"{status:4} {self.name:32} q={self.qubits:4} det={self.detectors}{exp:6} "
            f"obs={self.observables:2} ticks={self.ticks:4} "
            f"noiseless={'ok' if self.noiseless_ok else 'BAD'} "
            f"determ={'ok' if self.deterministic_ok else 'BAD'} dist={dist} {self.error}"
        )


def validate(
    name: str,
    circuit: stim.Circuit,
    expected_detectors: int | None = None,
    distance_search: bool = False,
    shots: int = 256,
) -> Report:
    
    err = ""
    
    clean = circuit.without_noise()
    det, obs = clean.compile_detector_sampler().sample(shots, separate_observables=True)
    noiseless_ok = not det.any() and not obs.any()
    if not noiseless_ok:
        bad = sorted(set(det.nonzero()[1].tolist()))[:10]
        err += f"nonzero detectors (first 10): {bad}; "

    deterministic_ok = True
    try:
        circuit.detector_error_model(decompose_errors=False, allow_gauge_detectors=False)
    except ValueError as e:
        deterministic_ok = False
        err += "DEM: " + str(e).splitlines()[0][:120]

    dist = None
    if distance_search and deterministic_ok and circuit.num_observables:
        errs = circuit.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=4,
            dont_explore_edges_with_degree_above=4,
            dont_explore_edges_increasing_symptom_degree=False,
            canonicalize_circuit_errors=True,
        )
        dist = len(errs)

    return Report(
        name=name,
        qubits=circuit.num_qubits,
        detectors=circuit.num_detectors,
        observables=circuit.num_observables,
        ticks=circuit.num_ticks,
        noiseless_ok=noiseless_ok,
        deterministic_ok=deterministic_ok,
        expected_detectors=expected_detectors,
        circuit_distance=dist,
        error=err,
    )
