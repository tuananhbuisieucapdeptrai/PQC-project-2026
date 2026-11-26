
from __future__ import annotations

import argparse
from pathlib import Path

from circuits.builder import NoiseModel
from circuits.validate import validate

OUT = Path(__file__).resolve().parent.parent / "out"


def surface_jobs(p: float):
    from circuits import surface_circ as sc
    from codes import surface

    for d in (3, 5, 7):
        for superdense in (False, True):
            for basis in ("Z", "X"):
                name = f"surface_d{d}_{'sd' if superdense else 'base'}_{basis.lower()}"

                def build(d=d, superdense=superdense, basis=basis):
                    lay = surface.build_surface_code(d)
                    if superdense:
                        lay.pairs = surface.pair_checks(lay)
                    circ = sc.surface_memory(lay, d, basis, superdense, NoiseModel(p=p))
                    return circ, sc.expected_detectors(lay, d)

                yield name, build


def barbell_jobs(p: float, rounds: int = 8):
    from circuits import barbell_circ as bc
    from codes import barbell

    for superdense in (True, False):
        for basis in ("Z", "X"):
            name = f"barbell242_{'sd' if superdense else 'base'}_{basis.lower()}"

            def build(superdense=superdense, basis=basis):
                lay = barbell.choose_layer_order(barbell.build_layout())
                frame = barbell.frame_sets(lay) if superdense else None
                circ = bc.barbell_memory(lay, rounds, basis, superdense, NoiseModel(p=p), frame)
                return circ, bc.expected_detectors(lay, rounds, basis)

            yield name, build


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=1e-3)
    ap.add_argument("--distance", action="store_true", help="run circuit-distance search (slow)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    for jobs in (surface_jobs(args.p), barbell_jobs(args.p)):
        for name, build in jobs:
            try:
                circ, expected = build()
            except NotImplementedError as e:
                print(f"TODO {name:32} {e}")
                continue
            (OUT / f"{name}.stim").write_text(str(circ))
            rep = validate(name, circ, expected_detectors=expected,
                           distance_search=args.distance and "surface_d3" in name)
            print(rep.row())


if __name__ == "__main__":
    main()
