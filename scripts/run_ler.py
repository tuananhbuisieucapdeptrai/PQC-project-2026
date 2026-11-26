
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sinter
from stimbposd import SinterDecoder_BPOSD

from circuits.builder import NoiseModel

OUT = Path(__file__).resolve().parent.parent / "out"
P_SURFACE = [5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3]
P_BARBELL = [5e-4, 1e-3, 2e-3, 3e-3]     # LER is already ~0.1 at 1e-3, so no higher p
# BP-OSD settings. OSD order 0: on the Barbell DEM (2592 detectors, ~93k error
# mechanisms) order 60 costs ~15 s/shot vs ~0.4 s/shot for order 0. Same settings
# for every circuit, so baseline vs superdense is a fair comparison.
BP_ITERS = 30
BARBELL_ROUNDS = 8


def make_task(circ, meta: dict, max_shots: int | None = None) -> sinter.Task:
    # full DEM, no decomposition: BP-OSD works on hyperedges directly
    opts = sinter.CollectionOptions(max_shots=max_shots)   # None = use the global limit
    return sinter.Task(circuit=circ, detector_error_model=circ.detector_error_model(),
                       json_metadata=meta, collection_options=opts)


def surface_tasks(ds: list[int], ps: list[float]):
    from circuits import surface_circ as sc
    from codes import surface

    for d in ds:
        lay = surface.build_surface_code(d)          # built once per d, reused for every p
        lay.pairs = surface.pair_checks(lay)
        for superdense in (False, True):
            for basis in ("Z", "X"):
                for p in ps:
                    circ = sc.surface_memory(lay, d, basis, superdense, NoiseModel(p=p))
                    yield make_task(circ, {"code": "surface", "d": d, "sd": superdense,
                                           "basis": basis, "p": p})


def barbell_tasks(ps: list[float], max_shots: int):
    from circuits import barbell_circ as bc
    from codes import barbell

    lay = barbell.choose_layer_order(barbell.build_layout())
    frame = barbell.frame_sets(lay)
    for superdense in (False, True):
        for basis in ("Z", "X"):
            for p in ps:
                circ = bc.barbell_memory(lay, BARBELL_ROUNDS, basis, superdense,
                                         NoiseModel(p=p), frame if superdense else None)
                yield make_task(circ, {"code": "barbell", "d": 8, "sd": superdense,
                                       "basis": basis, "p": p}, max_shots)


def plot(stats: list[sinter.TaskStats]) -> None:
    combos = sorted({(s.json_metadata["code"], s.json_metadata["basis"]) for s in stats})
    for code, basis in combos:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sinter.plot_error_rate(
            ax=ax,
            stats=stats,
            x_func=lambda s: s.json_metadata["p"],
            group_func=lambda s: {
                "label": f"d={s.json_metadata['d']} {'superdense' if s.json_metadata['sd'] else 'baseline'}",
                "color": f"C{[3, 5, 7, 8].index(s.json_metadata['d'])}",
                "linestyle": "--" if s.json_metadata["sd"] else "-",
                "sort": (s.json_metadata["d"], s.json_metadata["sd"]),
            },
            filter_func=lambda s: s.json_metadata["code"] == code and s.json_metadata["basis"] == basis,
        )
        ax.loglog()
        ax.set_xlabel("physical error rate p")
        ax.set_ylabel("logical error rate (whole experiment)")
        ax.set_title(f"{code}, {basis} memory, BP-OSD")
        ax.grid(which="both", alpha=0.3)
        ax.legend()
        path = OUT / f"ler_{code}_{basis.lower()}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


def print_table(stats: list[sinter.TaskStats]) -> None:
    rows = sorted(stats, key=lambda s: (s.json_metadata["code"], s.json_metadata["d"],
                                        s.json_metadata["basis"], s.json_metadata["p"],
                                        s.json_metadata["sd"]))
    print(f"{'code':8} {'d':>2} {'basis':5} {'p':>7} {'circuit':10} {'shots':>9} {'errors':>7} {'LER':>10}")
    for s in rows:
        m = s.json_metadata
        ler = s.errors / s.shots if s.shots else float("nan")
        print(f"{m['code']:8} {m['d']:>2} {m['basis']:5} {m['p']:>7.0e} "
              f"{'superdense' if m['sd'] else 'baseline':10} {s.shots:>9} {s.errors:>7} {ler:>10.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", default="surface,barbell", help="comma list: surface,barbell")
    ap.add_argument("--d", default="3,5,7", help="surface distances, comma list")
    ap.add_argument("--p", default=None, help="comma list of p values (default: built-in sweep)")
    ap.add_argument("--max-shots", type=int, default=1_000_000)
    ap.add_argument("--max-errors", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--osd-order", type=int, default=0)
    ap.add_argument("--barbell-max-shots", type=int, default=2000,
                    help="cap per Barbell task (~1 s/shot); low-p points get few errors")
    ap.add_argument("--csv", default=str(OUT / "ler_stats.csv"))
    ap.add_argument("--quick", action="store_true", help="surface d=3, p in {1e-3, 5e-3}, small budget")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.plot_only:
        stats = sinter.read_stats_from_csv_files(args.csv)
        print_table(stats)
        plot(stats)
        return

    codes = args.codes.split(",")
    ds = [int(x) for x in args.d.split(",")]
    ps = [float(x) for x in args.p.split(",")] if args.p else None
    if args.quick:
        codes, ds, ps = ["surface"], [3], [1e-3, 5e-3]
        args.max_shots, args.max_errors = 20_000, 50
        args.csv = str(OUT / "ler_quick.csv")

    tasks = []
    if "surface" in codes:
        tasks += list(surface_tasks(ds, ps or P_SURFACE))
    if "barbell" in codes:
        tasks += list(barbell_tasks(ps or P_BARBELL, args.barbell_max_shots))
    print(f"{len(tasks)} tasks, decoder = BP-OSD (osd_order={args.osd_order}), results -> {args.csv}")

    stats = sinter.collect(
        num_workers=args.workers,
        tasks=tasks,
        decoders=["bposd"],
        custom_decoders={"bposd": SinterDecoder_BPOSD(max_bp_iters=BP_ITERS, osd_order=args.osd_order)},
        max_shots=args.max_shots,
        max_errors=args.max_errors,
        save_resume_filepath=args.csv,
        print_progress=True,
    )
    print_table(stats)
    plot(stats)


if __name__ == "__main__":     # required: sinter starts worker processes
    main()
