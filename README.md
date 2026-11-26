# PQC 2026 Project 4: Superdense trick for non-self-dual codes

Memory-experiment circuits for the rotated surface code and the [[242,16,8]] Barbell code,
each with and without the superdense trick, plus BP-OSD benchmarks.

The write-up for Tasks A, B and C is in [`report/report.pdf`](report/report.pdf).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Layout

| Path | What it is |
|---|---|
| `codes/gf2.py` | GF(2) rank, nullspace, CSS logical operators |
| `codes/css.py` | `CSSCode`: Hx, Hz, commutation check, k, logicals |
| `codes/surface.py` | surface code layout, CNOT order, X/Z pairing |
| `codes/barbell.py` | Barbell layout, support split, layer order, frame sets |
| `circuits/builder.py` | noise model, measurement tracker, layer helpers |
| `circuits/validate.py` | checks: noiseless zeros, determinism, counts, distance |
| `circuits/surface_circ.py` | surface baseline and superdense rounds, detectors |
| `circuits/barbell_circ.py` | Barbell superdense and baseline (a) rounds, detectors with frame |
| `scripts/make_circuits.py` | builds all circuits into `out/` and prints the validation table |
| `scripts/draw.py` | timeline and detector-slice SVGs |
| `scripts/run_ler.py` | Task C: LER sweep with sinter + BP-OSD, tables and plots |
| `tests/` | unit tests |

## Reproduce

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m scripts.make_circuits        # Task B: circuits + validation
.venv/bin/python -m scripts.run_ler --quick      # Task C: small test run
.venv/bin/python -m scripts.run_ler              # Task C: full sweep (slow, resumable)
```

Outputs (circuits, CSV, plots) go to `out/`, which is not tracked in git.

## Conventions

- Measurement keys: `("X", i, r)`, `("Z", j, r)`, `("data", q)`. Detectors are built from keys, never from hand-counted `rec[-k]`.
- `order[t]` / list index = CX layer; `None` = idle slot.
- Every layer ends with `TICK` and applies idle noise (`NoiseModel(idle=True)`).
