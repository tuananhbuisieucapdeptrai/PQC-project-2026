
from __future__ import annotations

import sys
from pathlib import Path

import stim


def main(path: str) -> None:
    p = Path(path)
    circ = stim.Circuit.from_file(p)
    (p.parent / f"{p.stem}_timeline.svg").write_text(str(circ.diagram("timeline-svg")))
    ticks = range(0, min(circ.num_ticks, 14))
    (p.parent / f"{p.stem}_detslice.svg").write_text(
        str(circ.diagram("detslice-with-ops-svg", tick=ticks))
    )
    print("wrote diagrams next to", p)


if __name__ == "__main__":
    main(sys.argv[1])
