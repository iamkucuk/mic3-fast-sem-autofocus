#!/usr/bin/env python3
"""Select which arm serves each step cap, on Train-26 only (standard library only).

Arms (both already evaluated on every start in committed parent logs):
  - ``polish``:  PCP-C3 -> PhysicsAFAS polish, 0 neural weights
                 (``../pcp_fusion/logs/pcp_polish_episodes.csv.gz``, outcome column ``oc``)
  - ``system1``: System-1 typed head, commit b2a1ae4
                 (``../logs/jev_episodes.csv.gz``, outcome column ``oc``)

Rule (fixed in this docstring before the counts were read by this script): for each
cap in (15, 25, 50), serve the arm with more exact-optimum successes on the 26
Train-26 volumes (vol_01..17, vol_32..40). Rows of Blind-14 volumes (vol_18..31) are
dropped while reading, before any count is formed.

The script also reports how stable each per-cap choice is: the margin in episodes,
and whether it flips when any single Train-26 volume is left out.

Usage: python3 select_switch_train26.py [--out logs/train26_switch_selection.json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
CAPS = (15, 25, 50)
BLIND14 = frozenset(range(18, 32))
TRAIN26 = tuple(v for v in range(1, 41) if v not in BLIND14)
ARMS = {
    "polish": _SPIKE_DIR / "pcp_fusion" / "logs" / "pcp_polish_episodes.csv.gz",
    "system1": _SPIKE_DIR / "logs" / "jev_episodes.csv.gz",
}


def train26_success_by_volume(path: Path) -> dict[tuple[int, int], list[int]]:
    """(cap, vol) -> [successes, episodes], Train-26 rows only."""
    out: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    with gzip.open(path, "rt", newline="") as fh:
        rd = csv.reader(fh)
        hdr = next(rd)
        i_cap, i_vol, i_oc = hdr.index("cap"), hdr.index("vol"), hdr.index("oc")
        for row in rd:
            vol = int(row[i_vol])
            if vol in BLIND14:
                continue
            c = out[(int(row[i_cap]), vol)]
            c[0] += row[i_oc] == "0"
            c[1] += 1
    return dict(out)


def select(per_vol: dict[str, dict[tuple[int, int], list[int]]], vols: tuple[int, ...]) -> dict[int, dict]:
    res = {}
    for cap in CAPS:
        s = {a: sum(per_vol[a][(cap, v)][0] for v in vols) for a in ARMS}
        n = {a: sum(per_vol[a][(cap, v)][1] for v in vols) for a in ARMS}
        assert n["polish"] == n["system1"], (cap, n)
        if s["polish"] == s["system1"]:
            raise RuntimeError(f"tie at cap {cap}; the rule has no tie-break")
        res[cap] = {
            "arm": "polish" if s["polish"] > s["system1"] else "system1",
            "success": s,
            "episodes": n["polish"],
            "margin_episodes": abs(s["polish"] - s["system1"]),
        }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=_THIS_DIR / "logs" / "train26_switch_selection.json")
    args = ap.parse_args()

    per_vol = {a: train26_success_by_volume(p) for a, p in ARMS.items()}
    for a in ARMS:
        assert not any(v in BLIND14 for (_c, v) in per_vol[a]), "Blind-14 row leaked into selection"
        assert sorted({v for (_c, v) in per_vol[a]}) == list(TRAIN26)

    main_sel = select(per_vol, TRAIN26)
    lovo = {}
    for drop in TRAIN26:
        sel = select(per_vol, tuple(v for v in TRAIN26 if v != drop))
        flips = {cap: sel[cap]["arm"] for cap in CAPS if sel[cap]["arm"] != main_sel[cap]["arm"]}
        if flips:
            lovo[f"vol_{drop:02d}"] = {
                "flipped_caps": flips,
                "success_without": {cap: sel[cap]["success"] for cap in flips},
            }
    out = {
        "split": "train26_only",
        "blind14_rows_read": 0,
        "rule": "per cap, serve the arm with more Train-26 exact-optimum successes",
        "arms": {a: str(p.relative_to(_SPIKE_DIR)) for a, p in ARMS.items()},
        "selection": {str(c): main_sel[c] for c in CAPS},
        "leave_one_volume_out_flips": lovo,
        "threshold_note": (
            "Train-26 contains caps 25 and 50 only, so any total-budget cut in 26..50 "
            "realises this selection; the controller reuses System-1's existing "
            "total_budget >= 38 boundary. The cut value is a convention, not data-selected."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for c in CAPS:
        m = main_sel[c]
        print(f"cap {c}: {m['arm']:8s} polish {m['success']['polish']}/{m['episodes']} "
              f"system1 {m['success']['system1']}/{m['episodes']} margin {m['margin_episodes']}")
    print("LOVO flips:", json.dumps(lovo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
