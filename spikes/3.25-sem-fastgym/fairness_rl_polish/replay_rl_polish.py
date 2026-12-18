#!/usr/bin/env python3
"""Pure-stdlib replay and SHA-256 tamper check for the RL + PhysicsAFAS polish fairness control.

    /usr/bin/python3 spikes/3.25-sem-fastgym/fairness_rl_polish/replay_rl_polish.py --replay

Standard library only (no numpy, no dataset, no GPU); runs under Python 3.9+ with an empty
environment (``env -i``). It checks the SHA-256 of every file it reads, then recomputes every
table in ``RESULTS.md`` (exact match, OOB, wrong stop, truncated, steps, Manhattan path length,
paired volume-bootstrap intervals) from the per-episode logs and compares them with
``logs/rl_polish_results.json``. It also checks the recorded anchor parity (re-run ``rl_rtb`` vs
committed cells) and live-simulator parity counts; those two were run once by
``eval_rl_polish.py`` and are not re-executed here.

Exit codes: 0 all checks pass; 1 a digest, count or table check failed; 2 bad usage.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import re
import sys
import time
from pathlib import Path

CPU_CAP_S = 30.0

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent

CAPS = (50, 25, 15)
VIDS = tuple("vol_%02d" % i for i in range(1, 41))
BLIND14_VOLS = tuple("vol_%02d" % i for i in range(18, 32))
SPLITS = (("blind14", BLIND14_VOLS), ("full40", VIDS))
N_STARTS = {"blind14": 10206, "full40": 25346}
OC_LETTER = "SWTL"  # 0 success, 1 wrong_stop, 2 truncated, 3 left_area

# Paths relative to this folder.
F_POLISH = "logs/rl_phys_polish_episodes.csv.gz"
F_G4 = "logs/rl_rtb_lminms_episodes.csv.gz"
F_RESULTS = "logs/rl_polish_results.json"
F_CTRL = "controllers_rl.py"
F_EVAL = "eval_rl_polish.py"
F_HEADLINE = "../logs/episodes_headline.csv.gz"
F_PCP_POLISH = "../pcp_fusion/logs/pcp_polish_episodes.csv.gz"
F_PCP_CTRL = "../pcp_fusion/controllers.py"
F_PHYS_CTRL = "../controller.py"

# Digests of the files read, filled in after the single evaluation run (results commit).
# controllers_rl.py and eval_rl_polish.py are byte-identical to the pre-registration commit.
EXPECTED_SHA256 = {
    F_POLISH: "ef5f2fafc1d7a695d7cf77d854028556ee0067a0386428d19ec69f046c685db3",
    F_G4: "70e7170e196577cc1fa7ee65684c4d24bb8d69aa27becb123aae3ac664faa6a7",
    F_RESULTS: "3a5a75617c78e8f30c722a05a2b044377bcffd19cbc35fcb1c395265de3ef6b9",
    F_CTRL: "6ed14c0359b4e533e285c155c88fe3f37f00dd850c95e0a6bed998fbec3bc1e4",
    F_EVAL: "bf8e36e25323a08468dd534a8e4a2fe45e7b8737cf1ed1382f27a7ad71fefca2",
    F_HEADLINE: "d42e601f67860133c9a64b7c38f5e27df56b31bfe09f1ebfafecf8f6f77a737b",
    F_PCP_POLISH: "edb8de94c7d9ed5aa72eec40392984cb03623c13f858499f7d9ab077a85cd091",
    F_PCP_CTRL: "eb610f6d91cf4f7cdb0cd7fab43f260ab06cbb3d7865cd8d68541409a9bddd69",
    F_PHYS_CTRL: "a22885403d8d3891be38d1ee6d80032e2057afd1a7b74ee57ba50f320090a892",
}

METHODS = ("rl_phys_polish", "rl_rtb_lminms", "pcp_phys_polish", "rl_rtb", "phys_default")
COMPARISONS = (
    ("rl_phys_polish", "pcp_phys_polish"),
    ("rl_phys_polish", "rl_rtb"),
    ("rl_rtb_lminms", "rl_rtb"),
)
_CELL = re.compile(r"^([SWTL])(\d+)\.(\d+)\.(\d+)(h?)$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_gz_csv(path: Path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(io.StringIO(fh.read())))


def load_rows(base: Path) -> dict:
    """method -> {(cap, vid, sz, sx, sy): (oc, steps, path_l1, final_l1)}."""
    out = {m: {} for m in METHODS}
    for m, rel in (("rl_phys_polish", F_POLISH), ("rl_rtb_lminms", F_G4), ("pcp_phys_polish", F_PCP_POLISH)):
        for r in _read_gz_csv(base / rel):
            key = (int(r["cap"]), "vol_%02d" % int(r["vol"]), int(r["sz"]), int(r["sx"]), int(r["sy"]))
            out[m][key] = (int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"]))
    for r in _read_gz_csv(base / F_HEADLINE):
        key = (int(r["cap"]), "vol_%02d" % int(r["volume"]), int(r["z"]), int(r["x"]), int(r["y"]))
        for m, col in (("rl_rtb", "rl_rtb"), ("phys_default", "phys:default")):
            g = _CELL.match(r[col])
            if g is None:
                raise ValueError("bad cell %r" % r[col])
            out[m][key] = (OC_LETTER.index(g.group(1)), int(g.group(2)), int(g.group(3)), int(g.group(4)))
    return out


def per_volume(rows: dict) -> dict:
    """method -> cap -> vid -> [n, success, wrong, trunc, oob, sum_steps, sum_path_l1]."""
    pv = {m: {c: {v: [0] * 7 for v in VIDS} for c in CAPS} for m in METHODS}
    for m in METHODS:
        for (cap, vid, _z, _x, _y), (oc, steps, pl1, _fl1) in rows[m].items():
            a = pv[m][cap][vid]
            a[0] += 1
            a[1 + oc] += 1
            a[5] += steps
            a[6] += pl1
    return pv


_RESAMPLES: dict = {}


def bootstrap_diff(a: dict, b: dict, vids, n_boot: int = 10000, seed: int = 0):
    """Paired volume bootstrap, same scheme as ../pcp_fusion/replay_pcp_fusion.py::bootstrap_diff."""
    d = [a[v] - b[v] for v in vids]
    k = len(d)
    mean = sum(d) / k
    key = (k, n_boot, seed)
    if key not in _RESAMPLES:
        rng = random.Random(seed)
        _RESAMPLES[key] = [[rng.randrange(k) for _ in range(k)] for _ in range(n_boot)]
    get = d.__getitem__
    boots = sorted(sum(map(get, idx)) / k for idx in _RESAMPLES[key])
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def verdict(lo: float, hi: float) -> str:
    if lo > 0:
        return "first better"
    if hi < 0:
        return "second better"
    return "spans 0"


def compute_tables(base: Path) -> dict:
    rows = load_rows(base)
    for m in METHODS:
        if len(rows[m]) != 3 * N_STARTS["full40"]:
            raise ValueError("%s has %d episode rows, expected %d" % (m, len(rows[m]), 3 * N_STARTS["full40"]))
    pv = per_volume(rows)
    summary = {}
    for sname, vids in SPLITS:
        summary[sname] = {}
        for m in METHODS:
            summary[sname][m] = {}
            for cap in CAPS:
                t = [sum(pv[m][cap][v][i] for v in vids) for i in range(7)]
                n = t[0]
                if n != N_STARTS[sname]:
                    raise ValueError("%s %s cap %d has n=%d" % (sname, m, cap, n))
                summary[sname][m][str(cap)] = {
                    "n": n, "success": t[1], "wrong_stop": t[2], "truncated": t[3], "left_area": t[4],
                    "sum_steps": t[5], "sum_path_l1": t[6],
                    "exact": round(t[1] / n, 4), "oob_rate": round(t[4] / n, 4),
                    "wrong_rate": round(t[2] / n, 4), "trunc_rate": round(t[3] / n, 4),
                    "mean_steps": round(t[5] / n, 2), "mean_path_l1": round(t[6] / n, 2),
                }
    boot = []
    for sname, vids in SPLITS:
        for a_m, b_m in COMPARISONS:
            for cap in CAPS:
                ra = {v: pv[a_m][cap][v][1] / pv[a_m][cap][v][0] for v in vids}
                rb = {v: pv[b_m][cap][v][1] / pv[b_m][cap][v][0] for v in vids}
                mean, lo, hi = bootstrap_diff(ra, rb, vids)
                better = sum(1 for v in vids if ra[v] > rb[v])
                worse = sum(1 for v in vids if ra[v] < rb[v])
                boot.append({
                    "split": sname, "cap": cap, "a": a_m, "b": b_m,
                    "mean_diff_pts": round(100 * mean, 2), "ci_lo_pts": round(100 * lo, 2),
                    "ci_hi_pts": round(100 * hi, 2), "verdict": verdict(lo, hi),
                    "vols_better": better, "vols_worse": worse, "vols_equal": len(vids) - better - worse,
                })
    return {"summary": summary, "bootstrap": boot}


def _fail(msg: str) -> int:
    print("FAIL: " + msg)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", action="store_true", help="verify digests and recompute every table")
    args = ap.parse_args(argv)
    if not args.replay:
        ap.print_usage()
        return 2
    t0 = time.process_time()

    for rel, want in EXPECTED_SHA256.items():
        p = _THIS_DIR / rel
        if not p.is_file():
            return _fail("missing file " + rel)
        got = sha256_file(p)
        if got != want:
            return _fail("SHA-256 mismatch for %s: got %s" % (rel, got))
    print("SHA-256: %d of %d files match" % (len(EXPECTED_SHA256), len(EXPECTED_SHA256)))

    doc = json.loads((_THIS_DIR / F_RESULTS).read_text(encoding="utf-8"))
    try:
        tables = compute_tables(_THIS_DIR)
    except (ValueError, KeyError) as e:
        return _fail("recompute: %s" % e)
    recomputed = json.loads(json.dumps(tables, sort_keys=True))
    if recomputed["summary"] != doc["summary"]:
        return _fail("summary tables differ from the results JSON")
    if recomputed["bootstrap"] != doc["bootstrap"]:
        return _fail("bootstrap intervals differ from the results JSON")
    print("Tables: %d methods x 2 splits x 3 caps and %d bootstrap rows recomputed, all equal"
          % (len(METHODS), len(recomputed["bootstrap"])))

    anc = doc["anchor_rl_rtb"]
    if anc["checked"] != 3 * N_STARTS["full40"] or anc["diffs"] != 0:
        return _fail("anchor rl_rtb parity: %d diffs of %d" % (anc["diffs"], anc["checked"]))
    live = doc["live_parity"]
    if live["episodes"] != 432 or live["mismatches"] != 0:
        return _fail("live parity: %d mismatches of %d" % (live["mismatches"], live["episodes"]))
    print("Recorded anchor parity 0 of %d diffs; recorded live parity 0 of %d mismatches"
          % (anc["checked"], live["episodes"]))

    cpu = time.process_time() - t0
    if cpu > CPU_CAP_S:
        return _fail("CPU %.1f s over the %.0f s cap" % (cpu, CPU_CAP_S))
    print("PASS (%.2f s CPU)" % cpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
