#!/usr/bin/env python3
"""Single pre-registered run of the RL + PhysicsAFAS polish fairness control (see PREREG.md).

    python3 eval_rl_polish.py --semfg-repo <upstream clone with data/, cache/, pretrained/> [--smoke]

1. Table-driven ``FastSim`` over all 40 volumes x all 25,346 lattice starts x caps 50/25/15 for
   ``rl_phys_polish``, ``rl_rtb_lminms`` (G4) and the anchor ``rl_rtb`` (must reproduce all 76,038
   committed cells of ``../logs/episodes_headline.csv.gz``).
2. Live un-memoized ``SEMSimulator`` parity on raw micrographs (real RL features, real PhysicsAFAS
   metrics): 18 volumes x 4 starts x 3 caps x 2 new arms = 432 episodes, 0 mismatches required.
3. Writes the two episode logs and ``logs/rl_polish_results.json``; tables come from
   ``replay_rl_polish.compute_tables`` on the written logs.

``--smoke`` checks mechanics on 1 volume (+2 live starts) and prints pass/fail only, no rates.
CPU only; one BLAS/OpenMP thread per worker.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_PARENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import replay_rl_polish as rp  # noqa: E402

CAPS = (50, 25, 15)
VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41))
BLIND14_VOLS = tuple(f"vol_{i:02d}" for i in range(18, 32))
LIVE_VOLS = list(BLIND14_VOLS) + ["vol_01", "vol_12", "vol_16", "vol_39"]
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
OUTCODE = {"success": "S", "wrong_stop": "W", "truncated": "T", "left_area": "L"}
EP_HEADER = ["cap", "vol", "sz", "sx", "sy", "oc", "steps", "s1_steps", "path_l1", "final_l1", "fz", "fx", "fy", "reason"]
NEW_ARMS = ("rl_phys_polish", "rl_rtb_lminms")


def _setup_paths(repo: str) -> None:
    os.environ["SEMFG_REPO"] = repo
    for p in (str(_THIS_DIR), str(_PARENT_DIR), repo, str(Path(repo) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _fast_worker(task: tuple) -> dict[str, Any]:
    vid, repo = task
    _setup_paths(repo)
    import controllers_rl as crl
    import experiments as ex
    import fastsim as fs
    from afas_rl_v2 import ObservationBuilder

    tab = ex.tables()[vid]  # installs the cached-feature patches (lmin_ms "ms" score mode)
    pol = ex.policy()
    polish = crl.RLPhysicsPolishController(pol, ObservationBuilder)
    vi = int(vid[4:])
    rows: dict[str, list] = {a: [] for a in NEW_ARMS}
    anchor: dict[str, str] = {}
    t0 = time.time()
    for cap in CAPS:
        for st in tab.lattice_starts():
            # anchor: committed rl_rtb, harness as experiments._episodes_worker
            sim = fs.FastSim(tab, cap)
            sim.reset(st)
            ex.rl_rtb(sim)
            h = ""
            if not sim.done:
                sim.stop()
                h = "h"
            r = sim.result_row()
            anchor[f"{cap}:{st[0]},{st[1]},{st[2]}"] = f"{OUTCODE[r['outcome']]}{r['steps']}.{r['path_l1']}.{r['final_l1']}{h}"

            for arm in NEW_ARMS:
                sim = fs.FastSim(tab, cap)
                sim.reset(st)
                info = polish.run(sim) if arm == "rl_phys_polish" else crl.rl_rtb_lminms(sim, pol, ObservationBuilder)
                if not sim.done:
                    raise AssertionError(f"{arm} left the episode open on {vid} cap={cap} st={st}")
                r = sim.result_row()
                if not 1 <= r["steps"] <= cap:
                    raise AssertionError(f"step accounting {r['steps']} > {cap} on {vid} st={st}")
                fz, fx, fy = (int(v) for v in r["final"])
                rows[arm].append([cap, vi, st[0], st[1], st[2], OUT_MAP[r["outcome"]], int(r["steps"]),
                                  int(info["s1_steps"]), int(r["path_l1"]), int(r["final_l1"]), fz, fx, fy,
                                  info["handoff_reason"]])
    return {"volume": vid, "rows": rows, "anchor": anchor, "wall_s": round(time.time() - t0, 1)}


def _live_worker(task: tuple) -> dict[str, Any]:
    vid, repo, expected, n_starts = task
    _setup_paths(repo)
    import cv2

    cv2.setNumThreads(1)
    import numpy as np

    import controllers_rl as crl
    from afas_rl_v2 import ObservationBuilder, RLPolicy
    from sem_fastgym import SEMSimulator
    from sem_fastgym.benchmark import _sample_starts

    data = Path(repo) / "data" / "sem_fastgym_v1"
    pol = RLPolicy(str(Path(repo) / "pretrained" / "plain47_64_64_32"))
    polish = crl.RLPhysicsPolishController(pol, ObservationBuilder)
    vi = int(vid[4:])
    sim0 = SEMSimulator(data, volume_ids=[vid], max_steps=50, open_world_margin=2)
    chosen = _sample_starts(sim0.start_offsets(vid), n_starts, np.random.default_rng(13 + vi))
    out = {"episodes": 0, "mismatches": 0, "samples": [], "cpu_s": 0.0, "acquisitions": 0}
    for cap in CAPS:
        sim = SEMSimulator(data, volume_ids=[vid], max_steps=cap, open_world_margin=2)
        for st in chosen:
            st = tuple(int(v) for v in st)
            key = f"{cap}:{st[0]},{st[1]},{st[2]}"
            for arm in NEW_ARMS:
                sim.reset(volume_id=vid, start=st)
                t = time.process_time()
                info = polish.run(sim) if arm == "rl_phys_polish" else crl.rl_rtb_lminms(sim, pol, ObservationBuilder)
                out["cpu_s"] += time.process_time() - t
                res = sim.stop()
                got = [OUT_MAP[str(res.outcome)], int(res.steps), [int(v) for v in res.final_offset], int(info["s1_steps"])]
                out["episodes"] += 1
                out["acquisitions"] += int(res.steps)
                if got != expected[arm][key]:
                    out["mismatches"] += 1
                    if len(out["samples"]) < 5:
                        out["samples"].append({"arm": arm, "vol": vid, "key": key, "got": got, "expected": expected[arm][key]})
    return {"volume": vid, **out}


def _write_gz_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    # mtime=0 keeps the gzip bytes (and SHA-256) a function of the content only
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-repo", required=True, help="upstream clone at the pinned commit, with data/, cache/, pretrained/")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--live-starts-per-vol", type=int, default=4)
    ap.add_argument("--prereg-commit", default="", help="hash of the pre-registration commit")
    ap.add_argument("--smoke", action="store_true", help="mechanics check on 1 volume; prints pass/fail only")
    args = ap.parse_args()
    repo = str(Path(args.semfg_repo).resolve())
    _setup_paths(repo)
    t0 = time.time()

    vids = ("vol_01",) if args.smoke else VIDS
    live_vols = ["vol_01"] if args.smoke else LIVE_VOLS
    n_live = 2 if args.smoke else args.live_starts_per_vol

    by_vol: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(vids))) as pool:
        for r in pool.map(_fast_worker, [(v, repo) for v in sorted(vids, key=lambda v: -(v in ("vol_14", "vol_15")))]):
            by_vol[r["volume"]] = r
            print(f"[{time.time() - t0:6.1f}s] FastSim {r['volume']} done ({r['wall_s']} s)", flush=True)

    # Anchor: re-run rl_rtb vs committed cells
    cell_re = re.compile(r"^[SWTL]\d+\.\d+\.\d+h?$")
    ref: dict[tuple[str, str], str] = {}
    with gzip.open(_PARENT_DIR / "logs" / "episodes_headline.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            ref[(f"vol_{r['volume']}", f"{r['cap']}:{r['z']},{r['x']},{r['y']}")] = r["rl_rtb"]
    checked = diffs = 0
    for v in vids:
        for k, cell in by_vol[v]["anchor"].items():
            assert cell_re.match(cell), cell
            checked += 1
            diffs += cell != ref[(v, k)]
    print(f"[{time.time() - t0:6.1f}s] Anchor rl_rtb: {diffs} diffs of {checked} committed cells", flush=True)

    rows = {a: sorted((row for v in vids for row in by_vol[v]["rows"][a]), key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))
            for a in NEW_ARMS}
    expected = {v: {a: {} for a in NEW_ARMS} for v in live_vols}
    for a in NEW_ARMS:
        for row in rows[a]:
            v = f"vol_{row[1]:02d}"
            if v in expected:
                expected[v][a][f"{row[0]}:{row[2]},{row[3]},{row[4]}"] = [row[5], row[6], [row[10], row[11], row[12]], row[7]]

    live = {"episodes": 0, "mismatches": 0, "samples": [], "cpu_s": 0.0, "acquisitions": 0}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(live_vols))) as pool:
        for lr in pool.map(_live_worker, [(v, repo, expected[v], n_live) for v in live_vols]):
            for k in ("episodes", "mismatches", "cpu_s", "acquisitions"):
                live[k] += lr[k]
            live["samples"].extend(lr["samples"])
            print(f"[{time.time() - t0:6.1f}s] Live {lr['volume']}: {lr['mismatches']} mismatches of {lr['episodes']}", flush=True)
    print(f"[{time.time() - t0:6.1f}s] Live parity: {live['mismatches']} mismatches of {live['episodes']}", flush=True)

    if args.smoke:
        ok = diffs == 0 and live["mismatches"] == 0 and checked == 3 * 343 and live["episodes"] == 12
        print("SMOKE " + ("PASS" if ok else "FAIL") + " (mechanics only; no rates printed)")
        return 0 if ok else 1

    if checked != 76038 or diffs != 0:
        raise SystemExit(f"Anchor check failed ({diffs} diffs of {checked}); run is void per PREREG.md")

    out_dir = _THIS_DIR / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_gz_csv(out_dir / "rl_phys_polish_episodes.csv.gz", EP_HEADER, rows["rl_phys_polish"])
    _write_gz_csv(out_dir / "rl_rtb_lminms_episodes.csv.gz", EP_HEADER, rows["rl_rtb_lminms"])

    tables = rp.compute_tables(_THIS_DIR)
    reasons = {a: {str(c): dict(sorted(Counter(r[13] for r in rows[a] if r[0] == c).items())) for c in CAPS} for a in NEW_ARMS}
    doc = {
        "meta": {
            "protocol": "PREREG.md (single pre-registered run)",
            "prereg_commit": args.prereg_commit,
            "simulator": "FastSim (table-driven), upstream pinned commit 95d5048",
            "rl_bundle": "plain47_64_64_32 (deploy_meta model id plain47_64_64_32_all40)",
            "stage2": "controller.PhysicsAFASController(max_excursion=6)(sim, prior=prior); hand-off steps_remaining<=1 or RL STOP",
            "blind14_note": "RL policy trained on all 40 volumes and PhysicsAFAS designed viewing all 40: Blind-14 is not held out for this control",
            "wall_s": round(time.time() - t0, 1),
        },
        "anchor_rl_rtb": {"checked": checked, "diffs": diffs},
        "live_parity": {
            "volumes": live_vols, "starts_per_volume": n_live, "caps": list(CAPS), "arms": list(NEW_ARMS),
            "episodes": live["episodes"], "mismatches": live["mismatches"], "mismatch_samples": live["samples"],
            "ms_per_acquisition_cpu": round(1e3 * live["cpu_s"] / max(live["acquisitions"], 1), 2),
        },
        "handoff_reasons": reasons,
        "summary": tables["summary"],
        "bootstrap": tables["bootstrap"],
        "sha256": {rel: rp.sha256_file(_THIS_DIR / rel) for rel in rp.EXPECTED_SHA256 if rel != rp.F_RESULTS},
    }
    (out_dir / "rl_polish_results.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for sname in ("blind14", "full40"):
        print(f"\n=== {sname} ===")
        for m in rp.METHODS:
            cells = []
            for c in CAPS:
                s = tables["summary"][sname][m][str(c)]
                cells.append(f"c{c} {s['exact']:.4f} ({s['success']}/{s['n']}) oob {s['oob_rate']:.4f} "
                             f"steps {s['mean_steps']:.2f} path {s['sum_path_l1']}")
            print(f"  {m:16s} | " + " | ".join(cells))
    for b in tables["bootstrap"]:
        print(f"  {b['split']:7s} c{b['cap']} {b['a']} - {b['b']}: {b['mean_diff_pts']:+.2f} "
              f"({b['ci_lo_pts']:+.2f} to {b['ci_hi_pts']:+.2f}) {b['verdict']}")
    print(f"\nDone in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
