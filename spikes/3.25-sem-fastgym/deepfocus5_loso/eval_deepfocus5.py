#!/usr/bin/env python3
"""Closed-loop evaluation of the purpose-trained 7-fold 5-crop DeepFocus baseline (DeepFocus5).

    SEMFG_REPO=<upstream clone with data/, cache/> python eval_deepfocus5.py [--workers 10] [--smoke]

Inputs: the 7 held-out fold prediction files ``raw/pred_deepfocus5_<session>.csv`` (5-crop
consensus outputs of the network trained on the other 6 sessions, for every open-world point of
the held-out session's volumes). Each volume's predictor is read ONLY from the file of its own
session's fold; a query with no entry raises ``KeyError`` (fail loud).

Closed loop, upstream ``baselines/deepfocus_style.py::closed_loop`` on the benchmark's own episode
rules (table-driven ``FastSim``; start frame = step 1, every acquisition costs 1 step):
acquire the DeepFocus pair (p - 1z, p + 1z), jump by the rounded prediction (upstream rounds and
does not clip, so no clip here), repeat. Arms (all fixed before the run, no tuning):

- ``df5:3:plain``  upstream-faithful: ``MAX_ITER = 3``, stop at the last answer;
- ``df5:3:rtb``    same + return-to-best (highest ``lmin_ms`` score among acquired frames);
- ``df5:all:plain`` / ``df5:all:rtb`` iterate until the prediction rounds to no move;
- ``df5:all:polish`` equal-footing control: the DeepFocus loop until it predicts no move (1-step
  reserve) hands off to the same PhysicsAFAS polish as ``../fairness_rl_polish`` and
  ``../pcp_fusion`` (``PhysicsAFASController(max_excursion=6)`` seeded with every acquired frame);
- ``df5:3:polish``  same, after the upstream 3-iteration loop. Added after a 1-volume smoke run on
  vol_25 (a Blind-14 volume) showed the until-no-move loop rarely predicts no move and spends the
  budget before the hand-off; both polish arms were fixed before the 40-volume run.

Anchor: the committed ``cnniter:p2:3:plain`` row is re-run through this harness and must match
``../logs/pervolume_all_configs.csv.gz`` per volume and cap.

Writes ``logs/deepfocus5_episodes.csv.gz`` (one cell per arm: outcome, steps, path L1, final L1,
``h`` if the harness had to stop) and ``logs/deepfocus5_run.json``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_PARENT_DIR))

CAPS = (50, 25, 15)
VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41))
SESSIONS = ("2026-03-29", "2026-04-03", "2026-08-24", "2026-08-27", "2026-10-08", "2026-10-29", "2026-10-31")
DZS = (-1, 1)  # upstream _sources(arm="pair"): (z - 1, x, y), (z + 1, x, y)
NO_CLIP = 10**6  # upstream rounds and does not clip
ARMS = ("df5:3:plain", "df5:3:rtb", "df5:all:plain", "df5:all:rtb", "df5:3:polish", "df5:all:polish")
ANCHOR = "cnniter:p2:3:plain"
PHYS_MAX_EXCURSION = 6  # same Stage-2 settings as ../fairness_rl_polish/controllers_rl.py
MIN_POLISH_REM = 1
OUTCODE = {"success": "S", "wrong_stop": "W", "truncated": "T", "left_area": "L"}


def load_fold_predictions(raw: Path, meta: dict[str, str]) -> dict[str, dict]:
    """vid -> {(z, x, y): (dz, dx, dy)}, each volume from its own session's held-out fold only."""
    out: dict[str, dict] = {}
    for s in SESSIONS:
        with (raw / f"pred_deepfocus5_{s}.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                v = r["volume_id"]
                if meta[v] != s:
                    raise AssertionError(f"leakage: {v} (session {meta[v]}) in fold file {s}")
                out.setdefault(v, {})[(int(r["z"]), int(r["x"]), int(r["y"]))] = (
                    float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"]))
    if sorted(out) != list(VIDS):
        raise AssertionError("fold files do not cover the 40 volumes")
    return out


def make_predictor(table: dict):
    import fastsim as fs

    def _pred(frames, sim):
        tab, i = fs._resolve(frames[0])
        o = tab.offsets[i]
        p_abs = (o[0] - DZS[0], o[1], o[2])
        return table[p_abs]  # KeyError = query with no held-out prediction: fail loud

    return _pred


def make_df5_polish(predictor, max_iter: int | None):
    """DeepFocus loop (``max_iter`` rounds, None = until no move; a round starts only if the budget pays its missing frames, the
    jump and a 1-step reserve) -> the same PhysicsAFAS polish as the RL / PCP-C3 polish controls."""
    import numpy as np

    import controller as ctl

    def _run(sim) -> None:
        prior = {tuple(int(v) for v in sim.rel_pos): ctl.compute_physics_metrics(sim.image)}
        answer = tuple(int(v) for v in sim.rel_pos)

        imgs: dict = {answer: sim.image}
        it = 0
        while max_iter is None or it < max_iter:
            need = sum((answer[0] + d, answer[1], answer[2]) not in imgs for d in DZS) + 1 + MIN_POLISH_REM
            if sim.steps_remaining < need:
                break
            frames = []
            for d in DZS:
                q = (answer[0] + d, answer[1], answer[2])
                if q not in imgs:
                    img, done, _ = sim.move_to(*q)
                    if done:
                        return
                    imgs[q] = img
                    prior.setdefault(q, ctl.compute_physics_metrics(img))
                frames.append(imgs[q])
            j = [int(np.clip(round(float(v)), -NO_CLIP, NO_CLIP)) for v in predictor(frames, sim)]
            it += 1
            if not any(j):
                break
            answer = (answer[0] + j[0], answer[1] + j[1], answer[2] + j[2])
            if sim.rel_pos != answer:  # as make_cnn_iter: a jump onto the current point costs no acquisition
                img, done, _ = sim.move_to(*answer)
                if done:
                    return
                imgs[answer] = img
                prior.setdefault(answer, ctl.compute_physics_metrics(img))
        if not sim.done and sim.rel_pos != answer and sim.steps_remaining >= 1:
            img, done, _ = sim.move_to(*answer)
            if done:
                return
        if not sim.done:
            ctl.PhysicsAFASController(max_excursion=PHYS_MAX_EXCURSION)(sim, prior=prior)
        if not sim.done:
            sim.stop()

    return _run


def _worker(task):
    vid, preds = task
    import experiments as ex
    import fastsim as fs
    import sota_baselines as sb

    tab = ex.tables()[vid]
    pred = make_predictor(preds)
    cells: dict[str, list[str]] = {a: [] for a in ARMS}
    anchor: dict[int, list[int]] = {}
    for cap in CAPS:
        fns = {
            "df5:3:plain": sb.make_cnn_iter(DZS, pred, 3, False, ex._score, clip=NO_CLIP),
            "df5:3:rtb": sb.make_cnn_iter(DZS, pred, 3, True, ex._score, clip=NO_CLIP),
            "df5:all:plain": sb.make_cnn_iter(DZS, pred, None, False, ex._score, clip=NO_CLIP),
            "df5:all:rtb": sb.make_cnn_iter(DZS, pred, None, True, ex._score, clip=NO_CLIP),
            "df5:3:polish": make_df5_polish(pred, 3),
            "df5:all:polish": make_df5_polish(pred, None),
        }
        anc_fn = ex.build_method(ANCHOR, cap, tab)
        cnt = [0, 0, 0, 0, 0, 0]  # n, S, W, T, L, sum_steps
        for st in tab.lattice_starts():
            for arm, fn in fns.items():
                sim = fs.FastSim(tab, cap)
                sim.reset(st)
                fn(sim)
                h = ""
                if not sim.done:
                    sim.stop()
                    h = "h"
                r = sim.result_row()
                if not 1 <= r["steps"] <= cap:
                    raise AssertionError(f"step accounting {r['steps']} > {cap} on {vid} {arm} {st}")
                cells[arm].append(f"{OUTCODE[r['outcome']]}{r['steps']}.{r['path_l1']}.{r['final_l1']}{h}")
            sim = fs.FastSim(tab, cap)
            sim.reset(st)
            anc_fn(sim)
            if not sim.done:
                sim.stop()
            r = sim.result_row()
            cnt[0] += 1
            cnt[1 + "SWTL".index(OUTCODE[r["outcome"]])] += 1
            cnt[5] += r["steps"]
        anchor[cap] = cnt
    return vid, [(cap, st) for cap in CAPS for st in tab.lattice_starts()], cells, anchor


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="1 volume, print counts only, write nothing")
    args = ap.parse_args()
    t0 = time.time()
    with (_PARENT_DIR / "logs" / "volumes_meta.csv").open(encoding="utf-8") as fh:
        meta = {r["volume_id"]: r["acquired_date"] for r in csv.DictReader(fh)}
    preds = load_fold_predictions(_THIS_DIR / "raw", meta)
    vids = ("vol_25",) if args.smoke else VIDS

    import experiments as ex  # noqa: F401  (fails here, not in a worker, if SEMFG_REPO is wrong)

    results = {}
    order = sorted(vids, key=lambda v: -(v in ("vol_14", "vol_15")))
    with ProcessPoolExecutor(max_workers=min(args.workers, len(vids))) as pool:
        for vid, keys, cells, anchor in pool.map(_worker, [(v, preds[v]) for v in order]):
            results[vid] = (keys, cells, anchor)
            print(f"[{time.time() - t0:7.1f}s] {vid} done", flush=True)

    # Anchor: committed cnniter:p2:3:plain per-volume counts
    ref = {}
    with gzip.open(_PARENT_DIR / "logs" / "pervolume_all_configs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == ANCHOR:
                ref[(r["volume"], int(r["cap"]))] = [int(r[k]) for k in
                                                     ("n", "success", "wrong_stop", "truncated", "left_area", "sum_steps")]
    anc_cells = anc_diff = 0
    for v in vids:
        for cap, got in results[v][2].items():
            anc_cells += 1
            anc_diff += got != ref[(v, cap)]
    print(f"Anchor {ANCHOR}: {anc_diff} of {anc_cells} volume x cap count rows differ", flush=True)

    summary = {}
    for arm in ARMS:
        for cap in CAPS:
            n = s = 0
            for v in vids:
                for (c, _), cell in zip(results[v][0], results[v][1][arm]):
                    if c == cap:
                        n += 1
                        s += cell[0] == "S"
            summary[f"{arm}@{cap}"] = [s, n]
            print(f"  {arm:14s} cap {cap}: {s} / {n}", flush=True)
    if args.smoke:
        return 0 if anc_diff == 0 else 1
    if anc_diff:
        raise SystemExit("anchor mismatch: harness does not reproduce the committed cnniter row")

    rows = []
    for v in VIDS:
        keys, cells, _ = results[v]
        for k, (cap, st) in enumerate(keys):
            rows.append([cap, v[4:], st[0], st[1], st[2], *(cells[a][k] for a in ARMS)])
    rows.sort(key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))
    logs = _THIS_DIR / "logs"
    logs.mkdir(exist_ok=True)
    _write_gz_csv(logs / "deepfocus5_episodes.csv.gz", ["cap", "volume", "z", "x", "y", *ARMS], rows)
    run = {
        "arms": list(ARMS),
        "dzs": list(DZS),
        "clip": "none (upstream rounds only)",
        "anchor": {"method": ANCHOR, "rows_checked": anc_cells, "rows_differing": anc_diff},
        "episodes_per_arm": len(rows),
        "wall_s": round(time.time() - t0, 1),
    }
    (logs / "deepfocus5_run.json").write_text(json.dumps(run, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(run), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
