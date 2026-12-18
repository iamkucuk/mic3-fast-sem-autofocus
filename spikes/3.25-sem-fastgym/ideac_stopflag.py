#!/usr/bin/env python3
"""Stop-confidence flag counts for the candidates of the unified leave-session-out pool.

The committed ``logs/stopflag_pervolume.csv.gz`` covers only the 18 candidates of ``66c8736``.
The unified pool (replay.py section 14) can also pick the bounded-jump candidates of ``979b1fe``
(``...:clip2/3/4``) and the Idea C candidates of ``028c3f8`` (``ideac:*``). This script writes
``logs/stopflag_v35clip.csv.gz`` and ``logs/stopflag_ideac.csv.gz`` with the same columns:

    python3 ideac_stopflag.py v35   --repo <SEM-FASTGym checkout with runs/episodes>
    python3 ideac_stopflag.py ideac --repo <checkout> --work <scratch dir> [--workers N]

``v35``   reads the per-episode flags that ``experiments.py`` already stored for the clipped
          candidates (``runs/episodes/*clip*.npz``) and counts them exactly as ``export_w3`` does.
``ideac`` re-runs the 21 Idea C -> PhysicsAFAS candidates on the table simulator. The original
          embedding cache and float32 pair heads were not kept, so it rebuilds them from the
          committed FP16 ONNX bundle (``bundle_ideac/``): render every open-world frame, encode it
          at 4 rotations with the held-out session's encoder, and use the FP16 pair-head weights.
          It then compares every (candidate, cap, volume) count with the committed
          ``logs/pervolume_ideac.csv.gz`` and writes the differences next to the flags
          (``logs/stopflag_ideac_check.json``). Nothing is silently replaced.

Flag signals use only frames the episode paid for:
- ``peak_unverified``: the stop point lacks 6 acquired axis neighbours with a lower lmin_ms score
  (or the episode left the area); identical to ``experiments.episode_flags``.
- ``model_l1``: L1 distance from the stop point to the target of the last model prediction made in
  the episode. For CNN candidates that is the last CNN jump target (clipped as the controller
  clipped it). For Idea C candidates it is the last posterior estimate the controller read
  (``IdeaCVoter.estimate``, including the restart's local 3-frame estimate), rounded to the lattice
  and compared in start-relative coordinates. The ``zprst`` restart computes its estimate without
  ``IdeaCVoter.estimate``, so for that candidate the signal is the last estimate before the restart.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

_THIS = Path(__file__).resolve().parent
LOGS = _THIS / "logs"
CAPS = (50, 25, 15)
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]
RULES = ["r1"] + [f"r2g{g}" for g in (2, 3, 4)] + [f"r3g{g}" for g in (2, 3, 4)]
HEADER = ["method", "cap", "volume", "n", "fail", "far_fail", "cnn_signal"] + \
    [f"{r}_{c}" for r in RULES for c in ("flag", "flag_fail", "flag_far")]
CROP = 320


def flag_cells(outcome_fail, final_l1, unver, model_l1) -> list[int]:
    """Same counting as experiments.export_w3 (numpy arrays of one volume)."""
    fail = outcome_fail
    far = final_l1 >= 2
    r1 = unver == 1
    r2 = [model_l1 >= g for g in (2, 3, 4)]
    cells = [len(fail), int(fail.sum()), int(far.sum()), int((model_l1 >= 0).sum())]
    for fl in [r1] + r2 + [r1 | x for x in r2]:
        cells += [int(fl.sum()), int((fl & fail).sum()), int((fl & far).sum())]
    return cells


# --------------------------------------------------------------------------- #
# V3.5 clipped candidates: counts from the stored episode flags
# --------------------------------------------------------------------------- #

def v35_rows(repo: Path) -> list[list]:
    import numpy as np

    sys.path.insert(0, str(_THIS))
    from replay import CLIPPED_

    epi = repo / "runs" / "episodes"
    committed = {}
    with gzip.open(LOGS / "pervolume_all_configs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            committed[(r["method"], int(r["cap"]), r["volume"])] = int(r["success"])
    out, mism = [], 0
    for spec in CLIPPED_:
        for cap in CAPS:
            d = np.load(epi / f"{spec.replace(':', '__')}__cap{cap}.npz")
            if "flags" not in d.files:
                raise RuntimeError(f"{spec}@{cap}: episode file has no stop flags")
            rows, vol, fl = d["rows"], d["vol"], d["flags"]
            for vi, vid in enumerate(VIDS):
                sel = vol == vi
                r, g = rows[sel], fl[sel]
                cells = flag_cells(r[:, 3] != 0, r[:, 6], g[:, 0], g[:, 1])
                if cells[0] - cells[1] != committed[(spec, cap, vid)]:
                    mism += 1
                out.append([spec, cap, vid] + cells)
    if mism:
        raise RuntimeError(f"{mism} (candidate, cap, volume) success counts differ from pervolume_all_configs")
    return out


# --------------------------------------------------------------------------- #
# Idea C: rebuild embeddings from the FP16 ONNX bundle, re-run, record flags
# --------------------------------------------------------------------------- #

def _stats(raw):
    """numpy port of colab_train_idea_c.frame_stats_torch; raw float32 (N, 1, H, W)."""
    import numpy as np

    sd = raw.std(axis=(2, 3)).squeeze(1)
    dx = raw[:, :, :, 1:] - raw[:, :, :, :-1]
    dy = raw[:, :, 1:, :] - raw[:, :, :-1, :]
    g2 = 0.5 * ((dx ** 2).mean(axis=(1, 2, 3)) + (dy ** 2).mean(axis=(1, 2, 3)))
    c = raw[:, :, 1:-1, 1:-1]
    lap = raw[:, :, :-2, 1:-1] + raw[:, :, 2:, 1:-1] + raw[:, :, 1:-1, :-2] + raw[:, :, 1:-1, 2:] - 4.0 * c
    lap2 = (lap ** 2).mean(axis=(1, 2, 3))
    n, ch, h, w = raw.shape
    ds = raw.reshape(n, ch, h // 2, 2, w // 2, 2).mean(axis=(3, 5))
    cdx = ds[:, :, :, 1:] - ds[:, :, :, :-1]
    cdy = ds[:, :, 1:, :] - ds[:, :, :-1, :]
    cg2 = 0.5 * ((cdx ** 2).mean(axis=(1, 2, 3)) + (cdy ** 2).mean(axis=(1, 2, 3)))
    return np.stack([np.log(sd + 1.0), np.log(np.sqrt(g2 + 1e-6) + 1.0), np.log(np.sqrt(lap2 + 1e-6) + 1.0),
                     np.log(np.sqrt(cg2 + 1e-6) + 1.0)], axis=1).astype(np.float32)


def _embed_volume(task):
    """Render every open-world frame of one volume (same offsets and order as the frame cache),
    encode it with the held-out session's FP16 encoder at 4 rotations, store float16 like the
    original cache."""
    vid, repo_s, work_s = task
    import numpy as np
    import onnxruntime as ort

    out = Path(work_s) / "emb_cache" / f"{vid}.npz"
    if out.is_file():
        return vid, 0.0
    t0 = time.time()
    sys.path.insert(0, str(_THIS))
    sys.path.insert(0, repo_s)
    import fastsim as fs
    from sem_fastgym import SEMSimulator

    repo = Path(repo_s)
    man = fs.load_manifest(repo / "data" / "sem_fastgym_v1")
    sess = man[vid]["acquired_date"]
    offs = [tuple(int(v) for v in o) for o in np.load(repo / "cache" / "frames_v1" / f"{vid}.npz")["offsets"]]
    sim = SEMSimulator(repo / "data" / "sem_fastgym_v1", volume_ids=[vid], max_steps=50, open_world_margin=fs.MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    enc = ort.InferenceSession(str(_THIS / "bundle_ideac" / f"idea_c_enc_{sess}.fp16.onnx"), so,
                               providers=["CPUExecutionProvider"])
    top = (388 - CROP) // 2
    emb = np.empty((len(offs), 4, 128), dtype=np.float16)
    stats = np.empty((len(offs), 4), dtype=np.float32)
    for b0 in range(0, len(offs), 64):
        chunk = offs[b0:b0 + 64]
        raw = np.stack([sim._render_at(o)[top:top + CROP, top:top + CROP] for o in chunk])[:, None].astype(np.float32)
        stats[b0:b0 + len(chunk)] = _stats(raw)
        mu = raw.mean(axis=(2, 3), keepdims=True)
        sd = raw.std(axis=(2, 3), keepdims=True)
        x0 = ((raw - mu) / (sd + 1.0)).astype(np.float32)
        for k in range(4):
            xk = np.ascontiguousarray(np.rot90(x0, k, axes=(2, 3))) if k else x0
            emb[b0:b0 + len(chunk), k] = enc.run(None, {"frame": xk})[0].astype(np.float16)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, offsets=np.asarray(offs, dtype=np.int8), emb=emb, stats=stats)
    return vid, time.time() - t0


def _heads_from_onnx(work: Path) -> None:
    """pair_head_<session>.npz with the FP16 ONNX weights (as float32) in NumpyPairHead layout."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    for f in sorted((_THIS / "bundle_ideac").glob("idea_c_head_*.fp16.onnx")):
        sess = f.name[len("idea_c_head_"):-len(".fp16.onnx")]
        m = onnx.load(str(f))
        for n in m.graph.node:
            if n.op_type == "Gemm":
                ta = {a.name: a.i for a in n.attribute}
                if ta.get("transB", 0) != 1 or ta.get("transA", 0) != 0:
                    raise RuntimeError(f"{f.name}: unexpected Gemm layout {ta}")
        w = {t.name.replace("__fp16", ""): numpy_helper.to_array(t).astype(np.float32) for t in m.graph.initializer}
        need = ["fc1.weight", "fc1.bias", "ln1.weight", "ln1.bias", "fc2.weight", "fc2.bias",
                "ln2.weight", "ln2.bias", "fc3.weight", "fc3.bias"]
        np.savez(work / f"pair_head_{sess}.npz", **{k: w[k] for k in need})


def _check_head(work: Path) -> float:
    """Max |NumpyPairHead - onnxruntime head| on random pair features (fails loud above 1e-2)."""
    import numpy as np
    import onnxruntime as ort

    sys.path.insert(0, str(_THIS))
    import eval_gpu_sota as eg

    rng = np.random.default_rng(0)
    worst = 0.0
    for f in sorted((_THIS / "bundle_ideac").glob("idea_c_head_*.fp16.onnx")):
        sess = f.name[len("idea_c_head_"):-len(".fp16.onnx")]
        z = rng.normal(size=(256, 399)).astype(np.float32)
        ref = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"pair_feat": z})[0]
        got = eg.NumpyPairHead(work / f"pair_head_{sess}.npz").forward(z)
        worst = max(worst, float(np.abs(ref - got).max()))
    if worst > 1e-2:
        raise RuntimeError(f"NumpyPairHead disagrees with the ONNX head by {worst}")
    return worst


_LAST: list = [None]


def _run_flagged(task):
    """eval_gpu_sota._run_ideac_volume with two hooks: remember the last Idea C estimate read in the
    episode, and compute the flag signals when the episode's result row is read."""
    vid, repo_s, work_s = task
    import numpy as np

    sys.path.insert(0, str(_THIS))
    sys.path.insert(0, str(Path(repo_s) / "scripts"))
    sys.path.insert(0, repo_s)
    import eval_gpu_sota as eg
    import fastsim as fs

    orig_est = eg.IdeaCVoter.estimate.fget

    def est(self):
        e = orig_est(self)
        if e is not None:
            _LAST[0] = tuple(int(round(float(v))) for v in e)
        return e

    eg.IdeaCVoter.estimate = property(est)
    orig_reset, orig_row = fs.FastSim.reset, fs.FastSim.result_row
    rec: list = []

    def reset(self, *a, **k):
        _LAST[0] = None
        return orig_reset(self, *a, **k)

    def result_row(self):
        r = orig_row(self)
        tab, final = self.t, self._pos
        acq = set(self.trace) if self.outcome != "left_area" else set(self.trace[:-1])
        if self.outcome == "left_area" or final not in tab.index:
            unver = 1
        else:
            sq = tab.metrics[tab.index[final]].score
            unver = 0
            for ax in range(3):
                for sg in (-1, 1):
                    nb = list(final)
                    nb[ax] += sg
                    nb = tuple(nb)
                    if nb not in acq or nb not in tab.index or tab.metrics[tab.index[nb]].score >= sq:
                        unver = 1
        # IdeaCVoter works in start-relative coordinates (sim.rel_pos); compare in the same frame.
        rel = tuple(final[a] - self._start[a] for a in range(3))
        ml = -1 if _LAST[0] is None else sum(abs(rel[a] - _LAST[0][a]) for a in range(3))
        rec.append((r["outcome"] != "success", r["final_l1"], unver, ml))
        return r

    fs.FastSim.reset, fs.FastSim.result_row = reset, result_row
    repo = Path(repo_s)
    vid_, rows_all, _ = eg._run_ideac_volume((vid, repo_s, str(repo / "data" / "sem_fastgym_v1"),
                                              str(repo / "cache" / "frames_v1"), work_s))
    n = rows_all[0][3]
    if len(rec) != n * len(rows_all):
        raise RuntimeError(f"{vid}: {len(rec)} flag records for {len(rows_all)} x {n} episodes")
    out = []
    for i, ra in enumerate(rows_all):
        a = np.asarray(rec[i * n:(i + 1) * n], dtype=np.int64)
        out.append((ra, [ra[0], ra[1], vid] + flag_cells(a[:, 0] == 1, a[:, 1], a[:, 2], a[:, 3])))
    return vid, out


def ideac_rows(repo: Path, work: Path, workers: int) -> tuple[list[list], dict]:
    work.mkdir(parents=True, exist_ok=True)
    _heads_from_onnx(work)
    head_diff = _check_head(work)
    t0 = time.time()
    vids = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid, dt in pool.map(_embed_volume, [(v, str(repo), str(work)) for v in vids]):
            print(f"[{time.time() - t0:7.1f}s] embedded {vid} ({dt:.0f} s)", flush=True)
    committed = {}
    with gzip.open(LOGS / "pervolume_ideac.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            committed[(r["method"], int(r["cap"]), r["volume"])] = r
    flag_rows, diff = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid, out in pool.map(_run_flagged, [(v, str(repo), str(work)) for v in vids]):
            for ra, fr in out:
                c = committed[(ra[0], ra[1], vid)]
                # counts: n, success, wrong_stop, truncated, left_area, ...
                d = {"success": ra[4] - int(c["success"]), "left_area": ra[7] - int(c["left_area"]),
                     "sum_steps": ra[8] - int(c["sum_steps"])}
                diff[f"{ra[0]}|{ra[1]}|{vid}"] = d
                flag_rows.append(fr)
            print(f"[{time.time() - t0:7.1f}s] re-ran {vid}", flush=True)
    by = {}
    for k, d in diff.items():
        m, cap, _ = k.split("|")
        t = by.setdefault(f"{m}@{cap}", {"volumes_differing": 0, "success_delta": 0, "abs_success_delta": 0,
                                         "steps_delta": 0})
        t["volumes_differing"] += any(d.values())
        t["success_delta"] += d["success"]
        t["abs_success_delta"] += abs(d["success"])
        t["steps_delta"] += d["sum_steps"]
    check = {"head_max_abs_diff_vs_onnxruntime": head_diff, "by_candidate_cap": by,
             "note": "re-run with embeddings rebuilt from the FP16 ONNX bundle vs the committed pervolume_ideac counts"}
    return flag_rows, check


def write(rows: list[list], name: str) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(rows)
    with gzip.open(LOGS / name, "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("part", choices=["v35", "ideac"])
    ap.add_argument("--repo", type=Path, required=True, help="SEM-FASTGym checkout with data/, cache/, runs/")
    ap.add_argument("--work", type=Path, help="scratch dir for the rebuilt Idea C embeddings (ideac)")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args(argv)
    if a.part == "v35":
        rows = v35_rows(a.repo)
        write(rows, "stopflag_v35clip.csv.gz")
        print(f"wrote {len(rows)} rows")
    else:
        if a.work is None:
            ap.error("ideac needs --work")
        rows, check = ideac_rows(a.repo, a.work, a.workers)
        write(rows, "stopflag_ideac.csv.gz")
        (LOGS / "stopflag_ideac_check.json").write_text(json.dumps(check, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
