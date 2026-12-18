"""Closest-SOTA baselines on the same leave-session-out split (audit BLOCKER-2).

Two published method families, ported onto the benchmark's own episode rules
(``SEMSimulator`` / ``FastSim``: every acquisition costs 1 step, the start frame is
step 1, moving past the 2-step margin ends the episode as ``left_area``):

1. **Iterated pure CNN (DeepFocus-style).** Schubert, Saxena & Kornfeld, Nat. Commun.
   15:948 (2024), as re-implemented upstream in ``baselines/deepfocus_style.py``
   (closed loop: acquire the CNN frames at the current point, jump by the rounded
   prediction, repeat; ``MAX_ITER = 3``). Here it uses *our* 14 leave-session-out
   CNNs (``pm2`` = frames at p-2z, p, p+2z; ``p2`` = frames at p, p+2z, the
   DeepFocus pair) with **no PhysicsAFAS**. Variants: 3 iterations (upstream) or
   iterate until the CNN predicts no move or the budget ends; plain (stop where
   the last jump landed) or with the same reserve-1 / return-to-best wrapper every
   other method gets (best = highest ``lmin_ms`` score among acquired frames).

2. **MAPFoSt** (Binding, Mikula & Denk, Microsc. Microanal. 19(1):38-55, 2013,
   doi:10.1017/S1431927612013852), via the authors' ``mapfost`` package
   (``est_aberr``), exactly as upstream ``baselines/mapfost_tables.py`` and
   ``baselines/mapfost_method.py`` use it: a symmetric focus pair (z-k, z+k),
   384 px centre crop, numerical aperture per grid step chosen from
   (0.25, 0.5, 1, 2) by calibration-fit error, an affine calibration from the
   estimate (defocus, two astigmatism terms) to the lattice offset fitted on the
   training volumes (each volume weighted equally), then up to ``max_iter``
   closed-loop corrections. The calibration is fitted on the 6 training sessions
   of each leave-session-out fold; (k, max_iter) is chosen on those same 6
   sessions, as upstream chooses it on each fold's training volumes.

Both run from tables precomputed once on real frames (``precompute``): the
MAPFoSt estimate at every open-area point, and the CNN output at every open-area
point that is not a recorded lattice start (lattice starts already have the
Colab GPU predictions in ``pred_cnn_<variant>.csv``; the margin points are run
on the local CPU with the same ONNX files and are marked as such).
"""

from __future__ import annotations

import os

# One thread per worker process; must be set before numpy loads.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Callable  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

MARGIN = 2
MAPFOST_KS = (1, 2)
MAPFOST_NAS = (0.25, 0.5, 1.0, 2.0)
MAPFOST_CROP = 384
MAPFOST_ITERS = (3, 5)
MAPFOST_MODES = ("direct", "visit")


# --------------------------------------------------------------------------- #
# Precompute (real frames; needs the dataset, the upstream package and onnxruntime)
# --------------------------------------------------------------------------- #

def _crop(img: np.ndarray, c: int = MAPFOST_CROP) -> np.ndarray:
    h, w = img.shape
    t, l_ = (h - c) // 2, (w - c) // 2
    return np.ascontiguousarray(img[t:t + c, l_:l_ + c])


def _precompute_volume(task: tuple[str, str, str, str, str]) -> str:
    vid, session, repo_root, dataset_root, out_dir = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    import cv2
    import onnxruntime as ort

    cv2.setNumThreads(1)
    sys.path.insert(0, str(Path(repo_root)))
    from mapfost.mapfost import est_aberr
    from sem_fastgym import SEMSimulator

    from cnn_jump import VARIANTS, preprocess

    out = Path(out_dir)
    f_map = out / "mapfost" / f"{vid}.npz"
    f_cnn = out / "cnn_margin" / f"{vid}.csv"
    if f_map.is_file() and f_cnn.is_file():
        return vid
    sim = SEMSimulator(dataset_root, volume_ids=[vid], max_steps=50, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    half = sim._grid_images.half  # noqa: SLF001 - building tables needs the lattice extent
    rng = [range(-h - MARGIN, h + MARGIN + 1) for h in half]
    frames = {}
    for z in rng[0]:
        for x in rng[1]:
            for y in rng[2]:
                frames[(z, x, y)] = sim._render_at((z, x, y))  # noqa: SLF001 - same path as step()
    inside = lambda q: all(abs(q[a]) <= half[a] + MARGIN for a in range(3))  # noqa: E731
    lattice = lambda q: all(abs(q[a]) <= half[a] for a in range(3))  # noqa: E731

    # MAPFoSt estimates (upstream mapfost_tables.build_grid_open, same arguments)
    offs = sorted(frames)
    est = np.full((len(MAPFOST_KS), len(MAPFOST_NAS), len(offs), 3), np.nan)
    ok = np.zeros((len(MAPFOST_KS), len(MAPFOST_NAS), len(offs)), dtype=bool)
    crops = {q: _crop(im) for q, im in frames.items()}
    for i, q in enumerate(offs):
        for ki, k in enumerate(MAPFOST_KS):
            lo, hi = (q[0] - k, q[1], q[2]), (q[0] + k, q[1], q[2])
            if not (inside(lo) and inside(hi)):
                continue
            pair = [crops[lo], crops[hi]]
            for ni, na in enumerate(MAPFOST_NAS):
                valid, _, res = est_aberr(pair, [float(-k), float(k)], pix_size_um=1.0, num_aperture=na,
                                          crop_size=(MAPFOST_CROP, MAPFOST_CROP), crop_ref=[0, 0],
                                          test_ims_aligned=1)
                if valid is True and res is not None:
                    est[ki, ni, i] = res.x
                    ok[ki, ni, i] = True
    f_map.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_map, offsets=np.asarray(offs, dtype=np.int8), est=est, ok=ok,
                        ks=np.asarray(MAPFOST_KS), nas=np.asarray(MAPFOST_NAS), half=np.asarray(half))

    # CNN outputs at open-area points that are not lattice starts (local CPU, same ONNX files)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    rows = []
    for variant, dzs in VARIANTS.items():
        sess = ort.InferenceSession(str(Path(repo_root) / "runs" / "cnn" / f"cnn_{variant}_{session}.onnx"), so,
                                    providers=["CPUExecutionProvider"])
        for q in offs:
            if lattice(q):
                continue
            src = [(q[0] + d, q[1], q[2]) for d in dzs]
            if not all(inside(s) for s in src):
                continue
            y = sess.run(None, {"x": preprocess([frames[s] for s in src])[None]})[0][0]
            rows.append([variant, vid, *q, *(round(float(v), 4) for v in y)])
    f_cnn.parent.mkdir(parents=True, exist_ok=True)
    with f_cnn.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
        w.writerows(rows)
    return vid


def precompute(repo_root: Path, dataset_root: Path, out_dir: Path, manifest: dict, workers: int) -> None:
    vids = sorted(manifest, key=lambda v: -int(manifest[v]["grid_size"]))  # biggest first
    tasks = [(v, manifest[v]["acquired_date"], str(repo_root), str(dataset_root), str(out_dir)) for v in vids]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid in pool.map(_precompute_volume, tasks):
            print(f"[{time.time() - t0:7.1f}s] tables done {vid}", flush=True)


def merge_cnn_margin(runs: Path, variant: str) -> dict:
    """{(vid, (z, x, y)): (dz, dx, dy)} for the CPU margin predictions of one variant."""
    tab = {}
    for f in sorted((runs / "cnn_margin").glob("vol_*.csv")):
        with f.open() as fh:
            for r in csv.DictReader(fh):
                if r["variant"] == variant:
                    tab[(r["volume_id"], (int(r["z"]), int(r["x"]), int(r["y"])))] = (
                        float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"]))
    return tab


# --------------------------------------------------------------------------- #
# MAPFoSt calibration (leave-session-out) and closed loop
# --------------------------------------------------------------------------- #

class MapfostTable:
    def __init__(self, path: Path):
        d = np.load(path)
        self.offsets = [tuple(int(v) for v in o) for o in d["offsets"]]
        self.index = {o: i for i, o in enumerate(self.offsets)}
        self.est, self.ok, self.half = d["est"], d["ok"], tuple(int(v) for v in d["half"])

    def design(self, ki: int, ni: int):
        """(features [est, 1], lattice offset) over recorded lattice points with a valid estimate
        (upstream ``_design``: the fit uses the recorded interior only)."""
        idx = [i for i, o in enumerate(self.offsets)
               if all(abs(o[a]) <= self.half[a] for a in range(3)) and self.ok[ki, ni, i]]
        F = np.concatenate([self.est[ki, ni, idx], np.ones((len(idx), 1))], 1)
        Y = np.asarray([self.offsets[i] for i in idx], dtype=float)
        return F, Y


def fit_calibration(tabs: dict[str, MapfostTable], train: list[str]) -> dict[int, dict]:
    """Per k: the NA with the lowest weighted fit error and its affine map (upstream ``fit``)."""
    out = {}
    for ki, k in enumerate(MAPFOST_KS):
        best = None
        for ni, na in enumerate(MAPFOST_NAS):
            F, Y, W = [], [], []
            for v in train:
                f, y = tabs[v].design(ki, ni)
                F.append(f)
                Y.append(y)
                W.append(np.full(len(f), 1.0 / max(len(f), 1)))
            F, Y, W = np.concatenate(F), np.concatenate(Y), np.concatenate(W)
            sw = np.sqrt(W)[:, None]
            A, *_ = np.linalg.lstsq(F * sw, Y * sw, rcond=None)
            mse = float(np.sum(W[:, None] * (Y - F @ A) ** 2) / np.sum(W))
            if best is None or mse < best[2]:
                best = (ni, A.T, mse)
        out[k] = {"k_index": ki, "na_index": best[0], "na": MAPFOST_NAS[best[0]], "A": best[1], "fit_mse": best[2]}
    return out


def table_estimator(mtab_by_vid: dict[str, "MapfostTable"], ki: int, ni: int) -> Callable:
    """MAPFoSt estimate for the pair (lo, hi) looked up in the precomputed table. The table holds
    ``est_aberr`` run on exactly these two frames, so this equals running it live. Only the lookup
    resolves the frame token; the controller itself sees episode-relative positions only."""
    import fastsim as fs

    def _est(lo_img, hi_img, k):
        tab, i = fs._resolve(lo_img)
        o = tab.offsets[i]
        m = mtab_by_vid[tab.vid]
        idx = m.index.get((o[0] + k, o[1], o[2]))
        if idx is None or not m.ok[ki, ni, idx]:
            return None
        return m.est[ki, ni, idx]

    return _est


def live_estimator(na: float) -> Callable:
    """``est_aberr`` on the two real frames (upstream ``mapfost_tables`` arguments)."""
    from mapfost.mapfost import est_aberr

    def _est(lo_img, hi_img, k):
        valid, _, res = est_aberr([_crop(lo_img), _crop(hi_img)], [float(-k), float(k)], pix_size_um=1.0,
                                  num_aperture=na, crop_size=(MAPFOST_CROP, MAPFOST_CROP), crop_ref=[0, 0],
                                  test_ims_aligned=1)
        return res.x if (valid is True and res is not None) else None

    return _est


def make_mapfost(estimator: Callable, A: np.ndarray, k: int, max_iter: int, mode: str, rtb: bool,
                 score_fn: Callable) -> Callable:
    """Upstream ``mapfost_method.mapfost`` on benchmark rules.

    Each iteration acquires the pair (p-k, p+k) at the current answer p (1 step each), takes the
    estimate and sets the answer to p - round(A [est, 1]). It ends when the estimate is invalid,
    the correction is zero, ``max_iter`` is reached, or the budget left cannot pay for another
    iteration plus the final move (so it never truncates). Then it moves to the answer and stops.

    - ``mode="direct"``: the next pair is acquired directly around the new answer; the answer frame
      itself is acquired only by the final move. This is upstream's accounting (``Episode.move`` is
      free there; only the two pair frames are charged).
    - ``mode="visit"``: also acquires the answer frame after every correction (1 more step each).
    - ``rtb``: at the end go to the acquired frame with the highest lmin_ms score instead.
    """

    def _run(sim) -> None:
        best = [sim.rel_pos, score_fn(sim.image)]

        def go(pos):
            if sim.rel_pos == pos:
                return False
            img, done, _ = sim.move_to(*pos)
            if not done:
                s = score_fn(img)
                if s > best[1]:
                    best[0], best[1] = pos, s
            return done

        answer = sim.rel_pos
        for _ in range(max_iter):
            # the pair (2) + one move that ends at the answer or the best frame; "visit" with
            # rtb needs one more (visit the answer, then go to the best frame)
            if sim.steps_remaining < 3 + (1 if (mode == "visit" and rtb) else 0):
                break
            p = answer
            pair = []
            for d in (-k, k):
                if go((p[0] + d, p[1], p[2])):
                    return
                pair.append(sim.image)
            est = estimator(pair[0], pair[1], k)
            if est is None:
                break
            off = A @ np.append(np.asarray(est, dtype=float), 1.0)
            tgt = tuple(int(p[a] - round(float(off[a]))) for a in range(3))
            if tgt == p:
                break
            answer = tgt
            if mode == "visit" and go(answer):
                return
        final = best[0] if rtb else answer
        if not sim.done and sim.rel_pos != final and sim.steps_remaining >= 1:
            sim.move_to(*final)
        if not sim.done:
            sim.stop()

    return _run


# --------------------------------------------------------------------------- #
# Iterated pure CNN (DeepFocus-style closed loop, no PhysicsAFAS)
# --------------------------------------------------------------------------- #

def make_cnn_iter(dzs: tuple[int, ...], predictor: Callable, max_iter: int | None, rtb: bool,
                  score_fn: Callable, clip: int = 6) -> Callable:
    """DeepFocus-style closed loop with no PhysicsAFAS.

    At the current answer p: acquire the CNN frames p + d z (frames already acquired are
    reused), predict the offset, jump by the rounded prediction (clipped to +-``clip`` per
    axis, as in the composite). Repeat ``max_iter`` times (None = until the CNN predicts no
    move or the budget cannot pay for another round). Never truncates: a round starts only
    if the budget left pays for its missing frames, the jump, and (``rtb``) one return step.

    - plain: stop at the CNN's last answer (going back there if frame acquisition moved away);
    - ``rtb``: return to the frame with the highest lmin_ms score acquired so far, then stop.
    """

    def _run(sim) -> None:
        imgs: dict = {sim.rel_pos: sim.image}
        best = [sim.rel_pos, score_fn(sim.image)]

        def acquire(pos):
            if pos in imgs:
                return imgs[pos], False
            img, done, _ = sim.move_to(*pos)
            if not done:
                imgs[pos] = img
                s = score_fn(img)
                if s > best[1]:
                    best[0], best[1] = pos, s
            return img, done

        answer = sim.rel_pos
        it = 0
        while max_iter is None or it < max_iter:
            p = answer
            need = sum((p[0] + d, p[1], p[2]) not in imgs for d in dzs) + 1 + (1 if rtb else 0)
            if sim.steps_remaining < need:
                break
            frames = []
            for d in dzs:
                img, done = acquire((p[0] + d, p[1], p[2]))
                if done:
                    return
                frames.append(img)
            j = [int(np.clip(round(float(v)), -clip, clip)) for v in predictor(frames, sim)]
            it += 1
            if not any(j):
                break
            answer = (p[0] + j[0], p[1] + j[1], p[2] + j[2])
            if sim.rel_pos != answer:
                img, done, _ = sim.move_to(*answer)
                if done:
                    return
                if answer not in imgs:
                    imgs[answer] = img
                    s = score_fn(img)
                    if s > best[1]:
                        best[0], best[1] = answer, s
        final = best[0] if rtb else answer
        if not sim.done and sim.rel_pos != final and sim.steps_remaining >= 1:
            sim.move_to(*final)
        if not sim.done:
            sim.stop()

    return _run


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Precompute MAPFoSt estimates and CNN margin outputs")
    ap.add_argument("--repo-root", type=Path, default=Path(os.environ.get("SEMFG_REPO", "/tmp/mic3-spike-325")))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--vids", nargs="*", default=None)
    a = ap.parse_args(argv)
    data = a.repo_root / "data" / "sem_fastgym_v1"
    with (data / "volumes.csv").open(encoding="utf-8") as fh:
        man = {r["volume_id"]: r for r in csv.DictReader(fh)}
    if a.vids:
        man = {v: man[v] for v in a.vids}
    precompute(a.repo_root, data, a.repo_root / "runs", man, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
