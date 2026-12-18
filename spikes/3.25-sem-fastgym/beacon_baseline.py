"""Upstream BEACON GP-BO baseline on the exact 7-fold leave-session-out split.

Faithful port of upstream ``baselines/methods.py:beacon`` (Pattison et al., 2025):
anisotropic Matern 3/2 Gaussian Process with UCB acquisition over the +-r box around
the starting setpoint, optimizing normalized image variance (``normvar``).

Evaluated under the exact ``FastSim`` / ``SEMSimulator`` open-world step-counted rules
(start frame = step 1, every move = 1 step, 2-step Gaussian MTF margin, moving past
``half + 2`` ends as ``left_area``) across all 25,346 starts (or seed-0 subset) and
caps 50 / 25 / 15 in three fair variants extracted from each GP-BO trajectory:

- ``plain``: upstream GP posterior argmax stop rule (moves to ``cand[argmax(mu)]``
  after ``iterations`` BO acquisitions, or truncates if budget runs out).
- ``rtb_nv``: reserve-1 Return-to-Best on BEACON's own ``normvar`` objective (never truncates).
- ``rtb_lm``: reserve-1 Return-to-Best on our multi-scale ``lmin_ms`` sharpness score
  (matching ``rl_rtb``, ``MAPFoSt + RTB``, and ``cnniter + RTB``).

Hyperparameters ``(r, iterations, noise_level)`` are selected strictly leave-one-session-out
(7 folds) on the 6 training sessions only, matching ``replay.py:choose``.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

MARGIN = 2
CAPS = (50, 25, 15)
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]
RADII = (2, 3)
NOISE_LEVELS = (0.001, 0.01, 0.1)
# Upstream grid has iterations=(15, 25, 35, 42) for caps 50/25; add 6 so cap 15
# (1 start + 2 norm + 5 init + 6 BO + 1 final move = 15) and 41 (cap 50 with final move)
# are never handicapped by step accounting.
ITERS_GRID = (6, 15, 25, 35, 41)
INIT_SIZE = 5
UCB_BETA = 2.0
MODES = ("plain", "rtb_nv", "rtb_lm")
COUNT_COLS = [
    "n", "success", "wrong_stop", "truncated", "left_area",
    "sum_steps", "sum_path_l1", "sum_final_l1", "sum_fail_l1", "within1", "harness_stops",
]


def _ep_seed(vid: str, start: tuple[int, int, int], r: int, nl: float) -> int:
    key = f"beacon:{vid}:{start[0]}:{start[1]}:{start[2]}:r{r}:nl{nl}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "little")


def _box_offsets(r: int) -> np.ndarray:
    return np.array(list(itertools.product(range(-r, r + 1), repeat=3)), dtype=np.int16)


# --------------------------------------------------------------------------- #
# Step 1: Precompute open-world normvar aligned 1:1 with cache/frames_v1
# --------------------------------------------------------------------------- #

def _precompute_normvar_vol(task: tuple[str, str, str, str, str]) -> str:
    vid, repo_root, data_root, cache_dir, out_dir = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    out_path = Path(out_dir) / f"{vid}.npz"
    if out_path.is_file():
        return vid
    sys.path.insert(0, repo_root)
    from sem_fastgym import SEMSimulator

    c = np.load(Path(cache_dir) / f"{vid}.npz")
    offsets = c["offsets"]
    half = c["half"]
    sim = SEMSimulator(data_root, volume_ids=[vid], max_steps=50, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    assert tuple(int(v) for v in sim._grid_images.half) == tuple(int(v) for v in half)
    nv = np.empty(len(offsets), dtype=np.float64)
    for i, (z, x, y) in enumerate(offsets):
        img = sim._render_at((int(z), int(x), int(y)))
        f = img.astype(np.float64)
        mean = float(f.mean())
        var = float(f.var())
        nv[i] = var / (max(mean, 1e-9) ** 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, offsets=offsets, half=half, normvar=nv)
    return vid


def precompute_normvar(repo_root: Path, data_root: Path, cache_dir: Path, nv_dir: Path, workers: int) -> None:
    vids = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
    tasks = [(v, str(repo_root), str(data_root), str(cache_dir), str(nv_dir)) for v in vids]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid in pool.map(_precompute_normvar_vol, tasks):
            print(f"[{time.time() - t0:6.1f}s] normvar {vid}", flush=True)


# --------------------------------------------------------------------------- #
# Step 2: Single-rollout BEACON evaluation for all (cap, iters, mode)
# --------------------------------------------------------------------------- #

def _rollout_beacon(
    start: tuple[int, int, int],
    half: tuple[int, int, int],
    index: dict[tuple[int, int, int], int],
    nv_arr: np.ndarray,
    lm_arr: np.ndarray,
    r: int,
    noise_level: float,
    max_iters: int,
    rng: np.random.Generator,
) -> dict:
    """Run one upstream BEACON GP-BO rollout up to ``max_iters`` and record the full trace.

    Matches ``baselines/methods.py:beacon`` line-for-line:
    - Step 1: start frame (already acquired)
    - Step 2: move to start - r
    - Reuse start (free, matching upstream ``_start_unread = True``)
    - Step 3: move to start + r
    - Steps 4..8: 5 random points from +-r box
    - Steps 9..8+max_iters: GP-BO (anisotropic Matern 3/2, UCB=2.0, L-BFGS-B refit every 10 iters)
    """
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    def inside_open(p: tuple[int, int, int]) -> bool:
        return all(abs(p[a]) <= half[a] + MARGIN for a in range(3))

    offs_box = _box_offsets(r)
    start_arr = np.asarray(start, dtype=np.int16)
    cand = start_arr[None, :] + offs_box  # (N, 3)
    scaled = offs_box.astype(np.float64) / float(r)

    # Trace arrays indexed by step (1-based: step 1 is index 0)
    cur_pos = start
    idx0 = index[start]
    best_nv_pos, best_nv_val = start, float(nv_arr[idx0])
    best_lm_pos, best_lm_val = start, float(lm_arr[idx0])
    path_l1 = 0
    steps = 1

    # Per-step snapshots (1-indexed step -> (cur_pos, path_l1, best_nv_pos, best_lm_pos))
    step_snap: dict[int, tuple[tuple[int, int, int], int, tuple[int, int, int], tuple[int, int, int]]] = {
        1: (cur_pos, path_l1, best_nv_pos, best_lm_pos)
    }
    oob_step: int | None = None
    oob_pos: tuple[int, int, int] | None = None
    oob_path_l1: int = 0

    def move_acquire(pos: tuple[int, int, int]) -> float | None:
        nonlocal cur_pos, path_l1, steps, best_nv_pos, best_nv_val, best_lm_pos, best_lm_val
        nonlocal oob_step, oob_pos, oob_path_l1
        path_l1 += abs(pos[0] - cur_pos[0]) + abs(pos[1] - cur_pos[1]) + abs(pos[2] - cur_pos[2])
        steps += 1
        cur_pos = pos
        if not inside_open(pos):
            oob_step = steps
            oob_pos = pos
            oob_path_l1 = path_l1
            return None
        ii = index[pos]
        nv = float(nv_arr[ii])
        lm = float(lm_arr[ii])
        if nv > best_nv_val:
            best_nv_pos, best_nv_val = pos, nv
        if lm > best_lm_val:
            best_lm_pos, best_lm_val = pos, lm
        step_snap[steps] = (cur_pos, path_l1, best_nv_pos, best_lm_pos)
        return nv

    # 1) Normalization corners: start - r, start (reused), start + r
    v_lo = move_acquire((start[0] - r, start[1] - r, start[2] - r))
    if v_lo is None:
        return {"oob_step": oob_step, "oob_pos": oob_pos, "oob_path_l1": oob_path_l1,
                "step_snap": step_snap, "gp_argmax": {}}
    v_mid = float(nv_arr[idx0])
    v_hi = move_acquire((start[0] + r, start[1] + r, start[2] + r))
    if v_hi is None:
        return {"oob_step": oob_step, "oob_pos": oob_pos, "oob_path_l1": oob_path_l1,
                "step_snap": step_snap, "gp_argmax": {}}

    norm_vals = (v_lo, v_mid, v_hi)
    norm_min = min(norm_vals)
    norm_range = (max(norm_vals) - norm_min) or 1.0

    X: list[np.ndarray] = []
    y: list[float] = []

    def add_cand(ci: int) -> bool:
        pos = (int(cand[ci, 0]), int(cand[ci, 1]), int(cand[ci, 2]))
        val = move_acquire(pos)
        if val is None:
            return False
        X.append(scaled[ci])
        y.append((val - norm_min) / norm_range)
        return True

    # 2) Initial random samples
    for _ in range(INIT_SIZE):
        if not add_cand(int(rng.integers(len(cand)))):
            return {"oob_step": oob_step, "oob_pos": oob_pos, "oob_path_l1": oob_path_l1,
                    "step_snap": step_snap, "gp_argmax": {}}

    kernel = ConstantKernel(1.0, (1e-2, 2.0)) * Matern(
        length_scale=np.ones(3), length_scale_bounds=(1e-2, 1.0), nu=1.5
    )
    noise = noise_level / norm_range
    gp = None
    gp_argmax: dict[int, tuple[int, int, int]] = {}  # it -> cand[argmax(mu)] at step 8 + it

    for it in range(max_iters + 1):
        ya = np.asarray(y, dtype=np.float64)
        # Note: none of ITERS_GRID = (6, 15, 25, 35, 41) is a multiple of 10, so
        # `it % 10 == 0 and it < K` is identical for every K in ITERS_GRID!
        train = (it % 10 == 0) and (it < max_iters)
        gp = GaussianProcessRegressor(
            kernel if (train or gp is None) else gp.kernel_,
            alpha=noise,
            optimizer="fmin_l_bfgs_b" if train else None,
            n_restarts_optimizer=4 if train else 0,
            random_state=int(rng.integers(2 ** 31)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(np.asarray(X, dtype=np.float64), ya - ya.mean())
        if it == max_iters:
            mu = gp.predict(scaled)
            best_i = int(np.argmax(mu))
            gp_argmax[it] = (int(cand[best_i, 0]), int(cand[best_i, 1]), int(cand[best_i, 2]))
            break
        mu, sd = gp.predict(scaled, return_std=True)
        if it in ITERS_GRID:
            best_i = int(np.argmax(mu))
            gp_argmax[it] = (int(cand[best_i, 0]), int(cand[best_i, 1]), int(cand[best_i, 2]))
        nxt = int(np.argmax(mu + UCB_BETA * sd))
        if not add_cand(nxt):
            break

    return {
        "oob_step": oob_step,
        "oob_pos": oob_pos,
        "oob_path_l1": oob_path_l1,
        "step_snap": step_snap,
        "gp_argmax": gp_argmax,
    }


def _reconstruct_outcome(
    tr: dict,
    half: tuple[int, int, int],
    cap: int,
    iters: int,
    mode: str,
) -> tuple[int, int, int, int]:
    """Return (outcome_code SWTL=0..3, steps, path_l1, final_l1) matching FastSim exactly."""
    def inside_open(p: tuple[int, int, int]) -> bool:
        return all(abs(p[a]) <= half[a] + MARGIN for a in range(3))

    oob_step = tr["oob_step"]
    step_snap = tr["step_snap"]

    if mode == "plain":
        target_step = 8 + iters
        if oob_step is not None and oob_step <= min(cap, target_step):
            pos = tr["oob_pos"]
            return 3, oob_step, tr["oob_path_l1"], abs(pos[0]) + abs(pos[1]) + abs(pos[2])
        if target_step > cap:
            cur_pos, pl1, _, _ = step_snap[cap]
            return 2, cap, pl1, abs(cur_pos[0]) + abs(cur_pos[1]) + abs(cur_pos[2])
        cur_pos, pl1, _, _ = step_snap[target_step]
        final = tr["gp_argmax"][iters]
        if cur_pos == final:
            oc = 0 if final == (0, 0, 0) else 1
            return oc, target_step, pl1, abs(final[0]) + abs(final[1]) + abs(final[2])
        if target_step >= cap:
            # Moving to final would exceed cap -> FastSim truncates at cur_pos
            return 2, cap, pl1, abs(cur_pos[0]) + abs(cur_pos[1]) + abs(cur_pos[2])
        steps = target_step + 1
        pl1 = pl1 + abs(final[0] - cur_pos[0]) + abs(final[1] - cur_pos[1]) + abs(final[2] - cur_pos[2])
        if not inside_open(final):
            return 3, steps, pl1, abs(final[0]) + abs(final[1]) + abs(final[2])
        oc = 0 if final == (0, 0, 0) else 1
        return oc, steps, pl1, abs(final[0]) + abs(final[1]) + abs(final[2])

    # Reserve-1 Return-to-Best (rtb_nv or rtb_lm): stop BO with >= 1 step left, move to best, stop.
    # Never truncates (since cap >= 15 and init takes 8 steps, 8 + it_stop <= cap - 1).
    it_stop = min(iters, cap - 9)
    stop_step = 8 + it_stop
    if oob_step is not None and oob_step <= stop_step:
        pos = tr["oob_pos"]
        return 3, oob_step, tr["oob_path_l1"], abs(pos[0]) + abs(pos[1]) + abs(pos[2])
    cur_pos, pl1, best_nv, best_lm = step_snap[stop_step]
    final = best_nv if mode == "rtb_nv" else best_lm
    steps = stop_step
    if cur_pos != final:
        steps += 1
        pl1 += abs(final[0] - cur_pos[0]) + abs(final[1] - cur_pos[1]) + abs(final[2] - cur_pos[2])
    oc = 0 if final == (0, 0, 0) else 1
    return oc, steps, pl1, abs(final[0]) + abs(final[1]) + abs(final[2])


def _run_volume_beacon(task: tuple[str, str, str, str, str, bool]) -> str:
    vid, repo_root, cache_dir, nv_dir, out_dir, seed0_only = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    out_file = Path(out_dir) / f"{vid}{'_seed0' if seed0_only else ''}.npz"
    if out_file.is_file():
        return vid

    sys.path.insert(0, repo_root)
    from sem_fastgym.benchmark import _sample_starts

    c = np.load(Path(cache_dir) / f"{vid}.npz")
    nv_d = np.load(Path(nv_dir) / f"{vid}.npz")
    offsets = [tuple(int(v) for v in o) for o in c["offsets"]]
    half = tuple(int(v) for v in c["half"])
    index = {o: i for i, o in enumerate(offsets)}
    nv_arr = nv_d["normvar"]
    lm_arr = c["phys"][:, 0]

    all_starts = sorted(o for o in offsets if all(abs(o[a]) <= half[a] for a in range(3)))
    seed0_set = set(_sample_starts(all_starts, 64, np.random.default_rng(0)))
    starts = sorted(seed0_set) if seed0_only else all_starts

    max_iters = max(ITERS_GRID)
    # Build config list: (r, nl, iters, mode, cap)
    # Store compact rows per (r, nl, iters, mode, cap) as (N_starts, 4) int16: [oc, steps, path_l1, final_l1]
    base_cfgs = [(r, nl) for r in RADII for nl in NOISE_LEVELS]
    spec_keys = [
        f"beacon:r{r}:nl{nl:g}:it{it}:{mode}:cap{cap}"
        for r, nl in base_cfgs
        for it in ITERS_GRID
        for mode in MODES
        for cap in CAPS
    ]
    res = {k: np.empty((len(starts), 4), dtype=np.int16) for k in spec_keys}

    for si, st in enumerate(starts):
        for r, nl in base_cfgs:
            rng = np.random.default_rng(_ep_seed(vid, st, r, nl))
            tr = _rollout_beacon(st, half, index, nv_arr, lm_arr, r, nl, max_iters, rng)
            for it in ITERS_GRID:
                for mode in MODES:
                    for cap in CAPS:
                        key = f"beacon:r{r}:nl{nl:g}:it{it}:{mode}:cap{cap}"
                        res[key][si] = _reconstruct_outcome(tr, half, cap, it, mode)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    is_interior = np.array([abs(st[0]) <= half[0] - 2 for st in starts], dtype=bool)
    is_seed0 = np.array([st in seed0_set for st in starts], dtype=bool)
    np.savez_compressed(
        out_file,
        starts=np.asarray(starts, dtype=np.int8),
        is_interior=is_interior,
        is_seed0=is_seed0,
        half=np.asarray(half, dtype=np.int8),
        **res,
    )
    return vid


# --------------------------------------------------------------------------- #
# Step 3: Export per-volume CSVs matching pervolume_all_configs / strata schema
# --------------------------------------------------------------------------- #

def _counts(arr: np.ndarray) -> list[int]:
    # arr columns: [oc, steps, path_l1, final_l1]
    if len(arr) == 0:
        return [0] * len(COUNT_COLS)
    oc = arr[:, 0]
    fail = oc != 0
    return [
        len(arr),
        int((oc == 0).sum()),
        int((oc == 1).sum()),
        int((oc == 2).sum()),
        int((oc == 3).sum()),
        int(arr[:, 1].sum()),
        int(arr[:, 2].sum()),
        int(arr[:, 3].sum()),
        int(arr[fail, 3].sum()),
        int((arr[:, 3] <= 1).sum()),
        0,
    ]


def export_beacon_logs(epi_dir: Path, out_dir: Path, seed0_only: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfgs = [(r, nl) for r in RADII for nl in NOISE_LEVELS]
    methods = [
        f"beacon:r{r}:nl{nl:g}:it{it}:{mode}"
        for r, nl in base_cfgs
        for it in ITERS_GRID
        for mode in MODES
    ]

    buf_all = io.StringIO()
    w_all = csv.writer(buf_all, lineterminator="\n")
    w_all.writerow(["method", "cap", "volume"] + COUNT_COLS)

    buf_st = io.StringIO()
    w_st = csv.writer(buf_st, lineterminator="\n")
    w_st.writerow(["method", "cap", "volume", "subset", "stratum"] + COUNT_COLS)

    for vid in VIDS:
        f = epi_dir / f"{vid}{'_seed0' if seed0_only else ''}.npz"
        d = np.load(f)
        interior = d["is_interior"]
        seed0 = d["is_seed0"]
        masks = {
            ("all", "interior"): interior,
            ("seed0", "all"): seed0,
            ("seed0", "interior"): seed0 & interior,
        }
        for m in methods:
            for cap in CAPS:
                arr = d[f"{m}:cap{cap}"]
                w_all.writerow([m, cap, vid] + _counts(arr))
                for (sub, strat), mask in masks.items():
                    w_st.writerow([m, cap, vid, sub, strat] + _counts(arr[mask]))

    suffix = "_seed0" if seed0_only else ""
    with gzip.open(out_dir / f"pervolume_beacon{suffix}.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf_all.getvalue())
    with gzip.open(out_dir / f"pervolume_beacon_strata{suffix}.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf_st.getvalue())
    print(f"Exported BEACON logs to {out_dir}", flush=True)


def verify_parity(repo_root: Path, data_root: Path, cache_dir: Path, nv_dir: Path, n_check: int = 40) -> None:
    """Spot-check trajectory reconstruction against step-by-step FastSim execution."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(repo_root))
    import fastsim as fs

    man = fs.load_manifest(data_root)
    diffs = 0
    checked = 0
    for vid in ("vol_01", "vol_16", "vol_25"):
        tab = fs.VolumeTable(vid, cache_dir, man[vid])
        nv_d = np.load(nv_dir / f"{vid}.npz")
        nv_arr = nv_d["normvar"]
        lm_arr = tab.phys[:, 0]
        starts = tab.lattice_starts()
        rng_s = np.random.default_rng(123)
        chosen = [starts[i] for i in rng_s.choice(len(starts), size=min(n_check, len(starts)), replace=False)]
        for st in chosen:
            for r in (2, 3):
                nl = 0.01
                rng = np.random.default_rng(_ep_seed(vid, st, r, nl))
                tr = _rollout_beacon(st, tab.half, tab.index, nv_arr, lm_arr, r, nl, max(ITERS_GRID), rng)
                for cap in CAPS:
                    for it in (6, 15, 41):
                        for mode in MODES:
                            oc, steps, pl1, fl1 = _reconstruct_outcome(tr, tab.half, cap, it, mode)
                            # Run explicit FastSim check for plain/rtb
                            sim = fs.FastSim(tab, cap)
                            sim.reset(st)
                            # Re-run exact GP loop with same seed on FastSim
                            rng2 = np.random.default_rng(_ep_seed(vid, st, r, nl))
                            _run_beacon_on_fastsim(sim, tab, nv_arr, lm_arr, r, nl, it, mode, rng2)
                            row = sim.result_row()
                            oc2 = "SWTL".index({"success": "S", "wrong_stop": "W", "truncated": "T", "left_area": "L"}[row["outcome"]])
                            if (oc, steps, pl1, fl1) != (oc2, row["steps"], row["path_l1"], row["final_l1"]):
                                diffs += 1
                                if diffs <= 5:
                                    print(f"DIFF {vid} {st} r={r} cap={cap} it={it} mode={mode}: fast={(oc,steps,pl1,fl1)} vs sim={(oc2,row['steps'],row['path_l1'],row['final_l1'])}")
                            checked += 1
    print(f"BEACON FastSim parity check: {checked - diffs}/{checked} exact matches ({diffs} diffs)", flush=True)
    assert diffs == 0, f"BEACON parity failed with {diffs} diffs"


def _run_beacon_on_fastsim(sim, tab, nv_arr, lm_arr, r, noise_level, iters, mode, rng) -> None:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern

    offs_box = _box_offsets(r)
    start_rel = sim.rel_pos
    cand = np.asarray(start_rel, dtype=np.int16)[None, :] + offs_box
    scaled = offs_box.astype(np.float64) / float(r)

    def _scores(tok):
        _, idx = fs._resolve(tok)
        return float(nv_arr[idx]), float(lm_arr[idx])

    import fastsim as fs

    nv0, lm0 = _scores(sim.image)
    best_nv = [start_rel, nv0]
    best_lm = [start_rel, lm0]

    def move_acq(pos_rel):
        img, done, _ = sim.move_to(*pos_rel)
        if done:
            return None
        nv, lm = _scores(img)
        if nv > best_nv[1]:
            best_nv[0], best_nv[1] = pos_rel, nv
        if lm > best_lm[1]:
            best_lm[0], best_lm[1] = pos_rel, lm
        return nv

    v_lo = move_acq((start_rel[0] - r, start_rel[1] - r, start_rel[2] - r))
    if v_lo is None:
        return
    v_mid = nv0
    v_hi = move_acq((start_rel[0] + r, start_rel[1] + r, start_rel[2] + r))
    if v_hi is None:
        return
    norm_min = min(v_lo, v_mid, v_hi)
    norm_range = (max(v_lo, v_mid, v_hi) - norm_min) or 1.0
    X, y = [], []

    def add_c(ci):
        p = (int(cand[ci, 0]), int(cand[ci, 1]), int(cand[ci, 2]))
        v = move_acq(p)
        if v is None:
            return False
        X.append(scaled[ci])
        y.append((v - norm_min) / norm_range)
        return True

    for _ in range(INIT_SIZE):
        if not add_c(int(rng.integers(len(cand)))):
            return

    kernel = ConstantKernel(1.0, (1e-2, 2.0)) * Matern(
        length_scale=np.ones(3), length_scale_bounds=(1e-2, 1.0), nu=1.5
    )
    noise = noise_level / norm_range
    gp = None
    eff_iters = iters if mode == "plain" else min(iters, sim.max_steps - 9)
    for it in range(eff_iters + 1):
        ya = np.asarray(y, dtype=np.float64)
        train = (it % 10 == 0) and (it < eff_iters)
        gp = GaussianProcessRegressor(
            kernel if (train or gp is None) else gp.kernel_,
            alpha=noise,
            optimizer="fmin_l_bfgs_b" if train else None,
            n_restarts_optimizer=4 if train else 0,
            random_state=int(rng.integers(2 ** 31)),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(np.asarray(X, dtype=np.float64), ya - ya.mean())
        if it == eff_iters:
            break
        mu, sd = gp.predict(scaled, return_std=True)
        if not add_c(int(np.argmax(mu + UCB_BETA * sd))):
            return
    if mode == "plain":
        mu = gp.predict(scaled)
        bi = int(np.argmax(mu))
        final = (int(cand[bi, 0]), int(cand[bi, 1]), int(cand[bi, 2]))
    elif mode == "rtb_nv":
        final = best_nv[0]
    else:
        final = best_lm[0]
    if not sim.done and sim.rel_pos != final:
        sim.move_to(*final)
    if not sim.done:
        sim.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Upstream BEACON GP-BO baseline on 7-fold LOSO split")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("normvar", "run", "export", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--repo", type=Path, required=True)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--cache", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--workers", type=int, default=24)
        p.add_argument("--seed0-only", action="store_true")
    a = ap.parse_args(argv)
    nv_dir = a.out / "normvar"
    epi_dir = a.out / "episodes"
    if a.cmd == "normvar":
        precompute_normvar(a.repo, a.data, a.cache, nv_dir, a.workers)
    elif a.cmd == "verify":
        verify_parity(a.repo, a.data, a.cache, nv_dir)
    elif a.cmd == "run":
        vids = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
        tasks = [(v, str(a.repo), str(a.cache), str(nv_dir), str(epi_dir), a.seed0_only) for v in vids]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for vid in pool.map(_run_volume_beacon, tasks):
                print(f"[{time.time() - t0:6.1f}s] beacon done {vid}", flush=True)
    elif a.cmd == "export":
        export_beacon_logs(epi_dir, a.out / "logs", seed0_only=a.seed0_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
