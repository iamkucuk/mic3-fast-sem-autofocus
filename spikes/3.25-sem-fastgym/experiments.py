"""Day-1 rigor experiments for Challenge 3.25 (closes audit findings H1/H2, tests idea #8 and the CNN).

Subcommands (all CPU):

- ``validate``  Real ``SEMSimulator`` vs table-driven ``FastSim`` on the Day-0 seed-0
                starts (64 per volume). Requires identical (outcome, steps, final
                offset) per episode, and that the real-sim default controller reproduces
                the Day-0 log. Also runs RL through the upstream loop
                (``afas_rl_v2.run_rl_pipeline`` driving the simulator, as in upstream's
                own ``test_simulator_drives_afas_rl_v2_directly``).
- ``run``       Every method/config from every recorded lattice start (exhaustive,
                25,346 starts) at caps 50/25/15 on ``FastSim``.
- ``pd``        Offline phase-diversity jump estimates for every start (+ LOSO stig map).
- ``export``    Writes the committed logs under ``logs/`` (``replay.py`` reads them).

Episode semantics are the upstream ones (see ``fastsim.py`` docstring). Every
controller here is deterministic, so any seeded 64-start subset is an exact subset
of the exhaustive run.
"""

from __future__ import annotations

import os

# Thread limits must be set before numpy / OpenCV load (one thread per worker process).
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

REPO = Path(os.environ.get("SEMFG_REPO", "/tmp/mic3-spike-325"))
DATA = REPO / "data" / "sem_fastgym_v1"
CACHE = REPO / "cache" / "frames_v1"
SEAM_CACHE = REPO / "cache" / "seam_v1"
RUNS = REPO / "runs"
EPI = RUNS / "episodes"
BUNDLE = REPO / "pretrained" / "plain47_64_64_32"
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]
CAPS = (50, 25, 15)
OUTCODE = {"success": "S", "wrong_stop": "W", "truncated": "T", "left_area": "L"}

sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import controller as ctl  # noqa: E402
import fastsim as fs  # noqa: E402

# --------------------------------------------------------------------------- #
# Physics controller configurations (H1: sensitivity sweep, ablations, LOSO grid)
# --------------------------------------------------------------------------- #

DEFAULTS = dict(
    stride2_gain_thresh=0.04, diag_asym_thresh=0.12, diag_peak_asym_thresh=0.20,
    lmax_shoulder_thresh=0.08, coarse_pull_thresh=0.10, coarse_climb_gain=0.05,
    diag2_asym_thresh=0.14, shoulder_coarse_tol=0.02, coarse_fine_drop_tol=0.12,
    max_excursion=6, coarse_push_steps=3,
)
INT_PARAMS = {"max_excursion", "coarse_push_steps"}


def physics_configs() -> dict[str, dict[str, Any]]:
    """name -> kwargs (+ '_score' feature mode). Default first."""
    out: dict[str, dict[str, Any]] = {"default": {}}
    for k, v in DEFAULTS.items():
        for tag, f in (("m50", 0.5), ("p50", 1.5)):
            nv = max(1, int(round(v * f))) if k in INT_PARAMS else round(v * f, 4)
            if k == "coarse_push_steps" and f == 0.5:
                nv = 2  # round(1.5) would tie; take the nearer integer that still differs
            out[f"sens_{k}_{tag}"] = {k: nv}
    out["abl_no_diagonal"] = {"use_diagonal_escape": False}
    out["abl_no_shoulder"] = {"use_shoulder_escape": False}
    out["abl_no_coarse"] = {"use_coarse_escape": False}
    out["abl_no_escapes"] = {"use_diagonal_escape": False, "use_shoulder_escape": False, "use_coarse_escape": False}
    out["score_single_s2"] = {"_score": "s2"}
    out["score_polar_total"] = {"_score": "polar"}
    # LOSO selection grid: 0.5x / 1x / 1.5x on the four constructor thresholds.
    keys = ["stride2_gain_thresh", "diag_asym_thresh", "diag_peak_asym_thresh", "lmax_shoulder_thresh"]
    for fs_ in itertools.product((0.5, 1.0, 1.5), repeat=4):
        if fs_ == (1.0, 1.0, 1.0, 1.0):
            continue
        name = "grid_" + "_".join(f"{f:g}" for f in fs_)
        out[name] = {k: round(DEFAULTS[k] * f, 4) for k, f in zip(keys, fs_)}
    return out


# --------------------------------------------------------------------------- #
# Table loading + score modes
# --------------------------------------------------------------------------- #

_TABLES: dict[str, fs.VolumeTable] = {}
_SCORE_MODE = {"mode": "ms"}
_MODE_METRICS: dict[tuple[str, str], list] = {}


def tables() -> dict[str, fs.VolumeTable]:
    if not _TABLES:
        man = fs.load_manifest(DATA)
        for v in VIDS:
            _TABLES[v] = fs.VolumeTable(v, CACHE, man[v])
        fs.install_patches()
        ctl.compute_physics_metrics = _mode_compute
    return _TABLES


def _mode_compute(img, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
    m = fs._cached_compute(img, scales, coarse_scales)
    mode = _SCORE_MODE["mode"]
    if mode == "ms" or not fs.is_token(img):
        return m
    tab, i = fs._resolve(img)
    key = (tab.vid, mode)
    if key not in _MODE_METRICS:
        alt = tab.phys[:, 6] if mode == "s2" else np.log(np.maximum(tab.rl[:, 1], 1e-12))
        _MODE_METRICS[key] = [
            ctl.PhysicsMetrics(float(a), mm.coarse_score, mm.lmax_score, mm.ellipticity, mm.major_angle_rad, mm.scale_scores)
            for a, mm in zip(alt, tab.metrics)
        ]
    return _MODE_METRICS[key][i]


# --------------------------------------------------------------------------- #
# Methods
# --------------------------------------------------------------------------- #

_POLICY = None


def policy():
    global _POLICY
    if _POLICY is None:
        from afas_rl_v2 import RLPolicy

        _POLICY = RLPolicy(str(BUNDLE))
    return _POLICY


def rl_raw(sim) -> None:
    """Day-0 RL loop (eval_benchmark.py:245-258): act until STOP or the budget ends (truncates)."""
    from afas_rl_v2 import ObservationBuilder

    pol = policy()
    builder = ObservationBuilder(pol.meta)
    last = None
    axis_map = {"Z": 0, "X": 1, "Y": 2}
    while not sim.done:
        obs = builder.build(pol.features(sim.image), last_action=last)
        act = pol.act(obs)
        if act == pol.stop_action:
            sim.stop()
            return
        ax, delta = pol.moves[act]
        d = [0, 0, 0]
        d[axis_map[ax]] = delta
        _, done, _ = sim.step(*d)
        last = act
        if done:
            return


def rl_rtb(sim) -> None:
    """RL + the same wrapper every other method has: keep 1 step in reserve, return to best, stop.

    "Best" = highest value of the policy's own first input feature (steer_lmin_s2),
    fixed before any result was seen. The policy's own STOP is respected.
    """
    from afas_rl_v2 import ObservationBuilder

    pol = policy()
    builder = ObservationBuilder(pol.meta)
    last = None
    axis_map = {"Z": 0, "X": 1, "Y": 2}
    feats = pol.features(sim.image)
    best_pos, best_val = sim.rel_pos, float(feats[0])
    while not sim.done:
        if sim.steps_remaining <= 1:
            if sim.rel_pos != best_pos and sim.steps_remaining >= 1:
                sim.move_to(*best_pos)
            if not sim.done:
                sim.stop()
            return
        obs = builder.build(feats, last_action=last)
        act = pol.act(obs)
        if act == pol.stop_action:
            sim.stop()
            return
        ax, delta = pol.moves[act]
        d = [0, 0, 0]
        d[axis_map[ax]] = delta
        img, done, _ = sim.step(*d)
        last = act
        if done:
            return
        feats = pol.features(img)
        if float(feats[0]) > best_val:
            best_pos, best_val = sim.rel_pos, float(feats[0])


def make_rl_upstream(cap: int, dac_steps: tuple[float, float, float]) -> Callable:
    """Upstream loop: ``afas_rl_v2.run_rl_pipeline(sim, grab_image_fn=sim.grab_image)``.

    Configured as upstream's own simulator test does (explicit DAC steps, zero settle
    delay), with this volume's DAC steps and MAX_STEPS_TO_TAKE = cap - 1 moves (the
    start frame is acquisition 1). The pipeline returns at the budget without
    stopping; the harness then calls ``sim.stop()`` exactly as ``evaluate_controller``
    does, so budget-limited episodes are scored where they ended (never truncated).
    """
    import afas_rl_v2 as afas

    assert dac_steps[1] == dac_steps[2], "pipeline uses one STIG_STEP_DAC for X and Y"

    def _run(sim) -> None:
        old = dict(afas.CONFIG)
        afas.CONFIG.update({
            "Z_STEP_DAC": float(dac_steps[0]), "STIG_STEP_DAC": float(dac_steps[1]),
            "MAX_STEPS_TO_TAKE": cap - 1, "MAX_TIME_SEC": 1e9, "STIG_MAX_DAC": 1e9,
            "SETTLE_T_MIN": 0.0, "SETTLE_ALPHA": 0.0, "VERBOSE": False,
        })
        try:
            stats: dict = {}
            grab = sim.grab_image if hasattr(sim, "grab_image") else (lambda _r=None: sim.image)
            afas.run_rl_pipeline(sim, grab_image_fn=grab, policy=policy(), stats=stats)
            sim._stop_reason = stats.get("stop_reason")
        finally:
            afas.CONFIG.clear()
            afas.CONFIG.update(old)

    return _run


def _patch_prepare_roi() -> None:
    import afas_rl_v2 as afas

    real = afas.prepare_roi
    if getattr(real, "_patched", False):
        return

    def prep(img, hw):
        return img if fs.is_token(img) else real(img, hw)

    prep._patched = True
    afas.prepare_roi = prep


def quadls_polar(sim) -> None:
    """Day-0 quadratic line search on polar_total (eval_benchmark.py), via the feature cache."""
    import eval_benchmark as eb

    global _real_polar
    if _real_polar is None and eb._polar_total_fn is not _polar_cached:
        _real_polar = eb._polar_total_fn
    eb._polar_total_fn = _polar_cached
    eb._quadratic_line_search_polar(sim)


_real_polar = None


def _polar_cached(img):
    if fs.is_token(img):
        tab, i = fs._resolve(img)
        return float(tab.rl[i, 1])
    return _real_polar(img)


def make_physics(cfg: dict[str, Any]) -> Callable:
    kw = {k: v for k, v in cfg.items() if not k.startswith("_")}
    mode = cfg.get("_score", "ms")
    c = ctl.PhysicsAFASController(**kw)

    def _run(sim) -> None:
        _SCORE_MODE["mode"] = mode
        try:
            c(sim)
        finally:
            _SCORE_MODE["mode"] = "ms"

    return _run


# --- coarse-jump initializers (phase diversity / CNN) in front of PhysicsAFAS ---

JUMP_CLIP = 6  # max |jump| per axis in lattice steps (the largest half-extent is 5)


def _split_clip(parts: list[str]) -> tuple[list[str], int]:
    """Remove an optional ``clipN`` token from a spec (bounded first jump: at most N lattice steps
    per axis on the start-time CNN jump; restart jumps keep ``JUMP_CLIP``)."""
    clips = [p for p in parts if p.startswith("clip")]
    if len(clips) > 1:
        raise ValueError(parts)
    rest = [p for p in parts if not p.startswith("clip")]
    return rest, (int(clips[0][4:]) if clips else JUMP_CLIP)


def make_jump_then_physics(dzs: tuple[int, ...], predictor: Callable, *, gate: float = 0.0,
                           phys_kwargs: dict[str, Any] | None = None, jump_clip: int = JUMP_CLIP) -> Callable:
    """Acquire frames at p + (d, 0, 0) for d in dzs, predict the offset to the optimum,
    jump there (1 step whatever the distance), then run frozen PhysicsAFAS with every
    acquired frame as prior. ``predictor(frames, sim) -> (dz, dx, dy) | None``."""
    c = ctl.PhysicsAFASController(**(phys_kwargs or {}))

    def _run(sim) -> None:
        p = sim.rel_pos
        start_img = sim.image  # frame at p, read before any move
        frames, prior = {}, {}
        for d in dzs:
            pos = (p[0] + d, p[1], p[2])
            if d == 0:
                img = start_img
            else:
                img, done, _ = sim.move_to(*pos)
                if done:
                    return
            frames[d] = img
            prior[pos] = ctl.compute_physics_metrics(img)
        pred = predictor([frames[d] for d in dzs], sim)
        sim._cnn_clip = jump_clip
        if pred is not None:
            j = [int(np.clip(round(float(v)), -jump_clip, jump_clip)) for v in pred]
            if sum(abs(v) for v in j) > gate:
                tgt = (p[0] + j[0], p[1] + j[1], p[2] + j[2])
                if tgt not in prior:
                    img, done, _ = sim.move_to(*tgt)
                    if done:
                        return
                    prior[tgt] = ctl.compute_physics_metrics(img)
        c(sim, prior=prior)

    return _run


class _HoldStop:
    """Proxy around a simulator: records every acquired image by episode-relative position,
    turns the controller's ``stop()`` into a no-op, and can hide ``reserve`` steps of budget
    so a later step is still available."""

    def __init__(self, sim, imgs: dict, reserve: int = 0):
        self._sim, self._imgs, self._reserve = sim, imgs, reserve
        self.stop_requested = False

    def __getattr__(self, k):
        return getattr(self._sim, k)

    @property
    def steps_remaining(self):
        return max(0, self._sim.steps_remaining - self._reserve)

    @property
    def done(self):
        return self._sim.done or self.stop_requested

    def move_to(self, rz, rx, ry):
        if self._reserve and self._sim.steps_remaining <= self._reserve:
            return self._sim.image, True, {}  # pretend the budget is over
        out = self._sim.move_to(rz, rx, ry)
        if not out[1]:
            self._imgs[self._sim.rel_pos] = out[0]
        return out

    def stop(self):
        self.stop_requested = True


def make_jump_restart(dzs: tuple[int, ...], predictor: Callable, gate: int,
                      phys_kwargs: dict[str, Any] | None = None, jump_clip: int = JUMP_CLIP) -> Callable:
    """CNN jump -> PhysicsAFAS, then a stop-confidence check (audit H4): acquire the CNN frames
    around the point PhysicsAFAS chose and ask the CNN again. If it predicts a jump of L1 >= gate,
    jump there and search again centred on that point (1 step held in reserve), then stop at
    whichever of the two end points has the higher score. ``phys_kwargs``: PhysicsAFAS thresholds
    (default = Day-0; ``max_excursion=3`` is the leave-session-out choice, audit HIGH-ROI-2).
    ``jump_clip``: per-axis limit of the start-time jump only (kill-test A1); the restart jump keeps
    ``JUMP_CLIP``."""
    c = ctl.PhysicsAFASController(**(phys_kwargs or {}))

    def _acquire(sim, imgs, pos):
        if pos in imgs:
            return imgs[pos], False
        img, done, _ = sim.move_to(*pos)
        if not done:
            imgs[pos] = img
        return img, done

    def _run(sim) -> None:
        imgs: dict = {sim.rel_pos: sim.image}
        p = sim.rel_pos
        frames = []
        for d in dzs:
            img, done = _acquire(sim, imgs, (p[0] + d, p[1], p[2]))
            if done:
                return
            frames.append(img)
        pred = predictor(frames, sim)
        sim._cnn_clip = jump_clip
        if pred is not None:
            j = [int(np.clip(round(float(v)), -jump_clip, jump_clip)) for v in pred]
            if any(j):
                _, done = _acquire(sim, imgs, (p[0] + j[0], p[1] + j[1], p[2] + j[2]))
                if done:
                    return
        proxy = _HoldStop(sim, imgs)
        c(proxy, prior={q: ctl.compute_physics_metrics(im) for q, im in imgs.items()})
        if sim.done:
            return
        q1 = sim.rel_pos
        s1 = ctl.compute_physics_metrics(imgs[q1]).score
        # second opinion needs: missing frames + 1 jump + >= 2 search steps + 1 return step
        need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in dzs) + 4
        if sim.steps_remaining >= need:
            restarted = False
            frames = []
            for d in dzs:
                img, done = _acquire(sim, imgs, (q1[0] + d, q1[1], q1[2]))
                if done:
                    return
                frames.append(img)
            pred = predictor(frames, sim)
            sim._cnn_clip = JUMP_CLIP
            if pred is not None:
                j = [int(np.clip(round(float(v)), -JUMP_CLIP, JUMP_CLIP)) for v in pred]
                if sum(abs(v) for v in j) >= gate:
                    tgt = (q1[0] + j[0], q1[1] + j[1], q1[2] + j[2])
                    if tgt not in imgs:
                        _, done = _acquire(sim, imgs, tgt)
                        if done:
                            return
                    # search centred on the new point only (prior = that frame)
                    proxy2 = _HoldStop(sim, imgs, reserve=1)
                    sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                    c(proxy2, prior=sub)
                    if sim.done:
                        return
                    q2 = sim.rel_pos
                    s2 = ctl.compute_physics_metrics(imgs[q2]).score
                    if s1 >= s2 and q2 != q1:
                        sim.move_to(*q1)
                    restarted = True
            if not restarted and not sim.done and sim.rel_pos != q1:
                sim.move_to(*q1)  # CNN agrees with the stop point: go back to it
        if not sim.done:
            sim.stop()

    return _run


_SEAM_TABLES: dict[str, Any] = {}
_SEAM_MARGIN_SIMS: dict[str, Any] = {}
_SEAM_MARGIN_CACHE: dict[tuple[str, tuple[int, int, int], tuple[int, int, int]], tuple[float, float, bool]] = {}
_SEAM_AXIS_DIRS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
)
SEAM_RESP_FLOOR = 0.3


def live_pair_shift(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, float, bool]:
    """Direct DoG band-pass Hann-windowed phase correlation on two raw uint8 micrographs."""
    import seam_cache as sc

    sh, resp, _dx, _dy, ok = sc.shift_px(img_a, img_b)
    return sh, resp, ok


def table_pair_shift(img_a: np.ndarray, img_b: np.ndarray,
                     seam_dir: Path | None = None,
                     vid_remap: dict[str, str] | None = None) -> tuple[float, float, bool]:
    """Resolve pairwise shift for FastSim frame tokens (or run live registration on raw images).

    Lattice pairs resolve O(1) from ``seam_v1/vol_XX.npz``; any margin pair outside the
    recorded lattice is rendered via ``SEMSimulator._render_at`` and registered with the
    exact same ``seam_cache.shift_px`` (memoized per process; zero silent fallbacks).
    ``vid_remap`` is used only by the shuffled-cache mutation test.
    """
    if not (fs.is_token(img_a) and fs.is_token(img_b)):
        return live_pair_shift(img_a, img_b)
    import seam_cache as sc

    tab_a, ia = fs._resolve(img_a)
    tab_b, ib = fs._resolve(img_b)
    if tab_a.vid != tab_b.vid:
        raise ValueError(f"cross-volume pair registration: {tab_a.vid} vs {tab_b.vid}")
    vid = tab_a.vid
    src_vid = vid_remap[vid] if vid_remap is not None else vid
    sdir = seam_dir or SEAM_CACHE
    tkey = (str(sdir), src_vid)
    if tkey not in _SEAM_TABLES:
        _SEAM_TABLES[tkey] = sc.SeamTable(src_vid, sdir)
    pa, pb = tab_a.offsets[ia], tab_b.offsets[ib]
    got = _SEAM_TABLES[tkey].lookup(pa, pb)
    if got is not None:
        sh, resp = got[0], got[1]
        ok = bool(np.isfinite(sh) and np.isfinite(resp))
        return sh, resp, ok
    if vid_remap is not None:
        # Shuffled mutation test: edge does not exist in the donor volume's lattice.
        return float("nan"), float("nan"), False
    mkey = (vid, pa, pb) if pa < pb else (vid, pb, pa)
    if mkey not in _SEAM_MARGIN_CACHE:
        from sem_fastgym import SEMSimulator

        if vid not in _SEAM_MARGIN_SIMS:
            msim = SEMSimulator(DATA, volume_ids=[vid], max_steps=50, open_world_margin=fs.MARGIN)
            msim.reset(volume_id=vid, start=(0, 0, 0))
            _SEAM_MARGIN_SIMS[vid] = msim
        msim = _SEAM_MARGIN_SIMS[vid]
        sh, resp, _dx, _dy, ok = sc.shift_px(msim._render_at(pa), msim._render_at(pb))  # noqa: SLF001
        _SEAM_MARGIN_CACHE[mkey] = (sh, resp, ok)
    return _SEAM_MARGIN_CACHE[mkey]


def make_seam_jump_restart(
    tau: float,
    k_jump: int,
    dzs: tuple[int, ...],
    predictor: Callable,
    gate: int,
    pair_shift_fn: Callable,
    phys_kwargs: dict[str, Any] | None = None,
    jump_clip: int = JUMP_CLIP,
    resp_floor: float = SEAM_RESP_FLOOR,
) -> Callable:
    """B2 labelled ablation: seam-aware stop audit + inward restart wrapping ``make_jump_restart``.

    Reads ONLY frames already acquired in this episode's own ``imgs`` store (zero extra
    audit acquisitions, zero recording-order or lattice-size inputs, zero wall detector):
    1. Run start-time CNN jump -> PhysicsAFAS (identical to ``make_jump_restart``).
    2. At stop point q1, register ``imgs[q1]`` against each axis neighbour already in ``imgs``
       (DoG band-pass 2/12 px, Hann window, phase correlation; ignore response < 0.3).
    3. If the largest shift is >= ``tau`` px, jump ``k_jump`` steps in the direction of that
       shifted neighbour and run a fresh PhysicsAFAS search with 1 step reserved; stop at
       whichever of q1 or q2 has the higher focus score.
    4. If no seam is found, run the existing CNN re-check and restart unchanged.
    """
    c = ctl.PhysicsAFASController(**(phys_kwargs or {}))

    def _acquire(sim, imgs, pos):
        if pos in imgs:
            return imgs[pos], False
        img, done, _ = sim.move_to(*pos)
        if not done:
            imgs[pos] = img
        return img, done

    def _run(sim) -> None:
        imgs: dict = {sim.rel_pos: sim.image}
        p = sim.rel_pos
        frames = []
        for d in dzs:
            img, done = _acquire(sim, imgs, (p[0] + d, p[1], p[2]))
            if done:
                return
            frames.append(img)
        pred = predictor(frames, sim)
        sim._cnn_clip = jump_clip
        if pred is not None:
            j = [int(np.clip(round(float(v)), -jump_clip, jump_clip)) for v in pred]
            if any(j):
                _, done = _acquire(sim, imgs, (p[0] + j[0], p[1] + j[1], p[2] + j[2]))
                if done:
                    return
        proxy = _HoldStop(sim, imgs)
        c(proxy, prior={q: ctl.compute_physics_metrics(im) for q, im in imgs.items()})
        if sim.done:
            return
        q1 = sim.rel_pos
        s1 = ctl.compute_physics_metrics(imgs[q1]).score

        # Step 1-2: Seam audit using ONLY axis neighbours already in imgs
        best_shift = -1.0
        best_resp = -1.0
        best_dir = None
        failed_regs = 0
        for dz, dx, dy in _SEAM_AXIS_DIRS:
            nb = (q1[0] + dz, q1[1] + dx, q1[2] + dy)
            if nb not in imgs:
                continue
            sh, resp, ok = pair_shift_fn(imgs[q1], imgs[nb])
            if not ok:
                failed_regs += 1
                continue
            if resp >= resp_floor and sh > best_shift:
                best_shift = sh
                best_resp = resp
                best_dir = (dz, dx, dy)

        try:
            sim._seam_triggered = bool(best_dir is not None and best_shift >= tau)
            sim._seam_restarted = False
            sim._seam_shift = float(best_shift)
            sim._seam_resp = float(best_resp)
            sim._seam_failed_regs = int(failed_regs)
        except AttributeError:
            pass

        # Step 3-4: If a seam touches q1, jump k_jump steps past the seam and re-search
        if best_dir is not None and best_shift >= tau:
            tgt = (q1[0] + k_jump * best_dir[0], q1[1] + k_jump * best_dir[1], q1[2] + k_jump * best_dir[2])
            if sim.steps_remaining >= 2:
                img, done, _ = sim.move_to(*tgt)
                if done:
                    return
                imgs[sim.rel_pos] = img
                try:
                    sim._seam_restarted = True
                except AttributeError:
                    pass
                proxy2 = _HoldStop(sim, imgs, reserve=1)
                sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                c(proxy2, prior=sub)
                if sim.done:
                    return
                q2 = sim.rel_pos
                s2 = ctl.compute_physics_metrics(imgs[q2]).score
                if s1 >= s2 and q2 != q1:
                    sim.move_to(*q1)
            if not sim.done:
                sim.stop()
            return

        # Step 5: No seam found -> existing CNN re-check unchanged
        need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in dzs) + 4
        if sim.steps_remaining >= need:
            restarted = False
            frames = []
            for d in dzs:
                img, done = _acquire(sim, imgs, (q1[0] + d, q1[1], q1[2]))
                if done:
                    return
                frames.append(img)
            pred = predictor(frames, sim)
            sim._cnn_clip = JUMP_CLIP
            if pred is not None:
                j = [int(np.clip(round(float(v)), -JUMP_CLIP, JUMP_CLIP)) for v in pred]
                if sum(abs(v) for v in j) >= gate:
                    tgt = (q1[0] + j[0], q1[1] + j[1], q1[2] + j[2])
                    if tgt not in imgs:
                        _, done = _acquire(sim, imgs, tgt)
                        if done:
                            return
                    proxy2 = _HoldStop(sim, imgs, reserve=1)
                    sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                    c(proxy2, prior=sub)
                    if sim.done:
                        return
                    q2 = sim.rel_pos
                    s2 = ctl.compute_physics_metrics(imgs[q2]).score
                    if s1 >= s2 and q2 != q1:
                        sim.move_to(*q1)
                    restarted = True
            if not restarted and not sim.done and sim.rel_pos != q1:
                sim.move_to(*q1)
        if not sim.done:
            sim.stop()

    return _run


_PRED_TABLES: dict[str, dict[tuple[str, tuple[int, int, int]], tuple[float, float, float]]] = {}


def table_predictor(name: str, dzs: tuple[int, ...]) -> Callable:
    """Look up a precomputed jump (CNN or PD) by the frames' setpoint. The table holds
    the model output for exactly these frames, so this equals running the model live."""

    def _pred(frames, sim):
        tab, i = fs._resolve(frames[0])
        o = tab.offsets[i]
        p_abs = (o[0] - dzs[0], o[1], o[2])
        pred = _PRED_TABLES[name][(tab.vid, p_abs)]  # KeyError = a CNN query with no table entry: fail loud
        _record_cnn(sim, p_abs, pred)
        return pred

    return _pred


def _record_cnn(sim, p_abs, pred) -> None:
    """Remember the last CNN query (absolute point, output) for the stop-confidence flag. Only
    frames the episode paid for were used to produce it."""
    try:
        sim._cnn_last = (p_abs, pred)
    except AttributeError:
        pass


def load_pred_table(name: str, path: Path) -> None:
    tab: dict = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            tab[(r["volume_id"], (int(r["z"]), int(r["x"]), int(r["y"])))] = (
                None if r["pred_dz"] == "" else (float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"]))
            )
    if name.startswith("cnn_"):
        # open-area points that are not lattice starts: local CPU outputs of the same ONNX files
        # (sota_baselines.precompute); lattice starts keep the Colab GPU outputs above.
        import sota_baselines as sb

        extra = sb.merge_cnn_margin(RUNS, name[4:])
        assert not (set(extra) & set(tab)), "margin table overlaps the lattice table"
        tab.update(extra)
    _PRED_TABLES[name] = tab


# --------------------------------------------------------------------------- #
# Method registry
# --------------------------------------------------------------------------- #

def build_method(spec: str, cap: int, tab: fs.VolumeTable) -> Callable:
    if spec == "rl_raw":
        return rl_raw
    if spec == "rl_rtb":
        return rl_rtb
    if spec == "rl_upstream":
        _patch_prepare_roi()
        return make_rl_upstream(cap, tab.dac_steps)
    if spec == "quadls_polar":
        return quadls_polar
    if spec.startswith("phys:"):
        return make_physics(physics_configs()[spec[5:]])
    if spec.startswith("seam:"):
        # seam:t<tau>:k<k>:restart:<pred_table_name>:<variant>:<gate>[:<physics config name>][:clip<N>]
        parts, clip = _split_clip(spec.split(":"))
        if not (parts[1].startswith("t") and parts[2].startswith("k") and parts[3] == "restart"):
            raise ValueError(spec)
        tau = float(parts[1][1:])
        k_jump = int(parts[2][1:])
        name, variant, gate = parts[4], parts[5], parts[6]
        kw = physics_configs()[parts[7]] if len(parts) > 7 else {}
        from cnn_jump import VARIANTS

        dzs = VARIANTS[variant]
        if name not in _PRED_TABLES:
            load_pred_table(name, RUNS / f"pred_{name}.csv")
        return make_seam_jump_restart(
            tau, k_jump, dzs, table_predictor(name, dzs), int(gate),
            table_pair_shift, phys_kwargs=kw, jump_clip=clip,
        )
    if spec.startswith("restart:"):
        # restart:<pred_table_name>:<variant>:<gate>[:<physics config name>][:clip<N>]
        parts, clip = _split_clip(spec.split(":"))
        name, variant, gate = parts[1], parts[2], parts[3]
        kw = physics_configs()[parts[4]] if len(parts) > 4 else {}
        from cnn_jump import VARIANTS

        dzs = VARIANTS[variant]
        if name not in _PRED_TABLES:
            load_pred_table(name, RUNS / f"pred_{name}.csv")
        return make_jump_restart(dzs, table_predictor(name, dzs), int(gate), phys_kwargs=kw, jump_clip=clip)
    if spec.startswith("cnniter:"):
        # cnniter:<variant>:<max_iter|all>:<plain|rtb>  (DeepFocus-style, no PhysicsAFAS)
        import sota_baselines as sb
        from cnn_jump import VARIANTS

        _, variant, iters, wrap = spec.split(":")
        name = f"cnn_{variant}"
        if name not in _PRED_TABLES:
            load_pred_table(name, RUNS / f"pred_{name}.csv")
        dzs = VARIANTS[variant]
        return sb.make_cnn_iter(dzs, table_predictor(name, dzs), None if iters == "all" else int(iters),
                                wrap == "rtb", _score)
    if spec.startswith("mapfost:"):
        # mapfost:<held-out session>:<k>:<max_iter>:<direct|visit>:<plain|rtb>
        import sota_baselines as sb

        _, held, k, iters, mode, wrap = spec.split(":")
        cal = mapfost_calibration(held)[int(k)]
        est = sb.table_estimator(mapfost_tables(), cal["k_index"], cal["na_index"])
        return sb.make_mapfost(est, cal["A"], int(k), int(iters), mode, wrap == "rtb", _score)
    if spec.startswith("jump:"):
        # jump:<pred_table_name>:<variant>[:<physics config name>][:clip<N>]
        parts, clip = _split_clip(spec.split(":"))
        name, variant = parts[1], parts[2]
        kw = physics_configs()[parts[3]] if len(parts) > 3 else {}
        from cnn_jump import VARIANTS

        dzs = VARIANTS[variant]
        if name not in _PRED_TABLES:
            load_pred_table(name, RUNS / f"pred_{name}.csv")
        return make_jump_then_physics(dzs, table_predictor(name, dzs), phys_kwargs=kw, jump_clip=clip)
    raise ValueError(spec)


def _score(img) -> float:
    return ctl.compute_physics_metrics(img).score


_MAPFOST: dict[str, Any] = {}


def mapfost_tables() -> dict:
    import sota_baselines as sb

    if "tabs" not in _MAPFOST:
        _MAPFOST["tabs"] = {v: sb.MapfostTable(RUNS / "mapfost" / f"{v}.npz") for v in VIDS}
    return _MAPFOST["tabs"]


def mapfost_calibration(held: str) -> dict:
    """Calibration fitted on the 6 sessions other than ``held`` (leave-session-out)."""
    import sota_baselines as sb

    key = f"cal:{held}"
    if key not in _MAPFOST:
        man = fs.load_manifest(DATA)
        train = [v for v in VIDS if man[v]["acquired_date"] != held]
        assert len(train) < len(VIDS), held
        _MAPFOST[key] = sb.fit_calibration(mapfost_tables(), train)
    return _MAPFOST[key]


def episode_flags(sim, tab) -> tuple[int, int]:
    """Stop-confidence signals from frames the episode paid for (audit HIGH-ROI-4).

    - ``peak_unverified`` (0/1): the stop point does not have all 6 axis neighbours acquired with a
      lower lmin_ms score than its own (or the episode left the area).
    - ``cnn_l1`` (-1 = no CNN query): L1 distance between the stop point and the target of the last
      CNN prediction made in the episode, clipped as the controller clipped that jump.
    """
    final = sim._pos
    acq = set(sim.trace) if sim.outcome != "left_area" else set(sim.trace[:-1])
    if sim.outcome == "left_area" or final not in tab.index:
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
    last = getattr(sim, "_cnn_last", None)
    if last is None or last[1] is None:
        cl = -1
    else:
        p_abs, pred = last
        clip = getattr(sim, "_cnn_clip", JUMP_CLIP)
        j = [int(np.clip(round(float(v)), -clip, clip)) for v in pred]
        cl = sum(abs(final[a] - (p_abs[a] + j[a])) for a in range(3))
    return unver, cl


def _flagged(spec: str) -> bool:
    return spec.startswith(("jump:cnn", "restart:", "cnniter:", "seam:"))


def _episodes_worker(task):
    spec, cap, vid = task
    tabs = tables()
    tab = tabs[vid]
    fn = build_method(spec, cap, tab)
    starts = tab.lattice_starts()
    rows = np.zeros((len(starts), 8), dtype=np.int16)
    flags = np.zeros((len(starts), 2), dtype=np.int16) if _flagged(spec) else None
    seam_info = np.zeros((len(starts), 5), dtype=np.float32) if spec.startswith("seam:") else None
    for k, st in enumerate(starts):
        sim = fs.FastSim(tab, cap)
        sim.reset(st)
        fn(sim)
        harness_stop = 0
        if not sim.done:
            sim.stop()
            harness_stop = 1
        r = sim.result_row()
        rows[k] = (*st, "SWTL".index(OUTCODE[r["outcome"]]), r["steps"], r["path_l1"], r["final_l1"], harness_stop)
        if flags is not None:
            flags[k] = episode_flags(sim, tab)
        if seam_info is not None:
            seam_info[k] = (
                float(getattr(sim, "_seam_triggered", False)),
                float(getattr(sim, "_seam_restarted", False)),
                float(getattr(sim, "_seam_shift", -1.0)),
                float(getattr(sim, "_seam_resp", -1.0)),
                float(getattr(sim, "_seam_failed_regs", 0)),
            )
    return vid, rows, flags, seam_info


def run_specs(specs: list[str], caps=CAPS, workers: int = 6, force: bool = False) -> None:
    EPI.mkdir(parents=True, exist_ok=True)
    todo = [(s, c) for s in specs for c in caps
            if force or not (EPI / f"{s.replace(':', '__')}__cap{c}.npz").is_file()]
    if not todo:
        return
    tasks = [(s, c, v) for s, c in todo for v in VIDS]
    t0 = time.time()
    results: dict[tuple[str, int], dict[str, np.ndarray]] = {k: {} for k in todo}
    fl: dict[tuple[str, int], dict[str, np.ndarray]] = {k: {} for k in todo}
    si: dict[tuple[str, int], dict[str, np.ndarray]] = {k: {} for k in todo}
    with ProcessPoolExecutor(max_workers=workers, initializer=tables) as pool:
        futs = {pool.submit(_episodes_worker, t): t for t in tasks}
        done_n = 0
        for f in futs:
            s, c, v = futs[f]
            vid, rows, flags, seam_info = f.result()
            results[(s, c)][vid] = rows
            fl[(s, c)][vid] = flags
            si[(s, c)][vid] = seam_info
            done_n += 1
            if len(results[(s, c)]) == len(VIDS):
                arr = np.concatenate([results[(s, c)][v] for v in VIDS])
                vol = np.concatenate([[VIDS.index(v)] * len(results[(s, c)][v]) for v in VIDS]).astype(np.int8)
                extra = {}
                if fl[(s, c)][VIDS[0]] is not None:
                    extra["flags"] = np.concatenate([fl[(s, c)][v] for v in VIDS])
                if si[(s, c)][VIDS[0]] is not None:
                    extra["seam_info"] = np.concatenate([si[(s, c)][v] for v in VIDS])
                np.savez_compressed(EPI / f"{s.replace(':', '__')}__cap{c}.npz", rows=arr, vol=vol, **extra)
                ex = float((arr[:, 3] == 0).mean())
                print(f"[{time.time() - t0:7.1f}s] {s:40s} cap={c:2d} exact={ex:.4f} n={len(arr)}", flush=True)


# --------------------------------------------------------------------------- #
# Validation: real SEMSimulator vs FastSim on the Day-0 seed-0 starts
# --------------------------------------------------------------------------- #

def _real_worker(task):
    spec, cap, vid, seed, n_starts = task
    import eval_benchmark as eb
    from sem_fastgym import evaluate_controller

    man = fs.load_manifest(DATA)
    row = man[vid]
    dac = (float(row["step_dz_dac"]), float(row["step_dsx_dac"]), float(row["step_dsy_dac"]))
    if spec == "rl_upstream":
        fn = make_rl_upstream(cap, dac)
    elif spec == "rl_raw":
        fn = rl_raw
    elif spec == "rl_rtb":
        fn = rl_rtb
    elif spec == "quadls_polar":
        fn = quadls_polar  # falls back to the real polar_total for real images
    elif spec.startswith("phys:"):
        cfg = physics_configs()[spec[5:]]
        fn = ctl.PhysicsAFASController(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    elif spec.startswith("pdlive:"):
        fn = make_jump_then_physics((-2, 0, 2), pd_live_predictor(spec.split(":")[1]))
    elif spec.startswith("cnnlive:"):
        from cnn_jump import VARIANTS

        # cnnlive:<variant>[:<physics config name>][:clip<N>]
        parts, clip = _split_clip(spec.split(":"))
        variant = parts[1]
        kw = physics_configs()[parts[2]] if len(parts) > 2 else {}
        fn = make_jump_then_physics(VARIANTS[variant], cnn_live_predictor(variant, row["acquired_date"]), phys_kwargs=kw,
                                    jump_clip=clip)
    elif spec.startswith("seamlive:"):
        from cnn_jump import VARIANTS

        # seamlive:t<tau>:k<k>:restartlive:<variant>:<gate>[:<physics config name>][:clip<N>]
        parts, clip = _split_clip(spec.split(":"))
        if not (parts[1].startswith("t") and parts[2].startswith("k") and parts[3] == "restartlive"):
            raise ValueError(spec)
        tau = float(parts[1][1:])
        k_jump = int(parts[2][1:])
        variant, gate = parts[4], parts[5]
        kw = physics_configs()[parts[6]] if len(parts) > 6 else {}
        fn = make_seam_jump_restart(
            tau, k_jump, VARIANTS[variant], cnn_live_predictor(variant, row["acquired_date"]),
            int(gate), live_pair_shift, phys_kwargs=kw, jump_clip=clip,
        )
    elif spec.startswith("restartlive:"):
        from cnn_jump import VARIANTS

        # restartlive:<variant>:<gate>[:<physics config name>][:clip<N>]
        parts, clip = _split_clip(spec.split(":"))
        variant, gate = parts[1], parts[2]
        kw = physics_configs()[parts[3]] if len(parts) > 3 else {}
        fn = make_jump_restart(VARIANTS[variant], cnn_live_predictor(variant, row["acquired_date"]), int(gate),
                               phys_kwargs=kw, jump_clip=clip)
    elif spec.startswith("cnniterlive:"):
        import sota_baselines as sb
        from cnn_jump import VARIANTS

        _, variant, iters, wrap = spec.split(":")
        fn = sb.make_cnn_iter(VARIANTS[variant], cnn_live_predictor(variant, row["acquired_date"]),
                              None if iters == "all" else int(iters), wrap == "rtb", _score)
    elif spec.startswith("mapfostlive:"):
        import sota_baselines as sb

        # mapfostlive:<k>:<max_iter>:<direct|visit>:<plain|rtb>; est_aberr runs on the real frames
        _, k, iters, mode, wrap = spec.split(":")
        cal = mapfost_calibration(row["acquired_date"])[int(k)]
        fn = sb.make_mapfost(sb.live_estimator(cal["na"]), cal["A"], int(k), int(iters), mode, wrap == "rtb", _score)
    else:
        raise ValueError(spec)
    res = evaluate_controller(fn, DATA, volumes=[vid], max_steps=cap, open_world_margin=2,
                              max_starts_per_volume=n_starts, seed=seed)
    return vid, [(tuple(e["start_offset"]), e["outcome"], e["steps"], tuple(e["final_offset"])) for e in res["episodes"]]


def _fast_spec(spec: str, tab) -> str:
    """Table-simulator spec that must reproduce a real-simulator spec episode by episode."""
    parts, clip = _split_clip(spec.split(":"))
    sfx = f":clip{clip}" if clip != JUMP_CLIP else ""
    if spec.startswith("pdlive:"):
        return f"jump:{parts[1]}:pm2"
    if spec.startswith("cnnlive:"):
        return f"jump:cnn_{parts[1]}:{parts[1]}" + (f":{parts[2]}" if len(parts) > 2 else "") + sfx
    if spec.startswith("seamlive:"):
        # seamlive:t<tau>:k<k>:restartlive:<variant>:<gate>[:<phys>][:clip<N>]
        return (f"seam:{parts[1]}:{parts[2]}:restart:cnn_{parts[4]}:{parts[4]}:{parts[5]}"
                + (f":{parts[6]}" if len(parts) > 6 else "") + sfx)
    if spec.startswith("restartlive:"):
        return f"restart:cnn_{parts[1]}:{parts[1]}:{parts[2]}" + (f":{parts[3]}" if len(parts) > 3 else "") + sfx
    if spec.startswith("cnniterlive:"):
        return "cnniter:" + ":".join(parts[1:])
    if spec.startswith("mapfostlive:"):
        return f"mapfost:{tab.session}:" + ":".join(parts[1:])
    return spec


def validate(specs: list[str], caps=CAPS, workers: int = 6, seed: int = 0, n_starts: int = 64,
             out: Path | None = None) -> dict:
    """Run specs on the real simulator and compare per episode with FastSim.
    Appends each (spec, cap) result to ``out`` as soon as it is done."""
    tabs = tables()
    report = json.loads(out.read_text()) if (out and out.is_file()) else {}
    for spec in specs:
        for cap in caps:
            t0 = time.time()
            with ProcessPoolExecutor(max_workers=workers) as pool:
                real = dict(pool.map(_real_worker, [(spec, cap, v, seed, n_starts) for v in VIDS]))
            dt = time.time() - t0
            n = mism = succ = 0
            examples = []
            for vid in VIDS:
                tab = tabs[vid]
                fn = build_method(_fast_spec(spec, tab), cap, tab)
                for st, outc, steps, fin in real[vid]:
                    sim = fs.FastSim(tab, cap)
                    sim.reset(st)
                    fn(sim)
                    if not sim.done:
                        sim.stop()
                    r = sim.result_row()
                    n += 1
                    succ += outc == "success"
                    if (r["outcome"], r["steps"], r["final"]) != (outc, steps, fin):
                        mism += 1
                        if len(examples) < 20:
                            examples.append({"vid": vid, "start": st, "real": [outc, steps, fin], "fast": [r["outcome"], r["steps"], r["final"]]})
            key = f"{spec}@cap{cap}"
            report[key] = {"episodes": n, "real_exact": round(succ / n, 4), "mismatches": mism,
                           "real_wall_sec": round(dt, 1), "examples": examples}
            print(key, json.dumps(report[key]), flush=True)
            if out:
                out.write_text(json.dumps(report, indent=1))
    return report


# --------------------------------------------------------------------------- #
# Phase diversity (idea #8): physics estimate of (e, B) from frames at p-2z, p, p+2z
# --------------------------------------------------------------------------- #

PD_DELTA = 2
PD_SNR = 3.0  # use a bin only if its power exceeds PD_SNR x the white-noise floor in all 3 frames
PD_MIN_BINS = 6
PD_MAX = 6.0


def pd_estimate(specs: list[np.ndarray], floors: list[float], mom: np.ndarray) -> tuple[float, float, float, float] | None:
    """Return (e, b, c, n_bins) where e = signed z offset from focus in lattice units and
    (b, c) = astigmatism in the same units, from Gaussian-probe power-spectrum ratios.

    log(P_j / P_0)(k) = const - 4 pi^2 k^T (Sigma_j - Sigma_0) k   (object cancels)
    Sigma(e) = s^2 [(e^2 + b^2 + c^2) I + 2 e [[b, c], [c, -b]]] + sigma0^2 I
    """
    s_m, s_0, s_p = specs
    f_m, f_0, f_p = floors
    ok = (s_m > PD_SNR * f_m) & (s_0 > PD_SNR * f_0) & (s_p > PD_SNR * f_p)
    if ok.sum() < PD_MIN_BINS:
        return None
    l_m = np.log(s_m[ok] - f_m)
    l_0 = np.log(s_0[ok] - f_0)
    l_p = np.log(s_p[ok] - f_p)
    A = np.column_stack([np.ones(ok.sum()), -4 * np.pi ** 2 * mom[ok]])  # (const, Dxx, 2Dxy-coef, Dyy)
    sol_p, *_ = np.linalg.lstsq(A, l_p - l_0, rcond=None)
    sol_m, *_ = np.linalg.lstsq(A, l_m - l_0, rcond=None)
    # mom columns are (kx^2, 2 kx ky, ky^2) -> coefficients are (Dxx, Dxy, Dyy)
    dxx_p, dxy_p, dyy_p = sol_p[1:]
    dxx_m, dxy_m, dyy_m = sol_m[1:]
    t_p = 0.5 * (dxx_p + dyy_p)
    t_m = 0.5 * (dxx_m + dyy_m)
    ssum = t_p + t_m  # = 2 s^2 Delta^2 under the model; must be > 0
    if ssum <= 0:
        return None
    e = PD_DELTA * (t_p - t_m) / (2.0 * ssum)
    s2 = ssum / (2.0 * PD_DELTA ** 2)
    b = ((0.5 * (dxx_p - dyy_p)) - (0.5 * (dxx_m - dyy_m))) / (4.0 * s2 * PD_DELTA)
    c = (dxy_p - dxy_m) / (4.0 * s2 * PD_DELTA)
    # Physical-range gate, added AFTER the ungated run (which missed by >2 on 89% of jumps over
    # all 40 volumes, raw estimates in the tens). Value set once from the lattice size (largest
    # half-extent 5, +1) and not tuned further: beyond it the Gaussian-probe fit has broken down.
    if not (abs(e) <= PD_MAX and abs(b) <= PD_MAX and abs(c) <= PD_MAX):
        return None
    return float(e), float(b), float(c), float(ok.sum())


def pd_table() -> list[list]:
    """(vid, z, x, y, e, b, c, n_bins) for every lattice start; None fields when the fit fails."""
    tabs = tables()
    mom = fs.pd_bin_moments()
    rows = []
    for vid in VIDS:
        tab = tabs[vid]
        for st in tab.lattice_starts():
            idx = [tab.index[(st[0] + d, st[1], st[2])] for d in (-PD_DELTA, 0, PD_DELTA)]
            est = pd_estimate([tab.spec[i] for i in idx], [tab.floor[i] for i in idx], mom)
            rows.append([vid, *st, *(est if est else (None,) * 4)])
    return rows


def pd_fit_and_predict(rows: list[list], man: dict) -> tuple[list[list], dict]:
    """Leave-one-session-out: fit the stig map W (DAC units) and a z gain on 6 sessions,
    predict the held-out one. Pure-physics z (gain 1) is reported alongside."""
    tabs = tables()
    sess = {v: man[v]["acquired_date"] for v in VIDS}
    preds, report = [], {}
    for held in sorted(set(sess.values())):
        tr = [r for r in rows if sess[r[0]] != held and r[4] is not None]
        te = [r for r in rows if sess[r[0]] == held]
        # features in DAC units: (b, c) * dz_dac ; targets: -(x, y) * stig_dac, -z
        X = np.array([[r[5] * tabs[r[0]].dac_steps[0], r[6] * tabs[r[0]].dac_steps[0]] for r in tr])
        Y = np.array([[-r[2] * tabs[r[0]].dac_steps[1], -r[3] * tabs[r[0]].dac_steps[2]] for r in tr])
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        ez = np.array([r[4] for r in tr])
        tz = np.array([-r[1] for r in tr], dtype=float)
        gz = float(np.dot(-ez, tz) / max(np.dot(ez, ez), 1e-9))  # least-squares z gain (pure physics = 1)
        report[held] = {"W": W.round(4).tolist(), "z_gain": round(gz, 4), "n_train": len(tr)}
        for r in te:
            vid, z, x, y = r[:4]
            if r[4] is None:
                preds.append([vid, z, x, y, "", "", "", "", "", ""])
                continue
            bc = np.array([r[5], r[6]]) * tabs[vid].dac_steps[0]
            sx, sy = (bc @ W) / np.array(tabs[vid].dac_steps[1:])
            preds.append([vid, z, x, y, round(-r[4], 4), round(float(sx), 4), round(float(sy), 4),
                          round(-gz * r[4], 4), round(float(sx), 4), round(float(sy), 4)])
    return preds, report


def jump_error_report(pred_path: Path, man: dict, cols=("pred_dz", "pred_dx", "pred_dy")) -> dict:
    out: dict[str, Any] = {}
    by_s: dict[str, list] = {}
    with pred_path.open() as fh:
        for r in csv.DictReader(fh):
            s = man[r["volume_id"]]["acquired_date"]
            if r[cols[0]] == "":
                by_s.setdefault(s, []).append(None)
                continue
            z, x, y = int(r["z"]), int(r["x"]), int(r["y"])
            j = [int(np.clip(round(float(r[c])), -JUMP_CLIP, JUMP_CLIP)) for c in cols]
            by_s.setdefault(s, []).append(abs(z + j[0]) + abs(x + j[1]) + abs(y + j[2]))
    allv = []
    for s, v in sorted(by_s.items()):
        ok = [e for e in v if e is not None]
        allv += ok
        out[s] = {"n": len(v), "fit_failed": len(v) - len(ok),
                  "miss_gt2": round(float(np.mean([e > 2 for e in ok])), 4) if ok else None,
                  "mean_residual_l1": round(float(np.mean(ok)), 3) if ok else None,
                  "exact_landing": round(float(np.mean([e == 0 for e in ok])), 4) if ok else None}
    out["all"] = {"n": len(allv), "miss_gt2": round(float(np.mean([e > 2 for e in allv])), 4),
                  "mean_residual_l1": round(float(np.mean(allv)), 3)}
    return out


# Live predictors (real images) for real-simulator spot checks -----------------

def pd_live_predictor(name: str) -> Callable:
    """Live PD on real frames with the LOSO map fitted without this volume's session."""
    rep = json.loads((RUNS / "pd_loso_fit.json").read_text())
    man = fs.load_manifest(DATA)
    mom = fs.pd_bin_moments()

    def _pred(frames, sim):
        specs, floors = zip(*[fs.pd_frame_spectrum(f) for f in frames])
        est = pd_estimate(list(specs), list(floors), mom)
        if est is None:
            return None
        e, b, c, _ = est
        row = man[sim.volume_id]
        W = np.array(rep[row["acquired_date"]]["W"])
        gz = 1.0 if name == "pd_phys" else rep[row["acquired_date"]]["z_gain"]
        dz = float(row["step_dz_dac"])
        sx, sy = (np.array([b, c]) * dz) @ W / np.array([float(row["step_dsx_dac"]), float(row["step_dsy_dac"])])
        return (-gz * e, float(sx), float(sy))

    return _pred


def cnn_live_predictor(variant: str, held_session: str) -> Callable:
    import onnxruntime as ort
    from cnn_jump import preprocess

    sess = ort.InferenceSession(str(RUNS / "cnn" / f"cnn_{variant}_{held_session}.onnx"), providers=["CPUExecutionProvider"])

    def _pred(frames, sim):
        x = preprocess(list(frames))[None]
        return tuple(float(v) for v in sess.run(None, {"x": x})[0][0])

    return _pred


# --------------------------------------------------------------------------- #
# Export committed logs (read by replay.py, standard library only)
# --------------------------------------------------------------------------- #

HEADLINE = [
    "phys:default", "rl_raw", "rl_upstream", "rl_rtb", "quadls_polar",
    "jump:pd_phys:pm2", "jump:pd_cal:pm2", "jump:pd_phys_zonly:pm2",
    "jump:cnn_pm2:pm2", "jump:cnn_p2:p2",
    "jump:pd_phys:pm2:sens_max_excursion_m50", "jump:cnn_pm2:pm2:sens_max_excursion_m50",
    "jump:cnn_p2:p2:sens_max_excursion_m50", "phys:sens_max_excursion_m50",
]
# H4 stop-confidence restart, one spec per gate. Exported per volume only: adding them to the
# per-episode file would push logs/ over the 2 MB budget.
RESTART = [f"restart:cnn_pm2:pm2:{g}" for g in (2, 3, 4, 6)]
# Wave 3: restart with the leave-session-out thresholds (max_excursion = 3), audit HIGH-ROI-2
RESTART_ME3 = [f"restart:cnn_pm2:pm2:{g}:sens_max_excursion_m50" for g in (2, 3, 4, 6)]
# Wave 3: iterated pure CNN, DeepFocus-style, no PhysicsAFAS (audit BLOCKER-2)
CNNITER = [f"cnniter:{v}:{i}:{w}" for v in ("pm2", "p2") for i in ("3", "all") for w in ("plain", "rtb")]
# Wave 3: MAPFoSt, calibration fitted per held-out session (audit BLOCKER-2)
SESSIONS = ("2026-03-29", "2026-04-03", "2026-08-24", "2026-08-27", "2026-10-08", "2026-10-29", "2026-10-31")
MAPFOST = [f"mapfost:{h}:{k}:{i}:{m}:{w}" for h in SESSIONS for k in (1, 2) for i in (3, 5)
           for m in ("direct", "visit") for w in ("plain", "rtb")]
# Kill-test A1 (2026-12-15): the 10 committed CNN composites with the start-time jump bounded to
# 2, 3 or 4 lattice steps per axis (the committed ones use JUMP_CLIP = 6)
CLIPPED = [f"{b}:clip{k}" for k in (2, 3, 4) for b in
           ["jump:cnn_pm2:pm2", "jump:cnn_pm2:pm2:sens_max_excursion_m50"] + RESTART + RESTART_ME3]
# B2 labelled ablation (2026-12-15): 4 fixed seam-aware stop-audit + inward-restart candidates
# (tau in {12, 18} px, k in {2, 3} steps, response >= 0.3), pre-registered before any B2 run.
SEAM_SPECS = [
    "seam:t12:k2:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
    "seam:t12:k3:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
    "seam:t18:k2:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
    "seam:t18:k3:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
]
# Methods that get interior / seed-0 aggregates (pervolume_strata.csv.gz)
STRATA = (["phys:default", "phys:sens_max_excursion_m50", "rl_raw", "rl_upstream", "rl_rtb", "quadls_polar",
           "jump:cnn_pm2:pm2", "jump:cnn_p2:p2", "jump:cnn_pm2:pm2:sens_max_excursion_m50",
           "jump:cnn_p2:p2:sens_max_excursion_m50"] + RESTART + RESTART_ME3 + CNNITER + CLIPPED + SEAM_SPECS)
FLAGGED = ["jump:cnn_pm2:pm2", "jump:cnn_pm2:pm2:sens_max_excursion_m50"] + RESTART + RESTART_ME3 + CNNITER


def _load_epi(spec: str, cap: int):
    f = EPI / f"{spec.replace(':', '__')}__cap{cap}.npz"
    if not f.is_file():
        return None
    d = np.load(f)
    return d["rows"], d["vol"]


def export(out: Path) -> None:
    from sem_fastgym.benchmark import _sample_starts

    out.mkdir(parents=True, exist_ok=True)
    tabs = tables()
    specs = ([f"phys:{k}" for k in physics_configs()] + [h for h in HEADLINE if not h.startswith("phys:")] + RESTART
             + RESTART_ME3 + CNNITER + MAPFOST + CLIPPED + SEAM_SPECS)
    # 1) per-volume aggregates for every method/config/cap
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["method", "cap", "volume", "n", "success", "wrong_stop", "truncated", "left_area",
                "sum_steps", "sum_path_l1", "sum_final_l1", "sum_fail_l1", "within1", "harness_stops"])
    missing = []
    for spec in specs:
        for cap in CAPS:
            got = _load_epi(spec, cap)
            if got is None:
                missing.append(f"{spec}@{cap}")
                continue
            rows, vol = got
            for vi, vid in enumerate(VIDS):
                r = rows[vol == vi]
                oc = r[:, 3]
                fail = oc != 0
                w.writerow([spec, cap, vid, len(r), int((oc == 0).sum()), int((oc == 1).sum()), int((oc == 2).sum()),
                            int((oc == 3).sum()), int(r[:, 4].sum()), int(r[:, 5].sum()), int(r[:, 6].sum()),
                            int(r[fail, 6].sum()), int((r[:, 6] <= 1).sum()), int(r[:, 7].sum())])
    with gzip.open(out / "pervolume_all_configs.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())
    # 2) per-episode rows for the headline methods (exhaustive starts), one row per start x cap
    heads = [h for h in HEADLINE if all(_load_epi(h, c) is not None for c in CAPS)]
    seed_sets = {}
    for vid in VIDS:
        offs = tabs[vid].lattice_starts()
        for sd in (0, 1, 2):
            seed_sets[(vid, sd)] = set(_sample_starts(offs, 64, np.random.default_rng(sd)))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["cap", "volume", "z", "x", "y", "seed_subsets"] + heads)
    for cap in CAPS:
        loaded = [_load_epi(h, cap) for h in heads]
        rows0, vol0 = loaded[0]
        for k in range(len(rows0)):
            vid = VIDS[int(vol0[k])]
            st = tuple(int(v) for v in rows0[k, :3])
            flags = "".join(str(sd) for sd in (0, 1, 2) if st in seed_sets[(vid, sd)])
            cells = []
            for rows, vol in loaded:
                r = rows[k]
                assert tuple(int(v) for v in r[:3]) == st and int(vol[k]) == int(vol0[k])
                cells.append(f"{'SWTL'[int(r[3])]}{int(r[4])}.{int(r[5])}.{int(r[6])}{'h' if r[7] else ''}")
            w.writerow([cap, vid[4:], *st, flags, *cells])
    with gzip.open(out / "episodes_headline.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())
    export_w3(out, tabs, seed_sets)
    meta = {"physics_configs": physics_configs(), "headline_methods": heads, "missing": missing,
            "episode_cell_format": "<outcome S|W|T|L><steps>.<path_l1>.<final_l1>[h = harness called stop()]"}
    (out / "export_meta.json").write_text(json.dumps(meta, indent=1))
    print("exported", len(specs), "specs; missing:", missing[:10], flush=True)


def _counts(r: np.ndarray) -> list[int]:
    oc = r[:, 3]
    fail = oc != 0
    return [len(r), int((oc == 0).sum()), int((oc == 1).sum()), int((oc == 2).sum()), int((oc == 3).sum()),
            int(r[:, 4].sum()), int(r[:, 5].sum()), int(r[:, 6].sum()), int(r[fail, 6].sum()),
            int((r[:, 6] <= 1).sum()), int(r[:, 7].sum())]


COUNT_COLS = ["n", "success", "wrong_stop", "truncated", "left_area", "sum_steps", "sum_path_l1", "sum_final_l1",
              "sum_fail_l1", "within1", "harness_stops"]


def export_w3(out: Path, tabs: dict, seed_sets: dict) -> None:
    """Wave-3 logs: per-volume aggregates on the interior / seed-0 subsets, and stop-flag counts.

    - interior: starts with |z| <= h_z - 2, so every start-time CNN frame (p +- 2z) is a real
      micrograph (no synthesised margin frame). Later frames in the episode may still be synthetic.
    - seed0: the Day-0 protocol's 64 starts per volume (2,560 episodes).
    - MAPFoSt specs carry a held-out session; their strata rows are written for that session's
      volumes only (the other volumes are training volumes for that calibration).
    """
    def subsets(vid, rows):
        st = [tuple(int(v) for v in r[:3]) for r in rows]
        hz = tabs[vid].half[0]
        interior = np.array([abs(t[0]) <= hz - 2 for t in st], dtype=bool)
        seed0 = np.array([t in seed_sets[(vid, 0)] for t in st], dtype=bool)
        return {("all", "interior"): interior, ("seed0", "all"): seed0, ("seed0", "interior"): seed0 & interior}

    man = fs.load_manifest(DATA)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["method", "cap", "volume", "subset", "stratum"] + COUNT_COLS)
    missing = []
    for spec in STRATA + MAPFOST:
        held = spec.split(":")[1] if spec.startswith("mapfost:") else None
        for cap in CAPS:
            got = _load_epi(spec, cap)
            if got is None:
                missing.append(f"{spec}@{cap}")
                continue
            rows, vol = got
            for vi, vid in enumerate(VIDS):
                if held is not None and man[vid]["acquired_date"] != held:
                    continue
                r = rows[vol == vi]
                for (sub, strat), m in subsets(vid, r).items():
                    w.writerow([spec, cap, vid, sub, strat] + _counts(r[m]))
    with gzip.open(out / "pervolume_strata.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())
    # stop-confidence flag counts (all starts)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    rules = ["r1"] + [f"r2g{g}" for g in (2, 3, 4)] + [f"r3g{g}" for g in (2, 3, 4)]
    w.writerow(["method", "cap", "volume", "n", "fail", "far_fail", "cnn_signal"]
               + [f"{r}_{c}" for r in rules for c in ("flag", "flag_fail", "flag_far")])
    for spec in FLAGGED:
        for cap in CAPS:
            f = EPI / f"{spec.replace(':', '__')}__cap{cap}.npz"
            if not f.is_file():
                missing.append(f"{spec}@{cap}")
                continue
            d = np.load(f)
            if "flags" not in d.files:
                raise RuntimeError(f"{f.name} has no stop flags: re-run it with --force")
            rows, vol, fl = d["rows"], d["vol"], d["flags"]
            for vi, vid in enumerate(VIDS):
                sel = vol == vi
                r, g = rows[sel], fl[sel]
                fail = r[:, 3] != 0
                far = r[:, 6] >= 2
                r1 = g[:, 0] == 1
                r2 = [g[:, 1] >= gate for gate in (2, 3, 4)]
                cells = [spec, cap, vid, len(r), int(fail.sum()), int(far.sum()), int((g[:, 1] >= 0).sum())]
                for fl_ in [r1] + r2 + [r1 | x for x in r2]:
                    cells += [int(fl_.sum()), int((fl_ & fail).sum()), int((fl_ & far).sum())]
                w.writerow(cells)
    with gzip.open(out / "stopflag_pervolume.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())
    # MAPFoSt calibrations (recorded, not recomputed by the replay)
    if (RUNS / "mapfost").is_dir():
        cal = {}
        for h in SESSIONS:
            c = mapfost_calibration(h)
            cal[h] = {str(k): {"na": v["na"], "fit_mse_steps2": round(v["fit_mse"], 4),
                               "A": np.round(v["A"], 4).tolist()} for k, v in c.items()}
        (out / "mapfost_calibration.json").write_text(json.dumps(cal, indent=1))
    if missing:
        print("export_w3 missing:", missing[:20], flush=True)


def cnn_parity(n_per_session: int = 6) -> dict:
    """Run each fold's ONNX locally on real frames and compare with the Colab prediction table."""
    import onnxruntime as ort
    from cnn_jump import VARIANTS, preprocess
    from sem_fastgym import SEMSimulator

    man = fs.load_manifest(DATA)
    rng = np.random.default_rng(0)
    rep = {}
    for variant, dzs in VARIANTS.items():
        load_pred_table(f"cnn_{variant}", RUNS / f"pred_cnn_{variant}.csv")
        tab = _PRED_TABLES[f"cnn_{variant}"]
        worst, n = 0.0, 0
        for sess in sorted({r["acquired_date"] for r in man.values()}):
            onnx = ort.InferenceSession(str(RUNS / "cnn" / f"cnn_{variant}_{sess}.onnx"), providers=["CPUExecutionProvider"])
            keys = [k for k in tab if man[k[0]]["acquired_date"] == sess]
            for i in rng.choice(len(keys), size=n_per_session, replace=False):
                vid, p = keys[int(i)]
                sim = SEMSimulator(DATA, volume_ids=[vid], max_steps=50, open_world_margin=2)
                sim.reset(volume_id=vid, start=(0, 0, 0))
                frames = [sim._render_at((p[0] + d, p[1], p[2])) for d in dzs]  # noqa: SLF001
                out = onnx.run(None, {"x": preprocess(frames)[None]})[0][0]
                worst = max(worst, float(np.abs(out - np.array(tab[(vid, p)])).max()))
                n += 1
        rep[variant] = {"checked": n, "max_abs_diff_grid_units": round(worst, 5)}
        print(variant, rep[variant], flush=True)
    return rep


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--specs", nargs="+", default=["phys:default", "rl_raw", "rl_upstream", "rl_rtb", "quadls_polar"])
    v.add_argument("--caps", nargs="+", type=int, default=list(CAPS))
    v.add_argument("--workers", type=int, default=6)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--n-starts", type=int, default=64)
    v.add_argument("--out", type=Path, default=RUNS / "validate.json")
    r = sub.add_parser("run")
    r.add_argument("--specs", nargs="+", required=True)
    r.add_argument("--caps", nargs="+", type=int, default=list(CAPS))
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--force", action="store_true")
    sub.add_parser("pd")
    sub.add_parser("cnn-parity")
    sub.add_parser("list-configs")
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, default=_THIS_DIR / "logs")
    a = ap.parse_args(argv)

    if a.cmd == "validate":
        validate(a.specs, a.caps, a.workers, a.seed, a.n_starts, out=a.out)
    elif a.cmd == "run":
        specs = []
        for s in a.specs:
            if s == "phys:ALL":
                specs += [f"phys:{k}" for k in physics_configs()]
            elif s == "mapfost:ALL":
                specs += MAPFOST
            elif s == "cnniter:ALL":
                specs += CNNITER
            elif s == "restart_me3:ALL":
                specs += RESTART_ME3
            elif s == "seam:ALL":
                specs += SEAM_SPECS
            else:
                specs.append(s)
        run_specs(specs, a.caps, a.workers, a.force)
    elif a.cmd == "pd":
        man = fs.load_manifest(DATA)
        rows = pd_table()
        preds, rep = pd_fit_and_predict(rows, man)
        (RUNS / "pd_loso_fit.json").write_text(json.dumps(rep, indent=1))
        hdr = ["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy", "cal_dz", "cal_dx", "cal_dy"]
        for name, cols in (("pd_phys", hdr[4:7]), ("pd_cal", hdr[7:10])):
            with (RUNS / f"pred_{name}.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(hdr[:4] + ["pred_dz", "pred_dx", "pred_dy"])
                for p in preds:
                    w.writerow(p[:4] + (p[4:7] if name == "pd_phys" else p[7:10]))
            err = jump_error_report(RUNS / f"pred_{name}.csv", man)
            (RUNS / f"jumperr_{name}.json").write_text(json.dumps(err, indent=1))
            print(name, json.dumps(err), flush=True)
        # z-only variants (stig left to PhysicsAFAS)
        for name in ("pd_phys", "pd_cal"):
            src = list(csv.DictReader((RUNS / f"pred_{name}.csv").open()))
            with (RUNS / f"pred_{name}_zonly.csv").open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
                for r_ in src:
                    w.writerow([r_["volume_id"], r_["z"], r_["x"], r_["y"], r_["pred_dz"],
                                "" if r_["pred_dz"] == "" else 0, "" if r_["pred_dz"] == "" else 0])
    elif a.cmd == "cnn-parity":
        rep = cnn_parity()
        (RUNS / "cnn_parity.json").write_text(json.dumps(rep, indent=1))
        man = fs.load_manifest(DATA)
        for v_ in ("pm2", "p2"):
            err = jump_error_report(RUNS / f"pred_cnn_{v_}.csv", man)
            (RUNS / f"jumperr_cnn_{v_}.json").write_text(json.dumps(err, indent=1))
            print(v_, json.dumps(err["all"]), flush=True)
    elif a.cmd == "export":
        export(a.out)
    elif a.cmd == "list-configs":
        for k, cfg in physics_configs().items():
            print(k, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
