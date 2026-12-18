"""Feature cache + table-driven twin of ``sem_fastgym.SEMSimulator`` for fast sweeps.

Why: sensitivity sweeps, ablations, leave-session-out selection and exhaustive starts
need millions of episodes. Every controller here reads an image only through a pure
per-frame feature function, and every frame of the open-world simulator is
deterministic (real PNG inside the lattice, seeded Gaussian-MTF synthesis in the
2-step margin). So we compute each frame's features once (``build``) and replay
episodes against a table (``FastSim``).

Fidelity: ``FastSim`` copies the upstream step accounting line by line
(``sem_fastgym/simulator.py`` at the pinned commit): start frame = step 1, every
``step``/``move_to`` call costs exactly 1 step whatever its L1 length, a move
requested when ``steps >= max_steps`` ends the episode as ``truncated`` without
moving, a target beyond ``half + open_world_margin`` on any axis ends it as
``left_area``, ``stop`` scores ``success`` only at offset (0, 0, 0).
``experiments.py validate`` replays sampled episodes on both simulators and
requires identical (outcome, steps, final offset) for every one.

The controller never sees an absolute offset: ``FastSim.image`` is an opaque frame
token (a 1-element int64 array) that only the patched feature functions resolve.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import controller as ctl  # noqa: E402

MARGIN = 2
# Phase-diversity spectral bins: rings over |k| (cycles/pixel) x angular sectors on [0, pi).
PD_RING_EDGES = np.array([0.010, 0.020, 0.030, 0.045, 0.060, 0.080, 0.100, 0.130, 0.170, 0.220, 0.300, 0.400])
PD_N_SECT = 8
PD_FLOOR_RING = (0.42, 0.5)  # highest-|k| annulus used as the white shot-noise floor


# --------------------------------------------------------------------------- #
# Per-frame feature extraction (pure functions of the uint8 image)
# --------------------------------------------------------------------------- #

def _pd_geometry(shape: tuple[int, int]):
    h, w = shape
    ky = np.fft.fftfreq(h)[:, None] * np.ones((1, w // 2 + 1))
    kx = np.fft.rfftfreq(w)[None, :] * np.ones((h, 1))
    kr = np.hypot(kx, ky)
    ang = np.mod(np.arctan2(ky, kx), np.pi)
    ring = np.digitize(kr, PD_RING_EDGES) - 1  # -1 below first edge, len-1 above last
    sect = np.minimum((ang / np.pi * PD_N_SECT).astype(int), PD_N_SECT - 1)
    n_ring = len(PD_RING_EDGES) - 1
    valid = (ring >= 0) & (ring < n_ring)
    label = np.where(valid, ring * PD_N_SECT + sect, -1)
    n_bins = n_ring * PD_N_SECT
    cnt = np.bincount(label[valid], minlength=n_bins).astype(np.float64)
    mom = np.stack(
        [
            np.bincount(label[valid], weights=(kx * kx)[valid], minlength=n_bins) / cnt,
            np.bincount(label[valid], weights=(2.0 * kx * ky)[valid], minlength=n_bins) / cnt,
            np.bincount(label[valid], weights=(ky * ky)[valid], minlength=n_bins) / cnt,
        ],
        axis=1,
    )
    floor_mask = (kr >= PD_FLOOR_RING[0]) & (kr <= PD_FLOOR_RING[1])
    return label, valid, n_bins, mom, floor_mask, np.outer(np.hanning(h), np.hanning(w))


_PD_GEOM: dict[tuple[int, int], Any] = {}


def pd_frame_spectrum(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (mean power per (ring, sector) bin, white-noise floor power) of a Hann-windowed frame."""
    shape = img.shape
    if shape not in _PD_GEOM:
        _PD_GEOM[shape] = _pd_geometry(shape)
    label, valid, n_bins, _mom, floor_mask, win = _PD_GEOM[shape]
    f = img.astype(np.float64)
    f = (f - f.mean()) * win
    p = np.abs(np.fft.rfft2(f)) ** 2
    cnt = np.bincount(label[valid], minlength=n_bins)
    binned = np.bincount(label[valid], weights=p[valid], minlength=n_bins) / np.maximum(cnt, 1)
    floor = float(np.median(p[floor_mask]))
    return binned, floor


def pd_bin_moments(shape: tuple[int, int] = (388, 388)) -> np.ndarray:
    if shape not in _PD_GEOM:
        _PD_GEOM[shape] = _pd_geometry(shape)
    return _PD_GEOM[shape][3]


def frame_features(img: np.ndarray, polar: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    from afas_rl_v2 import fft_polar_features

    m = ctl.compute_physics_metrics(img)
    phys = np.array(
        [m.score, m.coarse_score, m.lmax_score, m.ellipticity, m.major_angle_rad, *m.scale_scores],
        dtype=np.float64,
    )
    rl = np.asarray(fft_polar_features(img, polar), dtype=np.float64)
    spec, floor = pd_frame_spectrum(img)
    return phys, rl, spec, floor


def _build_volume(task: tuple[str, str, str, str]) -> str:
    vid, repo_root, dataset_root, out_dir = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    import cv2

    cv2.setNumThreads(1)
    sys.path.insert(0, str(Path(repo_root) / "scripts"))
    sys.path.insert(0, str(Path(repo_root)))
    import json

    from sem_fastgym import SEMSimulator

    meta = json.loads((Path(repo_root) / "pretrained" / "plain47_64_64_32" / "deploy_meta.json").read_text())
    polar = dict(meta["polar"])
    polar["band_edges"] = tuple(polar["band_edges"])

    out = Path(out_dir) / f"{vid}.npz"
    if out.is_file():
        return vid
    sim = SEMSimulator(dataset_root, volume_ids=[vid], max_steps=50, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    half = sim._grid_images.half  # noqa: SLF001 - building the cache needs the lattice extent
    rng = [range(-h - MARGIN, h + MARGIN + 1) for h in half]
    offs, phys, rl, spec, floor = [], [], [], [], []
    for z in rng[0]:
        for x in rng[1]:
            for y in rng[2]:
                img = sim._render_at((z, x, y))  # noqa: SLF001 - same render path as step()
                a, b, c, d = frame_features(img, polar)
                offs.append((z, x, y))
                phys.append(a)
                rl.append(b)
                spec.append(c)
                floor.append(d)
    np.savez_compressed(
        out,
        offsets=np.asarray(offs, dtype=np.int8),
        half=np.asarray(half, dtype=np.int8),
        phys=np.asarray(phys),
        rl=np.asarray(rl),
        spec=np.asarray(spec, dtype=np.float32),
        floor=np.asarray(floor),
    )
    return vid


def build(repo_root: Path, dataset_root: Path, out_dir: Path, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = [f"vol_{i:02d}" for i in range(1, 41)]
    # Biggest volumes first so the pool finishes evenly.
    vids.sort(key=lambda v: -(v in ("vol_14", "vol_15")))
    t0 = time.time()
    tasks = [(v, str(repo_root), str(dataset_root), str(out_dir)) for v in vids]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid in pool.map(_build_volume, tasks):
            print(f"[{time.time() - t0:7.1f}s] cached {vid}", flush=True)


# --------------------------------------------------------------------------- #
# Table-driven simulator
# --------------------------------------------------------------------------- #

class VolumeTable:
    """All per-frame features of one volume, indexed by absolute lattice offset."""

    _next_base = 0
    registry: dict[int, tuple["VolumeTable", int]] = {}

    def __init__(self, vid: str, cache_dir: Path, manifest_row: dict[str, str]):
        d = np.load(cache_dir / f"{vid}.npz")
        self.vid = vid
        self.half = tuple(int(v) for v in d["half"])
        self.offsets = [tuple(int(v) for v in o) for o in d["offsets"]]
        self.index = {o: i for i, o in enumerate(self.offsets)}
        self.phys = d["phys"]
        self.rl = d["rl"]
        self.spec = d["spec"].astype(np.float64)
        self.floor = d["floor"]
        self.metrics = [
            ctl.PhysicsMetrics(
                score=float(r[0]), coarse_score=float(r[1]), lmax_score=float(r[2]),
                ellipticity=float(r[3]), major_angle_rad=float(r[4]),
                scale_scores=(float(r[5]), float(r[6]), float(r[7])),
            )
            for r in self.phys
        ]
        self.base = VolumeTable._next_base
        VolumeTable._next_base += len(self.offsets)
        VolumeTable.registry[self.base] = (self, len(self.offsets))
        self.dac_steps = (
            float(manifest_row["step_dz_dac"]),
            float(manifest_row["step_dsx_dac"]),
            float(manifest_row["step_dsy_dac"]),
        )
        self.session = manifest_row["acquired_date"]
        self.grid_size = int(manifest_row["grid_size"])

    def lattice_starts(self) -> list[tuple[int, int, int]]:
        """All recorded lattice offsets, sorted exactly like ``GridImages.offsets()``."""
        return sorted(o for o in self.offsets if all(abs(o[a]) <= self.half[a] for a in range(3)))

    def token(self, offset) -> np.ndarray:
        return np.array([self.base + self.index[tuple(offset)]], dtype=np.int64)


def _resolve(tok: np.ndarray) -> tuple[VolumeTable, int]:
    g = int(tok[0])
    for base, (tab, n) in VolumeTable.registry.items():
        if base <= g < base + n:
            return tab, g - base
    raise KeyError(g)


def is_token(img: Any) -> bool:
    return isinstance(img, np.ndarray) and img.dtype == np.int64 and img.shape == (1,)


_real_compute = ctl.compute_physics_metrics


def _cached_compute(img, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
    if is_token(img):
        if tuple(scales) != ctl._SCALES or tuple(coarse_scales) != ctl._COARSE_SCALES:
            raise ValueError("feature cache only holds the default scales")
        tab, i = _resolve(img)
        return tab.metrics[i]
    return _real_compute(img, scales=scales, coarse_scales=coarse_scales)


def install_patches() -> None:
    """Route the controller's and the RL policy's feature calls through the cache."""
    ctl.compute_physics_metrics = _cached_compute
    import afas_rl_v2

    real_feats = afas_rl_v2.RLPolicy.features

    def feats(self, img):
        if is_token(img):
            tab, i = _resolve(img)
            return tab.rl[i].copy()
        return real_feats(self, img)

    afas_rl_v2.RLPolicy.features = feats


class FastSim:
    """Episode semantics identical to ``SEMSimulator`` (open-world mode), on cached frames."""

    def __init__(self, table: VolumeTable, max_steps: int, open_world_margin: int = MARGIN):
        self.t = table
        self.max_steps = int(max_steps)
        self.margin = int(open_world_margin)

    def reset(self, start: tuple[int, int, int]) -> np.ndarray:
        self._start = tuple(int(v) for v in start)
        self._pos = self._start
        self._img_pos = self._start  # last rendered setpoint (real sim keeps its last image)
        self._steps = 1
        self._done = False
        self._outcome: str | None = None
        self.path_l1 = 0
        self.trace: list[tuple[int, int, int]] = [self._pos]
        return self.image

    # read-only state
    @property
    def rel_pos(self):
        return tuple(self._pos[a] - self._start[a] for a in range(3))

    @property
    def steps(self):
        return self._steps

    @property
    def steps_remaining(self):
        return max(0, self.max_steps - self._steps)

    @property
    def done(self):
        return self._done

    @property
    def outcome(self):
        return self._outcome

    @property
    def image(self) -> np.ndarray:
        return self.t.token(self._img_pos)

    def _inside_open(self, o) -> bool:
        return all(abs(o[a]) <= self.t.half[a] + self.margin for a in range(3))

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._done:
            raise RuntimeError("episode already done")
        if self._steps >= self.max_steps:
            self._done, self._outcome = True, "truncated"
            return self.image, True, {}
        tgt = (self._pos[0] + int(dz), self._pos[1] + int(dx), self._pos[2] + int(dy))
        self.path_l1 += abs(int(dz)) + abs(int(dx)) + abs(int(dy))
        self._steps += 1
        if not self._inside_open(tgt):
            self._pos = tgt
            self.trace.append(tgt)
            self._done, self._outcome = True, "left_area"
            return self.image, True, {}
        self._pos = tgt
        self._img_pos = tgt
        self.trace.append(tgt)
        return self.image, False, {}

    def move_to(self, rz: int, rx: int, ry: int):
        cur = self.rel_pos
        return self.step(int(rz) - cur[0], int(rx) - cur[1], int(ry) - cur[2])

    def grab_image(self, _roi_coords=None):
        return self.image

    def stop(self):
        if not self._done:
            self._done = True
            self._outcome = "success" if self._pos == (0, 0, 0) else "wrong_stop"
        return self._outcome

    def result_row(self) -> dict[str, Any]:
        return {
            "outcome": self._outcome,
            "steps": self._steps,
            "path_l1": self.path_l1,
            "final": self._pos,
            "final_l1": sum(abs(v) for v in self._pos),
        }

    # SEMInterface (afas_rl_v2.run_rl_pipeline) - mirrors simulator.py lines 440-477
    def get_focus(self):
        return (30000.0 + self.rel_pos[0] * self.t.dac_steps[0], 0.0)

    def set_focus_safe(self, coarse_dac, fine_dac):
        if self._done:
            return
        cur_z, _ = self.get_focus()
        dz = int(round((float(coarse_dac) - cur_z) / self.t.dac_steps[0]))
        if dz != 0:
            self.step(dz=dz)

    def get_stigmation(self):
        _, rx, ry = self.rel_pos
        return (rx * self.t.dac_steps[1], ry * self.t.dac_steps[2])

    def set_stigmation(self, sx, sy):
        if self._done:
            return
        cx, cy = self.get_stigmation()
        dx = int(round((float(sx) - cx) / self.t.dac_steps[1]))
        dy = int(round((float(sy) - cy) / self.t.dac_steps[2]))
        if dx != 0 or dy != 0:
            self.step(dx=dx, dy=dy)


def load_manifest(dataset_root: Path) -> dict[str, dict[str, str]]:
    with (dataset_root / "volumes.csv").open(encoding="utf-8") as fh:
        return {r["volume_id"]: r for r in csv.DictReader(fh)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the per-frame feature cache")
    ap.add_argument("--repo-root", type=Path, default=Path("/tmp/mic3-spike-325"))
    ap.add_argument("--dataset-root", type=Path, default=Path("/tmp/mic3-spike-325/data/sem_fastgym_v1"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/mic3-spike-325/cache/frames_v1"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    build(a.repo_root, a.dataset_root, a.out, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
