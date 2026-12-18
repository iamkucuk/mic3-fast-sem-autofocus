#!/usr/bin/env python3
"""Pairwise DoG band-pass Hann-windowed phase correlation across all 40 SEM-FASTGym volumes.

    python spikes/3.25-sem-fastgym/seam_cache.py --workers 6

Computes shift (dx, dy, hypot(dx, dy)) and correlation response for every adjacent
recorded lattice neighbour pair (p, p + e_axis) across all 40 volumes (67,326 pairs
in total) and writes ``$SEMFG_REPO/cache/seam_v1/vol_XX.npz``.

Leakage invariant: this script reads ONLY the recorded micrograph PNGs keyed by
lattice offset via ``GridImages``. It NEVER reads ``dataset_labels.csv``, row order,
timestamps, or acquisition session metadata.

No silent fallbacks: any registration that raises or produces non-finite values is
counted in ``failed`` and stored as NaN.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)

REPO = Path(os.environ.get("SEMFG_REPO", "/tmp/mic3-spike-325"))
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]

_WIN_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _hann_window(shape: tuple[int, int]) -> np.ndarray:
    """Cached 2D float32 Hann window matching cv2.phaseCorrelate(a, b, win)."""
    if shape not in _WIN_CACHE:
        h, w = shape
        _WIN_CACHE[shape] = cv2.createHanningWindow((w, h), cv2.CV_32F)
    return _WIN_CACHE[shape]


def bandpass(img: np.ndarray) -> np.ndarray:
    """Difference-of-Gaussians band-pass filter (sigma=2.0 minus sigma=12.0 px, float32)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = img.astype(np.float32)
    return cv2.GaussianBlur(f, (0, 0), 2.0) - cv2.GaussianBlur(f, (0, 0), 12.0)


def phase_shift_bandpassed(bp_a: np.ndarray, bp_b: np.ndarray) -> tuple[float, float, float, float, bool]:
    """Phase correlation on pre-filtered frames -> (shift_px, response, dx, dy, ok)."""
    win = _hann_window(bp_a.shape)
    (dx, dy), response = cv2.phaseCorrelate(bp_a, bp_b, win)
    if not (np.isfinite(dx) and np.isfinite(dy) and np.isfinite(response)):
        return float("nan"), float("nan"), float("nan"), float("nan"), False
    return float(np.hypot(dx, dy)), float(response), float(dx), float(dy), True


def shift_px(img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, float, float, float, bool]:
    """Pairwise DoG band-pass Hann-windowed phase correlation on two raw uint8 micrographs.

    Returns ``(shift_px, response, dx, dy, ok)``. ``ok`` is False only if OpenCV
    returns a non-finite shift or response (never silently converted to 0).
    """
    return phase_shift_bandpassed(bandpass(img_a), bandpass(img_b))


def _build_volume(task: tuple[str, str, str, str, bool]) -> dict:
    vid, repo_root, dataset_root, out_dir, force = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    cv2.setNumThreads(1)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from sem_fastgym.oob_synth import GridImages

    out = Path(out_dir) / f"{vid}.npz"
    t0 = time.time()
    if out.is_file() and not force:
        d = np.load(out)
        r = d["response"]
        return {
            "vid": vid,
            "n_pairs": int(len(r)),
            "n_r05": int(np.sum(np.isfinite(r) & (r >= 0.5))),
            "n_r03": int(np.sum(np.isfinite(r) & (r >= 0.3))),
            "failed": int(d["failed"]),
            "sec": 0.0,
            "cached": True,
        }

    gi = GridImages(Path(dataset_root), vid)
    half = tuple(int(h) for h in gi.half)
    offsets = gi.offsets()
    off_set = set(offsets)

    # Filter every recorded micrograph once; GridImages never reads dataset_labels.csv.
    bp = {o: bandpass(gi.image(o)) for o in offsets}

    ps, axes, dxs, dys, shifts, resps = [], [], [], [], [], []
    failed = 0
    for o in offsets:
        for ax in (0, 1, 2):
            nb = list(o)
            nb[ax] += 1
            nb_t = (nb[0], nb[1], nb[2])
            if nb_t not in off_set:
                continue
            s, r, dx, dy, ok = phase_shift_bandpassed(bp[o], bp[nb_t])
            if not ok:
                failed += 1
            ps.append(o)
            axes.append(ax)
            dxs.append(dx)
            dys.append(dy)
            shifts.append(s)
            resps.append(r)

    resps_arr = np.asarray(resps, dtype=np.float32)
    np.savez_compressed(
        out,
        half=np.asarray(half, dtype=np.int8),
        p=np.asarray(ps, dtype=np.int8),
        axis=np.asarray(axes, dtype=np.int8),
        dx=np.asarray(dxs, dtype=np.float32),
        dy=np.asarray(dys, dtype=np.float32),
        shift=np.asarray(shifts, dtype=np.float32),
        response=resps_arr,
        failed=np.int64(failed),
    )
    return {
        "vid": vid,
        "n_pairs": int(len(resps_arr)),
        "n_r05": int(np.sum(np.isfinite(resps_arr) & (resps_arr >= 0.5))),
        "n_r03": int(np.sum(np.isfinite(resps_arr) & (resps_arr >= 0.3))),
        "failed": int(failed),
        "sec": time.time() - t0,
        "cached": False,
    }


class SeamTable:
    """In-memory lookup of pairwise neighbour shifts for one volume (lattice pairs only)."""

    def __init__(self, vid: str, seam_dir: Path) -> None:
        d = np.load(seam_dir / f"{vid}.npz")
        self.vid = vid
        self.half = tuple(int(v) for v in d["half"])
        self.failed = int(d["failed"])
        p = d["p"]
        ax = d["axis"]
        sh = d["shift"]
        rs = d["response"]
        dx = d["dx"]
        dy = d["dy"]
        # Keyed by canonical (p, axis) where edge connects p -> p + e_axis.
        self.edges: dict[tuple[int, int, int, int], tuple[float, float, float, float]] = {}
        for i in range(len(ax)):
            self.edges[(int(p[i, 0]), int(p[i, 1]), int(p[i, 2]), int(ax[i]))] = (
                float(sh[i]),
                float(rs[i]),
                float(dx[i]),
                float(dy[i]),
            )

    def lookup(self, a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[float, float, float, float] | None:
        """Return (shift_px, response, dx, dy) for adjacent lattice points a -> b, or None if not in lattice."""
        diff = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        if sum(abs(v) for v in diff) != 1:
            raise ValueError(f"SeamTable.lookup requires L1=1 neighbours, got {a} -> {b}")
        for ax in (0, 1, 2):
            if diff[ax] == 1:
                return self.edges.get((a[0], a[1], a[2], ax))
            if diff[ax] == -1:
                got = self.edges.get((b[0], b[1], b[2], ax))
                if got is None:
                    return None
                return got[0], got[1], -got[2], -got[3]
        raise AssertionError("unreachable")


def build(repo_root: Path, dataset_root: Path, out_dir: Path, workers: int, force: bool = False) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Biggest volumes first (11x11x11) so the worker pool finishes evenly.
    vids = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
    tasks = [(v, str(repo_root), str(dataset_root), str(out_dir), force) for v in vids]
    t0 = time.time()
    stats = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for st in pool.map(_build_volume, tasks):
            stats.append(st)
            tag = "cached" if st["cached"] else f"{st['sec']:.1f}s"
            print(
                f"[{time.time() - t0:7.1f}s] {st['vid']}: pairs={st['n_pairs']:4d} "
                f"r>=0.5:{st['n_r05']:4d} r>=0.3:{st['n_r03']:4d} failed={st['failed']} ({tag})",
                flush=True,
            )
    tot_pairs = sum(s["n_pairs"] for s in stats)
    tot_r05 = sum(s["n_r05"] for s in stats)
    tot_r03 = sum(s["n_r03"] for s in stats)
    tot_fail = sum(s["failed"] for s in stats)
    print(
        f"\nSeam cache complete in {time.time() - t0:.1f}s -> {out_dir}\n"
        f"Total lattice neighbour pairs: {tot_pairs:,} (expected 67,326)\n"
        f"Reliable r>=0.5: {tot_r05:,} ({tot_r05 / tot_pairs:.4f}); dropped r<0.5: {tot_pairs - tot_r05:,}\n"
        f"Usable   r>=0.3: {tot_r03:,} ({tot_r03 / tot_pairs:.4f}); dropped r<0.3: {tot_pairs - tot_r03:,}\n"
        f"Failed (non-finite): {tot_fail}",
        flush=True,
    )
    if tot_pairs != 67326:
        raise RuntimeError(f"Expected 67,326 lattice pairs, got {tot_pairs}")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", type=Path, default=REPO)
    ap.add_argument("--dataset-root", type=Path, default=REPO / "data" / "sem_fastgym_v1")
    ap.add_argument("--out", type=Path, default=REPO / "cache" / "seam_v1")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    build(a.repo_root, a.dataset_root, a.out, a.workers, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
