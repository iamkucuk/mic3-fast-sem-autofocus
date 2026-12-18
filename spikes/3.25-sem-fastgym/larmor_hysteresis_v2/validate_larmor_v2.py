#!/usr/bin/env python3
"""Live SEMSimulator PNG parity, real pixel-level Poisson shot noise, latency CSV, and Stage-2 sensitivity.

Runs on real upstream ``sem_fastgym.SEMSimulator`` 388x388 uint8 micrographs and writes:
1. ``logs/live_semsim_parity.json``: >= 280 live episodes of ``BALarmorMUHCController``
   and ``MUHCv3Controller`` on real SEMSimulator PNGs asserting 0 mismatches vs LensSimV2.
2. ``demo_larmor_v2.npz``: compact live CPU demo of unmodified ``vol_25`` 388x388 uint8
   micrographs executed end-to-end by ``replay_larmor_v2.py --live``.
3. ``logs/real_poisson_shot_noise.csv.gz``: real pixel-level Poisson + Gaussian readout
   shot-noise stress test on 388x388 micrographs (running real ``compute_physics_metrics``
   and ``pcp.describe`` on corrupted images, never scalar ``NoisyToken``).
4. ``logs/per_call_latency.csv.gz``: 200 raw unmemoized single-thread CPU call timings
   (ms) on real 388x388 uint8 micrographs for ``compute_physics_metrics``, ``pcp.describe``,
   ``pcp_polish``, and ``ba_larmor_mu_hc``.
5. ``logs/stage2_sensitivity.csv.gz``: +-25% perturbation sensitivity of v2
   controller parameters (``rho_thresh``, ``drop_min``, ``trust_tau``, ``cache_ttl``;
   inherited ``controller.py`` constants are not perturbed here) across Train-26 and Blind-14 volumes.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


class _RealImageSimAdapter:
    """Thin adapter exposing ``LensSimV2``-style interface over upstream ``SEMSimulator``."""

    def __init__(
        self,
        sem_sim: Any,
        *,
        cond: str = "H0",
        poisson_gain: float = 0.0,
        read_sigma: float = 2.0,
        seed: int = 0,
    ) -> None:
        self._sem = sem_sim
        self.cond = cond
        self.poisson_gain = float(poisson_gain)
        self.read_sigma = float(read_sigma)
        self._rng = np.random.default_rng(seed)
        self._done = False
        self._outcome: str | None = None
        self._steps = 1
        self._pos: tuple[int, int, int] = (0, 0, 0)
        self._start: tuple[int, int, int] = (0, 0, 0)
        self._act: tuple[int, int, int] = (0, 0, 0)
        self._last_dir = [0, 0, 0]
        self._w_axis = (1, 0, 0) if cond in ("H1z", "H1z_m") else (0, 0, 0)
        self._sigma = -1 if cond == "H1z_m" else 1
        self._cur_img: np.ndarray | None = None
        self._visited_raw: dict[tuple[int, int, int], np.ndarray] = {}

    def _corrupt(self, raw_u8: np.ndarray) -> np.ndarray:
        if self.poisson_gain <= 0.0:
            return raw_u8
        lam = np.maximum(raw_u8.astype(np.float64) * self.poisson_gain, 0.0)
        counts = self._rng.poisson(lam).astype(np.float64) / self.poisson_gain
        if self.read_sigma > 0.0:
            counts = counts + self._rng.normal(0.0, self.read_sigma, size=raw_u8.shape)
        return np.clip(np.rint(counts), 0.0, 255.0).astype(np.uint8)

    def reset(self, volume_id: str, start_pos: tuple[int, int, int], max_steps: int = 50, seed: int = 0) -> np.ndarray:
        self._rng = np.random.default_rng(seed)
        self._sem.max_steps = int(max_steps)
        raw = self._sem.reset(volume_id=volume_id, start=start_pos)
        self._start = tuple(int(v) for v in start_pos)
        self._pos = (0, 0, 0)
        self._act = self._start
        self._last_dir = [1, 1, 1]
        self._steps = 1
        self._done = False
        self._outcome = None
        self._visited_raw[self._act] = raw.copy()
        self._cur_img = self._corrupt(raw)
        return self._cur_img

    @property
    def rel_pos(self) -> tuple[int, int, int]:
        return self._pos

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def max_steps(self) -> int:
        return int(self._sem.max_steps)

    @property
    def steps_remaining(self) -> int:
        return max(0, int(self._sem.max_steps) - self._steps)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def image(self) -> np.ndarray:
        assert self._cur_img is not None
        return self._cur_img

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._done:
            raise RuntimeError("episode already done")
        if self._steps >= self.max_steps:
            self._done, self._outcome = True, "truncated"
            return self.image, True, {}
        du = (int(dz), int(dx), int(dy))
        self._steps += 1
        tgt = (self._pos[0] + du[0], self._pos[1] + du[1], self._pos[2] + du[2])
        if self.cond == "H0":
            raw, done, info = self._sem.step(du[0], du[1], du[2])
            self._pos = tuple(int(v) for v in self._sem.rel_pos)
            self._act = (self._start[0] + self._pos[0], self._start[1] + self._pos[1], self._start[2] + self._pos[2])
            if done:
                self._done = True
                self._outcome = str(info.get("outcome", "left_area" if not info.get("in_bounds", True) else "truncated"))
                return self.image, True, {}
            self._visited_raw[self._act] = raw.copy()
            self._cur_img = self._corrupt(raw)
            return self._cur_img, False, {}

        # Exact static backlash play operator matching LensSimV2:
        # sigma = +1 (H1z): act clipped to [cmd, cmd + w] (lag on negative moves)
        # sigma = -1 (H1z_m): act clipped to [cmd - w, cmd] (lag on positive moves)
        cmd_abs = (self._start[0] + tgt[0], self._start[1] + tgt[1], self._start[2] + tgt[2])
        act_list = list(self._act)
        for k in range(3):
            w = self._w_axis[k]
            if w <= 0:
                act_list[k] = cmd_abs[k]
            elif du[k] != 0:
                if self._sigma > 0:
                    lo = cmd_abs[k]
                    hi = cmd_abs[k] + w
                else:
                    lo = cmd_abs[k] - w
                    hi = cmd_abs[k]
                if act_list[k] < lo:
                    act_list[k] = lo
                elif act_list[k] > hi:
                    act_list[k] = hi
        act = (act_list[0], act_list[1], act_list[2])
        d_act = (act[0] - self._act[0], act[1] - self._act[1], act[2] - self._act[2])
        self._pos = tgt
        self._act = act
        if d_act == (0, 0, 0):
            raw = self._visited_raw[self._act]
            self._cur_img = self._corrupt(raw)
            return self._cur_img, False, {}
        raw, done, info = self._sem.step(d_act[0], d_act[1], d_act[2])
        if done:
            self._done = True
            self._outcome = str(info.get("outcome", "left_area"))
            return self.image, True, {}
        self._visited_raw[self._act] = raw.copy()
        self._cur_img = self._corrupt(raw)
        return self._cur_img, False, {}

    def move_to(self, rz: int, rx: int, ry: int):
        return self.step(int(rz) - self._pos[0], int(rx) - self._pos[1], int(ry) - self._pos[2])

    def stop(self) -> str:
        if not self._done:
            self._done = True
            self._outcome = "success" if self._act == (0, 0, 0) else "wrong_stop"
            if self.cond == "H0":
                self._sem.stop()
        return str(self._outcome)


def _parity_worker(args: tuple[str, dict[str, Any], dict[str, float]]) -> dict[str, Any]:
    vid, paths, frozen = args
    sys.path.insert(0, str(paths["semfg_root"]))
    sys.path.insert(0, str(paths["semfg_root"] / "scripts"))
    for p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import controller as ctl
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym.simulator import SEMSimulator

    man = fs.load_manifest(paths["data_root"])
    tab = fs.VolumeTable(vid, paths["frames_v1"], man[vid])
    pd = np.load(paths["pcp_cache"] / f"{vid}.npz")
    desc_tab = ls2.make_pcp_describe_fn(tab, pd)

    all_starts = [o for o in tab.offsets if all(abs(o[k]) <= tab.half[k] for k in range(3))]
    stride = max(1, len(all_starts) // 10)
    picked = all_starts[::stride][:10]

    # Run LIVE on real SEMSimulator PNGs first (BEFORE table patches!)
    sem = SEMSimulator(paths["data_root"], volume_ids=[vid], max_steps=50, open_world_margin=2)
    live_res: dict[tuple[str, tuple[int, int, int]], tuple[str, int, tuple[int, int, int]]] = {}
    for cname in ("ba_larmor_mu_hc", "mu_hc_v3"):
        for st in picked:
            adp = _RealImageSimAdapter(sem, cond="H0")
            adp.reset(vid, st, max_steps=50)
            if cname == "ba_larmor_mu_hc":
                lc.BALarmorMUHCController(
                    rho_thresh=frozen["rho_thresh"],
                    drop_min=frozen["drop_min"],
                    trust_tau=frozen["trust_tau"],
                    describe_fn=pcp.describe,
                    metrics_fn=ctl.compute_physics_metrics,
                ).run(adp)
            else:
                lc.MUHCv3Controller(
                    rho_thresh=frozen["rho_thresh"],
                    drop_min=frozen["drop_min"],
                    metrics_fn=ctl.compute_physics_metrics,
                ).run(adp)
            if not adp.done:
                adp.stop()
            live_res[(cname, st)] = (str(adp.outcome), int(adp.steps), tuple(int(v) for v in adp._act))

    # Now run LensSimV2 table sim on the exact same starts
    _ml, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, pd)
    ls2.install_v2_patches()
    mismatches = []
    n_ok_live = {"ba_larmor_mu_hc": 0, "mu_hc_v3": 0}
    try:
        for cname in ("ba_larmor_mu_hc", "mu_hc_v3"):
            tsim = ls2.LensSimV2(tab, 50, "H0")
            for st in picked:
                tsim.reset(st)
                if cname == "ba_larmor_mu_hc":
                    lc.BALarmorMUHCController(
                        rho_thresh=frozen["rho_thresh"],
                        drop_min=frozen["drop_min"],
                        trust_tau=frozen["trust_tau"],
                        describe_fn=desc_tab,
                    ).run(tsim)
                else:
                    lc.MUHCv3Controller(
                        rho_thresh=frozen["rho_thresh"],
                        drop_min=frozen["drop_min"],
                    ).run(tsim)
                if not tsim.done:
                    tsim.stop()
                t_tup = (str(tsim.outcome), int(tsim.steps), tuple(int(v) for v in tsim._act))
                l_tup = live_res[(cname, st)]
                n_ok_live[cname] += int(l_tup[0] == "success")
                if t_tup != l_tup:
                    mismatches.append({"vol": vid, "ctrl": cname, "start": list(st), "live": list(l_tup), "table": list(t_tup)})
    finally:
        restore()

    return {
        "vol": vid,
        "n_starts_per_ctrl": len(picked),
        "n_episodes": 2 * len(picked),
        "n_ok_live": n_ok_live,
        "mismatches": mismatches,
    }


def _poisson_worker(args: tuple[str, dict[str, Any], dict[str, float]]) -> list[list]:
    """Real pixel-level Poisson + Gaussian readout shot-noise stress test on 388x388 micrographs."""
    vid, paths, frozen = args
    sys.path.insert(0, str(paths["semfg_root"]))
    for p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import controller as ctl
    import controllers as pfc
    import fastsim as fs
    import larmor_controllers as lc
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym.simulator import SEMSimulator

    vi = int(vid[4:])
    man = fs.load_manifest(paths["data_root"])
    tab = fs.VolumeTable(vid, paths["frames_v1"], man[vid])
    all_starts = [o for o in tab.offsets if all(abs(o[k]) <= tab.half[k] for k in range(3))]
    stride = max(1, len(all_starts) // 36)
    picked = all_starts[::stride][:36]

    sem = SEMSimulator(paths["data_root"], volume_ids=[vid], max_steps=50, open_world_margin=2)
    rows: list[list] = []
    # (noise_label, cond, poisson_gain, read_sigma)
    conditions = (
        ("clean", "H0", 0.0, 0.0),
        ("poisson_g050_r2", "H0", 0.50, 2.0),
        ("poisson_g015_r2", "H0", 0.15, 2.0),
        ("h1z_clean", "H1z", 0.0, 0.0),
        ("h1z_poisson_g050_r2", "H1z", 0.50, 2.0),
    )
    for label, cond, gain, rsig in conditions:
        for cname in ("ba_larmor_mu_hc", "mu_hc_v3", "pcp_polish"):
            ok = la = ws = tr = sum_st = 0
            for idx_s, st in enumerate(picked):
                adp = _RealImageSimAdapter(sem, cond=cond, poisson_gain=gain, read_sigma=rsig)
                adp.reset(vid, st, max_steps=50, seed=100000 * vi + 1000 * idx_s + int(round(gain * 1000)))
                if cname == "ba_larmor_mu_hc":
                    lc.BALarmorMUHCController(
                        rho_thresh=frozen["rho_thresh"],
                        drop_min=frozen["drop_min"],
                        trust_tau=frozen["trust_tau"],
                        describe_fn=pcp.describe,
                        metrics_fn=ctl.compute_physics_metrics,
                    ).run(adp)
                elif cname == "mu_hc_v3":
                    lc.MUHCv3Controller(
                        rho_thresh=frozen["rho_thresh"],
                        drop_min=frozen["drop_min"],
                        metrics_fn=ctl.compute_physics_metrics,
                    ).run(adp)
                else:
                    pfc.PCPPhysicsPolishController(describe_fn=pcp.describe).run(adp)
                if not adp.done:
                    adp.stop()
                oc = adp.outcome
                ok += int(oc == "success")
                ws += int(oc == "wrong_stop")
                tr += int(oc == "truncated")
                la += int(oc == "left_area")
                sum_st += int(adp.steps)
            rows.append([label, cond, gain, rsig, cname, vi, len(picked), ok, ws, tr, la, sum_st])
    return rows


def _build_demo_npz(paths: dict[str, Any], frozen: dict[str, float], out_npz: Path) -> dict[str, Any]:
    """Capture unmodified vol_25 388x388 uint8 micrographs visited by 4 live CPU episodes."""
    sys.path.insert(0, str(paths["semfg_root"]))
    for p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import controller as ctl
    import larmor_controllers as lc
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym.simulator import SEMSimulator

    sem = SEMSimulator(paths["data_root"], volume_ids=["vol_25"], max_steps=50, open_world_margin=2)
    demo_starts = [(-3, -2, 2), (2, -3, -1)]
    frames_map: dict[tuple[int, int, int], np.ndarray] = {}
    episodes_meta = []

    for cname in ("ba_larmor_mu_hc", "mu_hc_v3"):
        for st in demo_starts:
            adp = _RealImageSimAdapter(sem, cond="H0")
            adp.reset("vol_25", st, max_steps=50)
            if cname == "ba_larmor_mu_hc":
                stat = lc.BALarmorMUHCController(
                    rho_thresh=frozen["rho_thresh"],
                    drop_min=frozen["drop_min"],
                    trust_tau=frozen["trust_tau"],
                    describe_fn=pcp.describe,
                    metrics_fn=ctl.compute_physics_metrics,
                ).run(adp)
            else:
                stat = lc.MUHCv3Controller(
                    rho_thresh=frozen["rho_thresh"],
                    drop_min=frozen["drop_min"],
                    metrics_fn=ctl.compute_physics_metrics,
                ).run(adp)
            if not adp.done:
                adp.stop()
            for k, arr in adp._visited_raw.items():
                frames_map[k] = arr
            episodes_meta.append({
                "ctrl": cname,
                "start": list(st),
                "outcome": str(adp.outcome),
                "steps": int(adp.steps),
                "final": list(adp._act),
                "phi_deg": stat.get("phi_deg"),
            })

    offsets = sorted(frames_map.keys())
    imgs = np.stack([frames_map[o] for o in offsets], axis=0).astype(np.uint8)
    np.savez_compressed(
        out_npz,
        volume=np.array("vol_25"),
        half=np.array([4, 4, 4], dtype=np.int32),
        offsets=np.asarray(offsets, dtype=np.int32),
        images=imgs,
        episodes_json=np.array(json.dumps(episodes_meta, sort_keys=True)),
    )
    return {"path": str(out_npz.name), "n_frames": len(offsets), "bytes": out_npz.stat().st_size, "episodes": episodes_meta}


def _benchmark_per_call_latency(paths: dict[str, Any], frozen: dict[str, float], out_csv: Path) -> dict[str, Any]:
    """Record 200 raw unmemoized single-thread CPU call timings (ms) on real 388x388 uint8 micrographs."""
    sys.path.insert(0, str(paths["semfg_root"]))
    for p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import controller as ctl
    import controllers as pfc
    import larmor_controllers as lc
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym.simulator import SEMSimulator

    sem = SEMSimulator(paths["data_root"], volume_ids=["vol_25"], max_steps=50, open_world_margin=2)
    sample_offsets = [(z, x, y) for z in (-3, -1, 0, 2) for x in (-2, 0, 2) for y in (-2, 0, 2)]
    raw_imgs = []
    for o in sample_offsets:
        raw_imgs.append(sem.reset(volume_id="vol_25", start=o).copy())

    rows: list[list] = []
    # Warmup
    ctl.compute_physics_metrics(raw_imgs[0])
    pcp.describe(raw_imgs[0])

    for i in range(200):
        img = raw_imgs[i % len(raw_imgs)]
        t0 = time.perf_counter()
        ctl.compute_physics_metrics(img)
        dt_phys = (time.perf_counter() - t0) * 1000.0
        rows.append(["compute_physics_metrics", i, round(dt_phys, 4)])

        t0 = time.perf_counter()
        pcp.describe(img)
        dt_pcp = (time.perf_counter() - t0) * 1000.0
        rows.append(["pcp_describe", i, round(dt_pcp, 4)])

    # Full unmemoized episodes to get exact per-step controller CPU latency
    for cname in ("pcp_polish", "ba_larmor_mu_hc", "mu_hc_v3"):
        for ep_i, st in enumerate(sample_offsets[:20]):
            adp = _RealImageSimAdapter(sem, cond="H0")
            adp.reset("vol_25", st, max_steps=50)
            t0 = time.perf_counter()
            if cname == "pcp_polish":
                pfc.PCPPhysicsPolishController(describe_fn=pcp.describe).run(adp)
            elif cname == "ba_larmor_mu_hc":
                lc.BALarmorMUHCController(
                    rho_thresh=frozen["rho_thresh"],
                    drop_min=frozen["drop_min"],
                    trust_tau=frozen["trust_tau"],
                    describe_fn=pcp.describe,
                    metrics_fn=ctl.compute_physics_metrics,
                ).run(adp)
            else:
                lc.MUHCv3Controller(
                    rho_thresh=frozen["rho_thresh"],
                    drop_min=frozen["drop_min"],
                    metrics_fn=ctl.compute_physics_metrics,
                ).run(adp)
            if not adp.done:
                adp.stop()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rows.append([f"{cname}_per_step", ep_i, round(dt_ms / max(1, adp.steps), 4)])

    _write_gz_csv(out_csv, ["op", "call_idx", "ms"], rows)
    by_op: dict[str, list[float]] = {}
    for op, _, ms in rows:
        by_op.setdefault(op, []).append(float(ms))
    return {op: {"n": len(v), "mean_ms": round(float(np.mean(v)), 3), "median_ms": round(float(np.median(v)), 3)} for op, v in by_op.items()}


def _sensitivity_worker(args: tuple[str, dict[str, Any], dict[str, float]]) -> list[list]:
    """Check +-25% perturbation sensitivity of v2 controller parameters (not inherited controller.py constants)."""
    vid, paths, frozen = args
    sys.path.insert(0, str(paths["semfg_root"]))
    sys.path.insert(0, str(paths["semfg_root"] / "scripts"))
    for p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import controller as ctl
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    vi = int(vid[4:])
    split = "blind14" if 18 <= vi <= 31 else "train26"
    man = fs.load_manifest(paths["data_root"])
    tab = fs.VolumeTable(vid, paths["frames_v1"], man[vid])
    pd = np.load(paths["pcp_cache"] / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, pd)
    ls2.install_v2_patches()

    all_starts = [o for o in tab.offsets if all(abs(o[k]) <= tab.half[k] for k in range(3))]
    picked = all_starts[::4]
    rows: list[list] = []
    # Perturb v2 controller parameters (rho_thresh, drop_min, cache_ttl, trust_tau) by +-25%
    variants = [
        ("baseline", 1.0, frozen["rho_thresh"], frozen["drop_min"], frozen["trust_tau"], 12),
        ("rho_075x", 0.75, round(frozen["rho_thresh"] * 0.75, 4), frozen["drop_min"], frozen["trust_tau"], 12),
        ("rho_125x", 1.25, round(frozen["rho_thresh"] * 1.25, 4), frozen["drop_min"], frozen["trust_tau"], 12),
        ("drop_075x", 0.75, frozen["rho_thresh"], round(frozen["drop_min"] * 0.75, 4), frozen["trust_tau"], 12),
        ("drop_125x", 1.25, frozen["rho_thresh"], round(frozen["drop_min"] * 1.25, 4), frozen["trust_tau"], 12),
        ("tau_075x", 0.75, frozen["rho_thresh"], frozen["drop_min"], round(frozen["trust_tau"] * 0.75, 4), 12),
        ("tau_125x", 1.25, frozen["rho_thresh"], frozen["drop_min"], round(frozen["trust_tau"] * 1.25, 4), 12),
        ("ttl_075x", 0.75, frozen["rho_thresh"], frozen["drop_min"], frozen["trust_tau"], 9),
        ("ttl_125x", 1.25, frozen["rho_thresh"], frozen["drop_min"], frozen["trust_tau"], 15),
    ]
    try:
        orig_ttl = lc.CACHE_TTL_STEPS
        for vname, mult, rho_t, drop_m, tau, ttl in variants:
            lc.CACHE_TTL_STEPS = ttl
            for cond in ("H0", "H1z", "H_Drift04"):
                sim = ls2.LensSimV2(tab, 50, cond)
                ok = 0
                for st in picked:
                    sim.reset(st)
                    lc.BALarmorMUHCController(
                        rho_thresh=rho_t, drop_min=drop_m, trust_tau=tau, describe_fn=desc
                    ).run(sim)
                    if not sim.done:
                        sim.stop()
                    ok += int(sim.outcome == "success")
                rows.append([vname, mult, cond, split, vi, len(picked), ok])
        lc.CACHE_TTL_STEPS = orig_ttl
    finally:
        restore()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--frames-v1", type=Path, required=True)
    ap.add_argument("--pcp-cache", type=Path, required=True)
    ap.add_argument("--tuning-json", type=Path, default=_THIS_DIR / "logs" / "train26_lodo_tuning.json")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--poisson-only", action="store_true", help="only re-run real pixel-level Poisson shot-noise test on Train-26 design volumes")
    ap.add_argument("--poisson-split", choices=("train26",), default="train26", help="volume split for Poisson check (strictly Train-26 design volumes)")
    args = ap.parse_args()

    tune = json.loads(args.tuning_json.read_text(encoding="utf-8"))
    frozen = tune["selected_params"]
    paths = {
        "semfg_root": args.semfg_root,
        "data_root": args.data_root,
        "frames_v1": args.frames_v1,
        "pcp_cache": args.pcp_cache,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Live SEMSimulator PNG Parity (>= 280 episodes across all 14 Blind-14 vols + 3 Train-26 vols = 340 episodes)
    if not args.poisson_only:
        parity_vols = [f"vol_{i:02d}" for i in range(18, 32)] + ["vol_01", "vol_08", "vol_16"]
        print(f"[{time.time()-t0:6.1f}s] Running live SEMSimulator PNG parity across {len(parity_vols)} volumes (340 episodes)...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(parity_vols))) as pool:
            par_res = list(pool.map(_parity_worker, [(v, paths, frozen) for v in parity_vols]))
        total_eps = sum(r["n_episodes"] for r in par_res)
        all_mm = [m for r in par_res for m in r["mismatches"]]
        parity_summary = {
            "total_live_episodes": total_eps,
            "n_volumes": len(parity_vols),
            "n_mismatches": len(all_mm),
            "ba_larmor_live_ok": sum(r["n_ok_live"]["ba_larmor_mu_hc"] for r in par_res),
            "mu_hc_v3_live_ok": sum(r["n_ok_live"]["mu_hc_v3"] for r in par_res),
            "per_vol": par_res,
        }
        (args.out_dir / "live_semsim_parity.json").write_text(json.dumps(parity_summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[{time.time()-t0:6.1f}s] Live SEMSimulator parity: {total_eps} episodes, {len(all_mm)} mismatches", flush=True)
        if len(all_mm) > 0:
            raise RuntimeError(f"Live SEMSimulator parity FAILED with {len(all_mm)} mismatches: {all_mm[:3]}")

        # 2. Live CPU demo bundle (demo_larmor_v2.npz)
        print(f"[{time.time()-t0:6.1f}s] Building live CPU demo_larmor_v2.npz...", flush=True)
        demo_meta = _build_demo_npz(paths, frozen, _THIS_DIR / "demo_larmor_v2.npz")
        print(f"[{time.time()-t0:6.1f}s] Demo bundle: {demo_meta}", flush=True)

    # 3. Real pixel-level Poisson + Gaussian shot-noise stress test on 388x388 micrographs (Train-26 design volumes only)
    blind14 = {f"vol_{i:02d}" for i in range(18, 32)}
    poisson_vols = [f"vol_{i:02d}" for i in range(1, 41) if f"vol_{i:02d}" not in blind14]
    if not set(poisson_vols).isdisjoint(blind14):
        raise RuntimeError("Poisson validation must not touch Blind-14 volumes")
    print(f"[{time.time()-t0:6.1f}s] Running real pixel-level Poisson shot-noise test on {len(poisson_vols)} Train-26 design volumes...", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(poisson_vols))) as pool:
        p_rows = [row for sub in pool.map(_poisson_worker, [(v, paths, frozen) for v in poisson_vols]) for row in sub]
    _write_gz_csv(
        args.out_dir / "real_poisson_shot_noise.csv.gz",
        ["noise_cond", "lag_cond", "poisson_gain", "read_sigma", "ctrl", "vol", "n", "exact", "ws", "trunc", "la", "sum_steps"],
        p_rows,
    )
    print(f"[{time.time()-t0:6.1f}s] Wrote real_poisson_shot_noise.csv.gz ({len(p_rows)} rows, Train-26 only)", flush=True)

    if args.poisson_only:
        return 0

    # 4. Raw per-call single-thread CPU latency CSV
    print(f"[{time.time()-t0:6.1f}s] Benchmarking 200 raw unmemoized CPU calls...", flush=True)
    lat_summary = _benchmark_per_call_latency(paths, frozen, args.out_dir / "per_call_latency.csv.gz")
    print(f"[{time.time()-t0:6.1f}s] Per-call latency: {json.dumps(lat_summary, sort_keys=True)}", flush=True)

    # 5. v2 controller parameter +-25% sensitivity check
    sens_vols = ["vol_01", "vol_08", "vol_16", "vol_18", "vol_25", "vol_31"]
    print(f"[{time.time()-t0:6.1f}s] Running v2 parameter +-25% sensitivity check...", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(sens_vols))) as pool:
        s_rows = [row for sub in pool.map(_sensitivity_worker, [(v, paths, frozen) for v in sens_vols]) for row in sub]
    _write_gz_csv(
        args.out_dir / "stage2_sensitivity.csv.gz",
        ["variant", "mult", "cond", "split", "vol", "n", "exact"],
        s_rows,
    )
    print(f"[{time.time()-t0:6.1f}s] Validation suite complete in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
