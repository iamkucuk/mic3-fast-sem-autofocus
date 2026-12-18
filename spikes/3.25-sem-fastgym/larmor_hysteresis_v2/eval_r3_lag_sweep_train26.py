#!/usr/bin/env python3
"""Pre-registered Round-3 Train-26 x0.5 / x1 / x2 lag-parameter sweep.

Runs ONCE on Train-26 design volumes ONLY (vol_01..vol_17, vol_32..vol_40;
15,140 starts; 0 Blind-14 volumes) with:
  - Frozen v2.1 controllers (`ba_larmor_mu_hc`, `mu_hc_v3` from `larmor_controllers.py`)
  - Unwrapped baselines (`rl_rtb_oos` using 5-day LODO OOS bundles, `pcp_polish`)
  - Exact v2.0 (`53e6d56`) `BacklashActuatorV2` wrapper (`ba2v20_rl_rtb`, `ba2v20_pcp_polish`)
  - Unmodified `lens_sim_v2.py` (extra x0.5 / x2 conditions registered in-memory only)

See PREREG_R3_LAG_SWEEP.md committed BEFORE execution.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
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
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import lens_metrics_v2 as lm2  # noqa: E402

Pos = tuple[int, int, int]
BLIND14 = frozenset(f"vol_{i:02d}" for i in range(18, 32))
TRAIN26 = tuple(f"vol_{i:02d}" for i in range(1, 41) if f"vol_{i:02d}" not in BLIND14)
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}

EXTRA_LAG_CONDITIONS: dict[str, dict[str, Any]] = {
    "H_DAC_Z15_bal": {"kind": "dac_z", "h_dac": 15.0, "sigma": "balanced"},
    "H_DAC_Z60_bal": {"kind": "dac_z", "h_dac": 60.0, "sigma": "balanced"},
    "H_Eddy_tau05": {"kind": "eddy", "alpha": 0.80, "axes": (0, 1, 2)},
    "H_Eddy_tau20": {"kind": "eddy", "alpha": 0.33, "axes": (0, 1, 2)},
    "H_Drift02": {"kind": "drift", "rate_z": 0.02},
    "H_Drift08": {"kind": "drift", "rate_z": 0.08},
}

SWEEP_REGIMES: tuple[str, ...] = (
    "H_DAC_Z15_bal",
    "H_DAC_Z30_bal",
    "H_DAC_Z60_bal",
    "H_Eddy_tau05",
    "H_Eddy45",
    "H_Eddy_tau20",
    "H_Drift02",
    "H_Drift04",
    "H_Drift08",
)

SWEEP_CTRLS: tuple[str, ...] = (
    "ba_larmor_mu_hc",
    "mu_hc_v3",
    "rl_rtb_oos",
    "pcp_polish",
    "ba2v20_rl_rtb",
    "ba2v20_pcp_polish",
)

PV_HDR = [
    "regime", "cond", "ctrl", "cap", "vol", "day",
    "n", "exact", "ws", "trunc", "la",
    "sum_steps", "sum_l1", "sum_rev", "sum_rev_z", "sum_rev_x", "sum_rev_y",
    "sum_par_ms", "sum_ser_ms", "sum_ind_ms",
]


class BacklashActuatorV2V20:
    """Exact copy of BacklashActuatorV2 from commit 53e6d56 (v2.0 first-look wrapper)."""

    def __init__(
        self,
        sim: Any,
        *,
        rho_thresh: float = 0.55,
        drop_min: float = 0.03,
        w_max: int = 3,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self._sim = sim
        self.rho_thresh = float(rho_thresh)
        self.drop_min = float(drop_min)
        self.w_max = int(w_max)
        self._metrics = metrics_fn or ctl.compute_physics_metrics

        self._vpos: list[int] = [int(v) for v in sim.rel_pos]
        self._last_dir: list[int] = [0, 0, 0]
        self.w_hat: list[int] = [0, 0, 0]
        self.w_confirmed: list[bool] = [False, False, False]
        self.eddy_mode: list[bool] = [False, False, False]
        self.eddy_checked: list[bool] = [False, False, False]

        self._cur_score: float = float(self._metrics(sim.image).score)
        self._prev_axis_state: list[tuple[float, int, int] | None] = [None, None, None]
        self._turn_info: list[tuple[float, float, int, int] | None] = [None, None, None]

    @property
    def rel_pos(self) -> Pos:
        return (self._vpos[0], self._vpos[1], self._vpos[2])

    @property
    def steps(self) -> int:
        return int(self._sim.steps)

    @property
    def max_steps(self) -> int:
        return int(self._sim.max_steps)

    @property
    def steps_remaining(self) -> int:
        return int(self._sim.steps_remaining)

    @property
    def done(self) -> bool:
        return bool(self._sim.done)

    @property
    def outcome(self):
        return self._sim.outcome

    @property
    def image(self):
        return self._sim.image

    @property
    def t(self):
        return self._sim.t

    def grab_image(self, roi_coords=None):
        return self._sim.grab_image(roi_coords)

    def stop(self):
        return self._sim.stop()

    def _raw_step(self, dz: int, dx: int, dy: int):
        img, done, info = self._sim.step(int(dz), int(dx), int(dy))
        for k, d in enumerate((dz, dx, dy)):
            if d != 0:
                self._last_dir[k] = 1 if d > 0 else -1
        if not done:
            self._cur_score = float(self._metrics(img).score)
        return img, done, info

    def _step_single_axis(self, axis: int, dv: int):
        s = 1 if dv > 0 else -1
        mag = abs(dv)
        is_rev = (self._last_dir[axis] != 0 and s == -self._last_dir[axis])
        s_before = self._cur_score

        if is_rev and self.w_confirmed[axis] and not self.eddy_mode[axis]:
            du = [0, 0, 0]
            du[axis] = s * (mag + self.w_hat[axis])
            img, done, info = self._raw_step(du[0], du[1], du[2])
            self._vpos[axis] += dv
            self._turn_info[axis] = None
            return img, done, info

        ti = self._turn_info[axis]
        if is_rev and not self.w_confirmed[axis] and not self.eddy_mode[axis] and ti is not None and ti[2] == -s:
            s_peak, s_turn, _cd, climb_steps = ti
            drop = s_peak - s_turn
            du1 = [0, 0, 0]
            du1[axis] = s
            img, done, info = self._raw_step(du1[0], du1[1], du1[2])
            if done:
                self._vpos[axis] += dv
                return img, done, info
            rho = (self._cur_score - s_turn) / max(drop, 1e-9)
            w_obs = 0
            if rho < self.rho_thresh:
                for j in range(2, self.w_max + 2):
                    if self._sim.steps_remaining <= 1:
                        break
                    img, done, info = self._raw_step(du1[0], du1[1], du1[2])
                    if done:
                        self._vpos[axis] += dv
                        return img, done, info
                    rho = (self._cur_score - s_turn) / max(drop, 1e-9)
                    if rho >= self.rho_thresh:
                        w_obs = j - 1
                        break
                    if j == 2 and not self.eddy_checked[axis] and self._sim.steps_remaining >= 2:
                        self.eddy_checked[axis] = True
                        img_h, done_h, info_h = self._raw_step(0, 0, 0)
                        if done_h:
                            self._vpos[axis] += dv
                            return img_h, done_h, info_h
                        if (self._cur_score - s_turn) / max(drop, 1e-9) >= self.rho_thresh:
                            self.eddy_mode[axis] = True
                            self.w_hat[axis] = 0
                            self.w_confirmed[axis] = False
                            w_obs = 0
                            img, done, info = img_h, done_h, info_h
                            break
                if not self.eddy_mode[axis] and w_obs > 0:
                    self.w_hat[axis] = min(self.w_max, w_obs)
                    if climb_steps == 1 or self.eddy_checked[axis]:
                        self.w_confirmed[axis] = True
            else:
                if climb_steps == 1:
                    self.w_hat[axis] = 0
                    self.w_confirmed[axis] = True

            rem_mag = mag - 1
            if rem_mag > 0 and not done and self._sim.steps_remaining >= 1:
                du_rem = [0, 0, 0]
                du_rem[axis] = s * rem_mag
                img, done, info = self._raw_step(du_rem[0], du_rem[1], du_rem[2])
            self._vpos[axis] += dv
            self._turn_info[axis] = None
            return img, done, info

        du = [0, 0, 0]
        du[axis] = dv
        img, done, info = self._raw_step(du[0], du[1], du[2])
        self._vpos[axis] += dv
        if not done:
            prev = self._prev_axis_state[axis]
            if prev is not None and prev[1] == s:
                s_pk, _pd, c_st = prev
                if self._cur_score > s_pk:
                    self._prev_axis_state[axis] = (self._cur_score, s, c_st + 1)
                    self._turn_info[axis] = None
                elif self._cur_score < s_pk - self.drop_min:
                    self._turn_info[axis] = (s_pk, self._cur_score, s, c_st)
                    self._prev_axis_state[axis] = None
            else:
                if self._cur_score < s_before - self.drop_min:
                    self._turn_info[axis] = (s_before, self._cur_score, s, 1)
                    self._prev_axis_state[axis] = None
                else:
                    self._prev_axis_state[axis] = (max(s_before, self._cur_score), s, 1)
                    self._turn_info[axis] = None
        return img, done, info

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._sim.done:
            raise RuntimeError("episode already done")
        dvs = (int(dz), int(dx), int(dy))
        nz = [k for k in range(3) if dvs[k] != 0]
        if not nz:
            return self._raw_step(0, 0, 0)
        if len(nz) == 1:
            return self._step_single_axis(nz[0], dvs[nz[0]])

        unconf_rev = [
            k for k in nz
            if self._last_dir[k] != 0
            and (1 if dvs[k] > 0 else -1) == -self._last_dir[k]
            and not self.w_confirmed[k]
            and not self.eddy_mode[k]
            and self._turn_info[k] is not None
        ]
        if unconf_rev and self._sim.steps_remaining >= len(unconf_rev) * (self.w_max + 2) + 3:
            img, done, info = self._sim.image, False, {}
            for k in unconf_rev:
                img, done, info = self._step_single_axis(k, dvs[k])
                if done:
                    return img, done, info
            rem = [dvs[k] if k not in unconf_rev else 0 for k in range(3)]
            if any(rem) and self._sim.steps_remaining >= 1:
                return self.step(rem[0], rem[1], rem[2])
            return img, done, info

        cmd = [0, 0, 0]
        for k in nz:
            s = 1 if dvs[k] > 0 else -1
            is_rev = (self._last_dir[k] != 0 and s == -self._last_dir[k])
            preload = self.w_hat[k] if (is_rev and self.w_confirmed[k] and not self.eddy_mode[k]) else 0
            cmd[k] = s * (abs(dvs[k]) + preload)
            self._vpos[k] += dvs[k]
            self._prev_axis_state[k] = None
            self._turn_info[k] = None
        return self._raw_step(cmd[0], cmd[1], cmd[2])

    def move_to(self, rz: int, rx: int, ry: int):
        return self.step(int(rz) - self._vpos[0], int(rx) - self._vpos[1], int(ry) - self._vpos[2])

    def get_focus(self):
        return (30000.0 + self._vpos[0] * self._sim.t.dac_steps[0], 0.0)

    def set_focus_safe(self, coarse_dac, fine_dac):
        if self.done:
            return
        cur_z, _ = self.get_focus()
        dz = int(round((float(coarse_dac) - cur_z) / self._sim.t.dac_steps[0]))
        if dz != 0:
            self.step(dz=dz)

    def get_stigmation(self):
        return (self._vpos[1] * self._sim.t.dac_steps[1], self._vpos[2] * self._sim.t.dac_steps[2])

    def set_stigmation(self, sx, sy):
        if self.done:
            return
        cx, cy = self.get_stigmation()
        dx = int(round((float(sx) - cx) / self._sim.t.dac_steps[1]))
        dy = int(round((float(sy) - cy) / self._sim.t.dac_steps[2]))
        if dx != 0 or dy != 0:
            self.step(dx=dx, dy=dy)


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def _worker(task: tuple[str, dict[str, Any], dict[str, float]]) -> dict[str, Any]:
    vid, cfg_args, frozen = task
    if vid in BLIND14:
        raise RuntimeError(f"FORBIDDEN: Blind-14 volume {vid} must NEVER be scored in Round-3 lag sweep!")

    semfg_root = cfg_args["semfg_root"]
    for p in (semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import afas_rl_v2
    import controllers as pfc
    import eval_larmor_v2 as ev2
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    # Register unseen x0.5 / x2 conditions in memory without editing lens_sim_v2.py
    for k, spec in EXTRA_LAG_CONDITIONS.items():
        ls2.LAG_CONDITIONS_V2[k] = spec

    t0 = time.time()
    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]

    man = fs.load_manifest(Path(cfg_args["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg_args["frames_v1"]), man[vid])
    pd = np.load(Path(cfg_args["pcp_cache"]) / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, pd)
    ls2.install_v2_patches()

    rl_bundle = Path(cfg_args["rl_models_dir"]) / f"lodo_{day}"
    if not (rl_bundle / "policy.onnx").is_file():
        raise FileNotFoundError(f"Missing LODO RL bundle: {rl_bundle}")
    rl_policy = afas_rl_v2.RLPolicy(str(rl_bundle))
    meta_id = str(rl_policy.meta.get("model_id", ""))
    if "all40" in meta_id.lower():
        raise RuntimeError(f"Forbidden all40 RL model detected: {meta_id}")

    pcp_cfg = pfc.FROZEN_POLISH_CONFIG
    pcp_polish = pfc.PCPPhysicsPolishController(
        mode=pcp_cfg["mode"],
        max_pcp_steps=pcp_cfg["max_pcp_steps"],
        min_polish_rem=pcp_cfg["min_polish_rem"],
        phys_max_excursion=pcp_cfg["phys_max_excursion"],
        use_polish=True,
        describe_fn=desc,
    )

    rho = float(frozen["rho_thresh"])
    drop = float(frozen["drop_min"])
    tau = float(frozen["trust_tau"])
    fit_memo: dict = {}
    ba_larmor = lc.BALarmorMUHCController(rho_thresh=rho, drop_min=drop, trust_tau=tau, describe_fn=desc, fit_memo=fit_memo)
    mu_hc_v3 = lc.MUHCv3Controller(rho_thresh=rho, drop_min=drop)

    starts = tab.lattice_starts()
    cap = 50
    pv_rows: list[list] = []

    try:
        for regime in SWEEP_REGIMES:
            for ctrl_name in SWEEP_CTRLS:
                sim = ls2.LensSimV2(tab, cap, regime, shot_noise_sigma=0.0)
                oc_cnt = [0, 0, 0, 0]
                s_steps = s_l1 = s_rev = s_rz = s_rx = s_ry = s_par = s_ser = s_ind = 0
                for st in starts:
                    sim.reset(st)
                    if ctrl_name == "ba_larmor_mu_hc":
                        ba_larmor.run(sim)
                    elif ctrl_name == "mu_hc_v3":
                        mu_hc_v3.run(sim)
                    elif ctrl_name == "rl_rtb_oos":
                        ev2._rl_rtb_run(sim, rl_policy, afas_rl_v2.ObservationBuilder)
                    elif ctrl_name == "pcp_polish":
                        pcp_polish.run(sim)
                    elif ctrl_name == "ba2v20_rl_rtb":
                        wsim = BacklashActuatorV2V20(sim, rho_thresh=rho, drop_min=drop)
                        ev2._rl_rtb_run(wsim, rl_policy, afas_rl_v2.ObservationBuilder)
                    elif ctrl_name == "ba2v20_pcp_polish":
                        wsim = BacklashActuatorV2V20(sim, rho_thresh=rho, drop_min=drop)
                        pcp_polish.run(wsim)
                    else:
                        raise KeyError(ctrl_name)
                    if not sim.done:
                        sim.stop()
                    r = sim.result_row()
                    oc = OUT_MAP[r["outcome"]]
                    steps = int(r["steps"])
                    if not (1 <= steps <= cap):
                        raise AssertionError(f"Bad steps {steps} on {vid} {regime} {ctrl_name} {st}")
                    ms = ls2.move_stats(sim.moves)
                    l1 = sum(ms["l1"])
                    rev_t = sum(ms["rev"])
                    par_ms, ser_ms, ind_ms = lm2.su7000_episode_times_ms(sim.moves, steps, vi)
                    oc_cnt[oc] += 1
                    s_steps += steps
                    s_l1 += l1
                    s_rev += rev_t
                    s_rz += ms["rev"][0]
                    s_rx += ms["rev"][1]
                    s_ry += ms["rev"][2]
                    s_par += par_ms
                    s_ser += ser_ms
                    s_ind += ind_ms
                pv_rows.append([
                    regime, regime, ctrl_name, cap, vi, day,
                    len(starts), oc_cnt[0], oc_cnt[1], oc_cnt[2], oc_cnt[3],
                    s_steps, s_l1, s_rev, s_rz, s_rx, s_ry, s_par, s_ser, s_ind,
                ])
    finally:
        restore()

    return {"vid": vid, "n_starts": len(starts), "wall_s": round(time.time() - t0, 2), "pv_rows": pv_rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-registered Round-3 Train-26 x0.5/x1/x2 lag sweep")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--frames-v1", required=True)
    ap.add_argument("--pcp-cache", required=True)
    ap.add_argument("--semfg-root", required=True)
    ap.add_argument("--rl-models-dir", default=str(_THIS_DIR / "models"))
    ap.add_argument("--out-dir", default=str(_THIS_DIR / "logs"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    if args.workers > 8:
        raise ValueError(f"Brief caps workers at <= 8, got {args.workers}")

    tune = json.loads((_THIS_DIR / "logs" / "train26_lodo_tuning.json").read_text(encoding="utf-8"))
    if tune.get("blind14_touched") is not False:
        raise RuntimeError("train26_lodo_tuning.json does not certify blind14_touched=False")
    frozen = tune["selected_params"]

    cfg_args = {
        "data_root": str(Path(args.data_root).resolve()),
        "frames_v1": str(Path(args.frames_v1).resolve()),
        "pcp_cache": str(Path(args.pcp_cache).resolve()),
        "semfg_root": str(Path(args.semfg_root).resolve()),
        "rl_models_dir": str(Path(args.rl_models_dir).resolve()),
    }

    t0 = time.time()
    all_rows: list[list] = []
    per_vol_wall: dict[str, float] = {}
    tasks = [(v, cfg_args, frozen) for v in TRAIN26]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_worker, tasks):
            all_rows.extend(res["pv_rows"])
            per_vol_wall[res["vid"]] = res["wall_s"]
            print(f"[done] {res['vid']} ({res['n_starts']} starts) in {res['wall_s']}s", flush=True)

    all_rows.sort(key=lambda r: (r[0], r[2], int(r[3]), int(r[4])))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "r3_lag_sweep_train26.csv.gz"
    _write_gz_csv(out_csv, PV_HDR, all_rows)

    meta = {
        "prereg_file": "PREREG_R3_LAG_SWEEP.md",
        "split": "Train-26 design volumes only (0 Blind-14 volumes)",
        "n_volumes": len(TRAIN26),
        "volumes": list(TRAIN26),
        "blind14_scored": False,
        "regimes": list(SWEEP_REGIMES),
        "controllers": list(SWEEP_CTRLS),
        "cap": 50,
        "frozen_params": frozen,
        "wrapper_version": "BacklashActuatorV2 exact copy from commit 53e6d56 (v2.0)",
        "workers": args.workers,
        "total_rows": len(all_rows),
        "wall_s": round(time.time() - t0, 2),
        "per_vol_wall_s": per_vol_wall,
    }
    (out_dir / "r3_lag_sweep_train26_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_csv} ({len(all_rows)} rows) in {meta['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
