#!/usr/bin/env python3
"""Evaluation runner for Track 3.25 lag/hysteresis side study (larmor_hysteresis_v2).

Evaluates lag-aware controllers (`ba_larmor_mu_hc`, `mu_hc_v3`, `BacklashActuatorV2` wrappers)
and baseline controllers (`pcp_polish`, out-of-sample `rl_rtb_oos`, `system1`, composed
`unified_3regime`) across SEM-FASTGym volumes (25,346 starts; Blind-14 = 10,206
starts; Train-26 = 15,140 starts) and Kill-Test gates (KT-1..KT-9).

Key guarantees:
- Reads frozen hyperparameters strictly from ``logs/train26_lodo_tuning.json``
  (asserts ``blind14_touched is False``).
- ZERO use of ``plain47_64_64_32_all40``: loads strictly Train-26-only RL ONNX on
  Blind-14 volumes and strictly 5-day LODO fold RL ONNX on Train-26 volumes.
- Uses ``lens_metrics_v2.py`` (upstream ``SETTLE_ALPHA = 0.005``) and symmetric
  ``NoisyToken`` shot-noise injection across Physics, RL, and PCP.
- Writes compact gzipped raw logs (total directory <= 12 MB) from which
  ``replay_larmor_v2.py`` recomputes every headline number and day-cluster CI.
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
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_U3_DIR = _SPIKE_DIR / "unified_3regime"
_RLP_DIR = _SPIKE_DIR / "fairness_rl_polish"
for _p in (str(_THIS_DIR), str(_U3_DIR), str(_PCP_DIR), str(_RLP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lens_metrics_v2 as lm2  # noqa: E402

VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41))
BLIND14 = frozenset(f"vol_{i:02d}" for i in range(18, 32))
TRAIN26 = tuple(v for v in VIDS if v not in BLIND14)
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
TRACE_EVERY = 16

# Primary evaluation job matrix: (label, cond, cap, shot_noise_sigma, controllers)
ALL_CTRLS = (
    "ba_larmor_mu_hc",
    "mu_hc_v3",
    "ba2_pcp_polish",
    "ba2_rl_rtb",
    "ba2_system1",
    "pcp_polish",
    "rl_rtb_oos",
    "system1",
)
CORE_CTRLS = (
    "ba_larmor_mu_hc",
    "mu_hc_v3",
    "ba2_pcp_polish",
    "ba2_rl_rtb",
    "pcp_polish",
    "rl_rtb_oos",
)
PRIMARY_CTRLS = ("ba_larmor_mu_hc", "mu_hc_v3")

EVAL_SPECS: tuple[tuple[str, str, int, float, tuple[str, ...]], ...] = (
    # KT-1 & KT-2: Zero-lag (cap 50 & cap 25)
    ("H0", "H0", 50, 0.0, ALL_CTRLS),
    ("H0", "H0", 25, 0.0, ALL_CTRLS),
    # KT-3: Physical Z-only hysteresis (both polarities + balanced!)
    ("H1z", "H1z", 50, 0.0, ALL_CTRLS),
    ("H1z", "H1z", 25, 0.0, CORE_CTRLS),
    ("H1z_m", "H1z_m", 50, 0.0, CORE_CTRLS),
    ("H_DAC_Z30", "H_DAC_Z30", 50, 0.0, ALL_CTRLS),
    ("H_DAC_Z30", "H_DAC_Z30", 25, 0.0, CORE_CTRLS),
    ("H_DAC_Z30_m", "H_DAC_Z30_m", 50, 0.0, CORE_CTRLS),
    ("H_DAC_Z30_bal", "H_DAC_Z30_bal", 50, 0.0, CORE_CTRLS),
    # KT-4: 3-axis backlash & sigma-invariance
    ("H1p", "H1p", 50, 0.0, ALL_CTRLS),
    ("H1m", "H1m", 50, 0.0, ALL_CTRLS),
    ("H2p", "H2p", 50, 0.0, CORE_CTRLS),
    ("H2m", "H2m", 50, 0.0, CORE_CTRLS),
    ("H_Preisach_bal", "H_Preisach_bal", 50, 0.0, CORE_CTRLS),
    # KT-5: Anti-cheat symmetric shot noise sigma_S = 0.015
    ("H0_n015", "H0", 50, 0.015, CORE_CTRLS),
    ("H1z_n015", "H1z", 50, 0.015, CORE_CTRLS),
    ("H1p_n015", "H1p", 50, 0.015, CORE_CTRLS),
    # KT-6: Eddy-current & thermal focus drift safety
    ("H_Eddy45", "H_Eddy45", 50, 0.0, CORE_CTRLS),
    ("H_Eddy45_Z", "H_Eddy45_Z", 50, 0.0, CORE_CTRLS),
    ("H_Drift04", "H_Drift04", 50, 0.0, CORE_CTRLS),
)

PV_HDR = [
    "regime", "cond", "ctrl", "cap", "noise", "vol", "day",
    "n", "exact", "ws", "trunc", "la",
    "sum_steps", "sum_l1", "sum_rev", "sum_rev_z", "sum_rev_x", "sum_rev_y",
    "sum_par_ms", "sum_ser_ms", "sum_ind_ms", "lin_mod_b50", "lin_hvy_b50",
]
B14_START_HDR = ["regime", "ctrl", "cap", "vol", "oc", "steps", "rev", "par_ms"]
TRACE_HDR = ["regime", "ctrl", "cap", "vol", "sz", "sx", "sy", "oc", "steps", "rev", "l1", "par_ms", "ser_ms", "ind_ms", "moves"]


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def _encode_moves(moves: list[tuple[int, int, int]]) -> str:
    return ";".join(f"{m[0]},{m[1]},{m[2]}" for m in moves)


def _rl_rtb_run(sim: Any, policy: Any, builder_cls: Any) -> None:
    """Standard RL + Return-to-Best using the provided leak-free policy (never all40)."""
    builder = builder_cls(policy.meta)
    last = None
    img = sim.image
    feats = policy.features(img)
    best_pos = tuple(int(v) for v in sim.rel_pos)
    best_val = float(feats[0])
    axis_map = {"Z": 0, "X": 1, "Y": 2}
    while not sim.done:
        if sim.steps_remaining <= 1:
            if tuple(int(v) for v in sim.rel_pos) != best_pos and sim.steps_remaining >= 1:
                sim.move_to(best_pos[0], best_pos[1], best_pos[2])
            if not sim.done:
                sim.stop()
            return
        obs = builder.build(feats, last_action=last)
        act = policy.act(obs)
        if act == policy.stop_action:
            if not sim.done:
                sim.stop()
            return
        ax, delta = policy.moves[act]
        d = [0, 0, 0]
        d[axis_map[ax]] = int(delta)
        img, done, _ = sim.step(d[0], d[1], d[2])
        last = act
        if done:
            return
        feats = policy.features(img)
        if float(feats[0]) > best_val:
            best_val = float(feats[0])
            best_pos = tuple(int(v) for v in sim.rel_pos)


class _LagAwareCNN:
    """CPU ONNX CNN predictor matching System-1's lag-exact adapter."""

    def __init__(self, ex, fs, tab, sess: str, data_root: str, lag_on: bool):
        self.ex, self.fs, self.tab, self.lag_on = ex, fs, tab, lag_on
        self.sess, self.data_root = sess, data_root
        self.table = ex._PRED_TABLES["cnn_pm2"]
        self.memo: dict = {}
        self._ort = None
        self._sim = None
        self._frames: dict = {}

    def _render(self, o):
        if o not in self._frames:
            if self._sim is None:
                from sem_fastgym import SEMSimulator
                self._sim = SEMSimulator(Path(self.data_root), volume_ids=[self.tab.vid], max_steps=50, open_world_margin=2)
                self._sim.reset(volume_id=self.tab.vid, start=(0, 0, 0))
            self._frames[o] = self._sim._render_at(o)
        return self._frames[o]

    def _live(self, offs):
        if self._ort is None:
            import cnn_jump as cj
            import onnxruntime as ort
            self._cj = cj
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            self._ort = ort.InferenceSession(
                str(_SPIKE_DIR / "bundle" / f"cnn_pm2_{self.sess}.fp16.onnx"),
                so, providers=["CPUExecutionProvider"],
            )
        x = self._cj.preprocess([self._render(o) for o in offs])[None]
        out = self._ort.run(None, {"x": x})[0][0]
        return tuple(float(v) for v in np.asarray(out, dtype=np.float64))

    def __call__(self, frames, sim):
        import lens_sim_v2 as ls2
        offs = tuple(self.tab.offsets[self.fs._resolve(ls2.unwrap_base_token(f))[1]] for f in frames)
        q = offs[1]
        if offs == ((q[0] - 2, q[1], q[2]), q, (q[0] + 2, q[1], q[2])) and (self.tab.vid, q) in self.table:
            pred = self.table[(self.tab.vid, q)]
        else:
            if offs not in self.memo:
                self.memo[offs] = self._live(offs)
            pred = self.memo[offs]
        self.ex._record_cnn(sim, q, pred)
        return pred


def _eval_volume_worker(task: tuple) -> dict[str, Any]:
    vid, cfg_args, frozen_params = task
    semfg_root = cfg_args["semfg_root"]
    for p in (semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import afas_rl_v2
    import controller as ctl
    import controllers as pfc
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs
    import jev_system1 as js1
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    t0 = time.time()
    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]
    is_b14 = vid in BLIND14

    man = fs.load_manifest(Path(cfg_args["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg_args["frames_v1"]), man[vid])
    pd = np.load(Path(cfg_args["pcp_cache"]) / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, pd)
    ls2.install_v2_patches()

    # Load strictly leak-free RL ONNX bundle (Train-26-only on Blind-14; LODO fold on Train-26)
    rl_models_dir = Path(cfg_args["rl_models_dir"])
    if is_b14:
        rl_bundle = rl_models_dir / "train26"
    else:
        rl_bundle = rl_models_dir / f"lodo_{day}"
    if not (rl_bundle / "policy.onnx").is_file():
        raise FileNotFoundError(f"Missing leak-free RL bundle: {rl_bundle}")
    rl_policy = afas_rl_v2.RLPolicy(str(rl_bundle))
    # Verify bundle metadata is strictly NOT all40
    meta_id = str(rl_policy.meta.get("model_id", ""))
    if "all40" in meta_id.lower():
        raise RuntimeError(f"Forbidden all40 RL model detected: {meta_id}")

    specs = cfg_args.get("eval_specs", EVAL_SPECS)
    need_system1 = any(c in ("system1", "ba2_system1") for _, _, _, _, ctrls in specs for c in ctrls)
    if need_system1:
        # System-1 LOSO context
        emb_d = np.load(Path(cfg_args["ideac_dir"]) / "emb_cache" / f"{vid}.npz")
        emb_map = {tuple(int(v) for v in o): i for i, o in enumerate(emb_d["offsets"])}
        perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
        emb_arr = emb_d["emb"][perm].astype(np.float32)
        stat_arr = emb_d["stats"][perm].astype(np.float32)
        head = eg.NumpyPairHead(Path(cfg_args["ideac_dir"]) / f"pair_head_{day}.npz")
        pair_cache: dict = {}

        def _encode(tok):
            _, idx = fs._resolve(ls2.unwrap_base_token(tok))
            return emb_arr[idx], stat_arr[idx]

        def _pair_eval(pa, ima, pb, imb):
            _, ia = fs._resolve(ls2.unwrap_base_token(ima))
            _, ib = fs._resolve(ls2.unwrap_base_token(imb))
            if ia <= ib:
                key = (ia, ib, pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            else:
                key = (ib, ia, pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2])
            got = pair_cache.get(key)
            if got is None:
                dp = np.array([[key[2], key[3], key[4]]], dtype=np.float32)
                mu, var = head.predict_pairs_sym8(
                    emb_arr[key[0]:key[0] + 1], emb_arr[key[1]:key[1] + 1],
                    stat_arr[key[0]:key[0] + 1], stat_arr[key[1]:key[1] + 1], dp,
                )
                got = pair_cache[key] = (mu[0].astype(np.float64), var[0].astype(np.float64))
            return got

        if "cnn_pm2" not in ex._PRED_TABLES:
            ex.load_pred_table("cnn_pm2", Path(cfg_args["cnn_pred"]))
        jev_head = js1.JevSystem1Head.load(_SPIKE_DIR / "models" / "jev_system1_loso.json.gz", fold_key=day)
        cnn_no_lag = _LagAwareCNN(ex, fs, tab, day, cfg_args["data_root"], False)
        cnn_lag = _LagAwareCNN(ex, fs, tab, day, cfg_args["data_root"], True)
    else:
        head = jev_head = cnn_no_lag = cnn_lag = _encode = _pair_eval = None

    pcp_cfg = pfc.FROZEN_POLISH_CONFIG
    pcp_polish = pfc.PCPPhysicsPolishController(
        mode=pcp_cfg["mode"], max_pcp_steps=pcp_cfg["max_pcp_steps"],
        min_polish_rem=pcp_cfg["min_polish_rem"], phys_max_excursion=pcp_cfg["phys_max_excursion"],
        use_polish=True, describe_fn=desc,
    )

    rho = float(frozen_params["rho_thresh"])
    drop = float(frozen_params["drop_min"])
    tau = float(frozen_params["trust_tau"])
    fit_memo: dict = {}
    ba_larmor = lc.BALarmorMUHCController(rho_thresh=rho, drop_min=drop, trust_tau=tau, describe_fn=desc, fit_memo=fit_memo)
    mu_hc_v3 = lc.MUHCv3Controller(rho_thresh=rho, drop_min=drop)

    starts = tab.lattice_starts()
    trace_set = set(starts[::TRACE_EVERY])
    pv_rows: list[list] = []
    b14_start_rows: list[list] = []
    trace_rows: list[list] = []

    def _run_ctrl(ctrl_name: str, sim: Any, cap: int) -> None:
        if ctrl_name == "ba_larmor_mu_hc":
            ba_larmor.run(sim)
        elif ctrl_name == "mu_hc_v3":
            mu_hc_v3.run(sim)
        elif ctrl_name == "pcp_polish":
            pcp_polish.run(sim)
        elif ctrl_name == "rl_rtb_oos":
            _rl_rtb_run(sim, rl_policy, afas_rl_v2.ObservationBuilder)
        elif ctrl_name == "system1":
            cfg = jev_head.caps_data[cap]
            js1.run_unified_jev_episode(
                sim, jev_head=jev_head, arm_cnn_spec=cfg["arm_cnn"], arm_ideac_spec=cfg["arm_ideac"], cap=cap,
                cnn_predict_fn=cnn_lag if sim.lag_on else cnn_no_lag, encode_fn=_encode, pair_head=head,
                pair_eval_fn=_pair_eval, pair_shift_fn=lambda _a, _b: (0.0, 0.0, False), compute_stop_heads=False,
            )
        elif ctrl_name == "ba2_pcp_polish":
            wsim = lc.BacklashActuatorV2(sim, rho_thresh=rho, drop_min=drop)
            pcp_polish.run(wsim)
        elif ctrl_name == "ba2_rl_rtb":
            wsim = lc.BacklashActuatorV2(sim, rho_thresh=rho, drop_min=drop)
            _rl_rtb_run(wsim, rl_policy, afas_rl_v2.ObservationBuilder)
        elif ctrl_name == "ba2_system1":
            wsim = lc.BacklashActuatorV2(sim, rho_thresh=rho, drop_min=drop)
            cfg = jev_head.caps_data[cap]
            js1.run_unified_jev_episode(
                wsim, jev_head=jev_head, arm_cnn_spec=cfg["arm_cnn"], arm_ideac_spec=cfg["arm_ideac"], cap=cap,
                cnn_predict_fn=cnn_lag if sim.lag_on else cnn_no_lag, encode_fn=_encode, pair_head=head,
                pair_eval_fn=_pair_eval, pair_shift_fn=lambda _a, _b: (0.0, 0.0, False), compute_stop_heads=False,
            )
        else:
            raise KeyError(ctrl_name)

    try:
        for regime, cond, cap, noise, ctrls in specs:
            for ctrl_name in ctrls:
                sim = ls2.LensSimV2(tab, cap, cond, shot_noise_sigma=noise)
                oc_cnt = [0, 0, 0, 0]
                s_steps = s_l1 = s_rev = s_rz = s_rx = s_ry = s_par = s_ser = s_ind = 0
                lin_mod = lin_hvy = 0
                store_b14_starts = (
                    is_b14
                    and ctrl_name in ("ba_larmor_mu_hc", "mu_hc_v3")
                    and regime in ("H0", "H1z", "H_DAC_Z30", "H_DAC_Z30_bal", "H1p", "H1m", "H2p", "H0_n015", "H_Eddy45", "H_Drift04")
                )
                store_trace = is_b14 and regime == "H0" and cap == 50

                for st in starts:
                    sim.reset(st)
                    _run_ctrl(ctrl_name, sim, cap)
                    if not sim.done:
                        sim.stop()
                    r = sim.result_row()
                    oc = OUT_MAP[r["outcome"]]
                    steps = int(r["steps"])
                    if not (1 <= steps <= cap):
                        raise AssertionError(f"Bad steps {steps} on {vid} {regime} {ctrl_name} c{cap} {st}")
                    ms = ls2.move_stats(sim.moves)
                    l1 = sum(ms["l1"])
                    rev = sum(ms["rev"])
                    par_ms, ser_ms, ind_ms = lm2.su7000_episode_times_ms(sim.moves, steps, vi)

                    oc_cnt[oc] += 1
                    s_steps += steps
                    s_l1 += l1
                    s_rev += rev
                    s_rz += ms["rev"][0]
                    s_rx += ms["rev"][1]
                    s_ry += ms["rev"][2]
                    s_par += par_ms
                    s_ser += ser_ms
                    s_ind += ind_ms
                    if lm2.linear_hit(oc, steps, l1, rev, 0.05, 0.50, 50):
                        lin_mod += 1
                    if lm2.linear_hit(oc, steps, l1, rev, 0.10, 1.00, 50):
                        lin_hvy += 1

                    if store_b14_starts:
                        b14_start_rows.append([regime, ctrl_name, cap, vi, oc, steps, rev, par_ms])
                    if store_trace and st in trace_set:
                        trace_rows.append([
                            regime, ctrl_name, cap, vi, st[0], st[1], st[2],
                            oc, steps, rev, l1, par_ms, ser_ms, ind_ms, _encode_moves(sim.moves),
                        ])

                n = len(starts)
                pv_rows.append([
                    regime, cond, ctrl_name, cap, f"{noise:.3f}", vi, day,
                    n, oc_cnt[0], oc_cnt[1], oc_cnt[2], oc_cnt[3],
                    s_steps, s_l1, s_rev, s_rz, s_rx, s_ry,
                    s_par, s_ser, s_ind, lin_mod, lin_hvy,
                ])
    finally:
        restore()

    return {
        "volume": vid,
        "pv_rows": pv_rows,
        "b14_start_rows": b14_start_rows,
        "trace_rows": trace_rows,
        "wall_s": round(time.time() - t0, 1),
    }


def _kt7_larmor_worker(task: tuple) -> list[list]:
    """KT-7: Online Larmor-phi recovery & 1-jump L1 vs fixed-180 on live B14 + synthetic +/-45, +/-60 on T26."""
    vid, pcp_cache, oob_path = task
    import larmor_controllers as lc
    import vendor_pcp_c3_065f6f2 as pcp

    oob = json.loads(Path(oob_path).read_text())["fits"]
    true_phi = math.degrees(float(oob[vid]["theta"][2])) % 360.0
    d = np.load(Path(pcp_cache) / f"{vid}.npz")
    idx_map = {tuple(int(v) for v in o): i for i, o in enumerate(d["offsets"])}
    half = tuple(int(v) for v in d["half"])
    starts = sorted(o for o in idx_map if all(abs(o[a]) <= half[a] for a in range(3)))
    vi = int(vid[4:])
    is_b14 = vid in BLIND14
    # On Blind-14: evaluate shift=0 (live true Larmor rotation) on stride-4 starts (~182 starts/vol)
    # On Train-26: evaluate synthetic shifts in (0, -45, +45, -60, +60) on stride-8 starts (~43-166 starts/vol)
    shifts = (0.0,) if is_b14 else (0.0, -45.0, 45.0, -60.0, 60.0)
    use_starts = starts[::4] if is_b14 else starts[::8]

    def rot_pol_phi(pol: np.ndarray, dphi_deg: float) -> np.ndarray:
        if dphi_deg == 0.0:
            return pol
        shift = (dphi_deg / 30.0) % 12.0
        i0 = int(math.floor(shift))
        frac = shift - i0
        return (1.0 - frac) * np.roll(pol, i0, axis=1) + frac * np.roll(pol, (i0 + 1) % 12, axis=1)

    def circ_err(a: float, b: float) -> float:
        return abs(((a - b + 180.0) % 360.0) - 180.0)

    out_rows: list[list] = []
    for sh in shifts:
        tgt_phi = (true_phi + sh) % 360.0
        n_ok = n_wc = 0
        sum_phi_err = sum_l1_larmor = sum_l1_fix = 0.0
        for st in use_starts:
            rel_pts = ((0, 0, 0), (2, 0, 0), (2, 2, 0), (2, 2, 2))
            frames = []
            for k, rp in enumerate(rel_pts):
                abs_p = (st[0] + rp[0], st[1] + rp[1], st[2] + rp[2])
                j = idx_map[abs_p]
                pol = rot_pol_phi(d["pol"][j], sh)
                f = pcp.make_frame(rp, pol, float(d["noise"][j]), pcp.DEFAULT_PARAMS)
                f.idx = k
                frames.append(f)
            pcache: dict = {}

            def pf(fa, fb):
                key = (fa.idx, fb.idx) if fa.idx < fb.idx else (fb.idx, fa.idx)
                if key not in pcache:
                    pcache[key] = pcp.pair_blur(frames[key[0]], frames[key[1]], pcp.DEFAULT_PARAMS)
                m, nc, sd = pcache[key]
                return (m, nc, sd) if key[0] == fa.idx else (-m, nc, sd)

            x8, se8, ph8, ph_se8 = lc.estimate_larmor_phi_and_jump(frames, pf, pcp.DEFAULT_PARAMS, fix_phi=False)
            x7, _, _, _ = lc.estimate_larmor_phi_and_jump(frames, pf, pcp.DEFAULT_PARAMS, fix_phi=True)
            if x8 is None or x7 is None:
                continue
            tru = np.array([-st[0], -st[1], -st[2]], dtype=np.float64)
            l1_8 = float(np.abs(np.clip(x8[:3], -6.0, 6.0) - tru).sum())
            l1_7 = float(np.abs(np.clip(x7[:3], -6.0, 6.0) - tru).sum())
            n_ok += 1
            sum_l1_larmor += l1_8
            sum_l1_fix += l1_7
            # Well-conditioned starts: Fisher SE on phi <= 15 deg AND position SE <= 1.5 steps
            if ph_se8 <= 15.0 and bool(np.all(se8 <= 1.5)):
                n_wc += 1
                sum_phi_err += circ_err(ph8, tgt_phi)
        out_rows.append([
            "blind14" if is_b14 else "train26",
            vi, int(round(sh)), round(tgt_phi, 2),
            n_ok, n_wc,
            round(sum_phi_err, 4),
            round(sum_l1_larmor, 4),
            round(sum_l1_fix, 4),
        ])
    return out_rows


def _kt8_grid_worker(task: tuple) -> list[list]:
    """KT-8: Variable-grid invariance across override_half in {3, 4, 5, 7} on common interior [-3, +3]^3."""
    vid, cfg_args, frozen_params = task
    for p in (cfg_args["semfg_root"], str(Path(cfg_args["semfg_root"]) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import controller as ctl
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    vi = int(vid[4:])
    man = fs.load_manifest(Path(cfg_args["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg_args["frames_v1"]), man[vid])
    pd = np.load(Path(cfg_args["pcp_cache"]) / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, pd)
    ls2.install_v2_patches()

    # Common real-data interior starts [-3, +3]^3 (343 starts/vol, guaranteed real on every volume!)
    common_starts = [(z, x, y) for z in range(-3, 4) for x in range(-3, 4) for y in range(-3, 4)]
    rho = float(frozen_params["rho_thresh"])
    drop = float(frozen_params["drop_min"])
    tau = float(frozen_params["trust_tau"])
    fit_memo: dict = {}
    ctrl = lc.BALarmorMUHCController(rho_thresh=rho, drop_min=drop, trust_tau=tau, describe_fn=desc, fit_memo=fit_memo)

    rows: list[list] = []
    try:
        for h_val in (3, 4, 5, 7):
            sim = ls2.LensSimV2(tab, 50, "H0", override_half=(h_val, h_val, h_val))
            ok = la = st_sum = 0
            for st in common_starts:
                sim.reset(st)
                ctrl.run(sim)
                if not sim.done:
                    sim.stop()
                r = sim.result_row()
                ok += int(r["outcome"] == "success")
                la += int(r["outcome"] == "left_area")
                st_sum += int(r["steps"])
            rows.append([vi, tab.half[0], h_val, len(common_starts), ok, la, st_sum])
    finally:
        restore()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--frames-v1", required=True)
    ap.add_argument("--pcp-cache", required=True)
    ap.add_argument("--ideac-dir", default="")
    ap.add_argument("--cnn-pred", default="")
    ap.add_argument("--rl-models-dir", required=True)
    ap.add_argument("--oob-fits", default="")
    ap.add_argument("--tuning-json", type=Path, default=_THIS_DIR / "logs" / "train26_lodo_tuning.json")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="optional per-volume pickle checkpoint dir")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--noisy-train26-only", action="store_true", help="rerun ONLY the 3 scalar-noise regimes on Train-26 design volumes (never touches Blind-14)")
    args = ap.parse_args()
    if args.workers > 24:
        raise SystemExit("at most 24 CPU workers")

    tune = json.loads(args.tuning_json.read_text())
    if tune.get("blind14_touched") is not False:
        raise SystemExit("Tuning file does not certify blind14_touched=False")
    frozen = tune["selected_params"]
    print(f"Loaded Train-26 frozen hyperparameters: {frozen} (from {args.tuning_json.name})", flush=True)

    if args.noisy_train26_only:
        noisy_specs = tuple(s for s in EVAL_SPECS if s[3] > 0.0)
        if not set(TRAIN26).isdisjoint(BLIND14):
            raise RuntimeError("TRAIN26 overlaps BLIND14")
        cfg_args = {
            "semfg_root": args.semfg_root,
            "data_root": args.data_root,
            "frames_v1": args.frames_v1,
            "pcp_cache": args.pcp_cache,
            "ideac_dir": args.ideac_dir,
            "cnn_pred": args.cnn_pred,
            "rl_models_dir": args.rl_models_dir,
            "eval_specs": noisy_specs,
        }
        t0 = time.time()
        order = sorted(TRAIN26, key=lambda v: -(v in ("vol_14", "vol_15", "vol_16")))
        by_vol: dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(order))) as pool:
            from concurrent.futures import as_completed
            futs = {pool.submit(_eval_volume_worker, (v, cfg_args, frozen)): v for v in order}
            for fut in as_completed(futs):
                res = fut.result()
                by_vol[res["volume"]] = res
                print(f"[{time.time()-t0:7.1f}s] noisy-t26 {res['volume']} {res['wall_s']}s pv={len(res['pv_rows'])} ({len(by_vol)}/{len(TRAIN26)})", flush=True)
        pv_rows = [row for v in TRAIN26 for row in by_vol[v]["pv_rows"]]
        args.out_dir.mkdir(parents=True, exist_ok=True)
        _write_gz_csv(args.out_dir / "noisy_regimes_train26.csv.gz", PV_HDR, pv_rows)
        meta = {
            "split": "train26_only",
            "blind14_touched": False,
            "volumes": list(TRAIN26),
            "regimes": [s[0] for s in noisy_specs],
            "controllers": list(CORE_CTRLS),
            "n_pv_rows": len(pv_rows),
            "frozen_params": frozen,
            "wall_s": round(time.time() - t0, 1),
        }
        (args.out_dir / "noisy_train26_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        print(f"[{time.time()-t0:7.1f}s] TRAIN-26 NOISY RERUN COMPLETE: {json.dumps(meta)}", flush=True)
        return 0

    cfg_args = {
        "semfg_root": args.semfg_root,
        "data_root": args.data_root,
        "frames_v1": args.frames_v1,
        "pcp_cache": args.pcp_cache,
        "ideac_dir": args.ideac_dir,
        "cnn_pred": args.cnn_pred,
        "rl_models_dir": args.rl_models_dir,
    }

    t0 = time.time()
    order = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15", "vol_16")))
    by_vol: dict[str, Any] = {}
    import pickle
    if args.ckpt_dir is not None:
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        for v in list(order):
            cp = args.ckpt_dir / f"{v}.pkl"
            if cp.is_file():
                by_vol[v] = pickle.loads(cp.read_bytes())
                order.remove(v)
        if by_vol:
            print(f"Resumed {len(by_vol)}/40 volumes from checkpoint; {len(order)} remaining", flush=True)
    if order:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(order))) as pool:
            from concurrent.futures import as_completed
            futs = {pool.submit(_eval_volume_worker, (v, cfg_args, frozen)): v for v in order}
            for fut in as_completed(futs):
                res = fut.result()
                by_vol[res["volume"]] = res
                if args.ckpt_dir is not None:
                    (args.ckpt_dir / f"{res['volume']}.pkl").write_bytes(pickle.dumps(res))
                print(f"[{time.time()-t0:7.1f}s] eval {res['volume']} {res['wall_s']}s pv={len(res['pv_rows'])} ({len(by_vol)}/40)", flush=True)

    pv_rows = [row for v in VIDS for row in by_vol[v]["pv_rows"]]
    b14_start_rows = [row for v in VIDS for row in by_vol[v]["b14_start_rows"]]
    trace_rows = [row for v in VIDS for row in by_vol[v]["trace_rows"]]

    # KT-7: Larmor OOD stress (all 40 volumes)
    print(f"[{time.time()-t0:7.1f}s] running KT-7 Larmor OOD stress...", flush=True)
    kt7_rows: list[list] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(VIDS))) as pool:
        for rows in pool.map(_kt7_larmor_worker, [(v, args.pcp_cache, args.oob_fits) for v in VIDS]):
            kt7_rows.extend(rows)

    # KT-8: Variable-grid invariance across 8 representative volumes spanning 7^3, 9^3, 11^3 (both splits)
    kt8_vols = ("vol_01", "vol_08", "vol_14", "vol_16", "vol_18", "vol_25", "vol_33", "vol_37")
    print(f"[{time.time()-t0:7.1f}s] running KT-8 variable-grid invariance...", flush=True)
    kt8_rows: list[list] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(kt8_vols))) as pool:
        for rows in pool.map(_kt8_grid_worker, [(v, cfg_args, frozen) for v in kt8_vols]):
            kt8_rows.extend(rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_gz_csv(args.out_dir / "per_volume_eval.csv.gz", PV_HDR, pv_rows)
    _write_gz_csv(args.out_dir / "primary_starts_b14.csv.gz", B14_START_HDR, b14_start_rows)
    _write_gz_csv(args.out_dir / "su7000_traces.csv.gz", TRACE_HDR, trace_rows)
    _write_gz_csv(
        args.out_dir / "kt7_larmor_ood.csv.gz",
        ["split", "vol", "shift_deg", "target_phi_deg", "n_starts", "n_well_cond", "sum_phi_err_deg", "sum_l1_larmor", "sum_l1_fix180"],
        kt7_rows,
    )
    _write_gz_csv(
        args.out_dir / "kt8_grid_invariance.csv.gz",
        ["vol", "native_half", "override_half", "n_starts", "exact", "la", "sum_steps"],
        kt8_rows,
    )
    run_meta = {
        "frozen_params": frozen,
        "selected_id": tune["selected_id"],
        "n_pv_rows": len(pv_rows),
        "n_b14_start_rows": len(b14_start_rows),
        "n_trace_rows": len(trace_rows),
        "n_kt7_rows": len(kt7_rows),
        "n_kt8_rows": len(kt8_rows),
        "wall_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "eval_run_meta.json").write_text(json.dumps(run_meta, indent=1, sort_keys=True) + "\n")
    print(f"[{time.time()-t0:7.1f}s] ALL LOCKED EVALUATIONS COMPLETE: {json.dumps(run_meta)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
