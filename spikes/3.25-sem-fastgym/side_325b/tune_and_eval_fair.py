#!/usr/bin/env python3
"""Nested 5-day Train-26 LODO tuning + exhaustive fair lag evaluation & parametric sweep (Side Study 3.25-B).

Strictly design-data only: NEVER loads or touches any Blind-14 volume (vol_18..vol_31).
CPU concurrency is strictly capped at <= 8 workers with 1 thread per worker.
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
_V2_DIR = _SPIKE_DIR / "larmor_hysteresis_v2"
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_RLP_DIR = _SPIKE_DIR / "fairness_rl_polish"
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_PCP_DIR), str(_RLP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lens_metrics_v2 as lm2  # noqa: E402
import sim_fair as sf  # noqa: E402

OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
TRACE_EVERY = 16

# Pre-registered tuning grids (PREREG.md Section 4 — equal footing <= 12 candidates each)
TUNE_GRIDS: dict[str, list[dict[str, Any]]] = {
    "ba_larmor_v22": [
        {"id": f"r{int(r*100)}_d{int(d*1000)}_{dw}", "rho_thresh": r, "drop_min": d, "trust_tau": 5.0, "dwell_mode": dw}
        for r in (0.55, 0.65)
        for d in (0.015, 0.022, 0.030)
        for dw in ("off", "gated")
    ],
    "mu_hc_v3_tuned": [
        {"id": f"r{int(r*100)}_d{int(d*1000)}", "rho_thresh": r, "drop_min": d}
        for r in (0.45, 0.55, 0.65, 0.72)
        for d in (0.015, 0.022, 0.030)
    ],
    "ba2_pcp_polish_tuned": [
        {"id": f"r{int(r*100)}_d{int(d*1000)}", "rho_thresh": r, "drop_min": d}
        for r in (0.45, 0.55, 0.65, 0.72)
        for d in (0.015, 0.022, 0.030)
    ],
    "ba2_rl_rtb_tuned": [
        {"id": f"r{int(r*100)}_d{int(d*1000)}", "rho_thresh": r, "drop_min": d}
        for r in (0.45, 0.55, 0.65, 0.72)
        for d in (0.015, 0.022, 0.030)
    ],
    "ba2_rl_dr_rtb_tuned": [
        {"id": f"r{int(r*100)}_d{int(d*1000)}", "rho_thresh": r, "drop_min": d}
        for r in (0.45, 0.55, 0.65, 0.72)
        for d in (0.015, 0.022, 0.030)
    ],
    "vendor_oneway_sweep": [
        {"id": f"w{sw}_p{pc}_n{np_}", "sweep_half": sw, "preload_clear": pc, "n_passes": np_}
        for sw in (2, 3, 4)
        for pc in (1, 2)
        for np_ in (1, 2)
    ],
    "nelder_mead_st": [
        {"id": f"s{st}_x{int(xa*10)}", "init_step": st, "xatol": xa}
        for st in (1, 2, 3)
        for xa in (0.5, 1.0)
    ],
}

TUNE_REGIMES: tuple[tuple[str, str, int, float], ...] = (
    ("H0_c50", "H0", 50, 0.0),
    ("H0_c25", "H0", 25, 0.0),
    ("H1z_c50", "H1z", 50, 0.0),
    ("H_DAC_Z30_bal_c50", "H_DAC_Z30_bal", 50, 0.0),
    ("H1p_c50", "H1p", 50, 0.0),
    ("H1m_c50", "H1m", 50, 0.0),
    ("H_Eddy45_c50", "H_Eddy45", 50, 0.0),
    ("H_Drift04_c50", "H_Drift04", 50, 0.0),
    ("H0_noise015_c50", "H0", 50, 0.015),
)

ALL_14_CTRLS: tuple[str, ...] = (
    "ba_larmor_v22",
    "ba_larmor_v21",
    "mu_hc_v3_tuned",
    "mu_hc_v3_v21",
    "vendor_oneway_sweep",
    "rl_dr_rtb_oos",
    "rl_dr_phys_polish_oos",
    "ba2_rl_dr_rtb_tuned",
    "ba2_rl_rtb_tuned",
    "ba2_pcp_polish_tuned",
    "rl_rtb_oos",
    "rl_phys_polish_oos",
    "pcp_polish",
    "nelder_mead_st",
)

# Exhaustive evaluation matrix: 20 core + 10 parametric magnitude / coupled eddy-settle regimes
EVAL_SPECS: tuple[tuple[str, str, int, float, tuple[str, ...]], ...] = (
    # Core zero-lag & static backlash
    ("H0", "H0", 50, 0.0, ALL_14_CTRLS),
    ("H0", "H0", 25, 0.0, ALL_14_CTRLS),
    ("H1z", "H1z", 50, 0.0, ALL_14_CTRLS),
    ("H1z", "H1z", 25, 0.0, ALL_14_CTRLS),
    ("H1z_m", "H1z_m", 50, 0.0, ALL_14_CTRLS),
    ("H_DAC_Z30", "H_DAC_Z30", 50, 0.0, ALL_14_CTRLS),
    ("H_DAC_Z30", "H_DAC_Z30", 25, 0.0, ALL_14_CTRLS),
    ("H_DAC_Z30_m", "H_DAC_Z30_m", 50, 0.0, ALL_14_CTRLS),
    ("H_DAC_Z30_bal", "H_DAC_Z30_bal", 50, 0.0, ALL_14_CTRLS),
    ("H1p", "H1p", 50, 0.0, ALL_14_CTRLS),
    ("H1m", "H1m", 50, 0.0, ALL_14_CTRLS),
    ("H2p", "H2p", 50, 0.0, ALL_14_CTRLS),
    ("H2m", "H2m", 50, 0.0, ALL_14_CTRLS),
    ("H_Preisach_bal", "H_Preisach_bal", 50, 0.0, ALL_14_CTRLS),
    # Fixed-_pair_memo scalar shot noise
    ("H0_n015", "H0", 50, 0.015, ALL_14_CTRLS),
    ("H1z_n015", "H1z", 50, 0.015, ALL_14_CTRLS),
    ("H1p_n015", "H1p", 50, 0.015, ALL_14_CTRLS),
    # Core eddy & drift
    ("H_Eddy45", "H_Eddy45", 50, 0.0, ALL_14_CTRLS),
    ("H_Eddy45_Z", "H_Eddy45_Z", 50, 0.0, ALL_14_CTRLS),
    ("H_Drift04", "H_Drift04", 50, 0.0, ALL_14_CTRLS),
    # Assumed parametric lag magnitude sweep (Claude F5)
    ("H_DAC_Z10_bal", "H_DAC_Z10_bal", 50, 0.0, ALL_14_CTRLS),
    ("H_DAC_Z60_bal", "H_DAC_Z60_bal", 50, 0.0, ALL_14_CTRLS),
    ("H_Eddy25", "H_Eddy25", 50, 0.0, ALL_14_CTRLS),
    ("H_Eddy80", "H_Eddy80", 50, 0.0, ALL_14_CTRLS),
    ("H_Drift02", "H_Drift02", 50, 0.0, ALL_14_CTRLS),
    ("H_Drift08", "H_Drift08", 50, 0.0, ALL_14_CTRLS),
    # Coupled physical eddy-settle model (Claude F7)
    ("H_EddyC_t05", "H_EddyC_t05", 50, 0.0, ALL_14_CTRLS),
    ("H_EddyC_t10", "H_EddyC_t10", 50, 0.0, ALL_14_CTRLS),
    ("H_EddyC_t20", "H_EddyC_t20", 50, 0.0, ALL_14_CTRLS),
    ("H_EddyCZ_t10", "H_EddyCZ_t10", 50, 0.0, ALL_14_CTRLS),
)

PV_HDR = [
    "regime", "cond", "ctrl", "cap", "noise", "vol", "day",
    "n", "exact", "ws", "trunc", "la",
    "sum_steps", "sum_l1", "sum_rev", "sum_rev_z", "sum_rev_x", "sum_rev_y",
    "sum_par_ms", "sum_ser_ms", "sum_ind_ms", "lin_mod_b50", "lin_hvy_b50",
]
START_HDR = ["regime", "ctrl", "cap", "vol", "oc", "steps", "rev", "par_ms"]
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


def _day_objective(day_metrics: dict[str, dict[str, float]], days: list[str]) -> float:
    vals = []
    for d in days:
        m = day_metrics[d]
        j = (
            0.25 * m["H0_c50"]
            + 0.15 * m["H0_c25"]
            + 0.15 * m["H1z_c50"]
            + 0.15 * m["H_DAC_Z30_bal_c50"]
            + 0.10 * 0.5 * (m["H1p_c50"] + m["H1m_c50"])
            + 0.10 * m["H_Eddy45_c50"]
            + 0.05 * m["H_Drift04_c50"]
            + 0.05 * m["H0_noise015_c50"]
            - 2.0 * max(0.0, m["H0_LA_pct"] - 1.0)
        )
        vals.append(j)
    return sum(vals) / len(vals)


def _load_rl_bundle(bundle_dir: Path, afas_rl_v2: Any) -> Any:
    if not (bundle_dir / "policy.onnx").is_file():
        raise FileNotFoundError(f"Missing RL bundle: {bundle_dir}")
    pol = afas_rl_v2.RLPolicy(str(bundle_dir))
    if "all40" in str(pol.meta.get("model_id", "")).lower():
        raise RuntimeError(f"Forbidden all40 RL model: {pol.meta.get('model_id')}")
    return pol


def _tune_volume_worker(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    vid, cfg = task
    sf.assert_design_only(vid)
    semfg_root = cfg["semfg_root"]
    for p in (semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import afas_rl_v2
    import controller as ctl
    import controllers as pfc
    import controllers_fair as cf
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    t0 = time.time()
    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]
    man = fs.load_manifest(Path(cfg["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg["frames_v1"]), man[vid])
    pd = np.load(Path(cfg["pcp_cache"]) / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = sf.make_fair_pcp_cache_installer(pcp, ctl, pd)
    sf.install_fair_v2_patches()

    rl_pol = _load_rl_bundle(Path(cfg["rl_models_dir"]) / f"lodo_{day}", afas_rl_v2)
    rl_dr_pol = _load_rl_bundle(Path(cfg["rl_dr_models_dir"]) / f"rl_dr_lodo_{day}", afas_rl_v2)

    pcp_cfg = pfc.FROZEN_POLISH_CONFIG
    pcp_polish = pfc.PCPPhysicsPolishController(
        mode=pcp_cfg["mode"], max_pcp_steps=pcp_cfg["max_pcp_steps"],
        min_polish_rem=pcp_cfg["min_polish_rem"], phys_max_excursion=pcp_cfg["phys_max_excursion"],
        use_polish=True, describe_fn=desc,
    )

    starts = tab.lattice_starts()[::int(cfg["tune_stride"])]
    fit_memo: dict = {}
    out: dict[str, dict[str, dict[str, list[int]]]] = {}

    try:
        for fam, cands in TUNE_GRIDS.items():
            fam_out: dict[str, dict[str, list[int]]] = {}
            for cand in cands:
                cid = cand["id"]
                c_out: dict[str, list[int]] = {}
                for rname, cond, cap, noise in TUNE_REGIMES:
                    sim = sf.FairLensSim(tab, cap, cond, shot_noise_sigma=noise)
                    n = ok = la = st_sum = rev_sum = par_ms_sum = 0
                    for st in starts:
                        sim.reset(st)
                        if fam == "ba_larmor_v22":
                            cf.BALarmorV22Controller(
                                rho_thresh=cand["rho_thresh"],
                                drop_min=cand["drop_min"],
                                trust_tau=cand["trust_tau"],
                                dwell_mode=cand["dwell_mode"],
                                describe_fn=desc,
                                fit_memo=fit_memo,
                            ).run(sim)
                        elif fam == "mu_hc_v3_tuned":
                            lc.MUHCv3Controller(
                                rho_thresh=cand["rho_thresh"],
                                drop_min=cand["drop_min"],
                            ).run(sim)
                        elif fam == "ba2_pcp_polish_tuned":
                            wsim = lc.BacklashActuatorV2(sim, rho_thresh=cand["rho_thresh"], drop_min=cand["drop_min"])
                            pcp_polish.run(wsim)
                        elif fam == "ba2_rl_rtb_tuned":
                            wsim = lc.BacklashActuatorV2(sim, rho_thresh=cand["rho_thresh"], drop_min=cand["drop_min"])
                            _rl_rtb_run(wsim, rl_pol, afas_rl_v2.ObservationBuilder)
                        elif fam == "ba2_rl_dr_rtb_tuned":
                            wsim = lc.BacklashActuatorV2(sim, rho_thresh=cand["rho_thresh"], drop_min=cand["drop_min"])
                            _rl_rtb_run(wsim, rl_dr_pol, afas_rl_v2.ObservationBuilder)
                        elif fam == "vendor_oneway_sweep":
                            cf.VendorOneWaySweepController(
                                sweep_half=cand["sweep_half"],
                                preload_clear=cand["preload_clear"],
                                n_passes=cand["n_passes"],
                            ).run(sim)
                        elif fam == "nelder_mead_st":
                            cf.NelderMeadSTController(
                                init_step=cand["init_step"],
                                xatol=cand["xatol"],
                            ).run(sim)
                        else:
                            raise KeyError(fam)
                        if not sim.done:
                            sim.stop()
                        r = sim.result_row()
                        ms = ls2.move_stats(sim.moves)
                        par_ms, _, _ = lm2.su7000_episode_times_ms(sim.moves, r["steps"], vi)
                        n += 1
                        ok += int(r["outcome"] == "success")
                        la += int(r["outcome"] == "left_area")
                        st_sum += int(r["steps"])
                        rev_sum += sum(ms["rev"])
                        par_ms_sum += par_ms
                    c_out[rname] = [n, ok, la, st_sum, rev_sum, par_ms_sum]
                fam_out[cid] = c_out
            out[fam] = fam_out
    finally:
        restore()
    return {"volume": vid, "day": day, "res": out, "wall_s": round(time.time() - t0, 1)}


def _select_nested_lodo(by_vol: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Select per-outer-fold hyperparameters strictly on the other 4 Train-26 days."""
    result: dict[str, Any] = {
        "split": "train26_nested_5day_lodo",
        "blind14_touched": False,
        "design_days": list(sf.TRAIN26_DAYS),
        "families": {},
    }
    for fam, cands in TUNE_GRIDS.items():
        cand_day_m: dict[str, dict[str, dict[str, float]]] = {}
        cand_pooled: dict[str, dict[str, Any]] = {}
        for cand in cands:
            cid = cand["id"]
            by_day = {d: {r[0]: [0] * 6 for r in TUNE_REGIMES} for d in sf.TRAIN26_DAYS}
            pooled = {r[0]: [0] * 6 for r in TUNE_REGIMES}
            for v in sf.TRAIN26_VOLS:
                d = by_vol[v]["day"]
                for rname, _, _, _ in TUNE_REGIMES:
                    vec = by_vol[v]["res"][fam][cid][rname]
                    for i in range(6):
                        by_day[d][rname][i] += vec[i]
                        pooled[rname][i] += vec[i]
            dm: dict[str, dict[str, float]] = {}
            for d in sf.TRAIN26_DAYS:
                m = {rname: 100.0 * by_day[d][rname][1] / max(1, by_day[d][rname][0]) for rname, _, _, _ in TUNE_REGIMES}
                m["H0_LA_pct"] = 100.0 * by_day[d]["H0_c50"][2] / max(1, by_day[d]["H0_c50"][0])
                dm[d] = m
            cand_day_m[cid] = dm
            cand_pooled[cid] = {
                "params": {k: v for k, v in cand.items() if k != "id"},
                "macro_day_obj": round(_day_objective(dm, list(sf.TRAIN26_DAYS)), 4),
                "h0_c50_pct": round(100.0 * pooled["H0_c50"][1] / max(1, pooled["H0_c50"][0]), 2),
                "h0_par_s": round(pooled["H0_c50"][5] / 1000.0 / max(1, pooled["H0_c50"][0]), 2),
                "h1z_c50_pct": round(100.0 * pooled["H1z_c50"][1] / max(1, pooled["H1z_c50"][0]), 2),
                "dac_bal_pct": round(100.0 * pooled["H_DAC_Z30_bal_c50"][1] / max(1, pooled["H_DAC_Z30_bal_c50"][0]), 2),
                "eddy45_pct": round(100.0 * pooled["H_Eddy45_c50"][1] / max(1, pooled["H_Eddy45_c50"][0]), 2),
            }

        per_fold: dict[str, Any] = {}
        for held_day in sf.TRAIN26_DAYS:
            inner_days = [d for d in sf.TRAIN26_DAYS if d != held_day]
            # Tie-breaker computed strictly on inner_days (zero held_day leakage!)
            def _inner_par_s(cid_: str) -> float:
                s_ms = sum(by_vol[v]["res"][fam][cid_]["H0_c50"][5] for v in sf.TRAIN26_VOLS if by_vol[v]["day"] != held_day)
                s_n = sum(by_vol[v]["res"][fam][cid_]["H0_c50"][0] for v in sf.TRAIN26_VOLS if by_vol[v]["day"] != held_day)
                return s_ms / 1000.0 / max(1, s_n)

            best_cid = max(
                (c["id"] for c in cands),
                key=lambda cid_: (_day_objective(cand_day_m[cid_], inner_days), -_inner_par_s(cid_)),
            )
            best_cand = next(c for c in cands if c["id"] == best_cid)
            per_fold[held_day] = {
                "selected_id": best_cid,
                "params": {k: v for k, v in best_cand.items() if k != "id"},
                "inner_4day_obj": round(_day_objective(cand_day_m[best_cid], inner_days), 4),
                "held_day_obj": round(_day_objective(cand_day_m[best_cid], [held_day]), 4),
            }
        result["families"][fam] = {"per_fold": per_fold, "candidates": cand_pooled}
    return result


def _eval_volume_worker(task: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    vid, cfg, nested_sel = task
    sf.assert_design_only(vid)
    semfg_root = cfg["semfg_root"]
    for p in (semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import afas_rl_v2
    import controller as ctl
    import controllers as pfc
    import controllers_fair as cf
    import controllers_rl as crl
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    t0 = time.time()
    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]
    man = fs.load_manifest(Path(cfg["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg["frames_v1"]), man[vid])
    pd = np.load(Path(cfg["pcp_cache"]) / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = sf.make_fair_pcp_cache_installer(pcp, ctl, pd)
    sf.install_fair_v2_patches()

    rl_pol = _load_rl_bundle(Path(cfg["rl_models_dir"]) / f"lodo_{day}", afas_rl_v2)
    rl_dr_pol = _load_rl_bundle(Path(cfg["rl_dr_models_dir"]) / f"rl_dr_lodo_{day}", afas_rl_v2)

    pcp_cfg = pfc.FROZEN_POLISH_CONFIG
    pcp_polish = pfc.PCPPhysicsPolishController(
        mode=pcp_cfg["mode"], max_pcp_steps=pcp_cfg["max_pcp_steps"],
        min_polish_rem=pcp_cfg["min_polish_rem"], phys_max_excursion=pcp_cfg["phys_max_excursion"],
        use_polish=True, describe_fn=desc,
    )
    rl_phys_polish = crl.RLPhysicsPolishController(rl_pol, afas_rl_v2.ObservationBuilder)
    rl_dr_phys_polish = crl.RLPhysicsPolishController(rl_dr_pol, afas_rl_v2.ObservationBuilder)

    # Strictly out-of-day nested-LODO parameters for this volume's held-out day
    fams = nested_sel["families"]
    p_v22 = fams["ba_larmor_v22"]["per_fold"][day]["params"]
    p_mu = fams["mu_hc_v3_tuned"]["per_fold"][day]["params"]
    p_ba2_pcp = fams["ba2_pcp_polish_tuned"]["per_fold"][day]["params"]
    p_ba2_rl = fams["ba2_rl_rtb_tuned"]["per_fold"][day]["params"]
    p_ba2_rldr = fams["ba2_rl_dr_rtb_tuned"]["per_fold"][day]["params"]
    p_vend = fams["vendor_oneway_sweep"]["per_fold"][day]["params"]
    p_nm = fams["nelder_mead_st"]["per_fold"][day]["params"]

    fit_memo: dict = {}
    ctrl_v22 = cf.BALarmorV22Controller(
        rho_thresh=p_v22["rho_thresh"], drop_min=p_v22["drop_min"], trust_tau=p_v22["trust_tau"],
        dwell_mode=p_v22["dwell_mode"], describe_fn=desc, fit_memo=fit_memo,
    )
    ctrl_v21 = cf.BALarmorV22Controller(
        rho_thresh=0.55, drop_min=0.030, trust_tau=5.0,
        dwell_mode="always", describe_fn=desc, fit_memo=fit_memo,
    )
    ctrl_mu_tuned = lc.MUHCv3Controller(rho_thresh=p_mu["rho_thresh"], drop_min=p_mu["drop_min"])
    ctrl_mu_v21 = lc.MUHCv3Controller(rho_thresh=0.55, drop_min=0.030)
    ctrl_vendor = cf.VendorOneWaySweepController(
        sweep_half=p_vend["sweep_half"], preload_clear=p_vend["preload_clear"], n_passes=p_vend["n_passes"],
    )
    ctrl_nm = cf.NelderMeadSTController(init_step=p_nm["init_step"], xatol=p_nm["xatol"])

    starts = tab.lattice_starts()
    trace_set = set(starts[::TRACE_EVERY])
    pv_rows: list[list] = []
    start_rows: list[list] = []
    trace_rows: list[list] = []

    store_start_regimes = {"H0", "H1z", "H_DAC_Z30_bal", "H1p", "H2p", "H_Eddy45", "H_EddyC_t10"}
    store_start_ctrls = {
        "ba_larmor_v22", "ba_larmor_v21", "mu_hc_v3_tuned", "vendor_oneway_sweep",
        "rl_dr_rtb_oos", "ba2_rl_rtb_tuned", "rl_rtb_oos", "pcp_polish",
    }

    def _run_one(cname: str, sim: Any) -> None:
        if cname == "ba_larmor_v22":
            ctrl_v22.run(sim)
        elif cname == "ba_larmor_v21":
            ctrl_v21.run(sim)
        elif cname == "mu_hc_v3_tuned":
            ctrl_mu_tuned.run(sim)
        elif cname == "mu_hc_v3_v21":
            ctrl_mu_v21.run(sim)
        elif cname == "vendor_oneway_sweep":
            ctrl_vendor.run(sim)
        elif cname == "rl_dr_rtb_oos":
            _rl_rtb_run(sim, rl_dr_pol, afas_rl_v2.ObservationBuilder)
        elif cname == "rl_dr_phys_polish_oos":
            rl_dr_phys_polish.run(sim)
        elif cname == "ba2_rl_dr_rtb_tuned":
            wsim = lc.BacklashActuatorV2(sim, rho_thresh=p_ba2_rldr["rho_thresh"], drop_min=p_ba2_rldr["drop_min"])
            _rl_rtb_run(wsim, rl_dr_pol, afas_rl_v2.ObservationBuilder)
        elif cname == "ba2_rl_rtb_tuned":
            wsim = lc.BacklashActuatorV2(sim, rho_thresh=p_ba2_rl["rho_thresh"], drop_min=p_ba2_rl["drop_min"])
            _rl_rtb_run(wsim, rl_pol, afas_rl_v2.ObservationBuilder)
        elif cname == "ba2_pcp_polish_tuned":
            wsim = lc.BacklashActuatorV2(sim, rho_thresh=p_ba2_pcp["rho_thresh"], drop_min=p_ba2_pcp["drop_min"])
            pcp_polish.run(wsim)
        elif cname == "rl_rtb_oos":
            _rl_rtb_run(sim, rl_pol, afas_rl_v2.ObservationBuilder)
        elif cname == "rl_phys_polish_oos":
            rl_phys_polish.run(sim)
        elif cname == "pcp_polish":
            pcp_polish.run(sim)
        elif cname == "nelder_mead_st":
            ctrl_nm.run(sim)
        else:
            raise KeyError(cname)

    try:
        for regime, cond, cap, noise, ctrls in EVAL_SPECS:
            for cname in ctrls:
                sim = sf.FairLensSim(tab, cap, cond, shot_noise_sigma=noise)
                oc_cnt = [0, 0, 0, 0]
                s_steps = s_l1 = s_rev = s_rz = s_rx = s_ry = s_par = s_ser = s_ind = 0
                lin_mod = lin_hvy = 0
                do_starts = (cap == 50 and regime in store_start_regimes and cname in store_start_ctrls)
                do_trace = (regime == "H0" and cap == 50)
                for st in starts:
                    sim.reset(st)
                    _run_one(cname, sim)
                    if not sim.done:
                        sim.stop()
                    r = sim.result_row()
                    oc = OUT_MAP[r["outcome"]]
                    steps = int(r["steps"])
                    if not (1 <= steps <= cap):
                        raise AssertionError(f"Bad steps {steps} on {vid} {regime} {cname} c{cap}")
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
                    if do_starts:
                        start_rows.append([regime, cname, cap, vi, oc, steps, rev, par_ms])
                    if do_trace and st in trace_set:
                        trace_rows.append([
                            regime, cname, cap, vi, st[0], st[1], st[2],
                            oc, steps, rev, l1, par_ms, ser_ms, ind_ms, _encode_moves(sim.moves),
                        ])
                n = len(starts)
                pv_rows.append([
                    regime, cond, cname, cap, f"{noise:.3f}", vi, day,
                    n, oc_cnt[0], oc_cnt[1], oc_cnt[2], oc_cnt[3],
                    s_steps, s_l1, s_rev, s_rz, s_rx, s_ry,
                    s_par, s_ser, s_ind, lin_mod, lin_hvy,
                ])
    finally:
        restore()
    return {
        "volume": vid,
        "pv_rows": pv_rows,
        "start_rows": start_rows,
        "trace_rows": trace_rows,
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--frames-v1", required=True)
    ap.add_argument("--pcp-cache", required=True)
    ap.add_argument("--rl-models-dir", required=True)
    ap.add_argument("--rl-dr-models-dir", required=True)
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--tune-stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse-tuning", type=Path, default=None, help="Optional existing nested_lodo_tuning.json to skip Phase A")
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("Worker contract caps CPU workers at <= 8")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "semfg_root": args.semfg_root,
        "data_root": args.data_root,
        "frames_v1": args.frames_v1,
        "pcp_cache": args.pcp_cache,
        "rl_models_dir": args.rl_models_dir,
        "rl_dr_models_dir": args.rl_dr_models_dir,
        "tune_stride": args.tune_stride,
    }

    t0 = time.time()
    order = sorted(sf.TRAIN26_VOLS, key=lambda v: -(v in ("vol_14", "vol_15", "vol_16")))

    if args.reuse_tuning is not None:
        nested_sel = json.loads(args.reuse_tuning.read_text(encoding="utf-8"))
        print(f"[Phase A] Reused {args.reuse_tuning}", flush=True)
    else:
        print(f"[Phase A] Nested 5-day Train-26 LODO tuning (stride={args.tune_stride}, workers={args.workers})...", flush=True)
        by_vol: dict[str, dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for out in pool.map(_tune_volume_worker, [(v, cfg) for v in order]):
                by_vol[out["volume"]] = out
                print(f"  [tune {time.time()-t0:6.1f}s] {out['volume']} ({out['day']}) {out['wall_s']}s", flush=True)
        nested_sel = _select_nested_lodo(by_vol)
        nested_sel["tune_stride"] = args.tune_stride
        nested_sel["tune_wall_s"] = round(time.time() - t0, 1)
        tune_path = args.out_dir / "nested_lodo_tuning.json"
        tune_path.write_text(json.dumps(nested_sel, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[Phase A] Saved {tune_path} in {nested_sel['tune_wall_s']}s", flush=True)
        for fam, fdata in nested_sel["families"].items():
            sel_str = ", ".join(f"{d[-5:]}:{fdata['per_fold'][d]['selected_id']}" for d in sf.TRAIN26_DAYS)
            print(f"  {fam:22s} -> {sel_str}", flush=True)

    t1 = time.time()
    print(f"\n[Phase B] Exhaustive Train-26 nested-LODO eval (26 vols, 15,140 starts, 30 regimes x 14 ctrls, workers={args.workers})...", flush=True)
    pv_rows: list[list] = []
    start_rows: list[list] = []
    trace_rows: list[list] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for out in pool.map(_eval_volume_worker, [(v, cfg, nested_sel) for v in order]):
            pv_rows.extend(out["pv_rows"])
            start_rows.extend(out["start_rows"])
            trace_rows.extend(out["trace_rows"])
            print(f"  [eval {time.time()-t1:6.1f}s] {out['volume']} {out['wall_s']}s", flush=True)

    pv_rows.sort(key=lambda r: (r[0], r[2], r[3], r[5]))
    start_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    trace_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4], r[5], r[6]))

    _write_gz_csv(args.out_dir / "fair_per_volume_train26.csv.gz", PV_HDR, pv_rows)
    _write_gz_csv(args.out_dir / "fair_starts_train26_core.csv.gz", START_HDR, start_rows)
    _write_gz_csv(args.out_dir / "fair_traces_h0_train26.csv.gz", TRACE_HDR, trace_rows)

    meta_out = {
        "split": "train26_nested_5day_lodo",
        "blind14_touched": False,
        "n_volumes": len(sf.TRAIN26_VOLS),
        "n_pv_rows": len(pv_rows),
        "n_start_rows": len(start_rows),
        "n_trace_rows": len(trace_rows),
        "eval_wall_s": round(time.time() - t1, 1),
        "total_wall_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "fair_eval_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase B] Done in {meta_out['eval_wall_s']}s (total {meta_out['total_wall_s']}s): pv={len(pv_rows)} starts={len(start_rows)} traces={len(trace_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
