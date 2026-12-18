#!/usr/bin/env python3
"""Strictly Train-26-only 5-day LODO CV hyperparameter tuning for BA-Larmor-MU-HC.

NEVER loads or touches any Blind-14 volume (vol_18..vol_31). Evaluates the
pre-registered 12-candidate grid (3 rho_thresh x 2 drop_min x 2 trust_tau)
across all 26 Train-26 volumes (5 acquisition days), computes 5-day LODO CV
held-out scores, selects the frozen hyperparameter tuple by the pre-registered
macro-day objective in PREREG.md, and writes ``logs/train26_lodo_tuning.json``.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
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
for _p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lens_metrics_v2 as lm2  # noqa: E402

BLIND14 = frozenset(f"vol_{i:02d}" for i in range(18, 32))
TRAIN26 = tuple(f"vol_{i:02d}" for i in range(1, 41) if f"vol_{i:02d}" not in BLIND14)
TRAIN26_DAYS = lm2.DAYS_BY_SPLIT["train26"]

# Pre-registered <= 3 dimensionless hyperparameters (PREREG.md Section 2)
GRID_RHO = (0.55, 0.65, 0.72)
GRID_DROP = (0.030, 0.045)
GRID_TAU = (3.0, 5.0)

CANDIDATES: list[dict[str, Any]] = [
    {"id": f"r{int(round(r*100))}_d{int(round(d*1000))}_t{int(round(t*10))}", "rho_thresh": r, "drop_min": d, "trust_tau": t}
    for r in GRID_RHO
    for d in GRID_DROP
    for t in GRID_TAU
]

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


def _worker(task: tuple[str, str, str, str, str, int]) -> dict[str, Any]:
    vid, semfg_root, data_root, frames_v1, pcp_cache, stride = task
    if vid in BLIND14:
        raise RuntimeError(f"Blind-14 volume {vid} is strictly forbidden during Train-26 tuning")
    for p in (semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import controller as ctl
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp

    t0 = time.time()
    man = fs.load_manifest(Path(data_root))
    tab = fs.VolumeTable(vid, Path(frames_v1), man[vid])
    pd = np.load(Path(pcp_cache) / f"{vid}.npz")
    desc = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, pd)
    ls2.install_v2_patches()

    starts = tab.lattice_starts()[::stride]
    vi = int(vid[4:])
    fit_memo: dict = {}
    res: dict[str, dict[str, list[int]]] = {}
    try:
        for cand in CANDIDATES:
            cid = cand["id"]
            ctrl = lc.BALarmorMUHCController(
                rho_thresh=cand["rho_thresh"],
                drop_min=cand["drop_min"],
                trust_tau=cand["trust_tau"],
                describe_fn=desc,
                fit_memo=fit_memo,
            )
            c_out: dict[str, list[int]] = {}
            for rname, cond, cap, noise in TUNE_REGIMES:
                sim = ls2.LensSimV2(tab, cap, cond, shot_noise_sigma=noise)
                n = ok = la = st_sum = rev_sum = par_ms_sum = 0
                for st in starts:
                    sim.reset(st)
                    ctrl.run(sim)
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
            res[cid] = c_out
    finally:
        restore()
    return {"volume": vid, "day": lm2.VOL_DAY[vi], "res": res, "wall_s": round(time.time() - t0, 1)}


def _day_objective(day_metrics: dict[str, dict[str, float]], days: list[str]) -> float:
    """Pre-registered macro-day composite objective (PREREG.md Section 2)."""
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--frames-v1", required=True)
    ap.add_argument("--pcp-cache", required=True)
    ap.add_argument("--stride", type=int, default=1, help="lattice start stride (1 = exhaustive Train-26)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=_THIS_DIR / "logs" / "train26_lodo_tuning.json")
    args = ap.parse_args()
    if args.workers > 24:
        raise SystemExit("at most 24 CPU workers")

    t0 = time.time()
    order = sorted(TRAIN26, key=lambda v: -(v in ("vol_14", "vol_15", "vol_16")))
    tasks = [(v, args.semfg_root, args.data_root, args.frames_v1, args.pcp_cache, args.stride) for v in order]
    by_vol: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for out in pool.map(_worker, tasks):
            by_vol[out["volume"]] = out
            print(f"[{time.time()-t0:6.1f}s] {out['volume']} ({out['day']}) {out['wall_s']}s", flush=True)

    # Aggregate per (candidate, day, regime)
    cand_day_metrics: dict[str, dict[str, dict[str, float]]] = {}
    cand_pooled: dict[str, dict[str, Any]] = {}
    for cand in CANDIDATES:
        cid = cand["id"]
        by_day: dict[str, dict[str, list[int]]] = {d: {r[0]: [0] * 6 for r in TUNE_REGIMES} for d in TRAIN26_DAYS}
        pooled: dict[str, list[int]] = {r[0]: [0] * 6 for r in TUNE_REGIMES}
        for v in TRAIN26:
            d = by_vol[v]["day"]
            for rname, _, _, _ in TUNE_REGIMES:
                vec = by_vol[v]["res"][cid][rname]
                for i in range(6):
                    by_day[d][rname][i] += vec[i]
                    pooled[rname][i] += vec[i]
        dm: dict[str, dict[str, float]] = {}
        for d in TRAIN26_DAYS:
            m = {rname: 100.0 * by_day[d][rname][1] / max(1, by_day[d][rname][0]) for rname, _, _, _ in TUNE_REGIMES}
            m["H0_LA_pct"] = 100.0 * by_day[d]["H0_c50"][2] / max(1, by_day[d]["H0_c50"][0])
            dm[d] = m
        cand_day_metrics[cid] = dm
        cand_pooled[cid] = {
            "params": {k: cand[k] for k in ("rho_thresh", "drop_min", "trust_tau")},
            "macro_day_obj": round(_day_objective(dm, list(TRAIN26_DAYS)), 4),
            "regimes": {
                rname: {
                    "n": pooled[rname][0],
                    "exact": pooled[rname][1],
                    "exact_pct": round(100.0 * pooled[rname][1] / max(1, pooled[rname][0]), 2),
                    "la": pooled[rname][2],
                    "la_pct": round(100.0 * pooled[rname][2] / max(1, pooled[rname][0]), 3),
                    "mean_steps": round(pooled[rname][3] / max(1, pooled[rname][0]), 2),
                    "mean_rev": round(pooled[rname][4] / max(1, pooled[rname][0]), 2),
                    "mean_par_s": round(pooled[rname][5] / 1000.0 / max(1, pooled[rname][0]), 2),
                }
                for rname, _, _, _ in TUNE_REGIMES
            },
        }

    # 5-day Leave-One-Day-Out CV on Train-26
    lodo_folds: dict[str, Any] = {}
    lodo_held_acc: dict[str, list[float]] = {r[0]: [] for r in TUNE_REGIMES}
    for held_day in TRAIN26_DAYS:
        inner_days = [d for d in TRAIN26_DAYS if d != held_day]
        best_cid = max(
            (c["id"] for c in CANDIDATES),
            key=lambda cid: (_day_objective(cand_day_metrics[cid], inner_days), -cand_pooled[cid]["regimes"]["H0_c50"]["mean_par_s"]),
        )
        held_m = cand_day_metrics[best_cid][held_day]
        lodo_folds[held_day] = {
            "selected_on_other_4_days": best_cid,
            "inner_4day_obj": round(_day_objective(cand_day_metrics[best_cid], inner_days), 4),
            "held_day_obj": round(_day_objective(cand_day_metrics[best_cid], [held_day]), 4),
            "held_day_metrics": {k: round(v, 2) for k, v in held_m.items()},
        }
        for rname, _, _, _ in TUNE_REGIMES:
            lodo_held_acc[rname].append(held_m[rname])

    # Global Train-26 frozen winner (selected strictly on Train-26, 0 Blind-14 access)
    selected_id = max(
        (c["id"] for c in CANDIDATES),
        key=lambda cid: (cand_pooled[cid]["macro_day_obj"], -cand_pooled[cid]["regimes"]["H0_c50"]["mean_par_s"]),
    )
    selected_cand = next(c for c in CANDIDATES if c["id"] == selected_id)

    doc = {
        "split": "train26_only",
        "blind14_touched": False,
        "volumes": list(TRAIN26),
        "train26_days": list(TRAIN26_DAYS),
        "stride": args.stride,
        "n_candidates": len(CANDIDATES),
        "selected_id": selected_id,
        "selected_params": {k: selected_cand[k] for k in ("rho_thresh", "drop_min", "trust_tau")},
        "lodo_5day_folds": lodo_folds,
        "lodo_5day_macro_held_pct": {rname: round(sum(vals) / len(vals), 2) for rname, vals in lodo_held_acc.items()},
        "candidates": cand_pooled,
        "wall_s": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")

    print("\n=== Train-26 5-Day LODO Tuning Summary ===")
    for cid, info in sorted(cand_pooled.items(), key=lambda kv: -kv[1]["macro_day_obj"]):
        r = info["regimes"]
        print(
            f"  {cid:14s} obj={info['macro_day_obj']:6.2f} | H0={r['H0_c50']['exact_pct']:5.2f}% (c25={r['H0_c25']['exact_pct']:5.2f}% LA={r['H0_c50']['la_pct']:.2f}% rev={r['H0_c50']['mean_rev']:4.1f} par={r['H0_c50']['mean_par_s']:4.1f}s) "
            f"H1z={r['H1z_c50']['exact_pct']:5.2f}% DAC={r['H_DAC_Z30_bal_c50']['exact_pct']:5.2f}% H1p={r['H1p_c50']['exact_pct']:5.2f}% H1m={r['H1m_c50']['exact_pct']:5.2f}% Eddy={r['H_Eddy45_c50']['exact_pct']:5.2f}% Drift={r['H_Drift04_c50']['exact_pct']:5.2f}% N15={r['H0_noise015_c50']['exact_pct']:5.2f}%"
        )
    print(f"SELECTED (Train-26 only): {selected_id} -> {doc['selected_params']}")
    print(f"5-day LODO held-out macro: {doc['lodo_5day_macro_held_pct']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
