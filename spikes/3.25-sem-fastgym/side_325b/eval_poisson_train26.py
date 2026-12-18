#!/usr/bin/env python3
"""All-26 Train-26 real pixel-level Poisson shot-noise & live SEMSimulator parity (Side Study 3.25-B).

Resolves Gemini BLOCKER #4:
- Fixes H1z polarity sign (sigma=+1: [cmd, cmd+w]) AND explicitly evaluates H1z_m (sigma=-1: [cmd-w, cmd]).
- Runs across ALL 26 Train-26 design volumes (24 starts/vol = 624 starts/condition; 0 omitted hard design
  volumes; 0 Blind-14 volumes!).
- Includes all fair baselines: ba_larmor_v22, ba_larmor_v21, mu_hc_v3_tuned, vendor_oneway_sweep,
  rl_dr_rtb_oos, rl_rtb_oos, pcp_polish, nelder_mead_st.
- Verifies 0 live SEMSimulator PNG mismatches vs FairLensSim on H0, H1z (+1), and H1z_m (-1).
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
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lens_metrics_v2 as lm2  # noqa: E402
import sim_fair as sf  # noqa: E402

POISSON_CTRLS: tuple[str, ...] = (
    "ba_larmor_v22",
    "ba_larmor_v21",
    "mu_hc_v3_tuned",
    "vendor_oneway_sweep",
    "rl_dr_rtb_oos",
    "rl_rtb_oos",
    "pcp_polish",
    "nelder_mead_st",
)

POISSON_CONDS: tuple[tuple[str, str, float, float], ...] = (
    ("h0_clean", "H0", 0.0, 0.0),
    ("h0_poisson_g050_r2", "H0", 0.50, 2.0),
    ("h0_poisson_g015_r2", "H0", 0.15, 2.0),
    ("h1z_clean", "H1z", 0.0, 0.0),
    ("h1z_poisson_g050_r2", "H1z", 0.50, 2.0),
    ("h1z_m_poisson_g050_r2", "H1z_m", 0.50, 2.0),
)


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def _rl_rtb_run_live(sim: Any, policy: Any, builder_cls: Any) -> None:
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


def _parity_and_poisson_worker(task: tuple[str, dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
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
    import fastsim as fs
    import larmor_controllers as lc
    import lens_sim_v2 as ls2
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym.simulator import SEMSimulator

    t0 = time.time()
    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]
    sf.install_fail_loud_image_checks()

    man = fs.load_manifest(Path(cfg["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg["frames_v1"]), man[vid])
    all_starts = tab.lattice_starts()
    n_pick = int(cfg["starts_per_vol"])
    stride = max(1, len(all_starts) // n_pick)
    picked = all_starts[::stride][:n_pick]

    rl_pol = afas_rl_v2.RLPolicy(str(Path(cfg["rl_models_dir"]) / f"lodo_{day}"))
    rl_dr_pol = afas_rl_v2.RLPolicy(str(Path(cfg["rl_dr_models_dir"]) / f"rl_dr_lodo_{day}"))

    fams = nested_sel["families"]
    p_v22 = fams["ba_larmor_v22"]["per_fold"][day]["params"]
    p_mu = fams["mu_hc_v3_tuned"]["per_fold"][day]["params"]
    p_vend = fams["vendor_oneway_sweep"]["per_fold"][day]["params"]
    p_nm = fams["nelder_mead_st"]["per_fold"][day]["params"]

    sem = SEMSimulator(Path(cfg["data_root"]), volume_ids=[vid], max_steps=50, open_world_margin=2)

    def _run_live_ctrl(cname: str, adp: Any) -> None:
        if cname == "ba_larmor_v22":
            cf.BALarmorV22Controller(
                rho_thresh=p_v22["rho_thresh"], drop_min=p_v22["drop_min"], trust_tau=p_v22["trust_tau"],
                dwell_mode=p_v22["dwell_mode"], describe_fn=pcp.describe, metrics_fn=ctl.compute_physics_metrics,
            ).run(adp)
        elif cname == "ba_larmor_v21":
            cf.BALarmorV22Controller(
                rho_thresh=0.55, drop_min=0.030, trust_tau=5.0,
                dwell_mode="always", describe_fn=pcp.describe, metrics_fn=ctl.compute_physics_metrics,
            ).run(adp)
        elif cname == "mu_hc_v3_tuned":
            lc.MUHCv3Controller(
                rho_thresh=p_mu["rho_thresh"], drop_min=p_mu["drop_min"], metrics_fn=ctl.compute_physics_metrics,
            ).run(adp)
        elif cname == "vendor_oneway_sweep":
            cf.VendorOneWaySweepController(
                sweep_half=p_vend["sweep_half"], preload_clear=p_vend["preload_clear"],
                n_passes=p_vend["n_passes"], metrics_fn=ctl.compute_physics_metrics,
            ).run(adp)
        elif cname == "rl_dr_rtb_oos":
            _rl_rtb_run_live(adp, rl_dr_pol, afas_rl_v2.ObservationBuilder)
        elif cname == "rl_rtb_oos":
            _rl_rtb_run_live(adp, rl_pol, afas_rl_v2.ObservationBuilder)
        elif cname == "pcp_polish":
            pfc.PCPPhysicsPolishController(describe_fn=pcp.describe).run(adp)
        elif cname == "nelder_mead_st":
            cf.NelderMeadSTController(
                init_step=p_nm["init_step"], xatol=p_nm["xatol"], metrics_fn=ctl.compute_physics_metrics,
            ).run(adp)
        else:
            raise KeyError(cname)

    # 1. Run all 6 real pixel-level Poisson/clean conditions (BEFORE installing table patches!)
    rows: list[list] = []
    parity_live: dict[tuple[str, tuple[int, int, int]], tuple[str, int, tuple[int, int, int]]] = {}
    parity_starts = picked[:4]

    for label, cond, gain, rsig in POISSON_CONDS:
        for cname in POISSON_CTRLS:
            ok = ws = tr = la = sum_st = sum_rev = sum_par = 0
            for idx_s, st in enumerate(picked):
                adp = sf.RealImageSimAdapterFair(
                    sem, cond=cond, poisson_gain=gain, read_sigma=rsig, dac_steps=tab.dac_steps,
                )
                sd = 100000 * vi + 1000 * idx_s + int(round(gain * 1000)) + (17 if cond == "H1z_m" else 0)
                adp.reset(vid, st, max_steps=50, seed=sd)
                _run_live_ctrl(cname, adp)
                if not adp.done:
                    adp.stop()
                oc = adp.outcome
                ok += int(oc == "success")
                ws += int(oc == "wrong_stop")
                tr += int(oc == "truncated")
                la += int(oc == "left_area")
                sum_st += int(adp.steps)
                ms = ls2.move_stats(adp.moves)
                sum_rev += sum(ms["rev"])
                par_ms, _, _ = lm2.su7000_episode_times_ms(adp.moves, int(adp.steps), vi)
                sum_par += par_ms
                if cname == "ba_larmor_v22" and gain == 0.0 and st in parity_starts and cond in ("H0", "H1z"):
                    parity_live[(cond, st)] = (str(oc), int(adp.steps), tuple(int(v) for v in adp._act))
            rows.append([label, cond, gain, rsig, cname, vi, day, len(picked), ok, ws, tr, la, sum_st, sum_rev, sum_par])

    # Also capture live H1z_m clean for parity check (4 starts)
    for st in parity_starts:
        adp = sf.RealImageSimAdapterFair(sem, cond="H1z_m", poisson_gain=0.0, read_sigma=0.0, dac_steps=tab.dac_steps)
        adp.reset(vid, st, max_steps=50, seed=0)
        _run_live_ctrl("ba_larmor_v22", adp)
        if not adp.done:
            adp.stop()
        parity_live[("H1z_m", st)] = (str(adp.outcome), int(adp.steps), tuple(int(v) for v in adp._act))

    # 2. Live PNG vs FairLensSim parity check across H0, H1z (+1), H1z_m (-1)
    pd = np.load(Path(cfg["pcp_cache"]) / f"{vid}.npz")
    desc_tab = ls2.make_pcp_describe_fn(tab, pd)
    _ml, restore = sf.make_fair_pcp_cache_installer(pcp, ctl, pd)
    sf.install_fair_v2_patches()
    mismatches = []
    n_parity = 0
    try:
        for cond in ("H0", "H1z", "H1z_m"):
            tsim = sf.FairLensSim(tab, 50, cond)
            for st in parity_starts:
                tsim.reset(st)
                cf.BALarmorV22Controller(
                    rho_thresh=p_v22["rho_thresh"], drop_min=p_v22["drop_min"], trust_tau=p_v22["trust_tau"],
                    dwell_mode=p_v22["dwell_mode"], describe_fn=desc_tab,
                ).run(tsim)
                if not tsim.done:
                    tsim.stop()
                t_tup = (str(tsim.outcome), int(tsim.steps), tuple(int(v) for v in tsim.actual))
                l_tup = parity_live[(cond, st)]
                n_parity += 1
                if t_tup != l_tup:
                    mismatches.append({"vol": vid, "cond": cond, "start": list(st), "live": list(l_tup), "table": list(t_tup)})
    finally:
        restore()

    return {
        "volume": vid,
        "rows": rows,
        "n_parity": n_parity,
        "mismatches": mismatches,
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
    ap.add_argument("--nested-tuning", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--starts-per-vol", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.workers > 8:
        raise SystemExit("Worker contract caps CPU workers at <= 8")

    nested_sel = json.loads(args.nested_tuning.read_text(encoding="utf-8"))
    cfg = {
        "semfg_root": args.semfg_root,
        "data_root": args.data_root,
        "frames_v1": args.frames_v1,
        "pcp_cache": args.pcp_cache,
        "rl_models_dir": args.rl_models_dir,
        "rl_dr_models_dir": args.rl_dr_models_dir,
        "starts_per_vol": args.starts_per_vol,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_rows: list[list] = []
    all_mismatches: list[dict] = []
    total_parity = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for out in pool.map(_parity_and_poisson_worker, [(v, cfg, nested_sel) for v in sf.TRAIN26_VOLS]):
            all_rows.extend(out["rows"])
            all_mismatches.extend(out["mismatches"])
            total_parity += int(out["n_parity"])
            print(
                f"  [poisson {time.time()-t0:6.1f}s] {out['volume']} parity={out['n_parity']} mis={len(out['mismatches'])} {out['wall_s']}s",
                flush=True,
            )

    all_rows.sort(key=lambda r: (r[0], r[4], r[5]))
    hdr = ["label", "cond", "gain", "read_sigma", "ctrl", "vol", "day", "n", "exact", "ws", "trunc", "la", "sum_steps", "sum_rev", "sum_par_ms"]
    _write_gz_csv(args.out_dir / "real_poisson_train26_all26.csv.gz", hdr, all_rows)
    parity_doc = {
        "split": "train26_all26",
        "blind14_touched": False,
        "n_volumes": len(sf.TRAIN26_VOLS),
        "starts_per_vol": args.starts_per_vol,
        "total_starts_per_condition": args.starts_per_vol * len(sf.TRAIN26_VOLS),
        "live_parity_episodes": total_parity,
        "live_parity_mismatches": len(all_mismatches),
        "mismatch_details": all_mismatches[:20],
        "wall_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "live_parity_train26.json").write_text(json.dumps(parity_doc, indent=2) + "\n", encoding="utf-8")
    print(
        f"[done] All-26 Train-26 Poisson + Parity in {parity_doc['wall_s']}s: "
        f"parity={total_parity} mismatches={len(all_mismatches)}",
        flush=True,
    )
    if all_mismatches:
        raise SystemExit(f"Live SEMSimulator parity FAILED: {len(all_mismatches)} mismatches!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
