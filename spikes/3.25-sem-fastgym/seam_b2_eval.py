#!/usr/bin/env python3
"""B2 Labelled Ablation Evaluation: 44-candidate 7-fold LOSO, 5 pass bars, trigger telemetry,
shuffled-cache mutation test, and 640-episode live real SEMSimulator validation.

    python spikes/3.25-sem-fastgym/seam_b2_eval.py --workers 6

Writes ``spikes/3.25-sem-fastgym/logs/seam_b2_ablation.json`` (read by ``replay.py --replay``
using the standard library only). Keeps B2 strictly as a labelled ablation next to the
``ee85bc8`` headline.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

import experiments as ex  # noqa: E402
import fastsim as fs  # noqa: E402
import replay as rp  # noqa: E402

LOGS = _THIS_DIR / "logs"
V35_POOL = rp.CNN_H4_C + rp.RESTART_ME3_ + rp.CLIPPED_
B2_POOL = V35_POOL + ex.SEAM_SPECS
SEAMLIVE_SPECS = [
    "seamlive:t12:k2:restartlive:pm2:2:sens_max_excursion_m50:clip2",
    "seamlive:t12:k3:restartlive:pm2:2:sens_max_excursion_m50:clip2",
    "seamlive:t18:k2:restartlive:pm2:2:sens_max_excursion_m50:clip2",
    "seamlive:t18:k3:restartlive:pm2:2:sens_max_excursion_m50:clip2",
]
THIN_FOLDS = ("2026-10-08", "2026-08-27")


def _load_pervol() -> tuple[dict, dict, list[str], list[str]]:
    with (LOGS / "volumes_meta.csv").open(encoding="utf-8") as fh:
        vols = {r["volume_id"]: r for r in csv.DictReader(fh)}
    vids = sorted(vols)
    session = {v: vols[v]["acquired_date"] for v in vids}
    sessions = sorted(set(session.values()))
    agg: dict[tuple[str, int], dict[str, dict[str, int]]] = defaultdict(dict)
    with gzip.open(LOGS / "pervolume_all_configs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            agg[(r["method"], int(r["cap"]))][r["volume"]] = {
                k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")
            }
    return agg, session, vids, sessions


def _loso_eval(agg, session, vids, sessions, cap: int, cands: list[str]):
    picks = {}
    fold_detail = []
    tot = defaultdict(int)
    per_vol = {}
    ve = {}
    for s in sessions:
        train = [v for v in vids if session[v] != s]
        test = [v for v in vids if session[v] == s]
        best = max(cands, key=lambda m: (sum(agg[(m, cap)][v]["success"] for v in train), -cands.index(m)))
        picks[s] = best
        tr_succ = sum(agg[(best, cap)][v]["success"] for v in train)
        te_succ = sum(agg[(best, cap)][v]["success"] for v in test)
        te_n = sum(agg[(best, cap)][v]["n"] for v in test)
        te_wrong = sum(agg[(best, cap)][v]["wrong_stop"] for v in test)
        fold_detail.append({
            "session": s,
            "n_volumes": len(test),
            "volumes": test,
            "picked": best,
            "train_successes": tr_succ,
            "test_successes": te_succ,
            "test_n": te_n,
            "test_exact": round(te_succ / te_n, 4),
            "test_wrong_stops": te_wrong,
            "is_thin_fold": s in THIN_FOLDS,
        })
        for v in test:
            c = agg[(best, cap)][v]
            per_vol[v] = dict(c)
            ve[v] = c["success"] / c["n"]
            for k, x in c.items():
                tot[k] += x
    n = tot["n"]
    fails = n - tot["success"]
    summary = {
        "n": n,
        "success": tot["success"],
        "exact": round(tot["success"] / n, 4),
        "macro": round(sum(ve.values()) / len(ve), 4),
        "within1": round(tot["within1"] / n, 4),
        "steps": round(tot["sum_steps"] / n, 2),
        "path_l1": round(tot["sum_path_l1"] / n, 2),
        "fail_l1": round(tot["sum_fail_l1"] / fails, 2) if fails else 0.0,
        "wrong_stop": tot["wrong_stop"],
        "truncated": tot["truncated"],
        "left_area": tot["left_area"],
    }
    return picks, fold_detail, summary, per_vol, ve


def _trigger_telemetry(picks_by_cap: dict[int, dict[str, str]], session: dict[str, str], vids: list[str]) -> dict:
    """Summarize B2 seam-audit trigger & restart rates by shell, by volume, and by response band."""
    out = {}
    # Compute for cap 50 LOSO picks AND for each of the 4 seam specs at cap 50
    def _agg_spec_map(spec_for_vol: dict[str, str], cap: int) -> dict:
        loaded = {}
        for sp in set(spec_for_vol.values()):
            if sp.startswith("seam:"):
                d = np.load(ex.EPI / f"{sp.replace(':', '__')}__cap{cap}.npz")
                loaded[sp] = (d["rows"], d["vol"], d["seam_info"])
        by_shell = defaultdict(lambda: {"n": 0, "triggered": 0, "restarted": 0, "r03_05": 0, "r_ge_05": 0, "failed_regs": 0})
        by_vol = {}
        tot = {"n": 0, "triggered": 0, "restarted": 0, "r03_05": 0, "r_ge_05": 0, "failed_regs": 0}
        for vi, vid in enumerate(vids):
            sp = spec_for_vol[vid]
            if sp not in loaded:
                by_vol[vid] = {"spec": sp, "n": 0, "triggered": 0, "restarted": 0, "trigger_rate": 0.0, "r03_05": 0, "failed_regs": 0}
                continue
            rows, vol, si = loaded[sp]
            sel = vol == vi
            r_v, s_v = rows[sel], si[sel]
            trig = s_v[:, 0] > 0.5
            rst = s_v[:, 1] > 0.5
            resp = s_v[:, 3]
            r03_05 = trig & (resp >= 0.3) & (resp < 0.5)
            r_ge_05 = trig & (resp >= 0.5)
            freg = int(s_v[:, 4].sum())
            nv = len(r_v)
            by_vol[vid] = {
                "spec": sp,
                "n": nv,
                "triggered": int(trig.sum()),
                "restarted": int(rst.sum()),
                "trigger_rate": round(float(trig.mean()), 4),
                "restart_rate": round(float(rst.mean()), 4),
                "r03_05": int(r03_05.sum()),
                "r_ge_05": int(r_ge_05.sum()),
                "failed_regs": freg,
            }
            tot["n"] += nv
            tot["triggered"] += int(trig.sum())
            tot["restarted"] += int(rst.sum())
            tot["r03_05"] += int(r03_05.sum())
            tot["r_ge_05"] += int(r_ge_05.sum())
            tot["failed_regs"] += freg
            shells = np.maximum.reduce([np.abs(r_v[:, 0]), np.abs(r_v[:, 1]), np.abs(r_v[:, 2])])
            for sh in np.unique(shells):
                m = shells == sh
                bs = by_shell[int(sh)]
                bs["n"] += int(m.sum())
                bs["triggered"] += int((trig & m).sum())
                bs["restarted"] += int((rst & m).sum())
                bs["r03_05"] += int((r03_05 & m).sum())
                bs["r_ge_05"] += int((r_ge_05 & m).sum())
                bs["failed_regs"] += int(s_v[m, 4].sum())
        tot["trigger_rate"] = round(tot["triggered"] / tot["n"], 4) if tot["n"] else 0.0
        tot["restart_rate"] = round(tot["restarted"] / tot["n"], 4) if tot["n"] else 0.0
        shell_out = {}
        for sh, d in sorted(by_shell.items()):
            d = dict(d)
            d["trigger_rate"] = round(d["triggered"] / d["n"], 4) if d["n"] else 0.0
            d["restart_rate"] = round(d["restarted"] / d["n"], 4) if d["n"] else 0.0
            shell_out[str(sh)] = d
        return {"total": tot, "by_shell": shell_out, "by_volume": by_vol}

    out["cap50_loso"] = _agg_spec_map({v: picks_by_cap[50][session[v]] for v in vids}, 50)
    out["cap25_loso"] = _agg_spec_map({v: picks_by_cap[25][session[v]] for v in vids}, 25)
    out["per_spec_cap50"] = {sp: _agg_spec_map({v: sp for v in vids}, 50)["total"] for sp in ex.SEAM_SPECS}
    return out


def _mutation_worker(task: tuple[str, str, int, dict[str, str]]) -> tuple[str, str, int, int, int]:
    """Run one seam: spec on one volume with a cross-volume shuffled seam cache (derangement)."""
    spec, vid, cap, remap = task
    tab = ex.tables()[vid]
    parts, clip = ex._split_clip(spec.split(":"))
    tau = float(parts[1][1:])
    k_jump = int(parts[2][1:])
    name, variant, gate = parts[4], parts[5], parts[6]
    kw = ex.physics_configs()[parts[7]] if len(parts) > 7 else {}
    from cnn_jump import VARIANTS

    dzs = VARIANTS[variant]
    if name not in ex._PRED_TABLES:
        ex.load_pred_table(name, ex.RUNS / f"pred_{name}.csv")
    pair_fn = lambda a, b: ex.table_pair_shift(a, b, vid_remap=remap)  # noqa: E731
    fn = ex.make_seam_jump_restart(
        tau, k_jump, dzs, ex.table_predictor(name, dzs), int(gate), pair_fn, phys_kwargs=kw, jump_clip=clip
    )
    succ = wrong = oob = 0
    for st in tab.lattice_starts():
        sim = fs.FastSim(tab, cap)
        sim.reset(st)
        fn(sim)
        if not sim.done:
            sim.stop()
        if sim.outcome == "success":
            succ += 1
        elif sim.outcome == "wrong_stop":
            wrong += 1
        elif sim.outcome == "left_area":
            oob += 1
    return spec, vid, succ, wrong, oob


def run_mutation_test(workers: int, base_cap50_succ: int) -> dict:
    """Audit item C1-4: shuffle seam cache between volumes (derangement); gain must vanish."""
    remap = {ex.VIDS[i]: ex.VIDS[(i + 13) % len(ex.VIDS)] for i in range(len(ex.VIDS))}
    assert all(k != v for k, v in remap.items()), "remap must be a derangement"
    tasks = [(sp, v, 50, remap) for sp in ex.SEAM_SPECS for v in ex.VIDS]
    t0 = time.time()
    by_spec: dict[str, dict[str, int]] = {sp: {"success": 0, "wrong_stop": 0, "left_area": 0} for sp in ex.SEAM_SPECS}
    with ProcessPoolExecutor(max_workers=workers, initializer=ex.tables) as pool:
        for sp, _vid, su, wr, oo in pool.map(_mutation_worker, tasks):
            by_spec[sp]["success"] += su
            by_spec[sp]["wrong_stop"] += wr
            by_spec[sp]["left_area"] += oo
    results = {}
    for sp in ex.SEAM_SPECS:
        su = by_spec[sp]["success"]
        results[sp] = {
            "success": su,
            "exact": round(su / 25346, 4),
            "wrong_stop": by_spec[sp]["wrong_stop"],
            "left_area": by_spec[sp]["left_area"],
            "delta_vs_base_24915": su - base_cap50_succ,
        }
    max_delta = max(r["delta_vs_base_24915"] for r in results.values())
    return {
        "derangement": "vol_i -> vol_{(i+13) mod 40} (zero self-maps)",
        "wall_sec": round(time.time() - t0, 1),
        "baseline_cap50_success": base_cap50_succ,
        "by_spec": results,
        "max_delta_vs_baseline": max_delta,
        "pass_gain_vanishes": bool(max_delta <= 0),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=LOGS / "seam_b2_ablation.json")
    ap.add_argument("--skip-live", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    agg, session, vids, sessions = _load_pervol()

    # 1. 44-candidate vs 40-candidate 7-fold LOSO across caps 50 / 25 / 15
    loso_40, loso_44, boot = {}, {}, {}
    picks_44 = {}
    per_vol_40, per_vol_44 = {}, {}
    for cap in ex.CAPS:
        p40, f40, s40, pv40, ve40 = _loso_eval(agg, session, vids, sessions, cap, V35_POOL)
        p44, f44, s44, pv44, ve44 = _loso_eval(agg, session, vids, sessions, cap, B2_POOL)
        picks_44[cap] = p44
        per_vol_40[cap] = pv40
        per_vol_44[cap] = pv44
        mean, lo, hi = rp.bootstrap_diff(ve44, ve40, vids, n_boot=10000, seed=0)
        loso_40[str(cap)] = {"picks": p40, "folds": f40, "summary": s40}
        loso_44[str(cap)] = {"picks": p44, "folds": f44, "summary": s44}
        boot[str(cap)] = {
            "net_successes": s44["success"] - s40["success"],
            "mean_diff_pts": round(mean * 100, 3),
            "ci95_pts": [round(lo * 100, 3), round(hi * 100, 3)],
            "not_entirely_below_0": bool(hi >= 0.0),
        }

    # Raw (non-held-out) per-candidate summary for all 4 seam specs
    raw_specs = {}
    for sp in ex.SEAM_SPECS:
        raw_specs[sp] = {}
        for cap in ex.CAPS:
            n = sum(agg[(sp, cap)][v]["n"] for v in vids)
            su = sum(agg[(sp, cap)][v]["success"] for v in vids)
            wr = sum(agg[(sp, cap)][v]["wrong_stop"] for v in vids)
            oo = sum(agg[(sp, cap)][v]["left_area"] for v in vids)
            st = sum(agg[(sp, cap)][v]["sum_steps"] for v in vids) / n
            raw_specs[sp][str(cap)] = {
                "success": su, "n": n, "exact": round(su / n, 4),
                "wrong_stop": wr, "left_area": oo, "steps": round(st, 2),
            }

    # Per-volume cap-50 comparison (44-cand LOSO vs 40-cand LOSO)
    pv50_cmp = {}
    worst_loss = (None, 0)
    raster_fails_40 = raster_fails_44 = 0
    for v in vids:
        c40 = per_vol_40[50][v]
        c44 = per_vol_44[50][v]
        ds = c44["success"] - c40["success"]
        if ds < worst_loss[1]:
            worst_loss = (v, ds)
        if int(v[4:]) <= 13:
            raster_fails_40 += c40["n"] - c40["success"]
            raster_fails_44 += c44["n"] - c44["success"]
        pv50_cmp[v] = {
            "n": c40["n"],
            "base_success": c40["success"],
            "b2_success": c44["success"],
            "delta_success": ds,
            "base_wrong_stop": c40["wrong_stop"],
            "b2_wrong_stop": c44["wrong_stop"],
            "base_left_area": c40["left_area"],
            "b2_left_area": c44["left_area"],
            "base_steps": round(c40["sum_steps"] / c40["n"], 2),
            "b2_steps": round(c44["sum_steps"] / c44["n"], 2),
            "delta_steps": round((c44["sum_steps"] - c40["sum_steps"]) / c40["n"], 2),
        }

    # 2. Trigger telemetry by shell & volume
    print("[1/3] Computing B2 trigger telemetry by shell and volume...", flush=True)
    telemetry = _trigger_telemetry(picks_44, session, vids)

    # 3. Shuffled-cache mutation test
    print("[2/3] Running shuffled-cache mutation test (4 specs x 40 volumes, cap 50)...", flush=True)
    mutation = run_mutation_test(a.workers, loso_40["50"]["summary"]["success"])

    # 4. 640-episode live real SEMSimulator validation (all 4 seamlive specs at cap 50)
    live_val = {}
    if not a.skip_live:
        print("[3/3] Running 640-episode live real SEMSimulator check (4 specs x 640 eps, cap 50)...", flush=True)
        live_val = ex.validate(SEAMLIVE_SPECS, caps=[50], workers=a.workers, seed=0, n_starts=16, out=None)

    # 5. Evaluate all 5 B2 pass bars
    s50_44 = loso_44["50"]["summary"]["success"]
    v24_w = pv50_cmp["vol_24"]["b2_wrong_stop"]
    v16_w = pv50_cmp["vol_16"]["b2_wrong_stop"]
    v21_w = pv50_cmp["vol_21"]["b2_wrong_stop"]
    max_single_vol_loss = -worst_loss[1]  # positive number = episodes lost
    bar1 = bool(s50_44 >= 24995)
    bar2 = bool(v24_w <= 10 and v16_w <= 70 and v21_w <= 241 and max_single_vol_loss <= 5)
    bar3 = bool(boot["25"]["not_entirely_below_0"] and boot["15"]["not_entirely_below_0"])
    bar4 = bool(raster_fails_44 <= 10)
    if live_val:
        live_rates = {k: v["mismatches"] / v["episodes"] for k, v in live_val.items()}
        bar5 = all(r <= 0.01 for r in live_rates.values())
    else:
        live_rates = {}
        bar5 = False

    bars = {
        "bar1_cap50_loso_ge_24995": {
            "pass": bar1,
            "measured_success": s50_44,
            "measured_exact": loso_44["50"]["summary"]["exact"],
            "baseline_success": loso_40["50"]["summary"]["success"],
            "net_gain": s50_44 - loso_40["50"]["summary"]["success"],
            "threshold": 24995,
        },
        "bar2_per_volume_targets_and_no_loss_gt_5": {
            "pass": bar2,
            "vol_24_wrong": v24_w, "vol_24_bar": 10,
            "vol_16_wrong": v16_w, "vol_16_bar": 70,
            "vol_21_wrong": v21_w, "vol_21_bar": 241,
            "worst_vol_loss_vid": worst_loss[0],
            "worst_vol_delta": worst_loss[1],
            "max_loss_bar": 5,
        },
        "bar3_no_loss_cap25_cap15": {
            "pass": bar3,
            "cap25_net": boot["25"]["net_successes"],
            "cap25_ci95_pts": boot["25"]["ci95_pts"],
            "cap15_net": boot["15"]["net_successes"],
            "cap15_ci95_pts": boot["15"]["ci95_pts"],
        },
        "bar4_raster_vol01_13_fails_le_10": {
            "pass": bar4,
            "measured_fails": raster_fails_44,
            "baseline_fails": raster_fails_40,
            "threshold": 10,
        },
        "bar5_live_sim_640_diff_le_1pct": {
            "pass": bar5,
            "per_spec_mismatches": {k: f"{v['mismatches']}/{v['episodes']} ({v['mismatches']/v['episodes']*100:.2f}%)"
                                    for k, v in live_val.items()},
            "threshold_pct": 1.0,
        },
        "all_5_pass": bool(bar1 and bar2 and bar3 and bar4 and bar5),
    }

    rep = {
        "label": "B2 labelled ablation (mechanism designed on all 40 volumes; reads recording order indirectly through drift shifts; pre-registered <=5.00% successful-stop trigger bar missed at 5.28% due to vol_14)",
        "pool_size": len(B2_POOL),
        "baseline_pool_size": len(V35_POOL),
        "seam_specs": ex.SEAM_SPECS,
        "loso_40": loso_40,
        "loso_44": loso_44,
        "bootstrap_44_vs_40": boot,
        "raw_seam_specs_all40": raw_specs,
        "per_volume_cap50": pv50_cmp,
        "thin_folds_cap50": [f for f in loso_44["50"]["folds"] if f["is_thin_fold"]],
        "vol_14_impact_cap50": pv50_cmp["vol_14"],
        "trigger_telemetry": telemetry,
        "mutation_test": mutation,
        "live_validation_640": live_val,
        "pass_bars": bars,
        "wall_sec": round(time.time() - t0, 1),
    }

    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")

    # Verbatim console report
    print("\n=== B2 LABELLED ABLATION: 44-CANDIDATE 7-FOLD LOSO ===")
    for cap in ("50", "25", "15"):
        s40 = loso_40[cap]["summary"]
        s44 = loso_44[cap]["summary"]
        b = boot[cap]
        print(f"Cap {cap}: 40-cand {s40['exact']:.4f} ({s40['success']:,}) -> 44-cand {s44['exact']:.4f} ({s44['success']:,}) "
              f"[net {b['net_successes']:+d}, wrong {s40['wrong_stop']}->{s44['wrong_stop']}, "
              f"oob {s40['left_area']}->{s44['left_area']}, steps {s40['steps']:.2f}->{s44['steps']:.2f}, "
              f"boot {b['mean_diff_pts']:+.2f} pts CI {b['ci95_pts']}]")
        print("  Per-fold picks:", {f["session"]: f["picked"] for f in loso_44[cap]["folds"]})

    print("\nThin folds (cap 50):")
    for f in rep["thin_folds_cap50"]:
        print(f"  {f['session']} ({f['volumes']}): picked={f['picked']} train_succ={f['train_successes']} "
              f"test_exact={f['test_exact']:.4f} ({f['test_successes']}/{f['test_n']}, wrong={f['test_wrong_stops']})")

    print("\nKey volumes at cap 50 (base -> B2 LOSO):")
    for v in ("vol_21", "vol_16", "vol_24", "vol_13", "vol_14"):
        c = pv50_cmp[v]
        print(f"  {v}: succ {c['base_success']}->{c['b2_success']} ({c['delta_success']:+d}), "
              f"wrong {c['base_wrong_stop']}->{c['b2_wrong_stop']}, "
              f"oob {c['base_left_area']}->{c['b2_left_area']}, "
              f"steps {c['base_steps']:.2f}->{c['b2_steps']:.2f} ({c['delta_steps']:+.2f})")
    print(f"  vol_01..13 fails: {raster_fails_40} -> {raster_fails_44} | worst single-volume delta: {worst_loss}")

    print("\nB2 cap-50 LOSO trigger rate by shell:")
    t50 = telemetry["cap50_loso"]
    print(f"  TOTAL: triggered={t50['total']['triggered']}/{t50['total']['n']} ({t50['total']['trigger_rate']*100:.2f}%), "
          f"restarted={t50['total']['restarted']} ({t50['total']['restart_rate']*100:.2f}%), "
          f"0.3<=r<0.5={t50['total']['r03_05']}, r>=0.5={t50['total']['r_ge_05']}, failed_regs={t50['total']['failed_regs']}")
    for sh, d in t50["by_shell"].items():
        print(f"  shell {sh}: n={d['n']:5d} triggered={d['triggered']:4d} ({d['trigger_rate']*100:5.2f}%) "
              f"restarted={d['restarted']:4d} (0.3<=r<0.5: {d['r03_05']}, r>=0.5: {d['r_ge_05']})")

    print("\nShuffled-cache mutation test (cap 50):")
    for sp, r in mutation["by_spec"].items():
        print(f"  {sp[:18]:18s}: succ={r['success']} ({r['exact']:.4f}) delta_vs_base={r['delta_vs_base_24915']:+d}")
    print(f"  Gain vanishes (max delta <= 0): {'PASS' if mutation['pass_gain_vanishes'] else 'FAIL'} (max={mutation['max_delta_vs_baseline']:+d})")

    print("\n5 B2 Pass Bars:")
    for k, v in bars.items():
        if k == "all_5_pass":
            continue
        print(f"  {k}: {'PASS' if v['pass'] else 'FAIL'} — {v}")
    print(f"  ALL 5 PASS: {bars['all_5_pass']}")
    print(f"\nWrote {a.out} in {rep['wall_sec']:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
