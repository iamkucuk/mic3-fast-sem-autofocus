#!/usr/bin/env python3
"""B1 Drift-Seam Forensics, Failure Classification, Clock Audit & Drift-Aware Reporting.

    python spikes/3.25-sem-fastgym/seam_forensics.py --out spikes/3.25-sem-fastgym/logs/seam_forensics.json

Post-hoc diagnostic script (uses the known optimum and the recording order in
``dataset_labels.csv``; NEVER imported by or fed to any controller).

Deliverables:
1. Full 40-volume seam map summary from ``$SEMFG_REPO/cache/seam_v1/vol_XX.npz`` (67,326 pairs),
   with dropped-registration counts and K1 full-boundary table.
2. Full failure classification of all cap-50 wrong stops of the headline controller
   (``restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2``), plus a committed compact
   stop-position table (``logs/cap50_stop_positions.csv.gz``) and B2 go/no-go audit check.
3. Statistical tests of B1 Claims 1, 2 (K2) and 3 (outer-shell seam shift vs failure rate),
   plus K3 opposite-face asymmetry.
4. Clock Audit of every learned component (held-out 3-frame CNN ``cnn_pm2`` and held-out
   Idea C pair network): (a) matched start distance on raster vs shell-ordered volumes across
   all 25,346 starts; (b) causal phase-registration intervention on the 2,560 Day-0 seed-0
   starts (raw vs phase-aligned input triplets).
5. Drift-aware reporting next to official scores: sharpness regret at cap-50 stops and exact
   success on shells 0-3 vs outer shells.
6. Unmodified 3-row micrograph figure (``figures/seam_traps_unmodified.png``): true optimum,
   inner neighbour across the seam, and trap for vol_21, vol_16 and vol_24.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

import experiments as ex  # noqa: E402
import failure_anatomy as fa  # noqa: E402
import fastsim as fs  # noqa: E402
import seam_cache as sc  # noqa: E402

HEADLINE_CAP50_SPEC = "restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2"
TRAP_POINTS = {
    "vol_21": (-1, -4, 1),
    "vol_16": (1, 4, -2),
    "vol_24": (4, 0, 0),
}
TRAP_INNER = {
    "vol_21": (-1, -3, 1),
    "vol_16": (1, 3, -2),
    "vol_24": (3, 0, 0),
}
REF_OPTIMA_VOLS = ("vol_21", "vol_16", "vol_24", "vol_19", "vol_25", "vol_33", "vol_05")
K3_VOLS = ("vol_16", "vol_21", "vol_24", "vol_18", "vol_20", "vol_22", "vol_23")
NB6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
NB26 = [(dz, dx, dy) for dz in (-1, 0, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dz, dx, dy) != (0, 0, 0)]
CROP = 320


def shell_of(o: tuple[int, int, int]) -> int:
    return max(abs(o[0]), abs(o[1]), abs(o[2]))


def load_recording_order(data_root: Path, vid: str) -> tuple[dict[tuple[int, int, int], int], bool]:
    """Read dataset_labels.csv row index as frame number t (post-hoc forensics only)."""
    order: dict[tuple[int, int, int], int] = {}
    shells: list[int] = []
    with (data_root / vid / "dataset_labels.csv").open(encoding="utf-8") as fh:
        for t, r in enumerate(csv.DictReader(fh)):
            o = (int(r["iz"]), int(r["ix"]), int(r["iy"]))
            order[o] = t
            shells.append(shell_of(o))
    is_shell_ordered = all(shells[i] <= shells[i + 1] for i in range(len(shells) - 1))
    return order, is_shell_ordered


# --------------------------------------------------------------------------- #
# 1. Headline cap-50 trace with stop positions and acquired neighbours
# --------------------------------------------------------------------------- #

def _trace_cap50_worker(task: tuple[str, str, int]) -> tuple[str, list[dict]]:
    spec, vid, cap = task
    tab = ex.tables()[vid]
    fn = ex.build_method(spec, cap, tab)
    out = []
    for st in tab.lattice_starts():
        sim = fs.FastSim(tab, cap)
        sim.reset(st)
        fn(sim)
        if not sim.done:
            sim.stop()
        acq = set(sim.trace) if sim.outcome != "left_area" else set(sim.trace[:-1])
        q = sim._pos
        acq_nbs = []
        for dz, dx, dy in NB6:
            nb = (q[0] + dz, q[1] + dx, q[2] + dy)
            if nb in acq:
                acq_nbs.append(nb)
        out.append({
            "start": st,
            "outcome": sim.outcome,
            "stop": q,
            "steps": int(sim.steps),
            "final_l1": int(sum(abs(v) for v in q)),
            "acq_nbs": acq_nbs,
        })
    return vid, out


def run_cap50_trace(spec: str, workers: int) -> dict[str, list[dict]]:
    with ProcessPoolExecutor(workers, initializer=ex.tables) as pool:
        res = dict(pool.map(_trace_cap50_worker, [(spec, v, 50) for v in ex.VIDS]))
    # Verify exact match against committed pervolume_all_configs.csv.gz
    committed = {}
    with gzip.open(_THIS_DIR / "logs" / "pervolume_all_configs.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == spec and int(r["cap"]) == 50:
                committed[r["volume"]] = (int(r["n"]), int(r["success"]), int(r["wrong_stop"]),
                                          int(r["truncated"]), int(r["left_area"]))
    for vid in ex.VIDS:
        eps = res[vid]
        c = Counter(e["outcome"] for e in eps)
        got = (len(eps), c["success"], c["wrong_stop"], c["truncated"], c["left_area"])
        if got != committed[vid]:
            raise RuntimeError(f"Cap-50 trace mismatch on {vid}: got {got}, committed {committed[vid]}")
    return res


# --------------------------------------------------------------------------- #
# 2. Seam map, K1/K2/K3, E5, E10, failure classification & B2 go/no-go gate
# --------------------------------------------------------------------------- #

def analyze_seams_and_failures(
    repo_root: Path,
    data_root: Path,
    seam_dir: Path,
    trace_by_vol: dict[str, list[dict]],
    stop_csv_out: Path,
) -> dict:
    from sem_fastgym import SEMSimulator

    man = fs.load_manifest(data_root)
    tabs = ex.tables()

    tot_pairs = tot_r05 = tot_r03 = tot_failed = 0
    per_volume = []
    traps_detail = {}
    optima_detail = {}
    all_optima_shifts = []

    e10_6nb_total = 0
    e10_26nb_total = 0

    wrong_stops_rows = []
    stop_point_counter: Counter = Counter()
    stop_point_meta: dict[tuple[str, tuple[int, int, int]], dict] = {}
    class_counts: Counter = Counter()
    other_breakdown: Counter = Counter()

    # B2 go/no-go audit check on cap-50 stops (tau in {12, 18}, r >= 0.3, acquired axis neighbours ONLY)
    b2_gate = {
        tau: {
            "trap_total": 0, "trap_fired": 0, "trap_fired_r03_05": 0,
            "succ_total": 0, "succ_fired": 0, "succ_fired_r03_05": 0,
            "wrong_other_total": 0, "wrong_other_fired": 0,
            "margin_pairs_computed": 0, "margin_pairs_failed": 0,
            "by_vol_succ_fired": Counter(),
        }
        for tau in (12, 18)
    }

    # Drift-aware sharpness regret at cap-50 stops
    regret_all = []
    regret_wrong = []
    regret_traps = []
    regret_by_hard: dict[str, list[float]] = defaultdict(list)
    left_area_count = 0

    # For K3 opposite-face asymmetry
    k3_table = {}

    csv_buf = io.StringIO()
    cw = csv.writer(csv_buf, lineterminator="\n")
    cw.writerow([
        "volume", "sz", "sx", "sy", "outcome", "qz", "qx", "qy", "steps",
        "final_l1", "stop_class", "max_acq_nb_shift_r03", "max_acq_nb_resp_r03",
    ])

    for vid in ex.VIDS:
        tab = tabs[vid]
        half = tab.half
        assert half[0] == half[1] == half[2], f"non-cubic half {half} on {vid}"
        h = half[0]
        st = sc.SeamTable(vid, seam_dir)
        order, is_shell_ordered = load_recording_order(data_root, vid)

        # Load lattice scores
        lat_offs = tab.lattice_starts()
        lat_set = set(lat_offs)
        scores = {o: tab.metrics[tab.index[o]].score for o in lat_offs}
        s_opt = scores[(0, 0, 0)]
        s_min = min(scores.values())
        s_max = max(scores.values())
        s_rng = s_max - s_min

        # E10: 6-nb and 26-nb non-optimum local maxima on recorded lattice
        n6_vol = n26_vol = 0
        peaks6 = set()
        peaks26 = set()
        for o in lat_offs:
            if o == (0, 0, 0):
                continue
            so = scores[o]
            nbs6 = [(o[0] + dz, o[1] + dx, o[2] + dy) for dz, dx, dy in NB6 if (o[0] + dz, o[1] + dx, o[2] + dy) in lat_set]
            if all(so > scores[nb] for nb in nbs6):
                n6_vol += 1
                peaks6.add(o)
                nbs26 = [(o[0] + dz, o[1] + dx, o[2] + dy) for dz, dx, dy in NB26 if (o[0] + dz, o[1] + dx, o[2] + dy) in lat_set]
                if all(so > scores[nb] for nb in nbs26):
                    n26_vol += 1
                    peaks26.add(o)
        e10_6nb_total += n6_vol
        e10_26nb_total += n26_vol

        # Seam map stats for this volume
        n_pairs = len(st.edges)
        resps = [v[1] for v in st.edges.values()]
        n_r05 = sum(np.isfinite(r) and r >= 0.5 for r in resps)
        n_r03 = sum(np.isfinite(r) and r >= 0.3 for r in resps)
        tot_pairs += n_pairs
        tot_r05 += n_r05
        tot_r03 += n_r03
        tot_failed += st.failed

        # Outer-shell boundary pairs: all lattice edges connecting shell (h-1) <-> shell h
        outer_r05, outer_r03 = [], []
        inner_r05, inner_r03 = [], []
        outer_total = inner_total = 0
        for (pz, px, py, ax), (sh, r, _dx, _dy) in st.edges.items():
            p = (pz, px, py)
            q = list(p)
            q[ax] += 1
            q_t = (q[0], q[1], q[2])
            sp, sq = shell_of(p), shell_of(q_t)
            lo, hi = (sp, sq) if sp <= sq else (sq, sp)
            if lo == h - 1 and hi == h:
                outer_total += 1
                if np.isfinite(r) and r >= 0.5:
                    outer_r05.append(sh)
                if np.isfinite(r) and r >= 0.3:
                    outer_r03.append(sh)
            elif lo == h - 2 and hi == h - 1:
                inner_total += 1
                if np.isfinite(r) and r >= 0.5:
                    inner_r05.append(sh)
                if np.isfinite(r) and r >= 0.3:
                    inner_r03.append(sh)

        # K2: outer-face inversion share (face-interior points of shell h: exactly one |coord| == h)
        inv_hits = 0
        inv_diffs = []
        for o in lat_offs:
            on_face = [a for a in range(3) if abs(o[a]) == h]
            if len(on_face) == 1:
                a = on_face[0]
                inner = list(o)
                inner[a] -= int(np.sign(o[a]))
                diff = scores[o] - scores[tuple(inner)]
                inv_diffs.append(diff / s_rng)
                if diff > 0:
                    inv_hits += 1
        outer_inv_share = inv_hits / len(inv_diffs)
        outer_inv_step = float(np.mean(inv_diffs))

        # K3: opposite-face asymmetry by shell (shells 1..h)
        if vid in K3_VOLS:
            k3_vol = {}
            for ax_idx, ax_name in enumerate(("z", "x", "y")):
                vals = []
                for s in range(1, h + 1):
                    pos_sc = [scores[o] for o in lat_offs if shell_of(o) == s and o[ax_idx] == s]
                    neg_sc = [scores[o] for o in lat_offs if shell_of(o) == s and o[ax_idx] == -s]
                    vals.append(round(float((np.mean(pos_sc) - np.mean(neg_sc)) / s_rng), 4))
                k3_vol[ax_name] = vals
            k3_table[vid] = k3_vol

        # E5: optima neighbours
        opt_nbs = []
        for ax_idx, sgn, lbl in ((0, -1, "z-1"), (0, 1, "z+1"), (1, -1, "x-1"), (1, 1, "x+1"), (2, -1, "y-1"), (2, 1, "y+1")):
            nb = [0, 0, 0]
            nb[ax_idx] = sgn
            nb_t = tuple(nb)
            sh, r, dx, dy = st.lookup((0, 0, 0), nb_t)
            dt = order[nb_t] - order[(0, 0, 0)]
            opt_nbs.append({"dir": lbl, "coord": list(nb_t), "shift_px": round(sh, 3), "response": round(r, 3), "dt": int(dt)})
            if np.isfinite(r) and r >= 0.3:
                all_optima_shifts.append((vid, lbl, sh, r, dt))
        if vid in REF_OPTIMA_VOLS:
            optima_detail[vid] = {"t": int(order[(0, 0, 0)]), "score": round(s_opt, 4), "neighbors": opt_nbs}

        # E5: traps neighbours
        if vid in TRAP_POINTS:
            tp = TRAP_POINTS[vid]
            tp_nbs = []
            for ax_idx, sgn, lbl in ((0, -1, "z-1"), (0, 1, "z+1"), (1, -1, "x-1"), (1, 1, "x+1"), (2, -1, "y-1"), (2, 1, "y+1")):
                nb = list(tp)
                nb[ax_idx] += sgn
                nb_t = tuple(nb)
                if nb_t not in lat_set:
                    tp_nbs.append({"dir": lbl, "coord": list(nb_t), "in_lattice": False})
                else:
                    sh, r, dx, dy = st.lookup(tp, nb_t)
                    dt = order[nb_t] - order[tp]
                    tp_nbs.append({
                        "dir": lbl, "coord": list(nb_t), "in_lattice": True,
                        "shift_px": round(sh, 3), "response": round(r, 3), "dt": int(dt),
                        "t": int(order[nb_t]), "score": round(scores[nb_t], 4),
                    })
            traps_detail[vid] = {
                "coord": list(tp), "t": int(order[tp]), "score": round(scores[tp], 4),
                "inner_coord": list(TRAP_INNER[vid]), "inner_t": int(order[TRAP_INNER[vid]]),
                "inner_score": round(scores[TRAP_INNER[vid]], 4),
                "opt_score": round(s_opt, 4), "neighbors": tp_nbs,
            }

        # Lazy real simulator for any acquired margin-neighbour pair in B2 gate check
        margin_sim = None
        margin_pair_cache: dict[tuple[tuple[int, int, int], tuple[int, int, int]], tuple[float, float, bool]] = {}

        def _acq_pair_shift(a: tuple[int, int, int], b: tuple[int, int, int]) -> tuple[float, float, bool]:
            got = st.lookup(a, b)
            if got is not None:
                return got[0], got[1], bool(np.isfinite(got[0]) and np.isfinite(got[1]))
            nonlocal margin_sim
            key = (a, b) if a < b else (b, a)
            if key not in margin_pair_cache:
                if margin_sim is None:
                    margin_sim = SEMSimulator(data_root, volume_ids=[vid], max_steps=50, open_world_margin=fs.MARGIN)
                    margin_sim.reset(volume_id=vid, start=(0, 0, 0))
                sh_, r_, _dx, _dy, ok_ = sc.shift_px(margin_sim._render_at(a), margin_sim._render_at(b))
                margin_pair_cache[key] = (sh_, r_, ok_)
                for tau in (12, 18):
                    b2_gate[tau]["margin_pairs_computed"] += 1
                    if not ok_:
                        b2_gate[tau]["margin_pairs_failed"] += 1
            return margin_pair_cache[key]

        # Inspect every cap-50 episode on this volume
        eps = trace_by_vol[vid]
        n_succ = n_wrong = n_oob = 0
        for e in eps:
            oc = e["outcome"]
            q = e["stop"]
            if oc == "success":
                n_succ += 1
            elif oc == "wrong_stop":
                n_wrong += 1
            elif oc == "left_area":
                n_oob += 1
                left_area_count += 1

            # Max acquired axis neighbour shift (r >= 0.3) for B2 gate check & CSV
            best_sh = -1.0
            best_r = -1.0
            if oc != "left_area":
                for nb in e["acq_nbs"]:
                    sh_, r_, ok_ = _acq_pair_shift(q, nb)
                    if ok_ and r_ >= 0.3 and sh_ > best_sh:
                        best_sh, best_r = sh_, r_

            # Sharpness regret (for all stopped episodes inside open world)
            if oc != "left_area" and q in tab.index:
                sq = tab.metrics[tab.index[q]].score
                reg = float((s_opt - sq) / s_rng)
                regret_all.append(reg)
                if oc == "wrong_stop":
                    regret_wrong.append(reg)
                    if vid in TRAP_POINTS and q == TRAP_POINTS[vid]:
                        regret_traps.append(reg)
                if vid in ("vol_21", "vol_16", "vol_24", "vol_13"):
                    regret_by_hard[vid].append(reg)

            # B2 go/no-go audit counters
            if oc == "success":
                for tau in (12, 18):
                    b2_gate[tau]["succ_total"] += 1
                    if best_sh >= tau:
                        b2_gate[tau]["succ_fired"] += 1
                        b2_gate[tau]["by_vol_succ_fired"][vid] += 1
                        if best_r < 0.5:
                            b2_gate[tau]["succ_fired_r03_05"] += 1
            elif oc == "wrong_stop":
                is_main_trap = (vid in TRAP_POINTS and q == TRAP_POINTS[vid])
                for tau in (12, 18):
                    if is_main_trap:
                        b2_gate[tau]["trap_total"] += 1
                        if best_sh >= tau:
                            b2_gate[tau]["trap_fired"] += 1
                            if best_r < 0.5:
                                b2_gate[tau]["trap_fired_r03_05"] += 1
                    else:
                        b2_gate[tau]["wrong_other_total"] += 1
                        if best_sh >= tau:
                            b2_gate[tau]["wrong_other_fired"] += 1

            # Classify wrong stops
            stop_cls = "success" if oc == "success" else ("left_area" if oc == "left_area" else "truncated")
            if oc == "wrong_stop":
                # Check all recorded lattice axis neighbours for seam evidence
                lat_seam = False
                max_lat_sh, max_lat_r, max_lat_dt = -1.0, -1.0, 0
                if q in lat_set:
                    for dz, dx, dy in NB6:
                        nb = (q[0] + dz, q[1] + dx, q[2] + dy)
                        if nb in lat_set:
                            sh_, r_, _dx, _dy = st.lookup(q, nb)
                            dt_ = abs(order[nb] - order[q])
                            if np.isfinite(r_) and r_ >= 0.3 and sh_ > max_lat_sh:
                                max_lat_sh, max_lat_r, max_lat_dt = sh_, r_, dt_
                            if np.isfinite(r_) and r_ >= 0.3 and sh_ >= 12.0 and dt_ >= 50:
                                lat_seam = True
                if lat_seam:
                    stop_cls = "seam_trap"
                elif q in peaks6 and q not in peaks26:
                    stop_cls = "axis_only_peak"
                else:
                    stop_cls = "other"
                    if q not in lat_set:
                        other_breakdown["margin_stop"] += 1
                    elif q in peaks26:
                        other_breakdown["true_26nb_peak_non_seam"] += 1
                    else:
                        other_breakdown["not_6nb_peak_budget_or_escape"] += 1
                class_counts[stop_cls] += 1
                stop_point_counter[(vid, q)] += 1
                if (vid, q) not in stop_point_meta:
                    stop_point_meta[(vid, q)] = {
                        "volume": vid,
                        "coord": list(q),
                        "in_lattice": q in lat_set,
                        "shell": shell_of(q),
                        "t": int(order[q]) if q in order else None,
                        "stop_class": stop_cls,
                        "is_6nb_peak": q in peaks6,
                        "is_26nb_peak": q in peaks26,
                        "max_lat_shift_px": round(max_lat_sh, 2) if max_lat_sh >= 0 else None,
                        "max_lat_resp": round(max_lat_r, 3) if max_lat_r >= 0 else None,
                        "max_lat_dt": int(max_lat_dt) if max_lat_sh >= 0 else None,
                        "score": round(scores[q], 4) if q in scores else None,
                        "opt_score": round(s_opt, 4),
                    }
                wrong_stops_rows.append((vid, e["start"], q, e["steps"], stop_cls))

            cw.writerow([
                vid, e["start"][0], e["start"][1], e["start"][2], oc,
                q[0], q[1], q[2], e["steps"], e["final_l1"], stop_cls,
                "" if best_sh < 0 else f"{best_sh:.3f}",
                "" if best_r < 0 else f"{best_r:.3f}",
            ])

        per_volume.append({
            "volume": vid,
            "session": man[vid]["acquired_date"],
            "half": h,
            "grid_size": int(man[vid]["grid_size"]),
            "step_dz_dac": float(man[vid]["step_dz_dac"]),
            "is_shell_ordered": is_shell_ordered,
            "n_pairs": n_pairs,
            "n_r05": n_r05,
            "n_r03": n_r03,
            "failed": st.failed,
            "outer_total_pairs": outer_total,
            "outer_n_r05": len(outer_r05),
            "outer_median_px_r05": round(float(np.median(outer_r05)), 3) if outer_r05 else None,
            "outer_p90_px_r05": round(float(np.quantile(outer_r05, 0.90)), 3) if outer_r05 else None,
            "outer_max_px_r05": round(float(np.max(outer_r05)), 3) if outer_r05 else None,
            "outer_share_ge12_r05": round(float(np.mean([x >= 12.0 for x in outer_r05])), 3) if outer_r05 else None,
            "outer_n_r03": len(outer_r03),
            "outer_median_px_r03": round(float(np.median(outer_r03)), 3) if outer_r03 else None,
            "inner_total_pairs": inner_total,
            "inner_n_r05": len(inner_r05),
            "inner_median_px_r05": round(float(np.median(inner_r05)), 3) if inner_r05 else None,
            "inner_n_r03": len(inner_r03),
            "inner_median_px_r03": round(float(np.median(inner_r03)), 3) if inner_r03 else None,
            "outer_inv_share": round(outer_inv_share, 4),
            "outer_inv_step": round(outer_inv_step, 4),
            "n6_false_peaks": n6_vol,
            "n26_false_peaks": n26_vol,
            "n_starts": len(eps),
            "cap50_success": n_succ,
            "cap50_wrong_stop": n_wrong,
            "cap50_left_area": n_oob,
            "cap50_fail_rate": round((len(eps) - n_succ) / len(eps), 6),
        })

    stop_csv_out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(stop_csv_out, "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(csv_buf.getvalue())

    # Claims 1, 2, 3 statistical tests on the 27 shell-ordered volumes (vol_14..40)
    shell_vols = [v for v in per_volume if v["is_shell_ordered"]]
    assert len(shell_vols) == 27, f"expected 27 shell-ordered volumes, got {len(shell_vols)}"

    # Claim 2 (K2): outer-shell inversion share vs cap-50 failure rate
    c2_x = [v["outer_inv_share"] for v in shell_vols]
    c2_y = [v["cap50_fail_rate"] for v in shell_vols]
    c2_pos = [v["volume"] in TRAP_POINTS for v in shell_vols]
    c2_rho = fa.spearman(c2_x, c2_y)
    c2_ci = fa.rho_interval(c2_x, c2_y, n_boot=10000, seed=0)
    c2_auc = fa.auc(c2_x, c2_pos)
    c2_pass = bool(c2_rho is not None and c2_rho >= 0.60 and c2_auc >= 0.90)

    # Claim 3 (Open): median reliable (r >= 0.5) outer-shell boundary shift from full seam map
    c3_meas = [v for v in shell_vols if v["outer_median_px_r05"] is not None]
    c3_x = [v["outer_median_px_r05"] for v in c3_meas]
    c3_y = [v["cap50_fail_rate"] for v in c3_meas]
    c3_pos = [v["volume"] in TRAP_POINTS for v in c3_meas]
    c3_rho = fa.spearman(c3_x, c3_y) if len(c3_meas) >= 3 else None
    c3_ci = fa.rho_interval(c3_x, c3_y, n_boot=10000, seed=0) if c3_rho is not None else None
    c3_auc = fa.auc(c3_x, c3_pos) if any(c3_pos) and not all(c3_pos) else None
    c3_pass = bool(c3_rho is not None and c3_auc is not None and c3_rho >= 0.60 and c3_auc >= 0.90)

    # Sensitivity for Claim 3 at r >= 0.3
    c3_r03_meas = [v for v in shell_vols if v["outer_median_px_r03"] is not None]
    c3_r03_x = [v["outer_median_px_r03"] for v in c3_r03_meas]
    c3_r03_y = [v["cap50_fail_rate"] for v in c3_r03_meas]
    c3_r03_pos = [v["volume"] in TRAP_POINTS for v in c3_r03_meas]
    c3_r03_rho = fa.spearman(c3_r03_x, c3_r03_y) if len(c3_r03_meas) >= 3 else None
    c3_r03_ci = fa.rho_interval(c3_r03_x, c3_r03_y, n_boot=10000, seed=0) if c3_r03_rho is not None else None
    c3_r03_auc = fa.auc(c3_r03_x, c3_r03_pos) if any(c3_r03_pos) and not all(c3_r03_pos) else None

    main3_count = sum(stop_point_counter[(v, p)] for v, p in TRAP_POINTS.items())
    total_wrong = sum(stop_point_counter.values())

    top_stops = []
    for (vid, q), cnt in stop_point_counter.most_common():
        row = dict(stop_point_meta[(vid, q)])
        row["count"] = int(cnt)
        top_stops.append(row)

    b2_gate_out = {}
    for tau, g in b2_gate.items():
        succ_rate = g["succ_fired"] / g["succ_total"] if g["succ_total"] else 0.0
        b2_gate_out[str(tau)] = {
            "tau_px": tau,
            "trap_fired": g["trap_fired"],
            "trap_total": g["trap_total"],
            "trap_fired_r03_05": g["trap_fired_r03_05"],
            "succ_fired": g["succ_fired"],
            "succ_total": g["succ_total"],
            "succ_fire_rate": round(succ_rate, 6),
            "succ_fired_r03_05": g["succ_fired_r03_05"],
            "wrong_other_fired": g["wrong_other_fired"],
            "wrong_other_total": g["wrong_other_total"],
            "margin_pairs_computed": g["margin_pairs_computed"],
            "margin_pairs_failed": g["margin_pairs_failed"],
            "pass_go_nogo": bool(g["trap_fired"] == g["trap_total"] and succ_rate <= 0.05),
            "top_vol_succ_fired": g["by_vol_succ_fired"].most_common(10),
        }

    return {
        "label": "post-hoc; uses the optimum and the recording order",
        "headline_cap50_spec": HEADLINE_CAP50_SPEC,
        "seam_map": {
            "total_lattice_pairs": tot_pairs,
            "reliable_r05": tot_r05,
            "dropped_r_lt_05": tot_pairs - tot_r05,
            "usable_r03": tot_r03,
            "dropped_r_lt_03": tot_pairs - tot_r03,
            "failed_nonfinite": tot_failed,
            "shell_ordered_volumes": [v["volume"] for v in shell_vols],
            "raster_volumes": [v["volume"] for v in per_volume if not v["is_shell_ordered"]],
        },
        "per_volume": per_volume,
        "traps_and_optima": {
            "traps": traps_detail,
            "ref_optima": optima_detail,
            "all_40_optima_r03_n": len(all_optima_shifts),
            "all_40_optima_max_shift_px": round(max(x[2] for x in all_optima_shifts), 3),
            "all_40_optima_median_shift_px": round(float(np.median([x[2] for x in all_optima_shifts])), 3),
        },
        "e10_false_peaks": {
            "non_optimum_6nb_peaks": e10_6nb_total,
            "non_optimum_26nb_peaks": e10_26nb_total,
            "axis_only_peaks": e10_6nb_total - e10_26nb_total,
        },
        "failure_classification": {
            "total_wrong_stops": total_wrong,
            "main_3_traps_count": main3_count,
            "main_3_traps_share": round(main3_count / total_wrong, 4),
            "by_class": dict(class_counts),
            "other_breakdown": dict(other_breakdown),
            "unique_wrong_stop_points": len(top_stops),
            "stop_points": top_stops,
        },
        "b2_go_nogo_gate": b2_gate_out,
        "claims": {
            "claim1_traps_sit_on_seams": {
                "pass": bool(main3_count == 395 and class_counts["seam_trap"] >= 395),
                "main_3_traps": main3_count,
                "total_seam_traps": int(class_counts["seam_trap"]),
                "total_wrong_stops": total_wrong,
                "trap_shifts_px": {
                    vid: next(n["shift_px"] for n in traps_detail[vid]["neighbors"]
                              if n.get("in_lattice") and tuple(n["coord"]) == TRAP_INNER[vid])
                    for vid in ("vol_21", "vol_16", "vol_24")
                },
                "trap_dt_frames": {
                    vid: next(n["dt"] for n in traps_detail[vid]["neighbors"]
                              if n.get("in_lattice") and tuple(n["coord"]) == TRAP_INNER[vid])
                    for vid in ("vol_21", "vol_16", "vol_24")
                },
            },
            "claim2_outer_inversion_predicts_failures": {
                "n_volumes": len(shell_vols),
                "spearman_rho": round(c2_rho, 4) if c2_rho is not None else None,
                "spearman_ci95": [round(c2_ci[0], 4), round(c2_ci[1], 4)] if c2_ci else None,
                "auc_trap3_vs_24": round(c2_auc, 4),
                "bar_rho": 0.60,
                "bar_auc": 0.90,
                "pass": c2_pass,
            },
            "claim3_seam_shift_predicts_failures": {
                "statistic": "median reliable (r>=0.5) outer-shell boundary shift from full seam map",
                "n_shell_volumes": len(shell_vols),
                "n_measurable_r05": len(c3_meas),
                "unmeasurable_r05_volumes": [v["volume"] for v in shell_vols if v["outer_median_px_r05"] is None],
                "spearman_rho": round(c3_rho, 4) if c3_rho is not None else None,
                "spearman_ci95": [round(c3_ci[0], 4), round(c3_ci[1], 4)] if c3_ci else None,
                "auc_trap3_vs_other_measurable": round(c3_auc, 4) if c3_auc is not None else None,
                "bar_rho": 0.60,
                "bar_auc": 0.90,
                "pass": c3_pass,
                "sensitivity_r03": {
                    "n_measurable_r03": len(c3_r03_meas),
                    "unmeasurable_r03_volumes": [v["volume"] for v in shell_vols if v["outer_median_px_r03"] is None],
                    "spearman_rho": round(c3_r03_rho, 4) if c3_r03_rho is not None else None,
                    "spearman_ci95": [round(c3_r03_ci[0], 4), round(c3_r03_ci[1], 4)] if c3_r03_ci else None,
                    "auc_trap3_vs_other_measurable": round(c3_r03_auc, 4) if c3_r03_auc is not None else None,
                },
                "conclusion": (
                    "the traps sit on seams; seams are common; the cause is not shown"
                    if not c3_pass
                    else "outer-shell seam shift clears both rho>=0.60 and AUC>=0.90"
                ),
            },
        },
        "k3_opposite_face_asymmetry": k3_table,
        "sharpness_regret_cap50": {
            "stopped_episodes": len(regret_all),
            "left_area_excluded": left_area_count,
            "all_stops_mean": round(float(np.mean(regret_all)), 5),
            "all_stops_median": round(float(np.median(regret_all)), 5),
            "all_stops_p95": round(float(np.quantile(regret_all, 0.95)), 5),
            "all_stops_p99": round(float(np.quantile(regret_all, 0.99)), 5),
            "wrong_stops_n": len(regret_wrong),
            "wrong_stops_mean": round(float(np.mean(regret_wrong)), 4),
            "wrong_stops_median": round(float(np.median(regret_wrong)), 4),
            "traps_395_mean": round(float(np.mean(regret_traps)), 4),
            "traps_395_median": round(float(np.median(regret_traps)), 4),
            "by_hard_volume": {
                v: {
                    "n": len(vals),
                    "mean": round(float(np.mean(vals)), 4),
                    "median": round(float(np.median(vals)), 4),
                    "p95": round(float(np.quantile(vals, 0.95)), 4),
                }
                for v, vals in regret_by_hard.items()
            },
        },
    }


# --------------------------------------------------------------------------- #
# 3. Drift-aware reporting: exact success by start shell (0-3 vs outer)
# --------------------------------------------------------------------------- #

def drift_aware_shells(data_root: Path) -> dict:
    """Exact success on starts in shells 0-3 vs outer shells (4-5) for the bounded-jump LOSO picks
    at caps 50, 25, 15 (cap 50 equals the unified headline in all 7 folds)."""
    man = fs.load_manifest(data_root)
    cands = fa.A1_POOL
    out = {}
    for cap in ex.CAPS:
        ch = fa.loso_choice(cap, cands)
        by_shell = defaultdict(lambda: [0, 0])  # shell -> [succ, n]
        shells_0_3 = [0, 0]
        shells_outer = [0, 0]
        raster_0_3 = [0, 0]
        shell_ord_0_3 = [0, 0]
        shell_ord_outer = [0, 0]
        total = [0, 0]
        for vi, vid in enumerate(ex.VIDS):
            spec = ch[man[vid]["acquired_date"]]
            rows, vol = fa._rows(spec, cap)
            r = rows[vol == vi]
            is_raster = int(vid[4:]) <= 13
            for row in r:
                s = max(abs(int(row[0])), abs(int(row[1])), abs(int(row[2])))
                ok = int(row[3] == 0)
                total[0] += ok
                total[1] += 1
                by_shell[s][0] += ok
                by_shell[s][1] += 1
                if s <= 3:
                    shells_0_3[0] += ok
                    shells_0_3[1] += 1
                    if is_raster:
                        raster_0_3[0] += ok
                        raster_0_3[1] += 1
                    else:
                        shell_ord_0_3[0] += ok
                        shell_ord_0_3[1] += 1
                else:
                    shells_outer[0] += ok
                    shells_outer[1] += 1
                    shell_ord_outer[0] += ok
                    shell_ord_outer[1] += 1
        out[str(cap)] = {
            "controller": "979b1fe bounded-jump LOSO (= unified headline at cap 50)",
            "all_starts": {"success": total[0], "n": total[1], "exact": round(total[0] / total[1], 4)},
            "shells_0_to_3": {"success": shells_0_3[0], "n": shells_0_3[1], "exact": round(shells_0_3[0] / shells_0_3[1], 4)},
            "shells_4_to_5": {"success": shells_outer[0], "n": shells_outer[1], "exact": round(shells_outer[0] / shells_outer[1], 4)},
            "raster_shells_0_to_3": {"success": raster_0_3[0], "n": raster_0_3[1], "exact": round(raster_0_3[0] / raster_0_3[1], 4)},
            "shell_ordered_shells_0_to_3": {"success": shell_ord_0_3[0], "n": shell_ord_0_3[1], "exact": round(shell_ord_0_3[0] / shell_ord_0_3[1], 4)},
            "shell_ordered_shells_4_to_5": {"success": shell_ord_outer[0], "n": shell_ord_outer[1], "exact": round(shell_ord_outer[0] / shell_ord_outer[1], 4)},
            "by_shell": {
                str(s): {"success": v[0], "n": v[1], "exact": round(v[0] / v[1], 4)}
                for s, v in sorted(by_shell.items())
            },
        }
    return out


# --------------------------------------------------------------------------- #
# 4. Clock Audit of EVERY learned component (cnn_pm2 + Idea C pair network)
# --------------------------------------------------------------------------- #

def _idea_c_all_pm2_preds(repo_root: Path, data_root: Path) -> dict[tuple[str, tuple[int, int, int]], tuple[float, float, float]]:
    """Compute held-out Idea C 3-frame (p-2z, p, p+2z) jump predictions on all 25,346 lattice starts
    using the cached FP16-rebuilt embeddings and pair heads in $SEMFG_REPO/w4/ideac/."""
    import eval_gpu_sota as eg

    ideac_dir = repo_root / "w4" / "ideac"
    man = fs.load_manifest(data_root)
    tabs = ex.tables()
    heads = {}
    preds: dict[tuple[str, tuple[int, int, int]], tuple[float, float, float]] = {}

    for vid in ex.VIDS:
        sess = man[vid]["acquired_date"]
        if sess not in heads:
            heads[sess] = eg.NumpyPairHead(ideac_dir / f"pair_head_{sess}.npz")
        head = heads[sess]
        tab = tabs[vid]
        emb_d = np.load(ideac_dir / "emb_cache" / f"{vid}.npz")
        emb_offs = [tuple(int(v) for v in o) for o in emb_d["offsets"]]
        emb_map = {o: i for i, o in enumerate(emb_offs)}
        perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
        emb_arr = emb_d["emb"][perm].astype(np.float32)
        stat_arr = emb_d["stats"][perm].astype(np.float32)

        starts = tab.lattice_starts()
        # Batch all 3 pairs per start: (-2, 0), (-2, +2), (0, +2)
        n = len(starts)
        i_m = np.array([tab.index[(p[0] - 2, p[1], p[2])] for p in starts], dtype=np.int64)
        i_0 = np.array([tab.index[p] for p in starts], dtype=np.int64)
        i_p = np.array([tab.index[(p[0] + 2, p[1], p[2])] for p in starts], dtype=np.int64)

        prec = np.zeros((n, 3), dtype=np.float64)
        info = np.zeros((n, 3), dtype=np.float64)
        for ia, ib, da, db in ((i_m, i_0, -2.0, 0.0), (i_m, i_p, -2.0, 2.0), (i_0, i_p, 0.0, 2.0)):
            dp = np.zeros((n, 3), dtype=np.float32)
            dp[:, 0] = db - da
            mu_mid, var_mid = head.predict_pairs_sym8(
                emb_arr[ia], emb_arr[ib], stat_arr[ia], stat_arr[ib], dp
            )
            mid_rel = np.zeros((n, 3), dtype=np.float64)
            mid_rel[:, 0] = 0.5 * (da + db)
            opt_rel = mid_rel + mu_mid.astype(np.float64)
            w = 1.0 / (var_mid.astype(np.float64) + 0.05)
            prec += w
            info += w * opt_rel
        est = info / prec
        for k, p in enumerate(starts):
            preds[(vid, p)] = (float(est[k, 0]), float(est[k, 1]), float(est[k, 2]))
    return preds


def _eval_jump_dict(preds: dict[tuple[str, tuple[int, int, int]], tuple[float, float, float]], tabs: dict) -> dict:
    """Stratify jump error by exact start L1 distance (0..9) and start shell (1..3),
    comparing raster (vol_01..13) vs shell-ordered (vol_14..40) at matched distance."""
    def _metrics(items):
        if not items:
            return None
        res_l1 = [x[0] for x in items]
        cont_l1 = [x[1] for x in items]
        return {
            "n": len(items),
            "mean_residual_l1": round(float(np.mean(res_l1)), 3),
            "mean_cont_l1": round(float(np.mean(cont_l1)), 3),
            "exact_landing": round(float(np.mean([e == 0 for e in res_l1])), 4),
            "miss_gt2": round(float(np.mean([e > 2 for e in res_l1])), 4),
        }

    by_d0 = {"raster": defaultdict(list), "shell": defaultdict(list)}
    by_shell = {"raster": defaultdict(list), "shell": defaultdict(list)}
    by_shell_int = {"raster": defaultdict(list), "shell": defaultdict(list)}

    for vid in ex.VIDS:
        grp = "raster" if int(vid[4:]) <= 13 else "shell"
        hz = tabs[vid].half[0]
        for p in tabs[vid].lattice_starts():
            pr = preds[(vid, p)]
            j = [int(np.clip(round(float(v)), -ex.JUMP_CLIP, ex.JUMP_CLIP)) for v in pr]
            res_l1 = abs(p[0] + j[0]) + abs(p[1] + j[1]) + abs(p[2] + j[2])
            cont_l1 = abs(p[0] + pr[0]) + abs(p[1] + pr[1]) + abs(p[2] + pr[2])
            d0 = abs(p[0]) + abs(p[1]) + abs(p[2])
            sh = shell_of(p)
            by_d0[grp][d0].append((res_l1, cont_l1))
            by_shell[grp][sh].append((res_l1, cont_l1))
            if abs(p[0]) <= hz - 2:
                by_shell_int[grp][sh].append((res_l1, cont_l1))

    # Matched L1 distance 1..9 (raster max L1 is 9)
    d0_table = []
    matched_r, matched_s = [], []
    for d0 in range(0, 10):
        mr = _metrics(by_d0["raster"][d0])
        ms = _metrics(by_d0["shell"][d0])
        d0_table.append({"d0": d0, "raster": mr, "shell": ms})
        if d0 >= 1 and mr and ms:
            matched_r.append(mr["mean_residual_l1"])
            matched_s.append(ms["mean_residual_l1"])

    shell_table = []
    for sh in (0, 1, 2, 3, 4, 5):
        shell_table.append({
            "shell": sh,
            "raster": _metrics(by_shell["raster"][sh]),
            "shell_ordered": _metrics(by_shell["shell"][sh]),
            "raster_interior": _metrics(by_shell_int["raster"][sh]),
            "shell_ordered_interior": _metrics(by_shell_int["shell"][sh]),
        })

    # Shell 1..3 pooled (matched shell support of 7x7x7 raster volumes)
    s13_r = [x for sh in (1, 2, 3) for x in by_shell["raster"][sh]]
    s13_s = [x for sh in (1, 2, 3) for x in by_shell["shell"][sh]]
    s13_ri = [x for sh in (1, 2, 3) for x in by_shell_int["raster"][sh]]
    s13_si = [x for sh in (1, 2, 3) for x in by_shell_int["shell"][sh]]

    return {
        "by_start_l1_0_to_9": d0_table,
        "equal_weight_d0_1_to_9_mean_res_l1": {
            "raster": round(float(np.mean(matched_r)), 3),
            "shell": round(float(np.mean(matched_s)), 3),
            "shell_minus_raster": round(float(np.mean(matched_s) - np.mean(matched_r)), 3),
        },
        "shells_1_to_3_pooled": {
            "raster": _metrics(s13_r),
            "shell_ordered": _metrics(s13_s),
            "raster_interior": _metrics(s13_ri),
            "shell_ordered_interior": _metrics(s13_si),
        },
        "by_shell": shell_table,
    }


def _clock_phase_reg_worker(task: tuple[str, str, str, list[tuple[int, int, int]]]) -> dict:
    """Run raw vs phase-registered 3-frame (p-2z, p, p+2z) inference for BOTH cnn_pm2 and Idea C
    on one volume's sampled starts."""
    vid, repo_s, data_s, starts = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "1"
    cv2.setNumThreads(1)
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)

    import onnxruntime as ort
    from cnn_jump import preprocess
    import eval_gpu_sota as eg
    import ideac_stopflag as isf
    from sem_fastgym import SEMSimulator

    repo = Path(repo_s)
    data = Path(data_s)
    man = fs.load_manifest(data)
    sess = man[vid]["acquired_date"]
    is_raster = int(vid[4:]) <= 13

    sim = SEMSimulator(data, volume_ids=[vid], max_steps=50, open_world_margin=fs.MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    cnn = ort.InferenceSession(str(repo / "runs" / "cnn" / f"cnn_pm2_{sess}.onnx"), so, providers=["CPUExecutionProvider"])
    enc = ort.InferenceSession(str(_THIS_DIR / "bundle_ideac" / f"idea_c_enc_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
    head = eg.NumpyPairHead(repo / "w4" / "ideac" / f"pair_head_{sess}.npz")

    # Pre-load Idea C cached raw embeddings for fast lookup when a frame isn't warped
    emb_d = np.load(repo / "w4" / "ideac" / "emb_cache" / f"{vid}.npz")
    emb_map = {tuple(int(v) for v in o): i for i, o in enumerate(emb_d["offsets"])}
    emb_raw_all = emb_d["emb"].astype(np.float32)
    stat_raw_all = emb_d["stats"].astype(np.float32)

    top = (388 - CROP) // 2

    def _encode_ideac_frame(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = img_u8[top:top + CROP, top:top + CROP][None, None].astype(np.float32)
        st_ = isf._stats(raw)[0]
        mu = raw.mean(axis=(2, 3), keepdims=True)
        sd = raw.std(axis=(2, 3), keepdims=True)
        x0 = ((raw - mu) / (sd + 1.0)).astype(np.float32)
        e4 = np.empty((4, 128), dtype=np.float32)
        for k in range(4):
            xk = np.ascontiguousarray(np.rot90(x0, k, axes=(2, 3))) if k else x0
            e4[k] = enc.run(None, {"frame": xk})[0][0]
        return e4, st_

    def _ideac_predict_3(e_m, s_m, e_0, s_0, e_p, s_p) -> tuple[float, float, float]:
        prec = np.zeros(3, dtype=np.float64)
        info = np.zeros(3, dtype=np.float64)
        for ea, sa, eb, sb, da, db in (
            (e_m, s_m, e_0, s_0, -2.0, 0.0),
            (e_m, s_m, e_p, s_p, -2.0, 2.0),
            (e_0, s_0, e_p, s_p, 0.0, 2.0),
        ):
            dp = np.array([[db - da, 0.0, 0.0]], dtype=np.float32)
            mu_mid, var_mid = head.predict_pairs_sym8(
                ea[None], eb[None], sa[None], sb[None], dp
            )
            opt_rel = np.array([0.5 * (da + db), 0.0, 0.0], dtype=np.float64) + mu_mid[0].astype(np.float64)
            w = 1.0 / (var_mid[0].astype(np.float64) + 0.05)
            prec += w
            info += w * opt_rel
        est = info / prec
        return float(est[0]), float(est[1]), float(est[2])

    def _warp_int(img_u8: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, int, int]:
        """Exact integer-pixel translation (zero bilinear interpolation blur!).

        Sub-pixel bilinear warping attenuates high-frequency gradient/Laplacian energy
        (e.g. -0.78 in log-Laplacian for a 0.4 px shift), mimicking defocus blur.
        Integer-pixel shifting preserves raw pixel values identically inside the 320x320
        center crop for shifts up to +/-34 px (since frames are 388x388).
        """
        ix, iy = int(round(dx)), int(round(dy))
        if ix == 0 and iy == 0:
            return img_u8, 0, 0
        h, w = img_u8.shape
        M = np.array([[1.0, 0.0, float(ix)], [0.0, 1.0, float(iy)]], dtype=np.float32)
        return cv2.warpAffine(img_u8, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101), ix, iy

    # Batch CNN calls on triplets where at least one frame was shifted by >= 1 integer pixel
    raw_xs, reg_xs, reg_indices = [], [], []
    per_start_meta = []

    for idx, p in enumerate(starts):
        pm = (p[0] - 2, p[1], p[2])
        pp = (p[0] + 2, p[1], p[2])
        im_m = sim._render_at(pm)
        im_0 = sim._render_at(p)
        im_p = sim._render_at(pp)

        bp_0 = sc.bandpass(im_0)
        sm, rm, dxm, dym, okm = sc.phase_shift_bandpassed(sc.bandpass(im_m), bp_0)
        sp, rp, dxp, dyp, okp = sc.phase_shift_bandpassed(sc.bandpass(im_p), bp_0)

        reg_m = bool(okm and rm >= 0.3)
        reg_p = bool(okp and rp >= 0.3)
        if reg_m:
            im_m_reg, ixm, iym = _warp_int(im_m, dxm, dym)
            moved_m = (ixm != 0 or iym != 0)
        else:
            im_m_reg, moved_m = im_m, False
        if reg_p:
            im_p_reg, ixp, iyp = _warp_int(im_p, dxp, dyp)
            moved_p = (ixp != 0 or iyp != 0)
        else:
            im_p_reg, moved_p = im_p, False

        # Idea C raw from emb_cache
        em_raw, sm_raw = emb_raw_all[emb_map[pm]], stat_raw_all[emb_map[pm]]
        e0_raw, s0_raw = emb_raw_all[emb_map[p]], stat_raw_all[emb_map[p]]
        ep_raw, sp_raw = emb_raw_all[emb_map[pp]], stat_raw_all[emb_map[pp]]
        ic_raw = _ideac_predict_3(em_raw, sm_raw, e0_raw, s0_raw, ep_raw, sp_raw)

        if moved_m or moved_p:
            em_reg, sm_reg = _encode_ideac_frame(im_m_reg) if moved_m else (em_raw, sm_raw)
            ep_reg, sp_reg = _encode_ideac_frame(im_p_reg) if moved_p else (ep_raw, sp_raw)
            ic_reg = _ideac_predict_3(em_reg, sm_reg, e0_raw, s0_raw, ep_reg, sp_reg)
            raw_xs.append(preprocess([im_m, im_0, im_p]))
            reg_xs.append(preprocess([im_m_reg, im_0, im_p_reg]))
            reg_indices.append(idx)
        else:
            ic_reg = ic_raw

        max_sh = max([v for ok, v in ((reg_m, sm), (reg_p, sp)) if ok], default=-1.0)
        crosses_shell = (shell_of(pm) != shell_of(p)) or (shell_of(pp) != shell_of(p))
        per_start_meta.append({
            "vid": vid,
            "is_raster": is_raster,
            "p": p,
            "shell": shell_of(p),
            "crosses_shell": crosses_shell,
            "n_reg_frames": int(reg_m) + int(reg_p),
            "max_reg_shift": max_sh,
            "ic_raw": ic_raw,
            "ic_reg": ic_reg,
            "cnn_raw": None,
            "cnn_reg": None,
        })

    # Run CNN in batches of 32 for all triplets where >= 1 frame registered
    if raw_xs:
        X_raw = np.stack(raw_xs)
        X_reg = np.stack(reg_xs)
        out_raw = []
        out_reg = []
        for b0 in range(0, len(X_raw), 32):
            out_raw.append(cnn.run(None, {"x": X_raw[b0:b0 + 32]})[0])
            out_reg.append(cnn.run(None, {"x": X_reg[b0:b0 + 32]})[0])
        Y_raw = np.concatenate(out_raw, axis=0)
        Y_reg = np.concatenate(out_reg, axis=0)
        for k, idx in enumerate(reg_indices):
            per_start_meta[idx]["cnn_raw"] = tuple(float(v) for v in Y_raw[k])
            per_start_meta[idx]["cnn_reg"] = tuple(float(v) for v in Y_reg[k])

    return {"vid": vid, "rows": per_start_meta}


def _paired_boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_clock_audit(repo_root: Path, data_root: Path, workers: int) -> dict:
    from sem_fastgym.benchmark import _sample_starts

    tabs = ex.tables()
    # Part A: matched start distance across all 25,346 starts
    cnn_preds: dict[tuple[str, tuple[int, int, int]], tuple[float, float, float]] = {}
    with (repo_root / "runs" / "pred_cnn_pm2.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cnn_preds[(r["volume_id"], (int(r["z"]), int(r["x"]), int(r["y"])))] = (
                float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"])
            )
    ideac_preds = _idea_c_all_pm2_preds(repo_root, data_root)

    part_a = {
        "cnn_pm2": _eval_jump_dict(cnn_preds, tabs),
        "ideac_pm2": _eval_jump_dict(ideac_preds, tabs),
    }

    # Part B: phase-registering the 3 input frames on Day-0 seed-0 subset (64 starts/vol = 2,560 starts)
    tasks = []
    for vid in ex.VIDS:
        starts = _sample_starts(tabs[vid].lattice_starts(), 64, np.random.default_rng(0))
        tasks.append((vid, str(repo_root), str(data_root), [tuple(int(v) for v in s) for s in starts]))

    t0 = time.time()
    all_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_clock_phase_reg_worker, tasks):
            all_rows.extend(res["rows"])
    dt_b = time.time() - t0

    # Fill cnn_raw == cnn_reg from pred_cnn_pm2.csv for unregistered (0-frame) triplets
    for r in all_rows:
        if r["cnn_raw"] is None:
            pr = cnn_preds[(r["vid"], r["p"])]
            r["cnn_raw"] = pr
            r["cnn_reg"] = pr

    def _err(p, pr):
        j = [int(np.clip(round(float(v)), -ex.JUMP_CLIP, ex.JUMP_CLIP)) for v in pr]
        res_l1 = abs(p[0] + j[0]) + abs(p[1] + j[1]) + abs(p[2] + j[2])
        cont_l1 = abs(p[0] + pr[0]) + abs(p[1] + pr[1]) + abs(p[2] + pr[2])
        return res_l1, cont_l1

    def _summarize_subset(rows: list[dict], model_key: str) -> dict:
        if not rows:
            return {"n": 0}
        rk, gk = f"{model_key}_raw", f"{model_key}_reg"
        raw_res, reg_res, raw_cont, reg_cont = [], [], [], []
        for r in rows:
            rr, rc = _err(r["p"], r[rk])
            gr, gc = _err(r["p"], r[gk])
            raw_res.append(rr)
            reg_res.append(gr)
            raw_cont.append(rc)
            reg_cont.append(gc)
        d_res = [g - a for a, g in zip(raw_res, reg_res)]
        d_cont = [g - a for a, g in zip(raw_cont, reg_cont)]
        ci_res = _paired_boot_ci(d_res)
        ci_cont = _paired_boot_ci(d_cont)
        return {
            "n": len(rows),
            "raw_res_l1": round(float(np.mean(raw_res)), 3),
            "reg_res_l1": round(float(np.mean(reg_res)), 3),
            "delta_res_l1": round(float(np.mean(d_res)), 4),
            "delta_res_l1_ci95": [round(ci_res[0], 4), round(ci_res[1], 4)],
            "raw_cont_l1": round(float(np.mean(raw_cont)), 3),
            "reg_cont_l1": round(float(np.mean(reg_cont)), 3),
            "delta_cont_l1": round(float(np.mean(d_cont)), 4),
            "delta_cont_l1_ci95": [round(ci_cont[0], 4), round(ci_cont[1], 4)],
            "raw_miss_gt2": round(float(np.mean([e > 2 for e in raw_res])), 4),
            "reg_miss_gt2": round(float(np.mean([e > 2 for e in reg_res])), 4),
        }

    reg_rows = [r for r in all_rows if r["n_reg_frames"] > 0]
    subsets = {
        "all_seed0_2560": all_rows,
        "registered_any_r03": reg_rows,
        "raster_registered": [r for r in reg_rows if r["is_raster"]],
        "shell_registered": [r for r in reg_rows if not r["is_raster"]],
        "shift_lt_3px": [r for r in reg_rows if r["max_reg_shift"] < 3.0],
        "shift_3_to_10px": [r for r in reg_rows if 3.0 <= r["max_reg_shift"] < 10.0],
        "shift_ge_10px": [r for r in reg_rows if r["max_reg_shift"] >= 10.0],
        "shift_ge_15px": [r for r in reg_rows if r["max_reg_shift"] >= 15.0],
        "shell_crossing_registered": [r for r in reg_rows if (not r["is_raster"]) and r["crosses_shell"]],
        "same_shell_registered": [r for r in reg_rows if (not r["is_raster"]) and (not r["crosses_shell"])],
    }

    part_b = {
        "sample": "Day-0 seed-0 subset (64 starts per volume x 40 volumes = 2,560 starts)",
        "warp_mode": "integer-pixel translation (round(dx), round(dy), INTER_NEAREST) to avoid bilinear interpolation blur",
        "wall_sec": round(dt_b, 1),
        "n_total_triplets": len(all_rows),
        "n_with_0_reg_frames": sum(r["n_reg_frames"] == 0 for r in all_rows),
        "n_with_1_reg_frame": sum(r["n_reg_frames"] == 1 for r in all_rows),
        "n_with_2_reg_frames": sum(r["n_reg_frames"] == 2 for r in all_rows),
        "cnn_pm2": {k: _summarize_subset(v, "cnn") for k, v in subsets.items()},
        "ideac_pm2": {k: _summarize_subset(v, "ic") for k, v in subsets.items()},
    }

    return {"part_a_matched_distance_all_25346": part_a, "part_b_phase_registered_intervention": part_b}


# --------------------------------------------------------------------------- #
# 5. Unmodified 3-row micrograph figure
# --------------------------------------------------------------------------- #

def make_traps_figure(data_root: Path, forensics: dict, fig_out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sem_fastgym.oob_synth import GridImages

    fig_out.parent.mkdir(parents=True, exist_ok=True)
    stop_counts = {
        (r["volume"], tuple(r["coord"])): r["count"]
        for r in forensics["failure_classification"]["stop_points"]
    }

    fig, axes = plt.subplots(3, 3, figsize=(11.5, 11.8), dpi=180)
    fig.suptitle(
        "Challenge 3.25 Cap-50 Seam Traps: Unmodified 8-bit Micrographs (vmin=0, vmax=255)\n"
        "395 of 420 cap-50 wrong stops end at these 3 outer-shell points (post-hoc; uses optimum & recording order)",
        fontsize=11,
        fontweight="bold",
        y=0.985,
    )

    row_specs = [
        ("vol_21", TRAP_INNER["vol_21"], TRAP_POINTS["vol_21"]),
        ("vol_16", TRAP_INNER["vol_16"], TRAP_POINTS["vol_16"]),
        ("vol_24", TRAP_INNER["vol_24"], TRAP_POINTS["vol_24"]),
    ]

    for row_i, (vid, inner_c, trap_c) in enumerate(row_specs):
        gi = GridImages(data_root, vid)
        td = forensics["traps_and_optima"]["traps"][vid]
        od = forensics["traps_and_optima"]["ref_optima"][vid]
        inner_nb = next(n for n in td["neighbors"] if n.get("in_lattice") and tuple(n["coord"]) == inner_c)
        cnt = stop_counts.get((vid, trap_c), 0)

        panels = [
            (
                gi.image((0, 0, 0)),
                f"{vid} OPTIMUM (0, 0, 0)\nframe t={od['t']} | lmin_ms={od['score']:.3f}",
            ),
            (
                gi.image(inner_c),
                f"{vid} INNER NEIGHBOUR {inner_c}\nframe t={td['inner_t']} | lmin_ms={td['inner_score']:.3f}",
            ),
            (
                gi.image(trap_c),
                f"{vid} TRAP {trap_c} ({cnt} wrong stops)\n"
                f"frame t={td['t']} (dt={inner_nb['dt']:+d}) | shift={inner_nb['shift_px']:.1f}px r={inner_nb['response']:.2f} | lmin_ms={td['score']:.3f}",
            ),
        ]
        for col_i, (img, title) in enumerate(panels):
            ax = axes[row_i, col_i]
            # Unmodified raw 8-bit pixels: exact [0, 255] grayscale, no contrast stretch, no overlay
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_title(title, fontsize=8.5, pad=4)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(fig_out, dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 6. Console report
# --------------------------------------------------------------------------- #

def print_summary(rep: dict) -> None:
    sm = rep["seam_map"]
    fc = rep["failure_classification"]
    cl = rep["claims"]
    print("\n=== B1 SEAM FORENSICS (post-hoc; uses optimum and recording order) ===")
    print(f"Total lattice neighbour pairs: {sm['total_lattice_pairs']:,} | "
          f"r>=0.5: {sm['reliable_r05']:,} (dropped {sm['dropped_r_lt_05']:,}) | "
          f"r>=0.3: {sm['usable_r03']:,} (dropped {sm['dropped_r_lt_03']:,}) | "
          f"failed(non-finite): {sm['failed_nonfinite']}")
    print(f"E10 lattice false peaks: 6-nb={rep['e10_false_peaks']['non_optimum_6nb_peaks']}, "
          f"26-nb={rep['e10_false_peaks']['non_optimum_26nb_peaks']}, "
          f"axis-only={rep['e10_false_peaks']['axis_only_peaks']}")

    print(f"\nCap-50 wrong stops ({fc['total_wrong_stops']} total; 3 main traps = {fc['main_3_traps_count']}):")
    print("  By class:", fc["by_class"], "| other breakdown:", fc["other_breakdown"])
    print("  Top 10 wrong-stop positions:")
    for r in fc["stop_points"][:10]:
        print(f"    {r['volume']} {tuple(r['coord'])} n={r['count']:3d} class={r['stop_class']:14s} "
              f"t={r['t']} max_shift={r['max_lat_shift_px']}px r={r['max_lat_resp']} dt={r['max_lat_dt']}")

    print("\nB2 Go/No-Go Gate (audit on cap-50 stops, acquired axis neighbours only, r>=0.3):")
    for tau, g in rep["b2_go_nogo_gate"].items():
        print(f"  tau={tau}px: traps={g['trap_fired']}/{g['trap_total']} (0.3<=r<0.5: {g['trap_fired_r03_05']}), "
              f"successes={g['succ_fired']}/{g['succ_total']} ({g['succ_fire_rate']*100:.2f}%, 0.3<=r<0.5: {g['succ_fired_r03_05']}), "
              f"margin_pairs={g['margin_pairs_computed']} (failed={g['margin_pairs_failed']}) -> "
              f"{'GO' if g['pass_go_nogo'] else 'NO-GO'}")

    print("\nB1 Claims 1-3:")
    c1 = cl["claim1_traps_sit_on_seams"]
    c2 = cl["claim2_outer_inversion_predicts_failures"]
    c3 = cl["claim3_seam_shift_predicts_failures"]
    print(f"  Claim 1 (traps sit on seams): {'PASS' if c1['pass'] else 'FAIL'} — "
          f"{c1['main_3_traps']}/{c1['total_wrong_stops']} at 3 main traps (total seam_trap={c1['total_seam_traps']}), "
          f"shifts={c1['trap_shifts_px']}, dt={c1['trap_dt_frames']}")
    print(f"  Claim 2 (outer-shell inversion predicts failures, 27 vols): {'PASS' if c2['pass'] else 'FAIL'} — "
          f"rho={c2['spearman_rho']:+.4f} (CI {c2['spearman_ci95']}), AUC={c2['auc_trap3_vs_24']:.4f} (bars: 0.60, 0.90)")
    print(f"  Claim 3 (outer-shell median shift r>=0.5 predicts failures, {c3['n_measurable_r05']}/27 measurable): "
          f"{'PASS' if c3['pass'] else 'FAIL'} — rho={c3['spearman_rho']} (CI {c3['spearman_ci95']}), "
          f"AUC={c3['auc_trap3_vs_other_measurable']} (bars: 0.60, 0.90)")
    print(f"    Sensitivity r>=0.3 ({c3['sensitivity_r03']['n_measurable_r03']}/27 measurable): "
          f"rho={c3['sensitivity_r03']['spearman_rho']} (CI {c3['sensitivity_r03']['spearman_ci95']}), "
          f"AUC={c3['sensitivity_r03']['auc_trap3_vs_other_measurable']}")
    print(f"    Conclusion: {c3['conclusion']}")

    ca = rep["clock_audit"]
    print("\n=== CLOCK AUDIT ===")
    for nm in ("cnn_pm2", "ideac_pm2"):
        a = ca["part_a_matched_distance_all_25346"][nm]
        eq = a["equal_weight_d0_1_to_9_mean_res_l1"]
        s13 = a["shells_1_to_3_pooled"]
        print(f"  Part A ({nm}, all 25,346 starts):")
        print(f"    Equal-weighted d0=1..9 mean res L1: raster={eq['raster']:.3f}, shell={eq['shell']:.3f} (diff={eq['shell_minus_raster']:+.3f})")
        print(f"    Shells 1-3 pooled res L1: raster={s13['raster']['mean_residual_l1']:.3f} (n={s13['raster']['n']}), "
              f"shell={s13['shell_ordered']['mean_residual_l1']:.3f} (n={s13['shell_ordered']['n']})")
        print(f"    Shells 1-3 interior res L1: raster={s13['raster_interior']['mean_residual_l1']:.3f} (n={s13['raster_interior']['n']}), "
              f"shell={s13['shell_ordered_interior']['mean_residual_l1']:.3f} (n={s13['shell_ordered_interior']['n']})")

    pb = ca["part_b_phase_registered_intervention"]
    print(f"\n  Part B (phase-registering 3 input frames, 2,560 seed-0 starts, {pb['wall_sec']:.1f}s):")
    print(f"    Registered frames per triplet: 0={pb['n_with_0_reg_frames']}, 1={pb['n_with_1_reg_frame']}, 2={pb['n_with_2_reg_frames']}")
    for nm in ("cnn_pm2", "ideac_pm2"):
        print(f"    Model {nm} (raw -> phase-registered, delta = reg - raw; + means worse after removing shift):")
        for k in ("all_seed0_2560", "registered_any_r03", "raster_registered", "shell_registered",
                  "shift_lt_3px", "shift_3_to_10px", "shift_ge_10px", "shift_ge_15px",
                  "shell_crossing_registered", "same_shell_registered"):
            s = pb[nm][k]
            if s["n"] == 0:
                continue
            print(f"      {k:26s} n={s['n']:4d} resL1: {s['raw_res_l1']:.3f}->{s['reg_res_l1']:.3f} "
                  f"({s['delta_res_l1']:+.4f}, CI {s['delta_res_l1_ci95']}) | "
                  f"contL1: {s['raw_cont_l1']:.3f}->{s['reg_cont_l1']:.3f} ({s['delta_cont_l1']:+.4f}, CI {s['delta_cont_l1_ci95']})")

    sr = rep["sharpness_regret_cap50"]
    print(f"\n=== DRIFT-AWARE REPORTING (next to official scores) ===")
    print(f"  Cap-50 sharpness regret ({sr['stopped_episodes']:,} stops; {sr['left_area_excluded']} left_area excluded): "
          f"all mean={sr['all_stops_mean']:.5f}, wrong(420) mean={sr['wrong_stops_mean']:.4f} median={sr['wrong_stops_median']:.4f}, "
          f"traps(395) mean={sr['traps_395_mean']:.4f} median={sr['traps_395_median']:.4f}")
    for cap in ("50", "25", "15"):
        ds = rep["drift_aware_shells"][cap]
        print(f"  Cap {cap} exact: all={ds['all_starts']['exact']:.4f} ({ds['all_starts']['success']}/{ds['all_starts']['n']}) | "
              f"shells 0-3={ds['shells_0_to_3']['exact']:.4f} ({ds['shells_0_to_3']['success']}/{ds['shells_0_to_3']['n']}) | "
              f"shells 4-5={ds['shells_4_to_5']['exact']:.4f} ({ds['shells_4_to_5']['success']}/{ds['shells_4_to_5']['n']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", type=Path, default=ex.REPO)
    ap.add_argument("--dataset-root", type=Path, default=ex.DATA)
    ap.add_argument("--seam-dir", type=Path, default=ex.REPO / "cache" / "seam_v1")
    ap.add_argument("--out", type=Path, default=_THIS_DIR / "logs" / "seam_forensics.json")
    ap.add_argument("--stop-csv", type=Path, default=_THIS_DIR / "logs" / "cap50_stop_positions.csv.gz")
    ap.add_argument("--fig-out", type=Path, default=_THIS_DIR / "figures" / "seam_traps_unmodified.png")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)

    t0 = time.time()
    print("[1/4] Tracing headline cap-50 episodes with stop positions...", flush=True)
    trace_by_vol = run_cap50_trace(HEADLINE_CAP50_SPEC, a.workers)

    print("[2/4] Analyzing 40-volume seam map, failures, Claims 1-3 & B2 gate...", flush=True)
    rep = analyze_seams_and_failures(a.repo_root, a.dataset_root, a.seam_dir, trace_by_vol, a.stop_csv)
    rep["drift_aware_shells"] = drift_aware_shells(a.dataset_root)

    print("[3/4] Running Clock Audit (cnn_pm2 + Idea C, matched distance + phase-registration)...", flush=True)
    rep["clock_audit"] = run_clock_audit(a.repo_root, a.dataset_root, a.workers)

    print("[4/4] Rendering unmodified 3-row seam-trap micrograph figure...", flush=True)
    make_traps_figure(a.dataset_root, rep, a.fig_out)

    rep["total_wall_sec"] = round(time.time() - t0, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print_summary(rep)
    print(f"\nWrote {a.out}, {a.stop_csv}, {a.fig_out} in {rep['total_wall_sec']:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
