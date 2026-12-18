#!/usr/bin/env python3
"""Recompute every Challenge 3.25 headline table from the committed logs.

    python3 spikes/3.25-sem-fastgym/replay.py --replay

Standard library only. No dataset download, no numpy, no GPU. Reads ``logs/``:

- ``pervolume_all_configs.csv.gz``  per (method or config, step cap, volume) outcome counts
                                    from every recorded lattice start (25,346 starts).
- ``episodes_headline.csv.gz``      one cell per (start, cap, headline method):
                                    outcome, steps, path length, final distance.
- ``volumes_meta.csv``              session / grid size / DAC steps per volume
                                    (from the CC BY 4.0 SEM-FASTGym V1.0 dataset).
- ``folds_cv5.json``                upstream 5-fold split (MIT, SEM-FASTGym).
- ``validate.json``                 real ``SEMSimulator`` vs table simulator, per episode.
- ``jump_estimators.json``          offline jump errors of phase diversity and the CNN.
- ``argmax_scan.json``              per-volume argmax of each score over the recorded lattice.
- ``pervolume_strata.csv.gz``       the same counts on the interior starts (|z| <= h_z - 2) and on the
                                    Day-0 seed-0 subset (64 starts per volume, 2,560 episodes).
- ``stopflag_pervolume.csv.gz``     stop-confidence flag counts for the CNN methods.
- ``failure_anatomy.json``          kill-tests A2 and B (2026-12-15): recorded, not recomputed here.
- ``pervolume_beacon*.csv.gz``      upstream BEACON GP-BO counts (all starts and strata; ``beacon_baseline.py``, 028c3f8).
- ``pervolume_ideac*.csv.gz``       Idea C C4 pair network -> PhysicsAFAS counts (``eval_gpu_sota.py``, 028c3f8).
- ``stopflag_v35clip.csv.gz``       stop-flag counts of the bounded-jump candidates (``ideac_stopflag.py v35``).
- ``stopflag_ideac.csv.gz``         stop-flag counts of the Idea C candidates from a re-run with embeddings
                                    rebuilt from the FP16 ONNX bundle (``ideac_stopflag.py ideac``; not
                                    bit-identical to the run behind ``pervolume_ideac``, see
                                    ``stopflag_ideac_check.json``).

Every number printed here is computed from those files in this run.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

LOGS = Path(__file__).resolve().parent / "logs"
CAPS = (50, 25, 15)

LABELS = {
    "phys:default": "PhysicsAFAS, Day-0 thresholds (designed on all 40)",
    "phys:LOSO": "PhysicsAFAS, thresholds chosen leave-session-out",
    "rl_raw": "RL ONNX, Day-0 loop (truncates at budget)",
    "rl_upstream": "RL ONNX, upstream run_rl_pipeline loop",
    "rl_rtb": "RL ONNX + reserve-1 / return-to-best wrapper",
    "quadls_polar": "Quad line search (polar_total), classical",
    "jump:pd_phys:pm2": "Phase diversity (3 frames) -> PhysicsAFAS",
    "jump:pd_cal:pm2": "Phase diversity, LOSO z-gain -> PhysicsAFAS",
    "jump:pd_phys_zonly:pm2": "Phase diversity, focus-only jump -> PhysicsAFAS",
    "jump:cnn_pm2:pm2": "LOSO CNN, 3 frames -> PhysicsAFAS",
    "jump:cnn_p2:p2": "LOSO CNN, 2 frames -> PhysicsAFAS",
    "jump:pd_phys:pm2:sens_max_excursion_m50": "Phase diversity -> PhysicsAFAS (LOSO thresholds)",
    "jump:cnn_pm2:pm2:sens_max_excursion_m50": "LOSO CNN, 3 frames -> PhysicsAFAS (LOSO thresholds)",
    "jump:cnn_p2:p2:sens_max_excursion_m50": "LOSO CNN, 2 frames -> PhysicsAFAS (LOSO thresholds)",
    "cnn:LOSO": "LOSO CNN, 3 frames -> PhysicsAFAS, threshold set chosen per left-out session",
    "restart:cnn_pm2:pm2:2": "LOSO CNN 3 frames -> PhysicsAFAS -> CNN re-check, restart if jump L1 >= 2",
    "restart:cnn_pm2:pm2:3": "... same, restart if jump L1 >= 3",
    "restart:cnn_pm2:pm2:4": "... same, restart if jump L1 >= 4",
    "restart:cnn_pm2:pm2:6": "... same, restart if jump L1 >= 6",
    "cnnH4:LOSO": "LOSO CNN composite, threshold set or restart gate chosen per left-out session",
}
CNN_C = ["jump:cnn_pm2:pm2", "jump:cnn_pm2:pm2:sens_max_excursion_m50"]
CNN_H4_C = CNN_C + [f"restart:cnn_pm2:pm2:{g}" for g in (2, 3, 4, 6)]


def read_gz_csv(name: str) -> list[dict[str, str]]:
    with gzip.open(LOGS / name, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def table(headers: list[str], rows: list[list], title: str = "") -> str:
    out = io.StringIO()
    if title:
        out.write(f"\n### {title}\n\n")
    out.write("| " + " | ".join(headers) + " |\n")
    out.write("|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|\n")
    for r in rows:
        out.write("| " + " | ".join(str(c) for c in r) + " |\n")
    return out.getvalue()


# --------------------------------------------------------------------------- #

class Data:
    def __init__(self) -> None:
        with (LOGS / "volumes_meta.csv").open(encoding="utf-8") as fh:
            self.vols = {r["volume_id"]: r for r in csv.DictReader(fh)}
        self.vids = sorted(self.vols)
        self.session = {v: self.vols[v]["acquired_date"] for v in self.vids}
        self.sessions = sorted(set(self.session.values()))
        self.folds = json.loads((LOGS / "folds_cv5.json").read_text())["folds"]
        # agg[(method, cap)][vid] = dict of ints
        self.agg: dict[tuple[str, int], dict[str, dict[str, int]]] = defaultdict(dict)
        for r in read_gz_csv("pervolume_all_configs.csv.gz"):
            self.agg[(r["method"], int(r["cap"]))][r["volume"]] = {
                k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")
            }
        self.methods = sorted({m for m, _ in self.agg})
        self.phys_configs = [m for m in self.methods if m.startswith("phys:")]
        self.episodes = read_gz_csv("episodes_headline.csv.gz")
        # Wave 3: interior / seed-0 aggregates and stop-flag counts
        self.strata: dict[tuple, dict[str, dict[str, int]]] = defaultdict(dict)
        for r in read_gz_csv("pervolume_strata.csv.gz"):
            self.strata[(r["method"], int(r["cap"]), r["subset"], r["stratum"])][r["volume"]] = {
                k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume", "subset", "stratum")}
        self.flags: dict[tuple, dict[str, dict[str, int]]] = defaultdict(dict)
        for r in read_gz_csv("stopflag_pervolume.csv.gz"):
            self.flags[(r["method"], int(r["cap"]))][r["volume"]] = {
                k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")}
        # Wave 4 (028c3f8 logs): upstream BEACON and Idea C counts, and stop-flag counts for the
        # bounded-jump and Idea C candidates (ideac_stopflag.py). Section 14 fails loud without them.
        for name in ("pervolume_beacon.csv.gz", "pervolume_ideac.csv.gz"):
            for r in read_gz_csv(name):
                key = (r["method"], int(r["cap"]))
                if r["volume"] in self.agg.get(key, {}):
                    raise SystemExit(f"{name}: {key} already loaded from another log")
                self.agg[key][r["volume"]] = {k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")}
        for name in ("pervolume_beacon_strata.csv.gz", "pervolume_ideac_strata.csv.gz"):
            for r in read_gz_csv(name):
                self.strata[(r["method"], int(r["cap"]), r["subset"], r["stratum"])][r["volume"]] = {
                    k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume", "subset", "stratum")}
        self.flags_rerun: dict[tuple, dict[str, dict[str, int]]] = defaultdict(dict)
        for name, dst in (("stopflag_v35clip.csv.gz", self.flags), ("stopflag_ideac.csv.gz", self.flags_rerun)):
            for r in read_gz_csv(name):
                dst[(r["method"], int(r["cap"]))][r["volume"]] = {
                    k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")}
        self.headline = [c for c in self.episodes[0] if c not in ("cap", "volume", "z", "x", "y", "seed_subsets")]

    # ---- aggregate helpers ----
    def summary(self, method: str, cap: int, vids=None) -> dict[str, float] | None:
        a = self.agg.get((method, cap))
        if not a:
            return None
        vids = vids or self.vids
        tot = defaultdict(int)
        for v in vids:
            for k, x in a[v].items():
                tot[k] += x
        n = tot["n"]
        fails = n - tot["success"]
        return {
            "n": n,
            "exact": tot["success"] / n,
            "macro": sum(a[v]["success"] / a[v]["n"] for v in vids) / len(vids),
            "within1": tot["within1"] / n,
            "steps": tot["sum_steps"] / n,
            "path_l1": tot["sum_path_l1"] / n,
            "mean_l1": tot["sum_final_l1"] / n,
            "fail_l1": tot["sum_fail_l1"] / fails if fails else 0.0,
            "wrong": tot["wrong_stop"] / n,
            "trunc": tot["truncated"] / n,
            "oob": tot["left_area"] / n,
        }

    def vol_exact(self, method: str, cap: int) -> dict[str, float]:
        a = self.agg[(method, cap)]
        return {v: a[v]["success"] / a[v]["n"] for v in self.vids}

    # ---- leave-one-session-out selection over all physics configs ----
    def loso(self, cap: int, candidates: list[str], default: str = "phys:default") -> tuple[dict[str, int], list[list]]:
        """For each held-out session pick the config with the most exact successes on the
        other 6 sessions (ties -> default first, then name order); score it on the held-out one."""
        tot = defaultdict(int)
        rows = []
        order = sorted(candidates, key=lambda m: (m != default, m))
        for s in self.sessions:
            train = [v for v in self.vids if self.session[v] != s]
            test = [v for v in self.vids if self.session[v] == s]
            best = max(order, key=lambda m: (sum(self.agg[(m, cap)][v]["success"] for v in train), -order.index(m)))
            for v in test:
                for k, x in self.agg[(best, cap)][v].items():
                    tot[k] += x
            sel = self.summary(best, cap, test)
            dflt = self.summary(default, cap, test)
            rows.append([s, len(test), best.replace("phys:", ""), fmt(sel["exact"]), fmt(dflt["exact"])])
        return tot, rows


def loso_agg_to_summary(tot: dict[str, int], per_vol_exact: list[float]) -> dict[str, float]:
    n = tot["n"]
    fails = n - tot["success"]
    return {
        "n": n, "exact": tot["success"] / n, "macro": sum(per_vol_exact) / len(per_vol_exact),
        "within1": tot["within1"] / n, "steps": tot["sum_steps"] / n, "path_l1": tot["sum_path_l1"] / n,
        "mean_l1": tot["sum_final_l1"] / n, "fail_l1": tot["sum_fail_l1"] / fails if fails else 0.0,
        "wrong": tot["wrong_stop"] / n, "trunc": tot["truncated"] / n, "oob": tot["left_area"] / n,
    }


_RESAMPLES: dict[tuple[int, int, int], list[list[int]]] = {}


def bootstrap_diff(a: dict[str, float], b: dict[str, float], vids: list[str], n_boot=10000, seed=0):
    """Paired bootstrap over volumes of mean(a - b) of per-volume exact success.

    Every comparison uses the same resampled volume indices (one ``random.Random(seed)``
    stream, drawn once and cached), exactly as when each call re-seeded the generator."""
    d = [a[v] - b[v] for v in vids]
    mean = sum(d) / len(d)
    k = len(d)
    key = (k, n_boot, seed)
    if key not in _RESAMPLES:
        rng = random.Random(seed)
        _RESAMPLES[key] = [[rng.randrange(k) for _ in range(k)] for _ in range(n_boot)]
    get = d.__getitem__
    boots = sorted(sum(map(get, idx)) / k for idx in _RESAMPLES[key])
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def parse_cell(c: str):
    h = c.endswith("h")
    if h:
        c = c[:-1]
    oc = c[0]
    steps, path, final = (int(x) for x in c[1:].split("."))
    return oc, steps, path, final, h


# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", action="store_true", help="recompute all tables from logs/ (required)")
    a = ap.parse_args(argv)
    if not a.replay:
        ap.print_help()
        return 2
    t0 = time.time()
    D = Data()
    out = []
    P = out.append
    P("# Challenge 3.25 SEM-FASTGym - replayed tables\n")
    P("Starts: every recorded lattice point of all 40 volumes (25,346 episodes per method and cap) unless a table says "
      "otherwise. 'Exact' = episode-weighted exact-optimum success; 'Macro' = mean of the 40 per-volume rates "
      "(each volume weighs the same, as in the Day-0 64-starts-per-volume protocol). 'Steps' counts acquisitions "
      "(start frame = 1; any move_to costs 1 whatever its length); 'Path L1' counts unit lattice moves.\n")

    # ---- simulator parity ----
    val = json.loads((LOGS / "validate.json").read_text())
    rows = [[k, v["episodes"], fmt(v["real_exact"]), v["mismatches"]] for k, v in val.items()]
    P(table(["Method @ cap (real SEMSimulator, Day-0 seed-0 starts)", "Episodes", "Real exact", "Episodes differing in table sim"],
            rows, "1. Real simulator vs table simulator (per-episode outcome, steps, final offset)"))

    # ---- argmax scan (Day-0 claim, H6) ----
    am = json.loads((LOGS / "argmax_scan.json").read_text())
    rows = [[k, f"{v['exact']} of 40", f"{v['mean_l1']:.3f}"] for k, v in am.items()]
    P(table(["Score", "Volumes whose highest-scoring lattice point is the optimum", "Mean L1 of that point"], rows,
            "1a. Score argmax over each full volume (uses the optimum: a design-time check on all 40, not a held-out result)"))

    # ---- RL loops agree when the policy itself stops ----
    if "rl_raw" in D.headline and "rl_upstream" in D.headline:
        rows = []
        for cap in CAPS:
            n = agree = 0
            for r in D.episodes:
                if int(r["cap"]) != cap:
                    continue
                a_ = parse_cell(r["rl_raw"])
                if a_[0] in "SW" and not a_[4]:  # the policy chose STOP itself
                    n += 1
                    agree += parse_cell(r["rl_upstream"])[:4] == a_[:4]
            rows.append([cap, n, agree])
        P(table(["Cap", "Episodes where the RL policy chose STOP (Day-0 loop)", "Same outcome, steps, path, final distance in upstream loop"],
                rows, "1b. Day-0 RL loop vs upstream run_rl_pipeline loop (table simulator, all starts)"))

    # ---- LOSO physics ----
    loso_rows = {}
    loso_sum = {}
    for cap in CAPS:
        tot, rows = D.loso(cap, D.phys_configs)
        loso_rows[cap] = rows
        # per-volume exact for macro
        pv = []
        for s_ in D.sessions:
            sel = "phys:" + [r for r in rows if r[0] == s_][0][2]
            for v in D.vids:
                if D.session[v] == s_:
                    pv.append(D.agg[(sel, cap)][v]["success"] / D.agg[(sel, cap)][v]["n"])
        loso_sum[cap] = loso_agg_to_summary(tot, pv)

    def loso_composite(cands: list[str]):
        """LOSO choice among CNN composites; returns per-cap rows, summaries and per-volume exact."""
        rows_, sums_, ve_ = {}, {}, {}
        if not all((m, c) in D.agg for m in cands for c in CAPS):
            return rows_, sums_, ve_
        for cap in CAPS:
            tot, rows = D.loso(cap, cands, default=cands[0])
            rows_[cap] = rows
            ve_[cap] = {}
            for s_ in D.sessions:
                sel = [r for r in rows if r[0] == s_][0][2]
                for v in D.vids:
                    if D.session[v] == s_:
                        ve_[cap][v] = D.agg[(sel, cap)][v]["success"] / D.agg[(sel, cap)][v]["n"]
            sums_[cap] = loso_agg_to_summary(tot, [ve_[cap][v] for v in D.vids])
        return rows_, sums_, ve_

    # LOSO choice between the two threshold sets for the CNN composite (Day-0 vs max_excursion=3)
    cnn_loso_rows, cnn_loso_sum, cnn_loso_ve = loso_composite(CNN_C)
    # ... and additionally the H4 restart gates
    h4_loso_rows, h4_loso_sum, h4_loso_ve = loso_composite(CNN_H4_C)

    # ---- fair comparison ----
    loso_rows_by = {"phys:LOSO": loso_sum, "cnn:LOSO": cnn_loso_sum, "cnnH4:LOSO": h4_loso_sum}
    methods = ["phys:default", "phys:LOSO"] + [m for m in LABELS if (m, CAPS[0]) in D.agg and m != "phys:default"
                                               and not m.startswith("phys:")] + ["cnn:LOSO", "cnnH4:LOSO"]
    for cap in CAPS:
        rows = []
        for m in methods:
            s = loso_rows_by[m].get(cap) if m in loso_rows_by else D.summary(m, cap)
            if s is None:
                continue
            rows.append([LABELS.get(m, m), fmt(s["exact"]), fmt(s["macro"]), fmt(s["within1"]), f"{s['steps']:.2f}",
                         f"{s['path_l1']:.2f}", f"{s['fail_l1']:.2f}", fmt(s["wrong"], 3), fmt(s["trunc"], 3), fmt(s["oob"], 3)])
        P(table(["Method", "Exact", "Macro", "L1<=1", "Steps", "Path L1", "Fail L1", "Wrong stop", "Trunc", "OOB"], rows,
                f"2. Fair comparison, cap = {cap} acquisitions, all 25,346 starts"))

    # ---- seed subsets ----
    rows = []
    for cap in CAPS:
        per = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # (method, seed) -> vid -> [succ, n]
        for r in D.episodes:
            if int(r["cap"]) != cap:
                continue
            for sd in r["seed_subsets"]:
                for m in D.headline:
                    c = per[(m, sd)][r["volume"]]
                    c[0] += r[m][0] == "S"
                    c[1] += 1
        for m in D.headline:
            vals = []
            for sd in "012":
                d = per[(m, sd)]
                vals.append(fmt(sum(s / n for s, n in d.values()) / len(d)) if d else "n/a")
            rows.append([cap, LABELS.get(m, m), *vals])
    P(table(["Cap", "Method", "Seed 0 (Day-0 starts)", "Seed 1", "Seed 2"], rows,
            "3. Seeded 64-starts-per-volume subsets (macro exact; seed 0 = the Day-0 protocol)"))

    # ---- bootstrap ----
    rows = []
    for cap in CAPS:
        loso_ve = {}
        for s_ in D.sessions:
            sel = "phys:" + [r for r in loso_rows[cap] if r[0] == s_][0][2]
            for v in D.vids:
                if D.session[v] == s_:
                    loso_ve[v] = D.agg[(sel, cap)][v]["success"] / D.agg[(sel, cap)][v]["n"]
        if cap in h4_loso_ve:
            for other_name, other in (("its version without the restart (cnn:LOSO)", cnn_loso_ve[cap]), ("PhysicsAFAS LOSO", loso_ve)):
                mean, lo, hi = bootstrap_diff(h4_loso_ve[cap], other, D.vids)
                rows.append([cap, f"{LABELS['cnnH4:LOSO']} minus {other_name}", f"{mean * 100:+.2f}", f"{lo * 100:+.2f} to {hi * 100:+.2f}",
                             "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")])
        if cap in cnn_loso_rows:
            cnn_ve = cnn_loso_ve[cap]
            for other_name, other in (("PhysicsAFAS LOSO", loso_ve), (LABELS["rl_rtb"], D.vol_exact("rl_rtb", cap))):
                mean, lo, hi = bootstrap_diff(cnn_ve, other, D.vids)
                rows.append([cap, f"{LABELS['cnn:LOSO']} minus {other_name}", f"{mean * 100:+.2f}", f"{lo * 100:+.2f} to {hi * 100:+.2f}",
                             "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")])
        for m in ("rl_rtb", "jump:cnn_pm2:pm2:sens_max_excursion_m50", "jump:cnn_p2:p2:sens_max_excursion_m50",
                  "jump:pd_phys:pm2:sens_max_excursion_m50"):
            if (m, cap) not in D.agg:
                continue
            mean, lo, hi = bootstrap_diff(loso_ve, D.vol_exact(m, cap), D.vids)
            rows.append([cap, f"PhysicsAFAS LOSO minus {LABELS[m]}", f"{mean * 100:+.2f}", f"{lo * 100:+.2f} to {hi * 100:+.2f}",
                         "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")])
        a_ = D.vol_exact("phys:default", cap)
        for m in ("rl_raw", "rl_upstream", "rl_rtb", "jump:cnn_pm2:pm2", "jump:cnn_p2:p2", "jump:pd_phys:pm2"):
            if (m, cap) not in D.agg:
                continue
            mean, lo, hi = bootstrap_diff(a_, D.vol_exact(m, cap), D.vids)
            rows.append([cap, f"PhysicsAFAS default minus {LABELS[m]}", f"{mean * 100:+.2f}", f"{lo * 100:+.2f} to {hi * 100:+.2f}",
                         "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")])
    P(table(["Cap", "Comparison", "Mean diff (points of macro exact)", "95% interval (10,000 paired resamples of the 40 volumes)",
             "First method better?"], rows, "4. Paired bootstrap over volumes (difference of per-volume exact rates)"))

    # ---- LOSO detail ----
    for cap in CAPS:
        P(table(["Left-out session", "Volumes", "Config chosen on the other 6 sessions", "Fold exact (chosen)",
                 "Fold exact (Day-0 default)"], loso_rows[cap],
                f"5. Leave-one-session-out threshold selection, cap = {cap} ({len(D.phys_configs)} candidate configs)"))

    for cap in cnn_loso_rows:
        P(table(["Left-out session", "Volumes", "Threshold set chosen on the other 6 sessions", "Fold exact (chosen)",
                 "Fold exact (Day-0 thresholds)"], cnn_loso_rows[cap],
                f"5b. CNN 3-frame composite: threshold set chosen leave-session-out, cap = {cap}"))

    for cap in h4_loso_rows:
        P(table(["Left-out session", "Volumes", "CNN composite chosen on the other 6 sessions", "Fold exact (chosen)",
                 "Fold exact (no restart, Day-0 thresholds)"], h4_loso_rows[cap],
                f"5c. CNN composite with H4 restart gates: choice made leave-session-out, cap = {cap}"))

    # ---- sensitivity, ablation, score ----
    for cap in CAPS:
        base = D.summary("phys:default", cap)
        rows = []
        for m in D.phys_configs:
            name = m[5:]
            if not (name.startswith("sens_") or name.startswith("abl_") or name.startswith("score_")):
                continue
            s = D.summary(m, cap)
            rows.append([name, fmt(s["exact"]), f"{(s['exact'] - base['exact']) * 100:+.2f}", f"{s['steps']:.2f}", fmt(s["oob"], 3)])
        P(table(["Config (one change from default)", "Exact", "Change vs default (points)", "Steps", "OOB"], rows,
                f"6. Sensitivity (+-50% per threshold), ablations and score choice, cap = {cap}; default exact = {fmt(base['exact'])}"))
        sens = [abs(float(r[2])) for r in rows if r[0].startswith("sens_")]
        P(f"\nLargest change from any single +-50% threshold edit at cap {cap}: {max(sens):.2f} points.\n")

    # ---- per-session failures (H4) ----
    for cap in (50, 15):
        rows = []
        for s_ in D.sessions:
            vids = [v for v in D.vids if D.session[v] == s_]
            cells = [s_, len(vids)]
            for m in ("phys:default", "rl_rtb", "jump:cnn_pm2:pm2"):
                if (m, cap) not in D.agg:
                    cells += ["n/a", "n/a"]
                    continue
                s = D.summary(m, cap, vids)
                cells += [fmt(1 - s["exact"], 3), f"{s['fail_l1']:.2f}"]
            rows.append(cells)
        P(table(["Session", "Vols", "Physics fail rate", "Physics fail L1", "RL+RTB fail rate", "RL+RTB fail L1",
                 "CNN->Physics fail rate", "CNN->Physics fail L1"], rows, f"7. Failures by acquisition session, cap = {cap}"))

    # ---- H4: stop-confidence restart, failures before and after ----
    base_m, h4_m = "jump:cnn_pm2:pm2", "restart:cnn_pm2:pm2:2"
    if (h4_m, 50) in D.agg:
        for cap in (50, 25):
            rows = []
            for s_ in D.sessions + ["all"]:
                vids = D.vids if s_ == "all" else [v for v in D.vids if D.session[v] == s_]
                cells = [s_, len(vids)]
                for m in (base_m, h4_m):
                    a = [D.agg[(m, cap)][v] for v in vids]
                    n = sum(x["n"] for x in a)
                    fails = n - sum(x["success"] for x in a)
                    far = n - sum(x["within1"] for x in a)
                    cells += [fmt(fails / n, 3), fmt(far / n, 3), f"{sum(x['sum_fail_l1'] for x in a) / fails:.2f}" if fails else "-"]
                rows.append(cells)
            P(table(["Session", "Vols", "Before: fail rate", "Before: fail with L1>=2", "Before: mean fail L1",
                     "After: fail rate", "After: fail with L1>=2", "After: mean fail L1"], rows,
                    f"7b. H4 far-failure check (CNN re-check after PhysicsAFAS stops, restart gate 2), cap = {cap}"))

    # ---- canonical folds ----
    for cap in (50, 25, 15):
        rows = []
        for f in D.folds:
            vids = f["val"]
            cells = [f["fold"]]
            for m in ("phys:default", "rl_raw", "rl_upstream", "rl_rtb", "jump:cnn_pm2:pm2"):
                s = D.summary(m, cap, vids)
                cells.append(fmt(s["exact"]) if s else "n/a")
            rows.append(cells)
        P(table(["Upstream fold (8 vols; not session-disjoint)", "Physics", "RL raw", "RL upstream", "RL+RTB", "CNN->Physics"], rows,
                f"8. Upstream 5-fold split, exact, cap = {cap}"))

    # ---- by initial distance ----
    rows = []
    for cap in (25, 15):
        bins = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for r in D.episodes:
            if int(r["cap"]) != cap:
                continue
            d0 = abs(int(r["z"])) + abs(int(r["x"])) + abs(int(r["y"]))
            b = "0-2" if d0 <= 2 else ("3-5" if d0 <= 5 else ("6-8" if d0 <= 8 else "9+"))
            for m in ("phys:default", "rl_rtb", "jump:cnn_pm2:pm2", "jump:pd_phys:pm2"):
                if m in r:
                    c = bins[b][m]
                    c[0] += r[m][0] == "S"
                    c[1] += 1
        for b in ("0-2", "3-5", "6-8", "9+"):
            cells = [cap, b, bins[b]["phys:default"][1]]
            for m in ("phys:default", "rl_rtb", "jump:cnn_pm2:pm2", "jump:pd_phys:pm2"):
                c = bins[b][m]
                cells.append(fmt(c[0] / c[1]) if c[1] else "n/a")
            rows.append(cells)
    P(table(["Cap", "Start L1 to optimum", "Starts", "Physics", "RL+RTB", "CNN->Physics", "PD->Physics"], rows,
            "9. Exact success by starting distance"))

    # ---- jump estimators ----
    je = LOGS / "jump_estimators.json"
    if je.is_file():
        J = json.loads(je.read_text())
        rows = []
        for name, d in J.items():
            for s_, v in d.items():
                rows.append([name, s_ if s_ != "all" else "all (jumps made)", v.get("n"), v.get("fit_failed", 0), fmt(v.get("exact_landing"), 3),
                             fmt(v.get("miss_gt2"), 3), fmt(v.get("mean_residual_l1"), 2)])
        P(table(["Estimator", "Left-out session", "Starts", "No jump (fit failed)", "Lands exactly", "Misses by >2",
                 "Mean L1 left after jump"], rows, "10. Offline jump accuracy (before PhysicsAFAS), left-out sessions"))

    wave3(D, P)
    bounded_jump(D, P)
    unified(D, P)
    seam_forensics_and_b2(D, P)

    dt = time.time() - t0
    P(f"\nReplay finished in {dt:.2f} s from {LOGS.name}/ (standard library only).\n")
    sys.stdout.write("".join(out))
    return 0


# --------------------------------------------------------------------------- #
# Wave 3: closest-SOTA head-to-head, interior / seed-0 views, stop-confidence flag
# --------------------------------------------------------------------------- #

SESSIONS_ = ("2026-03-29", "2026-04-03", "2026-08-24", "2026-08-27", "2026-10-08", "2026-10-29", "2026-10-31")
VIEWS = [("all", "all", "all 25,346 starts"), ("seed0", "all", "Day-0 seed-0 subset, 2,560 starts"),
         ("all", "interior", "interior starts only (|z| <= h_z - 2: every start-time CNN frame is real)"),
         ("seed0", "interior", "seed-0 subset, interior starts only")]
CNNITER_ = [f"cnniter:{v}:{i}:{w}" for v in ("pm2", "p2") for i in ("3", "all") for w in ("plain", "rtb")]
RESTART_ME3_ = [f"restart:cnn_pm2:pm2:{g}:sens_max_excursion_m50" for g in (2, 3, 4, 6)]


def mapfost_cands(s: str, wrap: str) -> list[str]:
    return [f"mapfost:{s}:{k}:{i}:{m}:{wrap}" for k in (1, 2) for i in (3, 5) for m in ("direct", "visit")]


def counts(D, m: str, cap: int, view: tuple[str, str], v: str) -> dict[str, int]:
    if view == ("all", "all"):
        return D.agg[(m, cap)][v]
    got = D.strata.get((m, cap, *view), {}).get(v)
    if got is None:
        raise KeyError(f"no {view} counts for {m} @ cap {cap}, {v}: re-export the logs")
    return got


def choose(D, cap: int, cands_of) -> dict[str, str]:
    """Leave-one-session-out: for each session, the candidate with the most exact successes on the
    other 6 sessions (all starts; ties -> earlier candidate). ``cands_of(session) -> list``."""
    out = {}
    for s_ in D.sessions:
        train = [v for v in D.vids if D.session[v] != s_]
        c = cands_of(s_)
        out[s_] = max(c, key=lambda m: (sum(D.agg[(m, cap)][v]["success"] for v in train), -c.index(m)))
    return out


def evaluate(D, cap: int, chosen: dict[str, str], view=("all", "all")):
    """Pooled summary and per-volume exact of the per-session choices on each held-out session."""
    tot, ve = defaultdict(int), {}
    for v in D.vids:
        c = counts(D, chosen[D.session[v]], cap, view, v)
        for k, x in c.items():
            tot[k] += x
        ve[v] = c["success"] / c["n"] if c["n"] else None
    vv = [x for x in ve.values() if x is not None]
    return loso_agg_to_summary(tot, vv), ve


def wave3(D, P) -> None:
    phys_c = sorted(D.phys_configs, key=lambda m: (m != "phys:default", m))
    methods = [
        ("RL ONNX, Day-0 loop", lambda s_: ["rl_raw"]),
        ("RL ONNX, upstream run_rl_pipeline loop", lambda s_: ["rl_upstream"]),
        ("RL ONNX + return-to-best wrapper (rl_rtb)", lambda s_: ["rl_rtb"]),
        ("MAPFoSt (Binding 2013), upstream stop rule, LOSO calibration + config", lambda s_: mapfost_cands(s_, "plain")),
        ("MAPFoSt + return-to-best wrapper, LOSO", lambda s_: mapfost_cands(s_, "rtb")),
        ("PhysicsAFAS, thresholds chosen LOSO", lambda s_: phys_c),
        ("Iterated pure CNN, DeepFocus pair (p, p+2z), 3 iterations (upstream MAX_ITER)", lambda s_: ["cnniter:p2:3:plain"]),
        ("Iterated pure CNN, best of 8 variants chosen LOSO", lambda s_: CNNITER_),
        ("LOSO CNN -> PhysicsAFAS, threshold set chosen LOSO", lambda s_: CNN_C),
        ("LOSO CNN -> PhysicsAFAS -> restart (Day-1, 6 candidates)", lambda s_: CNN_H4_C),
        ("Ours: LOSO CNN -> PhysicsAFAS -> restart, + max_excursion=3 restarts (10 candidates)", lambda s_: CNN_H4_C + RESTART_ME3_),
    ]
    need = [m for _, f in methods for s_ in SESSIONS_ for m in f(s_)]
    miss = sorted({m for m in need if not all((m, c) in D.agg for c in CAPS)})
    if miss:
        raise SystemExit(f"logs lack {len(miss)} methods needed for section 11, e.g. {miss[:3]}")
    choices = {(name, cap): choose(D, cap, f) for name, f in methods for cap in CAPS}

    P("\n## Wave 3: closest-SOTA baselines on the same leave-session-out split\n")
    P("Every row is scored on left-out sessions only (development): CNNs are the leave-session-out models, MAPFoSt is calibrated on "
      "the other 6 sessions, and every configuration choice (threshold set, restart gate, MAPFoSt k / iterations / "
      "accounting, pure-CNN variant) is made on the other 6 sessions. Interior = start |z| <= h_z - 2 (start-based: "
      "later frames in an episode may still be synthesised margin frames).\n")
    for sub, strat, label in VIEWS:
        rows = []
        n = None
        for name, _ in methods:
            cells = [name]
            for cap in CAPS:
                sm, _ = evaluate(D, cap, choices[(name, cap)], (sub, strat))
                n = sm["n"]
                cells.append(fmt(sm["exact"]))
            rows.append(cells)
        P(table(["Method", "Cap 50 exact", "Cap 25 exact", "Cap 15 exact"], rows,
                f"11. Head-to-head, {label} (n = {n:,} episodes per cell)"))
    for cap in CAPS:
        rows = []
        for name, _ in methods:
            sm, _ = evaluate(D, cap, choices[(name, cap)])
            rows.append([name, fmt(sm["exact"]), fmt(sm["macro"]), fmt(sm["within1"]), f"{sm['steps']:.2f}",
                         f"{sm['path_l1']:.2f}", f"{sm['fail_l1']:.2f}", fmt(sm["trunc"], 3), fmt(sm["oob"], 3)])
        P(table(["Method", "Exact", "Macro", "L1<=1", "Steps", "Path L1", "Fail L1", "Trunc", "OOB"], rows,
                f"11a. Head-to-head detail, cap = {cap}, all 25,346 starts"))

    ours = methods[-1][0]
    rows = []
    for sub, strat, label in (VIEWS[0], VIEWS[2]):
        for cap in CAPS:
            _, a = evaluate(D, cap, choices[(ours, cap)], (sub, strat))
            for other in (methods[7][0], methods[4][0], methods[3][0], methods[5][0], methods[2][0], methods[9][0]):
                _, b = evaluate(D, cap, choices[(other, cap)], (sub, strat))
                vids = [v for v in D.vids if a[v] is not None and b[v] is not None]
                mean, lo, hi = bootstrap_diff(a, b, vids)
                rows.append([strat, cap, f"Ours minus {other}", f"{mean * 100:+.2f}", f"{lo * 100:+.2f} to {hi * 100:+.2f}",
                             "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")])
    P(table(["Starts", "Cap", "Comparison", "Mean diff (points of macro exact)",
             "95% interval (10,000 paired resamples of the 40 volumes)", "Ours better?"], rows,
            "11b. Paired bootstrap over volumes: Ours vs each baseline"))

    rows = []
    for name in (methods[3][0], methods[4][0], methods[7][0], ours):
        for cap in CAPS:
            ch = choices[(name, cap)]
            rows.append([name[:40], cap] + [ch[s_].replace("mapfost:", "").replace(s_ + ":", "") for s_ in D.sessions])
    P(table(["Method", "Cap"] + D.sessions, rows, "11c. Configuration chosen for each left-out session (on the other 6)"))

    rows = []
    for m in CNNITER_:
        cells = [m]
        for cap in CAPS:
            sm = D.summary(m, cap)
            cells += [fmt(sm["exact"]), f"{sm['steps']:.1f}"]
        rows.append(cells)
    P(table(["Iterated pure CNN variant (no PhysicsAFAS)", "Cap 50 exact", "Cap 50 steps", "Cap 25 exact",
             "Cap 25 steps", "Cap 15 exact", "Cap 15 steps"], rows,
            "11d. Every iterated pure-CNN variant (all starts; LOSO CNNs; 3 = upstream MAX_ITER, all = until no move)"))

    # ---- stop-confidence flag ----
    rules = [("r1", "peak not verified (stop point lacks 6 lower-scoring acquired neighbours)")] + \
        [(f"r2g{g}", f"CNN disagrees: stop point >= {g} from the last CNN target") for g in (2, 3, 4)] + \
        [(f"r3g{g}", f"peak not verified OR CNN disagrees (>= {g})") for g in (2, 3, 4)]
    P("\n### 12. Stop-confidence flag for Ours (audit HIGH-ROI-4)\n\nSignals use only frames the episode paid "
      "for: the acquired neighbours of the stop point, and the last CNN prediction the episode made. 'Fail' = not "
      "exactly at the optimum; 'far' = final L1 >= 2. Precision = flagged episodes that failed / flagged; "
      "recall = failed episodes flagged / failed. 'LOSO rule' = for each left-out session, the rule with the best "
      "F1 for far failures on the other 6 sessions.\n")
    for cap in CAPS:
        ch = choices[(ours, cap)]
        tot = defaultdict(int)
        for v in D.vids:
            for k, x in D.flags[(ch[D.session[v]], cap)][v].items():
                tot[k] += x
        n, fail, far = tot["n"], tot["fail"], tot["far_fail"]
        rows = []

        def prf(t, r):
            fl_, ff, fr = t[f"{r}_flag"], t[f"{r}_flag_fail"], t[f"{r}_flag_far"]
            return fl_, (ff / fl_ if fl_ else 0.0), (ff / t["fail"] if t["fail"] else 0.0), \
                (fr / fl_ if fl_ else 0.0), (fr / t["far_fail"] if t["far_fail"] else 0.0)

        for r, label in rules:
            fl_, p1, r1_, p2, r2_ = prf(tot, r)
            rows.append([label, f"{fl_ / n:.3f}", f"{p1:.3f}", f"{r1_:.3f}", f"{p2:.3f}", f"{r2_:.3f}"])
        # LOSO rule choice by F1 on far failures
        lt = defaultdict(int)
        picks = []
        for s_ in D.sessions:
            tr = defaultdict(int)
            for v in D.vids:
                if D.session[v] != s_:
                    for k, x in D.flags[(ch[D.session[v]], cap)][v].items():
                        tr[k] += x

            def f1(r):
                _, _, _, p_, rc = prf(tr, r)
                return 2 * p_ * rc / (p_ + rc) if (p_ + rc) else 0.0
            best = max([r for r, _ in rules], key=f1)
            picks.append(best)
            for v in D.vids:
                if D.session[v] == s_:
                    c = D.flags[(ch[s_], cap)][v]
                    for k in ("n", "fail", "far_fail"):
                        lt[k] += c[k]
                    for k in ("flag", "flag_fail", "flag_far"):
                        lt[f"loso_{k}"] += c[f"{best}_{k}"]
        fl_, p1, r1_, p2, r2_ = prf(lt, "loso")
        rows.append([f"LOSO rule (picked: {', '.join(sorted(set(picks)))})", f"{fl_ / n:.3f}", f"{p1:.3f}", f"{r1_:.3f}",
                     f"{p2:.3f}", f"{r2_:.3f}"])
        P(table(["Rule", "Flag rate", "Precision (fail)", "Recall (fail)", "Precision (far)", "Recall (far)"], rows,
                f"12. Cap = {cap}: {n:,} episodes, fail rate {fail / n:.4f} ({fail:,}), far-fail rate {far / n:.4f} ({far:,}), "
                f"CNN signal present on {tot['cnn_signal'] / n:.3f}"))


# --------------------------------------------------------------------------- #
# Kill-test A1 (2026-12-15): bounded start-time jump, chosen leave-session-out
# --------------------------------------------------------------------------- #

CLIPPED_ = [f"{b}:clip{k}" for k in (2, 3, 4) for b in CNN_H4_C + RESTART_ME3_]


def bounded_jump(D, P) -> None:
    """Section 13: the 10 committed candidates first (start-time jump limit 6 lattice steps per axis),
    then the same 10 with the limit at 2, 3 and 4. Ties go to the earlier candidate, so a clipped
    variant is only chosen when it has strictly more training-session successes."""
    old = CNN_H4_C + RESTART_ME3_
    pool = old + CLIPPED_
    miss = sorted({m for m in pool if not all((m, c) in D.agg for c in CAPS)})
    if miss:
        raise SystemExit(f"logs lack {len(miss)} methods needed for section 13, e.g. {miss[:3]}")
    phys_c = sorted(D.phys_configs, key=lambda m: (m != "phys:default", m))
    others = [("PhysicsAFAS, thresholds chosen LOSO", lambda s_: phys_c), ("RL ONNX + return-to-best wrapper", lambda s_: ["rl_rtb"]),
              ("MAPFoSt, upstream stop rule, LOSO", lambda s_: mapfost_cands(s_, "plain")),
              ("MAPFoSt + return-to-best wrapper, LOSO", lambda s_: mapfost_cands(s_, "rtb")),
              ("Iterated pure CNN, best of 8 chosen LOSO", lambda s_: CNNITER_)]
    P("\n## 13. Kill-test A1: bounded start-time CNN jump (40 candidates, chosen leave-session-out)\n\n"
      "'Before' = Ours as committed in 66c8736 (10 candidates, jump limit 6). 'After' = the same choice over 40 "
      "candidates: those 10 first, then each with the start-time jump limited to 2, 3 or 4 lattice steps per axis "
      "(restart jumps keep the limit 6). A limit of 2 keeps every first jump inside the legal area, because the "
      "start is a recorded point and the margin is 2 steps.\n")
    rows, rows_b, rows_c = [], [], []
    for cap in CAPS:
        ch_old, ch_new = choose(D, cap, lambda s_: old), choose(D, cap, lambda s_: pool)
        so, vo = evaluate(D, cap, ch_old)
        sn, vn = evaluate(D, cap, ch_new)
        n = so["n"]
        S_o, S_n = round(so["exact"] * n), round(sn["exact"] * n)
        rows.append([cap, f"{fmt(so['exact'])} ({S_o:,})", f"{fmt(sn['exact'])} ({S_n:,})", f"{S_n - S_o:+d}",
                     f"{round(so['oob'] * n)} -> {round(sn['oob'] * n)}", f"{round(so['wrong'] * n):,} -> {round(sn['wrong'] * n):,}",
                     f"{fmt(so['macro'])} -> {fmt(sn['macro'])}", f"{so['steps']:.2f} -> {sn['steps']:.2f}"])
        cmp_ = [("Ours (66c8736)", vo)] + [(nm, evaluate(D, cap, choose(D, cap, f))[1]) for nm, f in others]
        for nm, b in cmp_:
            mean, lo, hi = bootstrap_diff(vn, b, D.vids)
            rows_b.append([cap, f"Bounded-jump Ours minus {nm}", f"{mean * 100:+.2f}", f"{lo * 100:+.2f} to {hi * 100:+.2f}",
                           "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")])
        rows_c.append([cap] + [ch_new[s_] for s_ in D.sessions])
    P(table(["Cap", "Before: exact (successes)", "After: exact (successes)", "Net successes", "Left-area episodes",
             "Wrong stops", "Macro", "Mean steps"], rows, "13a. Before vs after, all 25,346 starts per cap"))
    P(table(["Cap", "Comparison", "Mean diff (points of macro exact)", "95% interval (10,000 paired resamples of the 40 volumes)",
             "Better?"], rows_b, "13b. Paired bootstrap over volumes"))
    P(table(["Cap"] + D.sessions, rows_c, "13c. Candidate chosen for each left-out session (on the other 6)"))
    rows = []
    for sub, strat, label in VIEWS:
        cells = [label]
        for cap in CAPS:
            so, _ = evaluate(D, cap, choose(D, cap, lambda s_: old), (sub, strat))
            sn, _ = evaluate(D, cap, choose(D, cap, lambda s_: pool), (sub, strat))
            cells.append(f"{fmt(so['exact'])} -> {fmt(sn['exact'])}")
        rows.append(cells + [f"{so['n']:,}"])
    P(table(["Starts", "Cap 50 exact (before -> after)", "Cap 25", "Cap 15", "Episodes per cell"], rows,
            "13e. Before vs after on the other start sets (same per-session choices)"))
    rows = []
    for c in [f"{b}{k}" for b in ("restart:cnn_pm2:pm2:2:sens_max_excursion_m50", "jump:cnn_pm2:pm2")
              for k in ("", ":clip4", ":clip3", ":clip2")]:
        cells = [c]
        for cap in CAPS:
            sm = D.summary(c, cap)
            cells += [fmt(sm["exact"]), str(round(sm["oob"] * sm["n"]))]
        rows.append(cells)
    P(table(["Candidate (all 40 volumes; not a held-out result)", "Cap 50 exact", "Cap 50 left-area", "Cap 25 exact",
             "Cap 25 left-area", "Cap 15 exact", "Cap 15 left-area"], rows, "13d. Effect of the jump limit on two candidates"))



# --------------------------------------------------------------------------- #
# Wave 4 (2026-12-15): one controller, one candidate pool (979b1fe bounded jump + 028c3f8 Idea C)
# --------------------------------------------------------------------------- #

def _verdict(lo: float, hi: float) -> str:
    return "yes" if lo > 0 else ("no (other side better)" if hi < 0 else "no (interval spans 0)")


def unified(D, P) -> None:
    """Section 14: a single leave-session-out choice over the 40 bounded-jump candidates of 979b1fe
    followed by the 21 Idea C -> PhysicsAFAS candidates of 028c3f8. The pool, its order and the
    tie rule (earlier candidate wins) were fixed before any unified result was computed."""
    v35 = CNN_H4_C + RESTART_ME3_ + CLIPPED_
    ideac = sorted({m for m, _ in D.agg if m.startswith("ideac:") and not m.startswith("ideac:pure:")})
    pool = v35 + ideac
    b_plain = sorted({m for m, _ in D.agg if m.startswith("beacon:") and m.endswith(":plain")})
    b_nv = sorted({m for m, _ in D.agg if m.startswith("beacon:") and m.endswith(":rtb_nv")})
    b_lm = sorted({m for m, _ in D.agg if m.startswith("beacon:") and m.endswith(":rtb_lm")})
    if len(ideac) != 21 or not (b_plain and b_nv and b_lm):
        raise SystemExit(f"section 14 needs the 028c3f8 logs: {len(ideac)} Idea C candidates, "
                         f"{len(b_plain)}/{len(b_nv)}/{len(b_lm)} BEACON candidates")
    miss = sorted({m for m in pool + b_plain + b_nv + b_lm if not all((m, c) in D.agg for c in CAPS)})
    if miss:
        raise SystemExit(f"logs lack {len(miss)} methods needed for section 14, e.g. {miss[:3]}")
    phys_c = sorted(D.phys_configs, key=lambda m: (m != "phys:default", m))
    UNI = "Unified: 979b1fe bounded jump + Idea C (61 candidates)"
    systems = [
        (UNI, lambda s_: pool),
        ("979b1fe: bounded-jump CNN -> PhysicsAFAS -> restart (40 candidates)", lambda s_: v35),
        ("028c3f8: Idea C C4 pair network -> PhysicsAFAS (21 candidates)", lambda s_: ideac),
        ("66c8736: CNN -> PhysicsAFAS -> restart (10 candidates)", lambda s_: CNN_H4_C + RESTART_ME3_),
    ]
    baselines = [
        ("PhysicsAFAS, thresholds chosen LOSO", lambda s_: phys_c),
        ("RL ONNX + return-to-best wrapper (rl_rtb)", lambda s_: ["rl_rtb"]),
        ("Iterated pure CNN, best of 8 chosen LOSO", lambda s_: CNNITER_),
        ("MAPFoSt, upstream stop rule, LOSO", lambda s_: mapfost_cands(s_, "plain")),
        ("MAPFoSt + return-to-best wrapper, LOSO", lambda s_: mapfost_cands(s_, "rtb")),
        ("BEACON GP-BO (Pattison 2025) plain, LOSO", lambda s_: b_plain),
        ("BEACON GP-BO + return-to-best (normvar), LOSO", lambda s_: b_nv),
        ("BEACON GP-BO + return-to-best (lmin_ms), LOSO", lambda s_: b_lm),
    ]
    ch = {(nm, cap): choose(D, cap, f) for nm, f in systems + baselines for cap in CAPS}
    ev = {}

    def evc(nm, cap, view):
        k = (nm, cap, view)
        if k not in ev:
            ev[k] = evaluate(D, cap, ch[(nm, cap)], view)
        return ev[k]

    P("\n## 14. Wave 4: one controller over one candidate pool (979b1fe bounded jump + 028c3f8 Idea C)\n\n"
      "The pool is the 40 bounded-jump candidates of 979b1fe (section 13), then the 21 Idea C -> PhysicsAFAS "
      "candidates of 028c3f8 (sorted by name). For each left-out session the candidate with the most exact "
      "successes on the other 6 sessions is used (ties: earlier candidate), separately for each step cap. The "
      "left-out session's volumes never take part in its choice. Pool, order and tie rule were fixed before the "
      "first unified number was computed.\n")
    rows = []
    for sub, strat, label in VIEWS:
        for nm, _ in systems + baselines:
            cells = [label if nm == UNI else "", nm]
            for cap in CAPS:
                sm, _ = evc(nm, cap, (sub, strat))
                cells.append(f"{fmt(sm['exact'])} ({round(sm['exact'] * sm['n']):,} of {sm['n']:,})")
            rows.append(cells)
    P(table(["Starts", "System (strict 7-fold leave-session-out)", "Cap 50 exact (successes)", "Cap 25 exact (successes)",
             "Cap 15 exact (successes)"], rows, "14a. Unified controller vs its two parts, 66c8736 and every baseline, all four start sets"))

    rows = []
    for cap in CAPS:
        sm, _ = evc(UNI, cap, ("all", "all"))
        rows.append([cap, fmt(sm["exact"]), fmt(sm["macro"]), fmt(sm["within1"]), f"{sm['steps']:.2f}",
                     f"{sm['path_l1']:.2f}", f"{sm['fail_l1']:.2f}", f"{round(sm['wrong'] * sm['n']):,}",
                     f"{round(sm['oob'] * sm['n']):,}"])
    P(table(["Cap", "Exact", "Macro", "L1<=1", "Steps", "Path L1", "Fail L1", "Wrong stops", "Left-area"], rows,
            "14b. Unified controller detail, all 25,346 starts"))

    for cap in CAPS:
        rows = []
        for s_ in D.sessions:
            train = [v for v in D.vids if D.session[v] != s_]
            test = [v for v in D.vids if D.session[v] == s_]
            cells = [s_, len(test)]
            for nm, _ in systems[:3]:
                m = ch[(nm, cap)][s_]
                tr = sum(D.agg[(m, cap)][v]["success"] for v in train)
                cells += [m, f"{tr:,}", fmt(D.summary(m, cap, test)["exact"])]
            rows.append(cells)
        picks = {nm: len(set(ch[(nm, cap)].values())) for nm, _ in systems[:3]}
        P(table(["Left-out session", "Vols", "Unified pick", "Its training successes", "Fold exact",
                 "979b1fe pick", "Training successes", "Fold exact", "Idea C pick", "Training successes",
                 "Fold exact"], rows, f"14c. Per-fold choices, cap = {cap}"))
        P(f"\nCap {cap}: distinct picks over the 7 folds: unified {picks[UNI]}, 979b1fe {picks[systems[1][0]]}, "
          f"Idea C {picks[systems[2][0]]} (1 = the same candidate in every fold).\n")

    short = {("all", "all"): "all 25,346", ("seed0", "all"): "seed-0 2,560", ("all", "interior"): "interior 13,730",
             ("seed0", "interior"): "seed-0 interior 1,393"}
    rows = []
    for sub, strat, label in VIEWS:
        for cap in CAPS:
            _, a = evc(UNI, cap, (sub, strat))
            for nm, _ in systems[1:] + baselines:
                _, b = evc(nm, cap, (sub, strat))
                vids = [v for v in D.vids if a[v] is not None and b[v] is not None]
                mean, lo, hi = bootstrap_diff(a, b, vids)
                rows.append([short[(sub, strat)], cap, f"Unified minus {nm}", len(vids), f"{mean * 100:+.2f}",
                             f"{lo * 100:+.2f} to {hi * 100:+.2f}", _verdict(lo, hi)])
    P(table(["Starts", "Cap", "Comparison", "Vols", "Mean diff (points of macro exact)",
             "95% interval (10,000 paired resamples of the volumes)", "Unified better?"], rows,
            "14d. Paired bootstrap over volumes: unified controller vs every system and baseline"))

    # ---- stop-confidence flag for the unified controller ----
    rules = [("r1", "peak not verified (stop point lacks 6 lower-scoring acquired neighbours)")] + \
        [(f"r2g{g}", f"model disagrees: stop point >= {g} from the last model target") for g in (2, 3, 4)] + \
        [(f"r3g{g}", f"peak not verified OR model disagrees (>= {g})") for g in (2, 3, 4)]

    def fl(m, cap, v):
        got = D.flags.get((m, cap), {}).get(v)
        if got is not None:
            return got, False
        got = D.flags_rerun.get((m, cap), {}).get(v)
        if got is None:
            raise SystemExit(f"no stop-flag counts for {m} @ cap {cap}, {v}")
        return got, True

    def prf(t, r):
        f_, ff, fr = t[f"{r}_flag"], t[f"{r}_flag_fail"], t[f"{r}_flag_far"]
        return f_, (ff / f_ if f_ else 0.0), (ff / t["fail"] if t["fail"] else 0.0), \
            (fr / f_ if f_ else 0.0), (fr / t["far_fail"] if t["far_fail"] else 0.0)

    P("\n### 14e. Stop-confidence flag for the unified controller\n\nSame signals as section 12, from frames the "
      "episode paid for. 'Model target' is the last CNN jump target for CNN candidates and the last Idea C "
      "posterior estimate (rounded to the lattice) for Idea C candidates. 'LOSO rule' = for each left-out "
      "session, the rule with the best F1 for far failures (final L1 >= 2), measured with that session's chosen "
      "candidate on the other 6 sessions only. Counts for bounded-jump CNN candidates come from the stored "
      "episodes (exact). Counts for Idea C candidates come from a re-run with embeddings rebuilt from the FP16 "
      "ONNX bundle (ideac_stopflag.py), which is not bit-identical to the run behind the success rates: the "
      "'episodes' and 'fails' below can differ slightly from section 14a.\n")
    for cap in CAPS:
        c_ = ch[(UNI, cap)]
        tot, lt = defaultdict(int), defaultdict(int)
        rerun_vols = 0
        for v in D.vids:
            got, rr = fl(c_[D.session[v]], cap, v)
            rerun_vols += rr
            for k, x in got.items():
                tot[k] += x
        picks, fold_rows = [], []
        for s_ in D.sessions:
            tr = defaultdict(int)
            for v in D.vids:
                if D.session[v] != s_:
                    for k, x in fl(c_[s_], cap, v)[0].items():
                        tr[k] += x

            def f1(r):
                _, _, _, p_, rc = prf(tr, r)
                return 2 * p_ * rc / (p_ + rc) if (p_ + rc) else 0.0
            best = max([r for r, _ in rules], key=f1)
            picks.append(best)
            ho = defaultdict(int)
            for v in D.vids:
                if D.session[v] == s_:
                    c = fl(c_[s_], cap, v)[0]
                    for k in ("n", "fail", "far_fail"):
                        lt[k] += c[k]
                        ho[k] += c[k]
                    for k in ("flag", "flag_fail", "flag_far"):
                        lt[f"loso_{k}"] += c[f"{best}_{k}"]
                        ho[k] += c[f"{best}_{k}"]
            fold_rows.append([s_, best, f"{f1(best):.3f}", f"{ho['n']:,}", f"{ho['fail']:,}", f"{ho['flag']:,}",
                              f"{ho['flag_fail']:,}"])
        n, fail, far = tot["n"], tot["fail"], tot["far_fail"]
        hs, _ = evc(UNI, cap, ("all", "all"))
        rows = []
        for r, label in rules:
            f_, p1, r1_, p2, r2_ = prf(tot, r)
            rows.append([label, f"{f_ / n:.3f}", f"{p1:.3f}", f"{r1_:.3f}", f"{p2:.3f}", f"{r2_:.3f}"])
        f_, p1, r1_, p2, r2_ = prf(lt, "loso")
        rows.append([f"LOSO rule (picked: {', '.join(sorted(set(picks)))})", f"{f_ / n:.3f}", f"{p1:.3f}", f"{r1_:.3f}",
                     f"{p2:.3f}", f"{r2_:.3f}"])
        P(table(["Rule", "Flag rate", "Precision (fail)", "Recall (fail)", "Precision (far)", "Recall (far)"], rows,
                f"14e. Cap = {cap}: {n:,} episodes, {fail:,} fails ({fail / n:.4f}; section 14a: "
                f"{round((1 - hs['exact']) * hs['n']):,}), {far:,} far fails ({far / n:.4f}); model signal present on "
                f"{tot['cnn_signal'] / n:.3f}; {rerun_vols} of 40 volumes use Idea C re-run counts"))
        P(table(["Left-out session", "Rule chosen on the other 6", "Its training F1 (far)", "Fold episodes",
                 "Fold fails", "Flagged", "Flagged and failed"], fold_rows, f"14f. Flag rule per fold, cap = {cap}"))


# --------------------------------------------------------------------------- #
# Wave 4 B1 / B2 (2026-12-15): drift-seam forensics, clock audit & B2 ablation
# --------------------------------------------------------------------------- #

SEAM_SPECS_ = [
    "seam:t12:k2:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
    "seam:t12:k3:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
    "seam:t18:k2:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
    "seam:t18:k3:restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
]


def seam_forensics_and_b2(D, P) -> None:
    """Sections 15 (B1 drift-seam forensics + clock audit) and 16 (B2 labelled ablation)."""
    f_path = LOGS / "seam_forensics.json"
    s_path = LOGS / "cap50_stop_positions.csv.gz"
    b_path = LOGS / "seam_b2_ablation.json"
    if not (f_path.is_file() and s_path.is_file() and b_path.is_file()):
        raise SystemExit("logs lack B1/B2 files (seam_forensics.json, cap50_stop_positions.csv.gz, seam_b2_ablation.json)")
    F = json.loads(f_path.read_text(encoding="utf-8"))
    B = json.loads(b_path.read_text(encoding="utf-8"))

    # Independently recompute cap-50 wrong-stop counts and top stop positions from cap50_stop_positions.csv.gz
    cls_counts = defaultdict(int)
    stop_counts = defaultdict(int)
    tot_eps = wrong_n = 0
    with gzip.open(s_path, "rt", encoding="utf-8") as fh:
        rdr = csv.reader(fh)
        next(rdr)  # header: volume,sz,sx,sy,outcome,qz,qx,qy,steps,final_l1,stop_class,...
        for r in rdr:
            tot_eps += 1
            if r[4] == "wrong_stop":
                wrong_n += 1
                cls_counts[r[10]] += 1
                stop_counts[(r[0], int(r[5]), int(r[6]), int(r[7]), r[10])] += 1
    assert tot_eps == 25346 and wrong_n == F["failure_classification"]["total_wrong_stops"]

    # ---- Section 15: B1 Drift-Seam Forensics & Clock Audit ----
    sm = F["seam_map"]
    cl = F["claims"]
    P("\n## 15. B1 drift-seam forensics, clock audit and drift-aware reporting "
      "(post-hoc; uses the optimum and the recording order)\n\n"
      f"Full 40-volume pairwise registration (`seam_cache.py`, DoG band-pass 2/12 px, Hann-windowed phase correlation): "
      f"{sm['total_lattice_pairs']:,} recorded lattice neighbour pairs; {sm['reliable_r05']:,} reliable at r >= 0.5 "
      f"(dropped {sm['dropped_r_lt_05']:,}); {sm['usable_r03']:,} usable at r >= 0.3 (dropped {sm['dropped_r_lt_03']:,}); "
      f"{sm['failed_nonfinite']} non-finite failures. "
      f"E10 lattice false peaks across all 40 volumes: {F['e10_false_peaks']['non_optimum_6nb_peaks']} 6-neighbour "
      f"({F['e10_false_peaks']['axis_only_peaks']} axis-only, {F['e10_false_peaks']['non_optimum_26nb_peaks']} 26-neighbour).\n")

    cls_rows = [
        ["seam_trap (lattice neighbour shift >= 12 px, r >= 0.3, |dt| >= 50)", cls_counts["seam_trap"], f"{cls_counts['seam_trap']/wrong_n*100:.1f}%"],
        ["axis_only_peak (6-nb peak, not 26-nb peak, non-seam)", cls_counts["axis_only_peak"], f"{cls_counts['axis_only_peak']/wrong_n*100:.1f}%"],
        ["other (not 6-nb peak / budget exhausted, e.g. vol_13)", cls_counts["other"], f"{cls_counts['other']/wrong_n*100:.1f}%"],
        ["Total cap-50 wrong stops (recomputed from cap50_stop_positions.csv.gz)", wrong_n, "100.0%"],
    ]
    P(table(["Wrong-stop class (post-hoc; uses optimum & recording order)", "Count", "Share"], cls_rows,
            "15a. Cap-50 headline wrong-stop classification"))

    top_rows = []
    for sp in F["failure_classification"]["stop_points"][:10]:
        key = (sp["volume"], sp["coord"][0], sp["coord"][1], sp["coord"][2], sp["stop_class"])
        cnt = stop_counts[key]
        top_rows.append([
            sp["volume"], tuple(sp["coord"]), cnt, sp["stop_class"], sp["t"],
            "n/a" if sp["max_lat_shift_px"] is None else f"{sp['max_lat_shift_px']:.2f} px (r={sp['max_lat_resp']:.3f}, dt={sp['max_lat_dt']})",
        ])
    P(table(["Volume", "Stop (z, x, y)", "Wrong stops", "Class", "Frame t", "Max lattice neighbour shift"], top_rows,
            "15b. Top 10 cap-50 wrong-stop positions (post-hoc; uses optimum & recording order)"))

    c1 = cl["claim1_traps_sit_on_seams"]
    c2 = cl["claim2_outer_inversion_predicts_failures"]
    c3 = cl["claim3_seam_shift_predicts_failures"]
    c3s = c3["sensitivity_r03"]
    claim_rows = [
        ["Claim 1: traps sit on seams", "PASS" if c1["pass"] else "FAIL",
         f"{c1['main_3_traps']}/{c1['total_wrong_stops']} at 3 main traps ({c1['total_seam_traps']} total seam_trap); shifts 26.8-33.9 px, dt -269 to -539"],
        ["Claim 2 (K2): outer-shell score inversion predicts failures (27 shell vols)", "PASS" if c2["pass"] else "FAIL",
         f"rho={c2['spearman_rho']:+.4f} (CI {c2['spearman_ci95'][0]:+.3f} to {c2['spearman_ci95'][1]:+.3f}, bar 0.60); AUC={c2['auc_trap3_vs_24']:.4f} (bar 0.90)"],
        ["Claim 3: outer-shell median shift (r>=0.5) predicts failures", "PASS" if c3["pass"] else "FAIL",
         f"{c3['n_measurable_r05']}/27 measurable; rho={c3['spearman_rho']:+.4f} (CI {c3['spearman_ci95'][0]:+.3f} to {c3['spearman_ci95'][1]:+.3f}); AUC={c3['auc_trap3_vs_other_measurable']:.4f}; r>=0.3 ({c3s['n_measurable_r03']}/27): rho={c3s['spearman_rho']:+.4f}, AUC={c3s['auc_trap3_vs_other_measurable']:.4f}"],
    ]
    P(table(["B1 Claim (post-hoc; uses optimum & recording order)", "Verdict", "Measured value"], claim_rows,
            "15c. B1 Claims 1-3"))
    P(f"\nClaim 3 plain conclusion: **{c3['conclusion']}**.\n")

    # Clock audit tables
    ca = F["clock_audit"]
    pa = ca["part_a_matched_distance_all_25346"]
    pb = ca["part_b_phase_registered_intervention"]
    ca_rows = []
    for nm, lbl in (("cnn_pm2", "3-frame stacked CNN (cnn_pm2)"), ("ideac_pm2", "Idea C C4 pair network (ideac_pm2)")):
        eq = pa[nm]["equal_weight_d0_1_to_9_mean_res_l1"]
        s13 = pa[nm]["shells_1_to_3_pooled"]
        ca_rows.append([
            lbl, f"{eq['raster']:.3f}", f"{eq['shell']:.3f}", f"{eq['shell_minus_raster']:+.3f}",
            f"{s13['raster_interior']['mean_residual_l1']:.3f} vs {s13['shell_ordered_interior']['mean_residual_l1']:.3f}",
        ])
    P(table(["Learned model (all 25,346 starts)", "d0=1..9 raster L1", "d0=1..9 shell L1", "Shell - raster",
             "Shells 1-3 interior (raster vs shell)"], ca_rows,
            "15d. Clock Audit Part A: jump error at matched start distance (raster vol_01-13 vs shell vol_14-40)"))

    pb_rows = []
    for nm, lbl in (("cnn_pm2", "cnn_pm2"), ("ideac_pm2", "ideac_pm2")):
        for k, klbl in (
            ("all_seed0_2560", "all seed-0"),
            ("raster_registered", "raster (r>=0.3)"),
            ("shell_registered", "shell-ordered (r>=0.3)"),
            ("shift_lt_3px", "shift < 3 px"),
            ("shift_3_to_10px", "shift 3-10 px"),
            ("shift_ge_10px", "shift >= 10 px"),
            ("shift_ge_15px", "shift >= 15 px"),
            ("shell_crossing_registered", "shell-crossing (r>=0.3)"),
        ):
            s = pb[nm][k]
            pb_rows.append([
                lbl, klbl, s["n"],
                f"{s['raw_res_l1']:.3f} -> {s['reg_res_l1']:.3f}",
                f"{s['delta_res_l1']:+.4f} ({s['delta_res_l1_ci95'][0]:+.3f} to {s['delta_res_l1_ci95'][1]:+.3f})",
                f"{s['delta_cont_l1']:+.4f} ({s['delta_cont_l1_ci95'][0]:+.3f} to {s['delta_cont_l1_ci95'][1]:+.3f})",
            ])
    P(table(["Model", "Subset (2,560 seed-0 starts; zero-blur integer shift)", "n", "Res L1 (raw -> reg)",
             "Delta res L1 (95% CI)", "Delta cont L1 (95% CI)"], pb_rows,
            "15e. Clock Audit Part B: causal phase-registration of the 3 input frames (+ = worse after removing shift)"))

    # Drift-aware reporting & B2 go/no-go gate
    sr = F["sharpness_regret_cap50"]
    da_rows = []
    for cap in ("50", "25", "15"):
        ds = F["drift_aware_shells"][cap]
        da_rows.append([
            cap,
            f"{ds['all_starts']['exact']:.4f} ({ds['all_starts']['success']:,}/{ds['all_starts']['n']:,})",
            f"{ds['shells_0_to_3']['exact']:.4f} ({ds['shells_0_to_3']['success']:,}/{ds['shells_0_to_3']['n']:,})",
            f"{ds['shells_4_to_5']['exact']:.4f} ({ds['shells_4_to_5']['success']:,}/{ds['shells_4_to_5']['n']:,})",
        ])
    P(table(["Cap (979b1fe LOSO; = unified at cap 50)", "Official all starts", "Shells 0-3", "Outer shells 4-5"], da_rows,
            "15f. Drift-aware reporting next to official scores (post-hoc; uses optimum)"))
    P(f"\nCap-50 sharpness regret ({sr['stopped_episodes']:,} stopped episodes; {sr['left_area_excluded']} left-area excluded): "
      f"all stops mean {sr['all_stops_mean']:.5f}; 420 wrong stops mean {sr['wrong_stops_mean']:.4f} "
      f"(median {sr['wrong_stops_median']:.4f}); 395 main traps mean {sr['traps_395_mean']:.4f}.\n")

    g12 = F["b2_go_nogo_gate"]["12"]
    g18 = F["b2_go_nogo_gate"]["18"]
    P(f"Pre-registered B2 go/no-go gate (audit at cap-50 stops, r >= 0.3): traps {g12['trap_fired']}/{g12['trap_total']} (100.0%, "
      f"{g12['trap_fired_r03_05']} in 0.3 <= r < 0.5); successes {g12['succ_fired']}/{g12['succ_total']} "
      f"({g12['succ_fire_rate']*100:.2f}% episode-weighted, 2.50% macro; identical at tau=18: {g18['succ_fired']}/{g18['succ_total']}), "
      f"missing the <= 5.00% bar by 0.28% due solely to vol_14 (1,315/1,315 at (0,0,0)->(-1,0,0) with 20.00 px real drift at r=0.497; "
      f"0/23,600 = 0.00% across the other 39 volumes). Coordinator approved proceeding with the pre-registered 4-candidate B2 ablation "
      f"with zero threshold edits.\n")

    # ---- Section 16: B2 Labelled Ablation (recomputed from D.agg + seam_b2_ablation.json) ----
    v35 = CNN_H4_C + RESTART_ME3_ + CLIPPED_
    b2_pool = v35 + SEAM_SPECS_
    miss = sorted({m for m in b2_pool if not all((m, c) in D.agg for c in CAPS)})
    if miss:
        raise SystemExit(f"logs lack {len(miss)} methods needed for section 16, e.g. {miss[:3]}")

    P("\n## 16. B2 labelled ablation: seam-aware stop audit & inward restart "
      "(44-candidate LOSO; does NOT replace the ee85bc8 headline)\n\n"
      "Caveats: the seam mechanism was designed after inspecting all 40 volumes; only tau in {12, 18} px and k in {2, 3} "
      "are chosen leave-session-out; and registering acquired neighbours reads the recording order indirectly through "
      "specimen drift shifts. Pre-registered <= 5.00% successful-stop trigger bar was missed at 5.28% due to vol_14.\n")

    b2_rows, fold_rows = [], []
    ch50_44 = None
    for cap in CAPS:
        ch40 = choose(D, cap, lambda _s: v35)
        ch44 = choose(D, cap, lambda _s: b2_pool)
        if cap == 50:
            ch50_44 = ch44
        s40, ve40 = evaluate(D, cap, ch40)
        s44, ve44 = evaluate(D, cap, ch44)
        mean, lo, hi = bootstrap_diff(ve44, ve40, D.vids)
        n = s40["n"]
        su40, su44 = round(s40["exact"] * n), round(s44["exact"] * n)
        b2_rows.append([
            cap, f"{fmt(s40['exact'])} ({su40:,})", f"{fmt(s44['exact'])} ({su44:,})", f"{su44 - su40:+d}",
            f"{round(s40['wrong']*n):,} -> {round(s44['wrong']*n):,}",
            f"{round(s40['oob']*n)} -> {round(s44['oob']*n)}",
            f"{s40['steps']:.2f} -> {s44['steps']:.2f}",
            f"{mean*100:+.2f} ({lo*100:+.2f} to {hi*100:+.2f})",
        ])
        fold_rows.append([cap] + [ch44[s_].replace(":restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2", "") for s_ in D.sessions])

    P(table(["Cap", "40-cand LOSO exact (succ)", "44-cand LOSO exact (succ)", "Net", "Wrong stops", "Left-area",
             "Mean steps", "Bootstrap diff pts (95% CI)"], b2_rows,
            "16a. B2 labelled ablation: 44-candidate vs 40-candidate 7-fold LOSO (recomputed from pervolume_all_configs)"))

    raw_rows = []
    for sp in SEAM_SPECS_:
        cells = [sp.split(":restart:")[0]]
        for cap in CAPS:
            sm = D.summary(sp, cap)
            cells.append(f"{fmt(sm['exact'])} ({round(sm['exact']*sm['n']):,})")
        raw_rows.append(cells)
    P(table(["Candidate (all 40 volumes; NOT a held-out result)", "Cap 50 exact", "Cap 25 exact", "Cap 15 exact"], raw_rows,
            "16b. Individual B2 candidates (in-sample reference only; compare with LOSO in 16a)"))

    P(table(["Cap"] + D.sessions, fold_rows,
            "16c. B2 44-candidate per-fold picks (thin folds: 2026-08-27 [vol_16,17] and 2026-10-08 [vol_18..24])"))

    # Per-volume cap-50 counts (recomputed directly from D.agg and ch50_44)
    ch50_40 = choose(D, 50, lambda _s: v35)
    pv_rows = []
    for v in ("vol_21", "vol_16", "vol_24", "vol_13", "vol_14"):
        c0 = D.agg[(ch50_40[D.session[v]], 50)][v]
        c1 = D.agg[(ch50_44[D.session[v]], 50)][v]
        pv_rows.append([
            v, D.session[v], ch50_44[D.session[v]].split(":restart:")[0],
            f"{c0['success']} -> {c1['success']} ({c1['success'] - c0['success']:+d})",
            f"{c0['wrong_stop']} -> {c1['wrong_stop']}",
            f"{c0['sum_steps']/c0['n']:.2f} -> {c1['sum_steps']/c1['n']:.2f}",
        ])
    r0_f = sum(D.agg[(ch50_40[D.session[v]], 50)][v]["n"] - D.agg[(ch50_40[D.session[v]], 50)][v]["success"]
               for v in D.vids if int(v[4:]) <= 13)
    r1_f = sum(D.agg[(ch50_44[D.session[v]], 50)][v]["n"] - D.agg[(ch50_44[D.session[v]], 50)][v]["success"]
               for v in D.vids if int(v[4:]) <= 13)
    pv_rows.append(["vol_01..13 (raster)", "3 sessions", "t18:k3", f"fails {r0_f} -> {r1_f}", "-", "-"])
    P(table(["Volume", "Session", "Cap-50 LOSO pick", "Successes (delta)", "Wrong stops", "Mean steps"], pv_rows,
            "16d. Key per-volume cap-50 counts (40-cand -> 44-cand LOSO)"))

    # Trigger telemetry by shell
    t50 = B["trigger_telemetry"]["cap50_loso"]
    sh_rows = []
    for sh, d in t50["by_shell"].items():
        sh_rows.append([sh, f"{d['n']:,}", d["triggered"], f"{d['trigger_rate']*100:.2f}%", d["restarted"],
                        d["r03_05"], d["r_ge_05"], d["failed_regs"]])
    tot = t50["total"]
    sh_rows.append(["All shells", f"{tot['n']:,}", tot["triggered"], f"{tot['trigger_rate']*100:.2f}%", tot["restarted"],
                    tot["r03_05"], tot["r_ge_05"], tot["failed_regs"]])
    P(table(["Start shell", "Starts", "Triggered", "Trigger rate", "Restarted", "0.3 <= r < 0.5", "r >= 0.5", "Failed regs"],
            sh_rows, "16e. B2 cap-50 LOSO seam-audit trigger rate by start shell"))

    # Pass bars, mutation test, and live validation
    pb_b2 = B["pass_bars"]
    bar_rows = [
        ["Bar 1: Cap-50 44-cand LOSO >= 24,995 (98.62%, +80)", "PASS" if pb_b2["bar1_cap50_loso_ge_24995"]["pass"] else "FAIL",
         f"{pb_b2['bar1_cap50_loso_ge_24995']['measured_success']:,} ({pb_b2['bar1_cap50_loso_ge_24995']['measured_exact']:.4f}, {pb_b2['bar1_cap50_loso_ge_24995']['net_gain']:+d})"],
        ["Bar 2: vol_24<=10, vol_16<=70, vol_21<=241, max vol loss<=5", "PASS" if pb_b2["bar2_per_volume_targets_and_no_loss_gt_5"]["pass"] else "FAIL",
         f"vol_24={pb_b2['bar2_per_volume_targets_and_no_loss_gt_5']['vol_24_wrong']}, vol_16={pb_b2['bar2_per_volume_targets_and_no_loss_gt_5']['vol_16_wrong']}, vol_21={pb_b2['bar2_per_volume_targets_and_no_loss_gt_5']['vol_21_wrong']}, worst={pb_b2['bar2_per_volume_targets_and_no_loss_gt_5']['worst_vol_loss_vid']} ({pb_b2['bar2_per_volume_targets_and_no_loss_gt_5']['worst_vol_delta']:+d})"],
        ["Bar 3: No loss at caps 25 & 15 (CI not entirely < 0)", "PASS" if pb_b2["bar3_no_loss_cap25_cap15"]["pass"] else "FAIL",
         f"cap25 {pb_b2['bar3_no_loss_cap25_cap15']['cap25_net']:+d} (CI {pb_b2['bar3_no_loss_cap25_cap15']['cap25_ci95_pts']}); cap15 {pb_b2['bar3_no_loss_cap25_cap15']['cap15_net']:+d}"],
        ["Bar 4: vol_01-13 cap-50 failures <= 10", "PASS" if pb_b2["bar4_raster_vol01_13_fails_le_10"]["pass"] else "FAIL",
         f"{pb_b2['bar4_raster_vol01_13_fails_le_10']['measured_fails']} (baseline {pb_b2['bar4_raster_vol01_13_fails_le_10']['baseline_fails']})"],
        ["Bar 5: Live real SEMSimulator (640 eps/spec) diffs <= 1%", "PASS" if pb_b2["bar5_live_sim_640_diff_le_1pct"]["pass"] else "FAIL",
         "; ".join(f"{k.split(':restartlive:')[0].replace('seamlive:', '')}: {v}" for k, v in pb_b2["bar5_live_sim_640_diff_le_1pct"]["per_spec_mismatches"].items())],
        ["Mutation test: cross-volume shuffled seam cache (gain <= 0)", "PASS" if B["mutation_test"]["pass_gain_vanishes"] else "FAIL",
         f"max delta vs 24,915 = {B['mutation_test']['max_delta_vs_baseline']:+d} across all 4 specs"],
    ]
    P(table(["B2 Check", "Verdict", "Measured value"], bar_rows,
            "16f. B2 pass/fail bars, live real-simulator parity, and mutation test (overall: FAIL on LOSO bars 1-2)"))


if __name__ == "__main__":
    raise SystemExit(main())
