#!/usr/bin/env python3
"""Offline, standard-library-only replay of the unified 3-regime track.

Usage (no dataset, no NumPy, a few seconds):
    env -i /usr/bin/python3 spikes/3.25-sem-fastgym/unified_3regime/replay_unified_3regime.py --replay

Steps, each of which exits 1 on any mismatch:
  1. SHA-256 of every committed input: this track's code, pre-registration and logs, and
     the parent logs and frozen code it builds on.
  2. Re-derives the Train-26-only per-cap arm selection from the two parent episode logs
     (Blind-14 rows dropped while reading) and checks it against the committed JSON.
  3. Checks the unified controller's 76,038 episode rows against the parent arm logs
     (cap 50 vs System-1, caps 25 / 15 vs PCP-C3 -> PhysicsAFAS polish).
  4. Re-applies the pre-registered escape gate on the Train-26 rows of the escape episode
     log and checks the adoption decision.
  5. Recomputes every table (Blind-14, Full-40, Train-26, interior starts) and the paired
     volume-bootstrap intervals, and checks them against the expected values below.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
CAPS = (50, 25, 15)
BLIND14 = frozenset(range(18, 32))
TRAIN26 = tuple(v for v in range(1, 41) if v not in BLIND14)
ALL40 = tuple(range(1, 41))

# Paths relative to this directory -> SHA-256. Filled from the committed files.
SHA256: dict[str, str] = {'../controller.py': 'a22885403d8d3891be38d1ee6d80032e2057afd1a7b74ee57ba50f320090a892',
 '../jev_system1.py': '1525abd6c6c5817ec265f512dfd0a4ffab7ae7162f721391a1446561f6a01b3d',
 '../logs/jev_episodes.csv.gz': '75fdb4088f15b27d30d89246d6886b9a4d0def47f8b854d4d869f65a63b7a9a9',
 '../logs/volumes_meta.csv': 'f99a53e4448da91a34a0ed40662b3c7af30d5802077cb3e8dc4adf319f09b1e0',
 '../models/jev_system1_loso.json.gz': 'bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b',
 '../pcp_fusion/controllers.py': 'eb610f6d91cf4f7cdb0cd7fab43f260ab06cbb3d7865cd8d68541409a9bddd69',
 '../pcp_fusion/logs/pcp_polish_episodes.csv.gz': 'edb8de94c7d9ed5aa72eec40392984cb03623c13f858499f7d9ab077a85cd091',
 '../pcp_fusion/logs/regime_fusion_episodes.csv.gz': '87030114851946fddb76de1976d3dbf74e61614eec4e5ad68343ad4a53d7106e',
 '../pcp_fusion/logs/train26_handoff_tuning.json': '256fe8a75c982fb4531c82baed92cb8a17f6a8387c555705f1d40f34be7419f3',
 '../pcp_fusion/vendor_pcp_c3_065f6f2.py': '9727b78b92205df25e9c325e4dd2b0f5c64a02d71fc952ce96d5947a73f2e8ac',
 'controllers_u3.py': '120c59b56b565c302ea52f05203683dd91c6886bdc546913b384d32a9a5108c2',
 'escape_prereg.json': '5493ccb6c957952d82a58afab7724fcab5198c015e7e15058bcda8a32470b9aa',
 'eval_unified_3regime.py': 'ce1c6f42e3379f71f7aa2a60eeac167696775f493fdd2295f2d95e47fb9d3cd4',
 'logs/escape_ring_r3_xy_ee_episodes.csv.gz': '6047232e3e6c198a884f02cf15b8101c0488f6b99e47c2353725465ebf88b4a5',
 'logs/eval_unified_3regime.json': '34e95fdf801e9b97aaf546141f17cdc5c608075bd45ae1034a4d301bb1cc6773',
 'logs/train26_escape_tuning.json': '5428acca127b1ba503b0eea8c907625a053d27e803dd3a45412963e3c0eea689',
 'logs/train26_switch_selection.json': '768d8490722049a38237b7922ec60ad5b0118d054ed4baf110647320efb39775',
 'logs/unified_3regime_episodes.csv.gz': 'ade831e272138c16134e942e8c7955ce1fd5ce89ffa14da0c79039508e8e82b0',
 'select_switch_train26.py': '1c0c80fe1946e9d89ed114dc8a9375385cabccaf374b5f5647987ef436927228',
 'tune_escape_train26.py': '6bb45ebb11d061eb9085f7df86e924da7d111519830ab0c356071cada99c8c21'}

# Expected recomputed values (successes per split and cap), filled from the committed logs.
EXPECTED: dict[str, object] = {'bootstrap': {'blind14:escape-polish:15': [0.0, 0.0, 0.0],
               'blind14:escape-polish:25': [0.0, 0.0, 0.0],
               'blind14:escape-polish:50': [0.03, 0.0, 0.08],
               'blind14:unified-polish:15': [0.0, 0.0, 0.0],
               'blind14:unified-polish:25': [0.0, 0.0, 0.0],
               'blind14:unified-polish:50': [2.52, 0.09, 6.34],
               'blind14:unified-regime_fusion:15': [4.17, 0.0, 12.48],
               'blind14:unified-regime_fusion:25': [0.42, -1.51, 2.54],
               'blind14:unified-regime_fusion:50': [0.0, 0.0, 0.0],
               'blind14:unified-system1:15': [13.21, 3.95, 22.11],
               'blind14:unified-system1:25': [0.42, -1.51, 2.54],
               'blind14:unified-system1:50': [0.0, 0.0, 0.0],
               'full40:escape-polish:15': [0.0, 0.0, 0.0],
               'full40:escape-polish:25': [0.0, 0.0, 0.0],
               'full40:escape-polish:50': [0.26, 0.0, 0.75],
               'full40:unified-polish:15': [0.0, 0.0, 0.0],
               'full40:unified-polish:25': [0.0, 0.0, 0.0],
               'full40:unified-polish:50': [1.39, 0.0, 3.21],
               'full40:unified-regime_fusion:15': [1.46, 0.0, 4.38],
               'full40:unified-regime_fusion:25': [1.67, 0.25, 3.42],
               'full40:unified-regime_fusion:50': [0.0, 0.0, 0.0],
               'full40:unified-system1:15': [11.43, 7.1, 16.09],
               'full40:unified-system1:25': [1.67, 0.25, 3.42],
               'full40:unified-system1:50': [0.0, 0.0, 0.0]},
 'tables': {'blind14:all:escape': [9652, 9446, 8103, 10206],
            'blind14:all:polish': [9649, 9446, 8103, 10206],
            'blind14:all:regime_fusion': [9906, 9403, 7677, 10206],
            'blind14:all:system1': [9906, 9403, 6755, 10206],
            'blind14:all:unified': [9906, 9446, 8103, 10206],
            'blind14:interior:escape': [5382, 5325, 4864, 5670],
            'blind14:interior:polish': [5379, 5325, 4864, 5670],
            'blind14:interior:regime_fusion': [5552, 5309, 4578, 5670],
            'blind14:interior:system1': [5552, 5309, 3907, 5670],
            'blind14:interior:unified': [5552, 5325, 4864, 5670],
            'full40:all:escape': [24442, 24039, 21437, 25346],
            'full40:all:polish': [24367, 24039, 21437, 25346],
            'full40:all:regime_fusion': [24915, 23572, 21010, 25346],
            'full40:all:system1': [24915, 23572, 18328, 25346],
            'full40:all:unified': [24915, 24039, 21437, 25346],
            'full40:interior:escape': [13326, 13131, 11979, 13730],
            'full40:interior:polish': [13269, 13131, 11979, 13730],
            'full40:interior:regime_fusion': [13553, 12863, 11692, 13730],
            'full40:interior:system1': [13553, 12863, 10042, 13730],
            'full40:interior:unified': [13553, 13131, 11979, 13730],
            'train26:all:escape': [14790, 14593, 13334, 15140],
            'train26:all:polish': [14718, 14593, 13334, 15140],
            'train26:all:regime_fusion': [15009, 14169, 13333, 15140],
            'train26:all:system1': [15009, 14169, 11573, 15140],
            'train26:all:unified': [15009, 14593, 13334, 15140],
            'train26:interior:escape': [7944, 7806, 7115, 8060],
            'train26:interior:polish': [7890, 7806, 7115, 8060],
            'train26:interior:regime_fusion': [8001, 7554, 7114, 8060],
            'train26:interior:system1': [8001, 7554, 6135, 8060],
            'train26:interior:unified': [8001, 7806, 7115, 8060]},
 'unified_parent_diffs': {15: 0, 25: 0, 50: 0}}

ESC_NAME = "ring_r3_xy_ee"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    sys.exit(1)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gz(rel: str) -> list[dict[str, str]]:
    with gzip.open(HERE / rel, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def key(r: dict[str, str]) -> tuple[int, int, int, int, int]:
    return (int(r["cap"]), int(r["vol"]), int(r["sz"]), int(r["sx"]), int(r["sy"]))


def per_volume(rows: dict[tuple, int], stratum: dict[int, int] | None = None) -> dict[tuple[int, int], list[int]]:
    """(cap, vol) -> [successes, episodes]; ``stratum`` = grid half for interior filtering."""
    out: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    for (cap, vol, sz, _sx, _sy), oc in rows.items():
        if stratum is not None and abs(sz) > stratum[vol] - 2:
            continue
        c = out[(cap, vol)]
        c[0] += oc == 0
        c[1] += 1
    return out


def pooled(pv: dict, cap: int, vols: tuple[int, ...]) -> tuple[int, int]:
    return sum(pv[(cap, v)][0] for v in vols), sum(pv[(cap, v)][1] for v in vols)


def bootstrap(pa: dict, pb: dict, cap: int, vols: tuple[int, ...], n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Paired volume bootstrap of the unweighted mean per-volume exact-rate difference, in points."""
    d = [100.0 * (pa[(cap, v)][0] / pa[(cap, v)][1] - pb[(cap, v)][0] / pb[(cap, v)][1]) for v in vols]
    rng = random.Random(seed)
    k = len(d)
    means = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot))
    return round(sum(d) / k, 2), round(means[int(0.025 * n_boot)], 2), round(means[int(0.975 * n_boot) - 1], 2)


def main() -> int:
    if "--replay" not in sys.argv[1:]:
        print(__doc__)
        return 2

    # 1. Hashes.
    if not SHA256:
        fail("no SHA-256 table")
    for rel, exp in sorted(SHA256.items()):
        p = (HERE / rel).resolve()
        if not p.is_file():
            fail(f"missing {rel}")
        got = sha256(p)
        if got != exp:
            fail(f"SHA-256 mismatch {rel}: {got}")
    print(f"1. SHA-256 OK for {len(SHA256)} files")

    # Load episode logs: outcome per (cap, vol, sz, sx, sy).
    sys1_rows = read_gz("../logs/jev_episodes.csv.gz")
    sys1 = {key(r): int(r["oc"]) for r in sys1_rows}
    sys1_full = {key(r): (int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"])) for r in sys1_rows}
    pol_rows = read_gz("../pcp_fusion/logs/pcp_polish_episodes.csv.gz")
    pol = {key(r): int(r["oc"]) for r in pol_rows}
    pol_full = {key(r): (int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"]), int(r["fz"]), int(r["fx"]), int(r["fy"])) for r in pol_rows}
    rf = {key(r): int(r["oc"]) for r in read_gz("../pcp_fusion/logs/regime_fusion_episodes.csv.gz")}
    uni_rows = read_gz("logs/unified_3regime_episodes.csv.gz")
    uni = {key(r): int(r["oc"]) for r in uni_rows}
    esc_rows = read_gz(f"logs/escape_{ESC_NAME}_episodes.csv.gz")
    esc = {key(r): int(r["oc"]) for r in esc_rows}
    with (HERE / "../logs/volumes_meta.csv").open(newline="") as fh:
        half = {int(r["volume_id"].split("_")[1]): int(r["grid_size"]) // 2 for r in csv.DictReader(fh)}
    for name, d in (("system1", sys1), ("polish", pol), ("regime_fusion", rf), ("unified", uni), ("escape", esc)):
        if len(d) != 76038:
            fail(f"{name} has {len(d)} episodes, expected 76038")

    # 2. Train-26-only selection.
    sel = {}
    for cap in CAPS:
        sp = sum(1 for k, oc in pol.items() if k[0] == cap and k[1] not in BLIND14 and oc == 0)
        ss = sum(1 for k, oc in sys1.items() if k[0] == cap and k[1] not in BLIND14 and oc == 0)
        sel[cap] = ("polish" if sp > ss else "system1", sp, ss)
    committed = json.loads((HERE / "logs/train26_switch_selection.json").read_text())["selection"]
    for cap in CAPS:
        c = committed[str(cap)]
        if (c["arm"], c["success"]["polish"], c["success"]["system1"]) != sel[cap]:
            fail(f"selection mismatch at cap {cap}: {sel[cap]} vs {c}")
    if [sel[c][0] for c in (15, 25, 50)] != ["polish", "polish", "system1"]:
        fail(f"unexpected selection {sel}")
    print("2. Train-26 selection re-derived: " + ", ".join(f"cap {c} -> {sel[c][0]} ({sel[c][1]} vs {sel[c][2]})" for c in (15, 25, 50)))

    # 3. Unified rows vs parent arms.
    diffs = {50: 0, 25: 0, 15: 0}
    for r in uni_rows:
        k = key(r)
        bp = int(r["branch_polish"])
        if bp != (k[0] < 38):
            fail(f"branch flag wrong at {k}")
        if k[0] == 50:
            diffs[50] += (int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"])) != sys1_full[k]
        else:
            got = (int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"]), int(r["fz"]), int(r["fx"]), int(r["fy"]))
            diffs[k[0]] += got != pol_full[k]
    if diffs != EXPECTED["unified_parent_diffs"]:
        fail(f"unified vs parent diffs {diffs} != {EXPECTED['unified_parent_diffs']}")
    print(f"3. Unified vs parent arm logs: differing episodes cap50 {diffs[50]}, cap25 {diffs[25]}, cap15 {diffs[15]}")

    # 4. Escape gate on Train-26 rows.
    h2m = {c: 0 for c in CAPS}
    m2h = {c: 0 for c in CAPS}
    changed15 = 0
    la = {"esc": 0, "pol": 0}
    for r in esc_rows:
        k = key(r)
        if k[1] in BLIND14:
            continue
        a, b = pol[k], int(r["oc"])
        h2m[k[0]] += a == 0 and b != 0
        m2h[k[0]] += a != 0 and b == 0
        if k[0] == 15:
            changed15 += (b, int(r["steps"]), int(r["fz"]), int(r["fx"]), int(r["fy"])) != (pol_full[k][0], pol_full[k][1], *pol_full[k][4:])
        if k[0] == 50:
            la["esc"] += b == 3
            la["pol"] += a == 3
    checks = {
        "cap15_identical": changed15 == 0,
        "cap25_zero_hit_to_miss": h2m[25] == 0,
        "cap50_left_area_not_up": la["esc"] <= la["pol"],
        "cap50_net_gain_ge_15": m2h[50] - h2m[50] >= 15,
        "cap50_regress_le_10pct": h2m[50] <= 0.10 * m2h[50],
    }
    adopted = all(checks.values())
    tun = json.loads((HERE / "logs/train26_escape_tuning.json").read_text())
    if tun["gates"][ESC_NAME]["checks"] != checks or (tun["selected_and_adopted"] == ESC_NAME) != adopted:
        fail(f"escape gate mismatch: {checks} vs {tun['gates'][ESC_NAME]}")
    print(f"4. Escape {ESC_NAME} Train-26 gate: {checks} -> adopted={adopted}")
    fired_tight = sum(int(r["fired"]) for r in esc_rows if int(r["cap"]) in (15, 25))
    if fired_tight != 0:
        fail(f"escape fired {fired_tight} times at caps 15/25")
    ev = json.loads((HERE / "logs/eval_unified_3regime.json").read_text())
    lv = ev["live_unmemoized_verification"]
    par = ev["parity_vs_parent_logs"]
    if (lv["unified"]["mismatches"], lv["escape"]["mismatches"]) != (0, 0) or lv["unified"]["episodes"] != 216 or lv["escape"]["episodes"] != 270:
        fail(f"live verification record not clean: {lv}")
    if any(par[k][1] for k in ("cap50_vs_system1", "cap25_vs_polish", "cap15_vs_polish")):
        fail(f"parity record not clean: {par}")
    print(f"   escape fired 0 times at caps 15/25 on all 40 volumes, so unified + escape = unified episode for episode")
    print(f"   logged live un-memoized SEMSimulator check (not re-run here): unified 0/{lv['unified']['episodes']}, "
          f"escape 0/{lv['escape']['episodes']} mismatches ({lv['escape']['fired']} escape episodes fired)")

    # 5. Tables and intervals.
    arms = {"unified": uni, "regime_fusion": rf, "system1": sys1, "polish": pol, "escape": esc}
    pv_all = {n: per_volume(d) for n, d in arms.items()}
    pv_int = {n: per_volume(d, half) for n, d in arms.items()}
    got_tab: dict[str, dict[str, list[int]]] = {}
    for split, vols in (("blind14", tuple(sorted(BLIND14))), ("full40", ALL40), ("train26", TRAIN26)):
        for strat, pv in (("all", pv_all), ("interior", pv_int)):
            for n in arms:
                got_tab[f"{split}:{strat}:{n}"] = [pooled(pv[n], c, vols)[0] for c in CAPS] + [pooled(pv[n], 50, vols)[1]]
    if got_tab != EXPECTED["tables"]:
        for k in sorted(got_tab):
            if got_tab[k] != EXPECTED["tables"].get(k):
                print(f"  table {k}: got {got_tab[k]} expected {EXPECTED['tables'].get(k)}")
        fail("table mismatch")
    boots = {}
    for split, vols in (("blind14", tuple(sorted(BLIND14))), ("full40", ALL40)):
        for a_, b_ in (("unified", "regime_fusion"), ("unified", "system1"), ("unified", "polish"), ("escape", "polish")):
            for c in CAPS:
                boots[f"{split}:{a_}-{b_}:{c}"] = list(bootstrap(pv_all[a_], pv_all[b_], c, vols))
    if boots != EXPECTED["bootstrap"]:
        for k in sorted(boots):
            if boots[k] != EXPECTED["bootstrap"].get(k):
                print(f"  bootstrap {k}: got {boots[k]} expected {EXPECTED['bootstrap'].get(k)}")
        fail("bootstrap mismatch")

    print("5. Tables (exact-optimum successes, development, caps 50 / 25 / 15):")
    for split in ("blind14", "full40", "train26"):
        disp_split = "test14" if split == "blind14" else split
        for strat in ("all", "interior"):
            n_ = got_tab[f"{split}:{strat}:unified"][3]
            print(f"   {disp_split} {strat} ({n_} starts)")
            for n in arms:
                s = got_tab[f"{split}:{strat}:{n}"]
                print(f"     {n:14s} " + " / ".join(f"{100.0 * x / n_:.2f}%" for x in s[:3]) + f"  ({s[0]} / {s[1]} / {s[2]})")
    print("   paired volume bootstrap, mean per-volume diff in points [95% interval], 10,000 resamples, seed 0:")
    for k, v in boots.items():
        dk = k.replace("blind14:", "test14:")
        print(f"     {dk}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]")
    print("REPLAY OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
