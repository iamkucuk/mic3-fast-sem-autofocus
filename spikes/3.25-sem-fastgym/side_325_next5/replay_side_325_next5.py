#!/usr/bin/env python3
"""Offline, standard-library-only replay verifier for Track 3.25 side-325-next5
(Frozen Cap-25-only CNN-pm2 Reach-Clipped Warm-Start inside Unified; Test-14 + Full-40, development).

Usage:
  env -i PATH=/usr/bin:/bin /usr/bin/python3 spikes/3.25-sem-fastgym/side_325_next5/replay_side_325_next5.py --replay
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
NEXT4 = SPIKE / "side_325_next4"
if str(NEXT4) not in sys.path:
    sys.path.insert(0, str(NEXT4))

import replay_side_325_next4 as r4  # noqa: E402

LOGS = HERE / "logs"
TEST14 = tuple(range(18, 32))
FULL40 = tuple(range(1, 41))

TRACKED_FILES: tuple[str, ...] = (
    "PREREG_NEXT5.md",
    "unified_cnn_reachjump_cap25.py",
    "eval_side_325_next5.py",
    "logs/unified_baseline_full40_episodes.csv.gz",
    "logs/unified_cnn_reachjump_cap25_full40_episodes.csv.gz",
    "logs/eval_side_325_next5.json",
    "../side_325_next4/unified_cnn_reachjump.py",
    "../unified_3regime/logs/unified_3regime_episodes.csv.gz",
    "../pcp_fusion/vendor_pcp_c3_065f6f2.py",
    "../logs/volumes_meta.csv",
)


def paired_day_cluster_bootstrap(pa: dict, pb: dict, vols: tuple[int, ...], vol_day: dict[int, str], cap: int | None) -> dict[str, Any]:
    caps_use = r4.CAPS if cap is None else (cap,)
    by_day: dict[str, list[int]] = defaultdict(list)
    for v in vols:
        by_day[vol_day[v]].append(v)
    days = sorted(by_day)
    day_d = []
    for d_name in days:
        vs = by_day[d_name]
        ok_a = sum(pa[(c, v)][0] for c in caps_use for v in vs)
        ok_b = sum(pb[(c, v)][0] for c in caps_use for v in vs)
        nn = sum(pa[(c, v)][1] for c in caps_use for v in vs)
        day_d.append(100.0 * (ok_a - ok_b) / nn)
    rng = random.Random(r4.BOOT_SEED)
    k = len(day_d)
    means = sorted(sum(day_d[rng.randrange(k)] for _ in range(k)) / k for _ in range(r4.BOOT_N))
    return {
        "mean_pts": round(sum(day_d) / k, 2),
        "ci95_lo": round(means[int(0.025 * r4.BOOT_N)], 2),
        "ci95_hi": round(means[int(0.975 * r4.BOOT_N) - 1], 2),
    }


def compute(check_blind_looks: bool) -> dict[str, Any]:
    vol_day, t26_sess = r4.load_volumes_meta()
    uni_base = r4.read_ep_log(LOGS / "unified_baseline_full40_episodes.csv.gz", allow_test14=True, expected_rows=76038)
    uni_cand = r4.read_ep_log(LOGS / "unified_cnn_reachjump_cap25_full40_episodes.csv.gz", allow_test14=True, expected_rows=76038)
    committed_uni = r4.read_ep_log(SPIKE / "unified_3regime" / "logs" / "unified_3regime_episodes.csv.gz", allow_test14=True, expected_rows=76038)

    anchor_diffs = {"50": 0, "25": 0, "15": 0}
    cap50_diffs = 0
    cap15_diffs = 0
    for k, vb in uni_base.items():
        if vb != committed_uni[k]:
            anchor_diffs[str(k[0])] += 1
        if k not in uni_cand:
            r4.fail(f"Missing candidate episode key {k}")
        if k[0] == 50 and uni_cand[k] != vb:
            cap50_diffs += 1
        if k[0] == 15 and uni_cand[k] != vb:
            cap15_diffs += 1
    if any(anchor_diffs.values()):
        r4.fail(f"Anchor parity diffs vs committed unified_3regime: {anchor_diffs}")
    if cap50_diffs != 0 or cap15_diffs != 0:
        r4.fail(f"Cap-50/15 diffs: cap50={cap50_diffs}, cap15={cap15_diffs}")

    ev = json.loads((LOGS / "eval_side_325_next5.json").read_text(encoding="utf-8"))
    live = ev["live_unmemoized_verification"]
    live_keys = ("unified_baseline", "unified_cnn_reachjump_cap25", "unified_cnn_reachjump_cap25_diff")
    live_mism = sum(live[k]["mismatches"] for k in live_keys)
    live_eps = sum(live[k]["episodes"] for k in live_keys)
    if live_mism != 0:
        r4.fail(f"Live parity mismatches: {live_mism}")

    if check_blind_looks:
        bl_txt = (r4.REPO_ROOT / "BLIND_LOOKS.md").read_text(encoding="utf-8")
        fn = "unified_cnn_reachjump_cap25_full40_episodes.csv.gz"
        h = ev["output_sha256"][fn]
        if fn not in bl_txt or h not in bl_txt:
            r4.fail(f"BLIND_LOOKS.md missing {fn} with full SHA-256 {h}")

    arms = {"unified_baseline": uni_base, "unified_cnn_reachjump_cap25": uni_cand}
    pv = {n: r4.per_volume_stats(d) for n, d in arms.items()}

    splits = (("test14", TEST14), ("full40", FULL40), ("train26", r4.TRAIN26))
    tables: dict[str, Any] = {}
    for sp, vols in splits:
        tables[sp] = {}
        for arm in arms:
            cd = {}
            for c in r4.CAPS:
                ok, n, st, la = r4.pooled_cap(pv[arm], c, vols)
                cd[str(c)] = {"ok": ok, "n": n, "pct": round(100.0 * ok / n, 2), "mean_steps": round(st / n, 2), "left_area": la}
            ok3 = sum(cd[str(c)]["ok"] for c in r4.CAPS)
            n3 = sum(cd[str(c)]["n"] for c in r4.CAPS)
            la3 = sum(cd[str(c)]["left_area"] for c in r4.CAPS)
            cd["3cap_mean"] = {"ok": ok3, "n": n3, "pct": round(100.0 * ok3 / n3, 2), "left_area": la3}
            tables[sp][arm] = cd

    comp: dict[str, Any] = {}
    for sp, vols in splits:
        sd: dict[str, Any] = {}
        for c_key, c_val in (("50", 50), ("25", 25), ("15", 15), ("3cap_mean", None)):
            ta, tb = tables[sp]["unified_cnn_reachjump_cap25"][c_key], tables[sp]["unified_baseline"][c_key]
            pdiff = round(100.0 * (ta["ok"] - tb["ok"]) / ta["n"], 4)
            entry: dict[str, Any] = {
                "pooled_diff_pts": round(pdiff, 2),
                "raw_pooled_diff_pts": pdiff,
                "left_area_diff": ta["left_area"] - tb["left_area"],
                "vol_boot": r4.paired_vol_bootstrap(pv["unified_cnn_reachjump_cap25"], pv["unified_baseline"], c_val, vols),
                "ep_wald": r4.paired_episode_bootstrap(uni_cand, uni_base, vols, c_val),
            }
            if sp == "train26":
                entry["cv5_strat_boot"] = r4.session_stratified_cv5_bootstrap(
                    pv["unified_cnn_reachjump_cap25"], pv["unified_baseline"], t26_sess, c_val
                )
            if sp == "full40":
                entry["day_cluster_boot"] = paired_day_cluster_bootstrap(
                    pv["unified_cnn_reachjump_cap25"], pv["unified_baseline"], vols, vol_day, c_val
                )
            sd[c_key] = entry
        nz = {}
        for c in r4.CAPS:
            nz[str(c)] = [
                {
                    "vol": f"vol_{v:02d}",
                    "day": vol_day[v],
                    "base_ok": pv["unified_baseline"][(c, v)][0],
                    "cand_ok": pv["unified_cnn_reachjump_cap25"][(c, v)][0],
                    "n": pv["unified_cnn_reachjump_cap25"][(c, v)][1],
                    "diff_ep": pv["unified_cnn_reachjump_cap25"][(c, v)][0] - pv["unified_baseline"][(c, v)][0],
                    "diff_pts": round(
                        100.0 * (pv["unified_cnn_reachjump_cap25"][(c, v)][0] - pv["unified_baseline"][(c, v)][0]) / pv["unified_cnn_reachjump_cap25"][(c, v)][1],
                        2,
                    ),
                    "base_la": pv["unified_baseline"][(c, v)][3],
                    "cand_la": pv["unified_cnn_reachjump_cap25"][(c, v)][3],
                }
                for v in vols
                if pv["unified_cnn_reachjump_cap25"][(c, v)][0] != pv["unified_baseline"][(c, v)][0]
            ]
        sd["nonzero_volumes"] = nz
        comp[sp] = sd

    t14, f40 = comp["test14"], comp["full40"]
    gates = {
        "test14_cap25_pooled_gt_0": t14["25"]["raw_pooled_diff_pts"] > 0.0,
        "test14_cap25_vol_ci_lo_gt_0": t14["25"]["vol_boot"]["raw_ci95_lo"] > 0.0,
        "cap50_exact_zero_diff": cap50_diffs == 0,
        "cap15_exact_zero_diff": cap15_diffs == 0,
        "full40_cap25_pooled_gt_0": f40["25"]["raw_pooled_diff_pts"] > 0.0,
        "full40_cap25_vol_ci_lo_gt_0": f40["25"]["vol_boot"]["raw_ci95_lo"] > 0.0,
        "full40_3cap_vol_ci_lo_gt_0": f40["3cap_mean"]["vol_boot"]["raw_ci95_lo"] > 0.0,
        "anchor_parity_zero_diffs": not any(anchor_diffs.values()),
        "live_parity_zero_mismatches": live_mism == 0,
        "fail_loud_8_of_8": len(ev["fail_loud_checks"]) == 8,
    }
    verdict = "KEEP" if all(gates.values()) else "DO NOT KEEP"

    return {
        "study": "side-325-next5",
        "candidate": "unified_cnn_reachjump_cap25",
        "evidence_level": "development",
        "verdict": verdict,
        "gates": gates,
        "anchor_diffs": anchor_diffs,
        "cap50_diffs": cap50_diffs,
        "cap15_diffs": cap15_diffs,
        "live_parity": {
            "total_episodes": live_eps,
            "total_mismatches": live_mism,
            "base_episodes": live["unified_baseline"]["episodes"],
            "cand_episodes": live["unified_cnn_reachjump_cap25"]["episodes"],
            "diff_episodes": live["unified_cnn_reachjump_cap25_diff"]["episodes"],
            "ms_per_call_base": live["unified_baseline"]["ms_per_call"],
            "ms_per_call_cand": live["unified_cnn_reachjump_cap25"]["ms_per_call"],
        },
        "tables": tables,
        "comparison": comp,
    }


def print_report(res: dict[str, Any], n_files: int, elapsed: float) -> None:
    print(f"[PASS] SHA-256 verified on {n_files} tracked artifacts (side-325-next5, evidence={res['evidence_level']}).")
    lp = res["live_parity"]
    print(
        f"[PASS] Anchor diffs={res['anchor_diffs']} | Cap50 diffs={res['cap50_diffs']} | Cap15 diffs={res['cap15_diffs']} | "
        f"Live parity={lp['total_episodes']}/{lp['total_episodes']} ({lp['total_mismatches']} mismatches; "
        f"base={lp['base_episodes']}, cand={lp['cand_episodes']}, diff={lp['diff_episodes']}; "
        f"ms/call base={lp['ms_per_call_base']}, cand={lp['ms_per_call_cand']})"
    )
    print("=== Unified + Cap-25 CNN-pm2 Reach-Clipped Warm-Start vs Submitted Unified (development) ===")
    for sp in ("test14", "full40", "train26"):
        sd = res["comparison"][sp]
        tb, ta = res["tables"][sp]["unified_baseline"], res["tables"][sp]["unified_cnn_reachjump_cap25"]
        n_st = tb["50"]["n"]
        print(
            f"  [{sp.upper():7s} N={n_st:,}] Base: {tb['50']['pct']:.2f} / {tb['25']['pct']:.2f} / {tb['15']['pct']:.2f}% "
            f"(3-cap {tb['3cap_mean']['pct']:.2f}%) ({tb['50']['ok']}/{tb['25']['ok']}/{tb['15']['ok']}; "
            f"la={tb['50']['left_area']}/{tb['25']['left_area']}/{tb['15']['left_area']})"
        )
        print(
            f"  [{sp.upper():7s} N={n_st:,}] Cand: {ta['50']['pct']:.2f} / {ta['25']['pct']:.2f} / {ta['15']['pct']:.2f}% "
            f"(3-cap {ta['3cap_mean']['pct']:.2f}%) ({ta['50']['ok']}/{ta['25']['ok']}/{ta['15']['ok']}; "
            f"la={ta['50']['left_area']}/{ta['25']['left_area']}/{ta['15']['left_area']})"
        )
        for ck in ("50", "25", "15", "3cap_mean"):
            ce = sd[ck]
            vb, ew = ce["vol_boot"], ce["ep_wald"]
            extra = ""
            if "cv5_strat_boot" in ce:
                cv = ce["cv5_strat_boot"]
                extra = f" | cv5={cv['base_cv5_pct']:.2f}->{cv['cand_cv5_pct']:.2f} ({cv['diff_pts']:+.2f} [{cv['ci95_lo']:+.2f}, {cv['ci95_hi']:+.2f}])"
            if "day_cluster_boot" in ce:
                dc = ce["day_cluster_boot"]
                extra += f" | 7day=[{dc['ci95_lo']:+.2f}, {dc['ci95_hi']:+.2f}]"
            print(
                f"    cap={ck:9s}: pooled={ce['pooled_diff_pts']:+.2f} (W/L=+{ew['ep_wins']}/-{ew['ep_losses']}, net={ew['ep_net']:+d}, "
                f"epCI=[{ew['ci95_lo']:+.2f}, {ew['ci95_hi']:+.2f}], la_diff={ce['left_area_diff']:+d}) | "
                f"vol={vb['mean_pts']:+.2f} [{vb['ci95_lo']:+.2f}, {vb['ci95_hi']:+.2f}] W/T/L={vb['vols_wtl'][0]}/{vb['vols_wtl'][1]}/{vb['vols_wtl'][2]}{extra}"
            )
        nz25 = sd["nonzero_volumes"]["25"]
        if nz25:
            print(
                "    nonzero cap=25: "
                + ", ".join(
                    f"{x['vol']}:{x['base_ok']}->{x['cand_ok']}({x['diff_ep']:+d},{x['diff_pts']:+.2f}pp,la:{x['base_la']}->{x['cand_la']})"
                    for x in nz25
                )
            )
    print("=== PRE-REGISTERED GATES (PREREG_NEXT5.md) ===")
    for gk, gv in res["gates"].items():
        print(f"  {gk:32s}: {'PASS' if gv else 'FAIL'}")
    print(f"[ALL PASS] Replay verified in {elapsed:.2f}s (stdlib only). VERDICT: {res['verdict']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--skip-blind-looks-check", action="store_true")
    args = ap.parse_args()
    if not (args.write_manifest or args.replay):
        print(__doc__)
        return 2
    t0 = time.time()
    m_path = LOGS / "integrity_manifest_next5.json"
    e_path = LOGS / "expected_replay_next5.json"

    if args.write_manifest:
        man = {rel: r4.sha256_file((HERE / rel).resolve()) for rel in TRACKED_FILES}
        m_path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        res = compute(check_blind_looks=not args.skip_blind_looks_check)
        e_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print_report(res, len(man), time.time() - t0)
        return 0

    if not m_path.is_file() or not e_path.is_file():
        r4.fail(f"Missing manifest or expected file: {m_path}, {e_path}")
    man = json.loads(m_path.read_text(encoding="utf-8"))
    for rel in TRACKED_FILES:
        got = r4.sha256_file((HERE / rel).resolve())
        if got != man[rel]:
            r4.fail(f"SHA-256 TAMPER DETECTED on {rel}: expected {man[rel]}, got {got}")
    res = compute(check_blind_looks=not args.skip_blind_looks_check)
    exp = json.loads(e_path.read_text(encoding="utf-8"))
    if res != exp:
        r4.fail("Recomputed next5 replay results differ from pinned expected JSON")
    print_report(res, len(man), time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
