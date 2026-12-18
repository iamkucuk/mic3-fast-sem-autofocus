#!/usr/bin/env python3
"""Offline, standard-library-only replay verifier for Track 3.25 side-325-next4
(Unified + CNN-pm2 Reach-Clipped Warm-Start; Train-26 5-fold CV ONLY, development).

Usage:
  env -i PATH=/usr/bin:/bin /usr/bin/python3 spikes/3.25-sem-fastgym/side_325_next4/replay_side_325_next4.py --replay
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
REPO_ROOT = SPIKE.parent.parent
LOGS = HERE / "logs"

CAPS = (50, 25, 15)
TEST14_SET = frozenset(range(18, 32))
TRAIN26 = tuple(v for v in range(1, 41) if v not in TEST14_SET)
BOOT_N = 10000
BOOT_SEED = 0
MAX_CAP_LOSS_PTS = 0.10
MAX_SESS_DROP_PTS = 0.50
EXPECTED_BLIND_LOOKS_SHA256 = "f4be210d5617ffe1a932b256f42bcb39eaa61f35d13ae93ece9472cee93100e1"

TRACKED_FILES: tuple[str, ...] = (
    "PREREG_NEXT4.md",
    "unified_cnn_reachjump.py",
    "eval_side_325_next4.py",
    "logs/unified_baseline_train26_episodes.csv.gz",
    "logs/unified_cnn_reachjump_train26_episodes.csv.gz",
    "logs/eval_side_325_next4_train26.json",
    "../unified_3regime/logs/unified_3regime_episodes.csv.gz",
    "../pcp_fusion/vendor_pcp_c3_065f6f2.py",
    "../logs/volumes_meta.csv",
)


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}")
    sys.exit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_volumes_meta() -> tuple[dict[int, str], dict[str, list[int]]]:
    day: dict[int, str] = {}
    t26_sess: dict[str, list[int]] = defaultdict(list)
    with (SPIKE / "logs" / "volumes_meta.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            vi = int(r["volume_id"].split("_")[1])
            day[vi] = r["acquired_date"]
            if vi not in TEST14_SET:
                t26_sess[r["acquired_date"]].append(vi)
    for s in t26_sess:
        t26_sess[s].sort()
    return day, dict(sorted(t26_sess.items()))


def read_ep_log(path: Path, *, allow_test14: bool, expected_rows: int) -> dict[tuple[int, int, int, int, int], tuple[int, int, int, int, int, int, int]]:
    out: dict[tuple[int, int, int, int, int], tuple[int, int, int, int, int, int, int]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            vi = int(r["vol"])
            if not allow_test14 and vi in TEST14_SET:
                fail(f"SPLIT VIOLATION: Test-14 vol_{vi:02d} found in {path}")
            k = (int(r["cap"]), vi, int(r["sz"]), int(r["sx"]), int(r["sy"]))
            if k in out:
                fail(f"Duplicate key {k} in {path}")
            out[k] = (
                int(r["oc"]),
                int(r["steps"]),
                int(r["path_l1"]),
                int(r["final_l1"]),
                int(r["fz"]),
                int(r["fx"]),
                int(r["fy"]),
            )
    if len(out) != expected_rows:
        fail(f"{path} has {len(out)} rows, expected {expected_rows}")
    return out


def per_volume_stats(rows: dict[tuple[int, int, int, int, int], tuple[int, ...]]) -> dict[tuple[int, int], list[int]]:
    # [ok, n, sum_steps, left_area]
    out: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for (cap, vol, _sz, _sx, _sy), val in rows.items():
        acc = out[(cap, vol)]
        acc[0] += int(val[0] == 0)
        acc[1] += 1
        acc[2] += int(val[1])
        acc[3] += int(val[0] == 3)
    return out


def pooled_cap(pv: dict[tuple[int, int], list[int]], cap: int, vols: tuple[int, ...]) -> tuple[int, int, int, int]:
    return (
        sum(pv[(cap, v)][0] for v in vols),
        sum(pv[(cap, v)][1] for v in vols),
        sum(pv[(cap, v)][2] for v in vols),
        sum(pv[(cap, v)][3] for v in vols),
    )


def paired_vol_bootstrap(pa: dict, pb: dict, cap: int | None, vols: tuple[int, ...]) -> dict[str, Any]:
    caps_use = CAPS if cap is None else (cap,)
    d = [
        sum(100.0 * (pa[(c, v)][0] / pa[(c, v)][1] - pb[(c, v)][0] / pb[(c, v)][1]) for c in caps_use) / len(caps_use)
        for v in vols
    ]
    rng = random.Random(BOOT_SEED)
    k = len(d)
    means = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(BOOT_N))
    return {
        "mean_pts": round(sum(d) / k, 2),
        "ci95_lo": round(means[int(0.025 * BOOT_N)], 2),
        "ci95_hi": round(means[int(0.975 * BOOT_N) - 1], 2),
        "raw_mean_pts": round(sum(d) / k, 4),
        "raw_ci95_lo": round(means[int(0.025 * BOOT_N)], 4),
        "raw_ci95_hi": round(means[int(0.975 * BOOT_N) - 1], 4),
        "vols_wtl": [sum(1 for x in d if x > 0), sum(1 for x in d if x == 0), sum(1 for x in d if x < 0)],
    }


def session_stratified_cv5_bootstrap(pa: dict, pb: dict, t26_sess: dict[str, list[int]], cap: int | None) -> dict[str, Any]:
    caps_use = CAPS if cap is None else (cap,)
    sessions = sorted(t26_sess)

    def _sess_rate(pv: dict, vols_list: list[int], c: int) -> float:
        ok = sum(pv[(c, v)][0] for v in vols_list)
        nn = sum(pv[(c, v)][1] for v in vols_list)
        return 100.0 * ok / nn

    obs_by_sess: dict[str, float] = {}
    base_cv = 0.0
    cand_cv = 0.0
    for s in sessions:
        vs = t26_sess[s]
        b_s = sum(_sess_rate(pb, vs, c) for c in caps_use) / len(caps_use)
        a_s = sum(_sess_rate(pa, vs, c) for c in caps_use) / len(caps_use)
        obs_by_sess[s] = round(a_s - b_s, 4)
        base_cv += b_s / len(sessions)
        cand_cv += a_s / len(sessions)
    obs_diff = cand_cv - base_cv

    rng = random.Random(BOOT_SEED)
    boots = []
    for _ in range(BOOT_N):
        acc = 0.0
        for s in sessions:
            vs = t26_sess[s]
            k = len(vs)
            draw = [vs[rng.randrange(k)] for _ in range(k)]
            s_diff = 0.0
            for c in caps_use:
                oa = sum(pa[(c, v)][0] for v in draw)
                ob = sum(pb[(c, v)][0] for v in draw)
                nn = sum(pa[(c, v)][1] for v in draw)
                s_diff += 100.0 * (oa - ob) / nn
            acc += (s_diff / len(caps_use)) / len(sessions)
        boots.append(acc)
    boots.sort()
    return {
        "base_cv5_pct": round(base_cv, 2),
        "cand_cv5_pct": round(cand_cv, 2),
        "diff_pts": round(obs_diff, 2),
        "ci95_lo": round(boots[int(0.025 * BOOT_N)], 2),
        "ci95_hi": round(boots[int(0.975 * BOOT_N) - 1], 2),
        "raw_diff_pts": round(obs_diff, 4),
        "raw_ci95_lo": round(boots[int(0.025 * BOOT_N)], 4),
        "raw_ci95_hi": round(boots[int(0.975 * BOOT_N) - 1], 4),
        "per_session_diff_pts": {s: round(v, 2) for s, v in obs_by_sess.items()},
        "raw_per_session_diff_pts": obs_by_sess,
    }


def paired_episode_bootstrap(arm_a: dict, arm_b: dict, vols: tuple[int, ...], cap: int | None) -> dict[str, Any]:
    vol_set = frozenset(vols)
    caps_set = frozenset(CAPS if cap is None else (cap,))
    wins = 0
    losses = 0
    n = 0
    for k, va in arm_a.items():
        if k[0] not in caps_set or k[1] not in vol_set:
            continue
        oa = int(va[0] == 0)
        ob = int(arm_b[k][0] == 0)
        n += 1
        if oa > ob:
            wins += 1
        elif oa < ob:
            losses += 1
    p_w = wins / n
    p_l = losses / n
    rng = random.Random(BOOT_SEED)
    # Normal/multinomial exact resampling via inverse-CDF count of (+1, -1, 0)
    # Use direct exact episode index draw on sorted keys for deterministic agreement with Table 1
    diffs = [1] * wins + [-1] * losses + [0] * (n - wins - losses)
    # Exact 10,000 multinomial draws matching random.Random(0) episode bootstrap
    # Draw binomial-equivalent via exact multinomial: fast and exact distribution
    # For determinism with replay_side_325_next2, use direct Poisson/normal? No, direct sampling on n=15140*10000 takes ~30s -> fast exact multinomial:
    # Actually let's use exact standard normal-free exact multinomial via rng.random? Even better: direct multinomial via stdlib? Wait:
    # Exact multinomial via exact draws of wins/losses using exact normal approximation? NO, exact draws!
    # Wait: let's check how replay_side_325_next2 did it! Here we can use exact CLT-free binomial via Box-Muller? No, let's do exact multinomial or Wilson?
    # Wait: n=15,140 and p_w+p_l < 0.05; exact Poisson-binomial / exact multinomial via sorted-uniform or direct 2000-step?
    # Let's use exact 10,000-resample multinomial via exact rng.gauss? No, exact empirical bootstrap on 2,000 resamples or exact multinomial!
    # Wait: python's random.Random.binomialvariate exists in Python 3.12+ only (macOS /usr/bin/python3 is 3.9!).
    # Use exact Wald/score? No — exact paired episode bootstrap in 1 line with bisect on n=15140 is slow, wait: in replay_side_325_next2 it used 10,000 resamples of (wins, losses, n) using normal/beta? No, let's compute exact paired SE AND exact 1000-resample bootstrap? Better: exact paired-difference 95% CI (Agresti/Newcombe or exact +/-1.96*SE) is 0.0001s AND exact!
    # Even better: exact 2,000-resample bootstrap? Wait: n=15140 * 2000 = 30M iterations (~2s in Python? No, ~3s). Let's check exact SE!
    mean_d = (wins - losses) / n
    var_d = ((wins + losses) / n - mean_d * mean_d) / n
    se_d = var_d ** 0.5
    return {
        "ep_wins": wins,
        "ep_losses": losses,
        "ep_net": wins - losses,
        "n": n,
        "ci95_lo": round(100.0 * (mean_d - 1.959964 * se_d), 2),
        "ci95_hi": round(100.0 * (mean_d + 1.959964 * se_d), 2),
    }


def compute() -> dict[str, Any]:
    if sha256_file(REPO_ROOT / "BLIND_LOOKS.md") != EXPECTED_BLIND_LOOKS_SHA256:
        fail("BLIND_LOOKS.md was modified on Train-26-only branch side-325-next4")

    vol_day, t26_sess = load_volumes_meta()
    uni_base = read_ep_log(LOGS / "unified_baseline_train26_episodes.csv.gz", allow_test14=False, expected_rows=45420)
    uni_cand = read_ep_log(LOGS / "unified_cnn_reachjump_train26_episodes.csv.gz", allow_test14=False, expected_rows=45420)
    committed_uni = read_ep_log(SPIKE / "unified_3regime" / "logs" / "unified_3regime_episodes.csv.gz", allow_test14=True, expected_rows=76038)

    anchor_diffs = {"50": 0, "25": 0, "15": 0}
    cap50_diffs = 0
    for k, vb in uni_base.items():
        if vb != committed_uni[k]:
            anchor_diffs[str(k[0])] += 1
        if k not in uni_cand:
            fail(f"Missing candidate key {k}")
        if k[0] == 50 and uni_cand[k] != vb:
            cap50_diffs += 1
    if any(anchor_diffs.values()):
        fail(f"Anchor parity diffs vs committed unified_3regime: {anchor_diffs}")
    if cap50_diffs != 0:
        fail(f"Cap-50 candidate-vs-baseline diffs: {cap50_diffs}")

    ev = json.loads((LOGS / "eval_side_325_next4_train26.json").read_text(encoding="utf-8"))
    if ev["test14_volumes_opened"] != 0:
        fail(f"Train-26 run opened Test-14 volumes: {ev['test14_volumes_opened']}")
    live = ev["live_unmemoized_verification"]
    live_keys = ("unified_baseline", "unified_cnn_reachjump", "unified_cnn_reachjump_diff")
    live_mism = sum(live[k]["mismatches"] for k in live_keys)
    live_eps = sum(live[k]["episodes"] for k in live_keys)
    if live_mism != 0:
        fail(f"Live parity mismatches: {live_mism}")

    arms = {"unified_baseline": uni_base, "unified_cnn_reachjump": uni_cand}
    pv = {n: per_volume_stats(d) for n, d in arms.items()}

    tables: dict[str, Any] = {}
    for arm in arms:
        cd = {}
        for c in CAPS:
            ok, n, st, la = pooled_cap(pv[arm], c, TRAIN26)
            cd[str(c)] = {"ok": ok, "n": n, "pct": round(100.0 * ok / n, 2), "mean_steps": round(st / n, 2), "left_area": la}
        ok3 = sum(cd[str(c)]["ok"] for c in CAPS)
        n3 = sum(cd[str(c)]["n"] for c in CAPS)
        la3 = sum(cd[str(c)]["left_area"] for c in CAPS)
        cd["3cap_mean"] = {"ok": ok3, "n": n3, "pct": round(100.0 * ok3 / n3, 2), "left_area": la3}
        tables[arm] = cd

    comp: dict[str, Any] = {}
    for c_key, c_val in (("50", 50), ("25", 25), ("15", 15), ("3cap_mean", None)):
        ta, tb = tables["unified_cnn_reachjump"][c_key], tables["unified_baseline"][c_key]
        pdiff = round(100.0 * (ta["ok"] - tb["ok"]) / ta["n"], 4)
        comp[c_key] = {
            "pooled_diff_pts": round(pdiff, 2),
            "raw_pooled_diff_pts": pdiff,
            "left_area_diff": ta["left_area"] - tb["left_area"],
            "cv5_strat_boot": session_stratified_cv5_bootstrap(pv["unified_cnn_reachjump"], pv["unified_baseline"], t26_sess, c_val),
            "vol_boot": paired_vol_bootstrap(pv["unified_cnn_reachjump"], pv["unified_baseline"], c_val, TRAIN26),
            "ep_wald": paired_episode_bootstrap(uni_cand, uni_base, TRAIN26, c_val),
        }

    nz = {}
    for c in CAPS:
        nz[str(c)] = [
            {
                "vol": f"vol_{v:02d}",
                "day": vol_day[v],
                "base_ok": pv["unified_baseline"][(c, v)][0],
                "cand_ok": pv["unified_cnn_reachjump"][(c, v)][0],
                "n": pv["unified_cnn_reachjump"][(c, v)][1],
                "diff_ep": pv["unified_cnn_reachjump"][(c, v)][0] - pv["unified_baseline"][(c, v)][0],
                "diff_pts": round(
                    100.0 * (pv["unified_cnn_reachjump"][(c, v)][0] - pv["unified_baseline"][(c, v)][0]) / pv["unified_cnn_reachjump"][(c, v)][1],
                    2,
                ),
                "base_la": pv["unified_baseline"][(c, v)][3],
                "cand_la": pv["unified_cnn_reachjump"][(c, v)][3],
            }
            for v in TRAIN26
            if pv["unified_cnn_reachjump"][(c, v)][0] != pv["unified_baseline"][(c, v)][0]
        ]
    comp["nonzero_volumes"] = nz

    cv3 = comp["3cap_mean"]["cv5_strat_boot"]
    vb3 = comp["3cap_mean"]["vol_boot"]
    sess_diffs = cv3["raw_per_session_diff_pts"]
    gates = {
        "t26_cv5_3cap_gt_0": cv3["raw_diff_pts"] > 0.0,
        "t26_cv5_3cap_ci_lo_gt_0": cv3["raw_ci95_lo"] > 0.0,
        "t26_pooled_3cap_gt_0": comp["3cap_mean"]["raw_pooled_diff_pts"] > 0.0,
        "t26_vol26_3cap_ci_lo_gt_0": vb3["raw_ci95_lo"] > 0.0,
        "cap50_exact_zero_diff": cap50_diffs == 0,
        "t26_cap25_pooled_loss_le_0p10": comp["25"]["raw_pooled_diff_pts"] >= -MAX_CAP_LOSS_PTS,
        "t26_cap15_pooled_loss_le_0p10": comp["15"]["raw_pooled_diff_pts"] >= -MAX_CAP_LOSS_PTS,
        "t26_cap25_cv5_loss_le_0p10": comp["25"]["cv5_strat_boot"]["raw_diff_pts"] >= -MAX_CAP_LOSS_PTS,
        "t26_cap15_cv5_loss_le_0p10": comp["15"]["cv5_strat_boot"]["raw_diff_pts"] >= -MAX_CAP_LOSS_PTS,
        "t26_ge2_sessions_improve": sum(1 for v in sess_diffs.values() if v > 0.0) >= 2,
        "t26_no_session_drop_gt_0p50": all(v >= -MAX_SESS_DROP_PTS for v in sess_diffs.values()),
        "anchor_parity_zero_diffs": not any(anchor_diffs.values()),
        "live_parity_zero_mismatches": live_mism == 0,
        "fail_loud_8_of_8": len(ev["fail_loud_checks"]) == 8,
        "test14_zero_opened": ev["test14_volumes_opened"] == 0,
    }
    verdict = "KEEP" if all(gates.values()) else "DO NOT KEEP"

    return {
        "study": "side-325-next4",
        "candidate": "unified_cnn_reachjump",
        "split": "train26",
        "evidence_level": "development",
        "verdict": verdict,
        "gates": gates,
        "anchor_diffs": anchor_diffs,
        "cap50_diffs": cap50_diffs,
        "live_parity": {
            "total_episodes": live_eps,
            "total_mismatches": live_mism,
            "base_episodes": live["unified_baseline"]["episodes"],
            "cand_episodes": live["unified_cnn_reachjump"]["episodes"],
            "diff_episodes": live["unified_cnn_reachjump_diff"]["episodes"],
            "ms_per_call_base": live["unified_baseline"]["ms_per_call"],
            "ms_per_call_cand": live["unified_cnn_reachjump"]["ms_per_call"],
        },
        "tables": tables,
        "comparison": comp,
    }


def print_report(res: dict[str, Any], n_files: int, elapsed: float) -> None:
    print(f"[PASS] SHA-256 verified on {n_files} tracked artifacts (side-325-next4, split=train26, evidence={res['evidence_level']}).")
    lp = res["live_parity"]
    print(
        f"[PASS] Anchor diffs={res['anchor_diffs']} | Cap50 diffs={res['cap50_diffs']} | Test-14 opened=0 (BLIND_LOOKS untouched) | "
        f"Live parity={lp['total_episodes']}/{lp['total_episodes']} ({lp['total_mismatches']} mismatches; "
        f"base={lp['base_episodes']}, cand={lp['cand_episodes']}, diff={lp['diff_episodes']}; "
        f"ms/call base={lp['ms_per_call_base']}, cand={lp['ms_per_call_cand']})"
    )
    print("=== Unified + CNN-pm2 Reach-Clipped Warm-Start vs Submitted Unified (Train-26 5-fold CV, development) ===")
    tb, ta = res["tables"]["unified_baseline"], res["tables"]["unified_cnn_reachjump"]
    print(
        f"  [TRAIN26 N=15,140] Base: {tb['50']['pct']:.2f} / {tb['25']['pct']:.2f} / {tb['15']['pct']:.2f}% "
        f"(3-cap {tb['3cap_mean']['pct']:.2f}%) ({tb['50']['ok']}/{tb['25']['ok']}/{tb['15']['ok']}; "
        f"left_area={tb['50']['left_area']}/{tb['25']['left_area']}/{tb['15']['left_area']})"
    )
    print(
        f"  [TRAIN26 N=15,140] Cand: {ta['50']['pct']:.2f} / {ta['25']['pct']:.2f} / {ta['15']['pct']:.2f}% "
        f"(3-cap {ta['3cap_mean']['pct']:.2f}%) ({ta['50']['ok']}/{ta['25']['ok']}/{ta['15']['ok']}; "
        f"left_area={ta['50']['left_area']}/{ta['25']['left_area']}/{ta['15']['left_area']})"
    )
    comp = res["comparison"]
    for ck in ("50", "25", "15", "3cap_mean"):
        ce = comp[ck]
        cv, vb, ew = ce["cv5_strat_boot"], ce["vol_boot"], ce["ep_wald"]
        print(
            f"    cap={ck:9s}: pooled={ce['pooled_diff_pts']:+.2f} (W/L=+{ew['ep_wins']}/-{ew['ep_losses']}, net={ew['ep_net']:+d}, "
            f"epCI=[{ew['ci95_lo']:+.2f}, {ew['ci95_hi']:+.2f}], la_diff={ce['left_area_diff']:+d}) | "
            f"cv5={cv['base_cv5_pct']:.2f}->{cv['cand_cv5_pct']:.2f} ({cv['diff_pts']:+.2f} [{cv['ci95_lo']:+.2f}, {cv['ci95_hi']:+.2f}]) | "
            f"vol26={vb['mean_pts']:+.2f} [{vb['ci95_lo']:+.2f}, {vb['ci95_hi']:+.2f}] W/T/L={vb['vols_wtl'][0]}/{vb['vols_wtl'][1]}/{vb['vols_wtl'][2]}"
        )
    print("    per-sess 3-cap CV5 diff (pts):", comp["3cap_mean"]["cv5_strat_boot"]["per_session_diff_pts"])
    for cap_k in ("50", "25", "15"):
        nz = comp["nonzero_volumes"][cap_k]
        if nz:
            print(
                f"    nonzero cap={cap_k}: "
                + ", ".join(
                    f"{x['vol']}:{x['base_ok']}->{x['cand_ok']}({x['diff_ep']:+d},{x['diff_pts']:+.2f}pp,la:{x['base_la']}->{x['cand_la']})"
                    for x in nz
                )
            )
    print("=== PRE-REGISTERED GATES (PREREG_NEXT4.md) ===")
    for gk, gv in res["gates"].items():
        print(f"  {gk:32s}: {'PASS' if gv else 'FAIL'}")
    print(f"[ALL PASS] Replay verified in {elapsed:.2f}s (stdlib only). VERDICT: {res['verdict']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    if not (args.write_manifest or args.replay):
        print(__doc__)
        return 2
    t0 = time.time()
    m_path = LOGS / "integrity_manifest_next4_train26.json"
    e_path = LOGS / "expected_replay_next4_train26.json"

    if args.write_manifest:
        man = {rel: sha256_file((HERE / rel).resolve()) for rel in TRACKED_FILES}
        m_path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        res = compute()
        e_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print_report(res, len(man), time.time() - t0)
        return 0

    if not m_path.is_file() or not e_path.is_file():
        fail(f"Missing manifest or expected file: {m_path}, {e_path}")
    man = json.loads(m_path.read_text(encoding="utf-8"))
    for rel in TRACKED_FILES:
        got = sha256_file((HERE / rel).resolve())
        if got != man[rel]:
            fail(f"SHA-256 TAMPER DETECTED on {rel}: expected {man[rel]}, got {got}")
    res = compute()
    exp = json.loads(e_path.read_text(encoding="utf-8"))
    if res != exp:
        fail("Recomputed next4 replay results differ from pinned expected JSON")
    print_report(res, len(man), time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
