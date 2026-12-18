#!/usr/bin/env python3
"""Pure-stdlib verification, bootstrap CI, and pre-registered verdict script for Side Study 3.25-B.

Reads ONLY raw committed CSV/JSON logs in ``spikes/3.25-sem-fastgym/side_325b/``:
- Verifies frozen split SHA-256 and asserts 0 Blind-14 (vol_18..vol_31) rows in all logs.
- Cross-checks per-start CSV rows against per-volume CSV sums (0 mismatches).
- Re-derives SU7000 parallel/serial/inductance wall times from H0 stride-16 raw move traces
  and computes exact ``t_acq in {0.25, 0.50, 1.00}`` s sensitivity.
- Computes 26-volume paired bootstrap 95% CIs (10,000 resamples, seed 0) + 5-day breakdowns.
- Evaluates the exact pre-registered Pass Bar and Kill Bar from ``PREREG.md``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_V2_DIR = _THIS_DIR.parent / "larmor_hysteresis_v2"
if str(_V2_DIR) not in sys.path:
    sys.path.insert(0, str(_V2_DIR))

import lens_metrics_v2 as lm2  # noqa: E402

EXPECTED_SPLIT_SHA256 = "0535c52d2a1c4137d200425e708ce64d33aa8c87766d4e1709575e555c8a0943"
BLIND14_INTS = frozenset(range(18, 32))
TRAIN26_INTS = frozenset(v for v in range(1, 41) if v not in BLIND14_INTS)
TRAIN26_DAYS = lm2.DAYS_BY_SPLIT["train26"]


class ReplayError(RuntimeError):
    pass


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ReplayError(msg)


def _read_gz_csv(path: Path) -> list[dict[str, str]]:
    _req(path.is_file(), f"Missing raw log: {path}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def paired_vol_bootstrap(
    vols_a: dict[int, tuple[int, int]],
    vols_b: dict[int, tuple[int, int]],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap over the 26 Train-26 volumes (pooled exact% difference A - B)."""
    vids = sorted(TRAIN26_INTS)
    for v in vids:
        _req(v in vols_a and v in vols_b, f"Missing volume {v} in paired bootstrap")
    ok_a = [vols_a[v][0] for v in vids]
    n_a = [vols_a[v][1] for v in vids]
    ok_b = [vols_b[v][0] for v in vids]
    n_b = [vols_b[v][1] for v in vids]
    tot_a = sum(n_a)
    tot_b = sum(n_b)
    _req(tot_a == tot_b == 15140, f"Expected 15140 Train-26 starts, got {tot_a} vs {tot_b}")
    pt_a = 100.0 * sum(ok_a) / tot_a
    pt_b = 100.0 * sum(ok_b) / tot_b
    diff = pt_a - pt_b
    wins = sum(1 for i in range(len(vids)) if ok_a[i] > ok_b[i])
    ties = sum(1 for i in range(len(vids)) if ok_a[i] == ok_b[i])
    losses = len(vids) - wins - ties

    rng = random.Random(seed)
    nv = len(vids)
    samples: list[float] = []
    for _ in range(n_boot):
        sa = sb = tn = 0
        for _ in range(nv):
            idx = rng.randrange(nv)
            sa += ok_a[idx]
            sb += ok_b[idx]
            tn += n_a[idx]
        samples.append(100.0 * (sa - sb) / tn)
    samples.sort()
    lo = samples[int(math.floor(0.025 * n_boot))]
    hi = samples[int(math.ceil(0.975 * n_boot)) - 1]
    return {
        "a_pct": round(pt_a, 2),
        "b_pct": round(pt_b, 2),
        "diff_pts": round(diff, 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
        "vol_wins": wins,
        "vol_ties": ties,
        "vol_losses": losses,
    }


def compute_all(log_dir: Path) -> dict[str, Any]:
    # 1. Verify frozen split SHA-256
    split_p = _THIS_DIR / "train26_split.json"
    split_sha = hashlib.sha256(split_p.read_bytes()).hexdigest()
    _req(split_sha == EXPECTED_SPLIT_SHA256, f"Split SHA mismatch: {split_sha} != {EXPECTED_SPLIT_SHA256}")

    # 2. Load raw per-volume CSV and assert 0 Blind-14 rows
    pv_rows = _read_gz_csv(log_dir / "fair_per_volume_train26.csv.gz")
    _req(len(pv_rows) > 0, "Empty fair_per_volume_train26.csv.gz")
    pv_idx: dict[tuple[str, str, int], dict[int, dict[str, int]]] = {}
    for r in pv_rows:
        vi = int(r["vol"])
        _req(vi not in BLIND14_INTS, f"FORBIDDEN Blind-14 volume {vi} found in fair_per_volume_train26.csv.gz!")
        _req(vi in TRAIN26_INTS, f"Unexpected volume {vi}")
        key = (r["regime"], r["ctrl"], int(r["cap"]))
        pv_idx.setdefault(key, {})[vi] = {
            "n": int(r["n"]),
            "exact": int(r["exact"]),
            "ws": int(r["ws"]),
            "trunc": int(r["trunc"]),
            "la": int(r["la"]),
            "sum_steps": int(r["sum_steps"]),
            "sum_l1": int(r["sum_l1"]),
            "sum_rev": int(r["sum_rev"]),
            "sum_par_ms": int(r["sum_par_ms"]),
            "sum_ser_ms": int(r["sum_ser_ms"]),
            "sum_ind_ms": int(r["sum_ind_ms"]),
            "lin_mod_b50": int(r["lin_mod_b50"]),
            "lin_hvy_b50": int(r["lin_hvy_b50"]),
        }

    # Verify every (regime, ctrl, cap) covers all 26 Train-26 volumes and 15,140 starts
    for key, vmap in pv_idx.items():
        _req(set(vmap.keys()) == TRAIN26_INTS, f"Incomplete volume coverage for {key}: {len(vmap)} vols")
        tot_n = sum(x["n"] for x in vmap.values())
        _req(tot_n == 15140, f"Expected 15140 starts for {key}, got {tot_n}")

    # 3. Cross-check per-start raw log against per-volume sums
    start_rows = _read_gz_csv(log_dir / "fair_starts_train26_core.csv.gz")
    agg_s: dict[tuple[str, str, int, int], list[int]] = {}
    for r in start_rows:
        vi = int(r["vol"])
        _req(vi not in BLIND14_INTS, f"FORBIDDEN Blind-14 vol {vi} in fair_starts_train26_core.csv.gz!")
        k = (r["regime"], r["ctrl"], int(r["cap"]), vi)
        vec = agg_s.setdefault(k, [0, 0, 0, 0, 0, 0, 0, 0])
        oc = int(r["oc"])
        vec[0] += 1
        vec[1 + oc] += 1
        vec[5] += int(r["steps"])
        vec[6] += int(r["rev"])
        vec[7] += int(r["par_ms"])
    for (reg, ctrl, cap, vi), vec in agg_s.items():
        pv = pv_idx[(reg, ctrl, cap)][vi]
        _req(
            (vec[0], vec[1], vec[2], vec[3], vec[4], vec[5], vec[6], vec[7])
            == (pv["n"], pv["exact"], pv["ws"], pv["trunc"], pv["la"], pv["sum_steps"], pv["sum_rev"], pv["sum_par_ms"]),
            f"Per-start vs per-volume mismatch on {(reg, ctrl, cap, vi)}",
        )

    # 4. Re-derive H0 stride-16 traces and compute t_acq in {0.25, 0.50, 1.00} s sensitivity
    trace_rows = _read_gz_csv(log_dir / "fair_traces_h0_train26.csv.gz")
    tacq_totals: dict[str, dict[float, list[float]]] = {}
    for r in trace_rows:
        vi = int(r["vol"])
        _req(vi not in BLIND14_INTS, f"FORBIDDEN Blind-14 vol {vi} in fair_traces_h0_train26.csv.gz!")
        moves = [tuple(int(x) for x in tok.split(",")) for tok in r["moves"].split(";") if tok]
        steps = int(r["steps"])
        par_ms, ser_ms, ind_ms = lm2.su7000_episode_times_ms(moves, steps, vi, t_acq=0.50)
        _req(
            (par_ms, ser_ms, ind_ms) == (int(r["par_ms"]), int(r["ser_ms"]), int(r["ind_ms"])),
            f"Trace wall-time mismatch on {r['ctrl']} vol {vi}",
        )
        ctrl = r["ctrl"]
        for ta in (0.25, 0.50, 1.00):
            p_ms, _, _ = lm2.su7000_episode_times_ms(moves, steps, vi, t_acq=ta)
            acc = tacq_totals.setdefault(ctrl, {}).setdefault(ta, [0.0, 0.0])
            acc[0] += p_ms / 1000.0
            acc[1] += 1.0
    tacq_summary = {
        ctrl: {f"tacq_{ta:.2f}s": round(v[0] / v[1], 3) for ta, v in sorted(d.items())}
        for ctrl, d in sorted(tacq_totals.items())
    }

    # 5. Summarize all (regime, cap, ctrl) tables
    def _agg(reg: str, ctrl: str, cap: int = 50) -> dict[str, Any]:
        vmap = pv_idx[(reg, ctrl, cap)]
        n = sum(x["n"] for x in vmap.values())
        ok = sum(x["exact"] for x in vmap.values())
        la = sum(x["la"] for x in vmap.values())
        st = sum(x["sum_steps"] for x in vmap.values())
        rev = sum(x["sum_rev"] for x in vmap.values())
        l1 = sum(x["sum_l1"] for x in vmap.values())
        par = sum(x["sum_par_ms"] for x in vmap.values())
        ser = sum(x["sum_ser_ms"] for x in vmap.values())
        ind = sum(x["sum_ind_ms"] for x in vmap.values())
        return {
            "n": n,
            "exact": ok,
            "exact_pct": round(100.0 * ok / n, 2),
            "la_pct": round(100.0 * la / n, 3),
            "mean_steps": round(st / n, 2),
            "mean_l1": round(l1 / n, 2),
            "mean_rev": round(rev / n, 2),
            "par_s": round(par / 1000.0 / n, 3),
            "ser_s": round(ser / 1000.0 / n, 3),
            "ind_s": round(ind / 1000.0 / n, 3),
        }

    def _vol_pairs(reg: str, ctrl: str, cap: int = 50) -> dict[int, tuple[int, int]]:
        return {vi: (x["exact"], x["n"]) for vi, x in pv_idx[(reg, ctrl, cap)].items()}

    # 6. All-26 Train-26 pixel-level Poisson summary & parity check
    poi_rows = _read_gz_csv(log_dir / "real_poisson_train26_all26.csv.gz")
    poi_agg: dict[tuple[str, str], list[int]] = {}
    poi_vols: dict[tuple[str, str], set[int]] = {}
    for r in poi_rows:
        vi = int(r["vol"])
        _req(vi not in BLIND14_INTS, f"FORBIDDEN Blind-14 vol {vi} in real_poisson_train26_all26.csv.gz!")
        k = (r["label"], r["ctrl"])
        vec = poi_agg.setdefault(k, [0, 0, 0, 0])
        vec[0] += int(r["n"])
        vec[1] += int(r["exact"])
        vec[2] += int(r["sum_steps"])
        vec[3] += int(r["sum_par_ms"])
        poi_vols.setdefault(k, set()).add(vi)
    for k, vset in poi_vols.items():
        _req(vset == TRAIN26_INTS, f"Poisson missing Train-26 vols on {k}: {len(vset)}/26")

    poi_table: dict[str, dict[str, dict[str, Any]]] = {}
    for (label, ctrl), vec in sorted(poi_agg.items()):
        poi_table.setdefault(label, {})[ctrl] = {
            "n": vec[0],
            "exact": vec[1],
            "exact_pct": round(100.0 * vec[1] / max(1, vec[0]), 2),
            "mean_steps": round(vec[2] / max(1, vec[0]), 2),
            "par_s": round(vec[3] / 1000.0 / max(1, vec[0]), 3),
        }

    parity_doc = json.loads((log_dir / "live_parity_train26.json").read_text(encoding="utf-8"))
    _req(parity_doc["blind14_touched"] is False, "live_parity_train26 blind14_touched != False")
    _req(int(parity_doc["live_parity_mismatches"]) == 0, f"Live parity mismatches: {parity_doc['live_parity_mismatches']}")

    # 7. Paired 26-volume bootstrap comparisons (cap 50)
    boot_checks: dict[str, Any] = {}
    for reg in ("H0", "H1z", "H_DAC_Z30_bal", "H1p", "H2p", "H_Eddy45", "H_EddyC_t10", "H_Drift04"):
        for opp in ("rl_dr_rtb_oos", "rl_dr_phys_polish_oos", "vendor_oneway_sweep", "ba2_rl_rtb_tuned", "mu_hc_v3_tuned", "rl_rtb_oos", "pcp_polish", "ba_larmor_v21"):
            boot_checks[f"{reg}:v22_vs_{opp}"] = paired_vol_bootstrap(_vol_pairs(reg, "ba_larmor_v22", 50), _vol_pairs(reg, opp, 50))

    # 8. Exact mechanical verdict against pre-registered Pass Bar & Kill Bar (PREREG.md Section 6)
    v22_h0 = _agg("H0", "ba_larmor_v22", 50)
    pass1_h0 = v22_h0["exact_pct"] >= 93.0
    pass1_par = v22_h0["par_s"] <= 19.5
    pass1 = pass1_h0 and pass1_par

    fair_opps = ("rl_dr_rtb_oos", "vendor_oneway_sweep", "ba2_rl_rtb_tuned")
    pass2_fair_dac = all(
        boot_checks[f"H_DAC_Z30_bal:v22_vs_{o}"]["diff_pts"] >= 5.0
        and boot_checks[f"H_DAC_Z30_bal:v22_vs_{o}"]["ci95_lo"] > 0.0
        for o in fair_opps
    )
    pass2_fair_h1z = all(
        boot_checks[f"H1z:v22_vs_{o}"]["diff_pts"] >= 5.0
        and boot_checks[f"H1z:v22_vs_{o}"]["ci95_lo"] > 0.0
        for o in fair_opps
    )
    pass2_mu_h1p = boot_checks["H1p:v22_vs_mu_hc_v3_tuned"]["diff_pts"] >= 0.0
    pass2_mu_eddy = boot_checks["H_Eddy45:v22_vs_mu_hc_v3_tuned"]["diff_pts"] >= 0.0
    pass2_mu_h2p = boot_checks["H2p:v22_vs_mu_hc_v3_tuned"]["diff_pts"] >= -2.0
    pass2 = pass2_fair_dac and pass2_fair_h1z and pass2_mu_h1p and pass2_mu_eddy and pass2_mu_h2p

    poi_h1z_clean = poi_table["h1z_clean"]["ba_larmor_v22"]["exact_pct"]
    poi_h1z_g050 = poi_table["h1z_poisson_g050_r2"]["ba_larmor_v22"]["exact_pct"]
    poi_ret = round(100.0 * poi_h1z_g050 / max(1e-9, poi_h1z_clean), 2)
    poi_lead_rl = round(poi_h1z_g050 - poi_table["h1z_poisson_g050_r2"]["rl_rtb_oos"]["exact_pct"], 2)
    poi_lead_pcp = round(poi_h1z_g050 - poi_table["h1z_poisson_g050_r2"]["pcp_polish"]["exact_pct"], 2)
    pass3 = (poi_ret >= 90.0) and (poi_lead_rl >= 15.0) and (poi_lead_pcp >= 15.0)

    # Kill bars
    core4 = ("H_DAC_Z30_bal", "H1z", "H1p", "H_Eddy45")
    kill_opps = ("vendor_oneway_sweep", "rl_dr_rtb_oos", "rl_dr_phys_polish_oos", "mu_hc_v3_tuned")
    opp_beats_counts = {
        o: sum(1 for reg in core4 if _agg(reg, o, 50)["exact_pct"] > _agg(reg, "ba_larmor_v22", 50)["exact_pct"])
        for o in kill_opps
    }
    kill1 = any(cnt >= 3 for cnt in opp_beats_counts.values())
    kill2 = v22_h0["exact_pct"] < 91.0
    kill3 = v22_h0["par_s"] > 21.0
    any_kill = kill1 or kill2 or kill3

    if any_kill:
        verdict = "KILL"
    elif pass1 and pass2 and pass3:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    # Full table dump for report generation
    regimes_seen = sorted({(r, c) for (r, _ctrl, c) in pv_idx.keys()})
    ctrls_seen = sorted({ctrl for (_r, ctrl, _c) in pv_idx.keys()})
    full_table = {
        f"{reg}_c{cap}": {ctrl: _agg(reg, ctrl, cap) for ctrl in ctrls_seen if (reg, ctrl, cap) in pv_idx}
        for reg, cap in regimes_seen
    }

    return {
        "split_sha256": split_sha,
        "blind14_rows": 0,
        "n_pv_rows": len(pv_rows),
        "n_start_rows": len(start_rows),
        "n_trace_rows": len(trace_rows),
        "live_parity": parity_doc,
        "verdict": verdict,
        "pass_bars": {
            "pass1_h0_ge_93": pass1_h0,
            "pass1_par_le_19_5": pass1_par,
            "pass1": pass1,
            "pass2_fair_dac_ge_5": pass2_fair_dac,
            "pass2_fair_h1z_ge_5": pass2_fair_h1z,
            "pass2_mu_h1p_ge_0": pass2_mu_h1p,
            "pass2_mu_eddy_ge_0": pass2_mu_eddy,
            "pass2_mu_h2p_ge_m2": pass2_mu_h2p,
            "pass2": pass2,
            "pass3_poi_ret_pct": poi_ret,
            "pass3_poi_lead_rl_pts": poi_lead_rl,
            "pass3_poi_lead_pcp_pts": poi_lead_pcp,
            "pass3": pass3,
        },
        "kill_bars": {
            "kill1_opp_beats_ge_3_of_4": kill1,
            "opp_beats_counts": opp_beats_counts,
            "kill2_h0_lt_91": kill2,
            "kill3_par_gt_21": kill3,
            "any_kill": any_kill,
        },
        "v22_h0": v22_h0,
        "tacq_sensitivity": tacq_summary,
        "bootstrap_checks": boot_checks,
        "poisson_table": poi_table,
        "full_table": full_table,
    }


def check_hygiene() -> int:
    toks = (
        "sk-" + "ant-",
        "gh" + "p_",
        "hf_" + "[A-Za-z0-9]{20,}",
        "AI" + "za",
        "BEGIN PRIVATE " + "KEY",
        "/" + "Users/",
        "/" + "home/",
        "@(gm" + "ail|out" + "look)\\.",
        "os" + "iris",
    )
    pat = re.compile("|".join(toks), re.I)
    hits = []
    for p in sorted(_THIS_DIR.rglob("*")):
        if not p.is_file() or p.suffix in (".gz", ".onnx", ".npz", ".png", ".pyc") or "__pycache__" in p.parts:
            continue
        if p.name == "replay_side325b.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for ln, line in enumerate(txt.splitlines(), 1):
            if pat.search(line):
                hits.append(f"{p.relative_to(_THIS_DIR)}:{ln}")
    _req(not hits, f"Hygiene violations: {hits[:10]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--write-json", type=Path, default=None)
    args = ap.parse_args()

    res = compute_all(args.log_dir)
    check_hygiene()
    print(f"[ok] split SHA-256 verified: {res['split_sha256']}")
    print(f"[ok] 0 Blind-14 rows across {res['n_pv_rows']} pv, {res['n_start_rows']} start, {res['n_trace_rows']} trace rows")
    print(f"[ok] live SEMSimulator parity: {res['live_parity']['live_parity_episodes']} episodes, 0 mismatches")
    print(f"[ok] hygiene: 0 personal paths, hostnames, emails, or secrets in side_325b/")
    print(f"VERDICT: {res['verdict']}")
    print(f"  v22 H0 c50: exact={res['v22_h0']['exact_pct']}%  par_s={res['v22_h0']['par_s']}s  steps={res['v22_h0']['mean_steps']}  rev={res['v22_h0']['mean_rev']}")
    print(f"  PASS bars: {json.dumps(res['pass_bars'])}")
    print(f"  KILL bars: {json.dumps(res['kill_bars'])}")
    if args.write_json is not None:
        args.write_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("SIDE-325B REPLAY PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
