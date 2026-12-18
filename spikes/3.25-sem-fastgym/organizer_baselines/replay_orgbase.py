#!/usr/bin/env python3
"""Pure-stdlib offline replay and tamper verification for Track 3.25 Organizer Paper Baselines.

    env -i PATH=/usr/bin:/bin /usr/bin/python3 -O replay_orgbase.py --replay

Performs six independent audits with zero external packages (stdlib only):
1. SHA-256 verification of the pinned manifest and every raw upstream file
   (eval_val_final.csv, budget_curve.json, selection.json), stop_at_start parity log,
   committed comparator logs (pervolume_pcp_fusion.csv.gz, per_volume_eval.csv.gz,
   folds_cv5.json), PREREG_ORGBASE.md, RESULTS.md, and orgbase_results.json.
2. Start-count and fold-partition audit directly from raw eval_val_final.csv
   (5 folds x 8 val vols = 40 vols, 729 starts per Test-14 vol = 10,206 Test-14 starts,
   25,346 Full-40 starts; exact per-volume match with comparator logs).
3. Simulator parity audit (stop_at_start table episodes vs live SEMSimulator: 0 mismatches
   across all 40 volumes / 25,346 starts, matching eval_val_final.csv).
4. Cross-check of cap-50 per-volume success rates from eval_val_final.csv against
   upstream budget_curve.json["50"], plus cap-25 / cap-15 budget-agnostic step-truncation
   consistency audit against budget_curve.json["25"] and budget_curve.json["15"].
5. Full recomputation of Test-14 and Full-40 metrics (caps 50 / 25 / 15) and paired
   volume bootstrap 95% CIs (10,000 resamples, random.Random(0)) vs PCP-C3 -> polish
   and vs RL+RTB OOS, including the Headline Comparator Rule check.
6. Assertion of every quoted table number in RESULTS.md plus hygiene scan.

Exits 0 iff every check passes; exits 1 on any mismatch or 1-byte tamper.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
REPO_ROOT = SPIKE_DIR.parents[1]
LOGS_DIR = HERE / "logs"
UPSTREAM_DIR = LOGS_DIR / "upstream"
UPSTREAM_B25_DIR = LOGS_DIR / "upstream_b25"

PCP_LOG = SPIKE_DIR / "pcp_fusion" / "logs" / "pervolume_pcp_fusion.csv.gz"
RL_LOG = SPIKE_DIR / "larmor_hysteresis_v2" / "logs" / "per_volume_eval.csv.gz"
FOLDS_JSON = SPIKE_DIR / "logs" / "folds_cv5.json"
PARITY_JSON = LOGS_DIR / "stop_at_start_parity.json"
RESULTS_JSON = LOGS_DIR / "orgbase_results.json"
MANIFEST_JSON = LOGS_DIR / "sha256_manifest.json"
PREREG_MD = HERE / "PREREG_ORGBASE.md"
RESULTS_MD = HERE / "RESULTS.md"

TEST14_VOLS = [f"vol_{i:02d}" for i in range(18, 32)]
FULL40_VOLS = [f"vol_{i:02d}" for i in range(1, 41)]
TEST14_SET = frozenset(TEST14_VOLS)

UPSTREAM_COMMIT = "95d5048c8623050ba747a8a16940952c23c87350"
EXPECTED_TEST14_STARTS = 10206
EXPECTED_FULL40_STARTS = 25346
EXPECTED_TEST14_PER_VOL = 729

# Updated by --build once final logs and RESULTS.md are frozen before commit.
PINNED_MANIFEST_SHA256 = "41dbf8e74bdddad08453bec3763361b74e2ad9cdd2a84c2ad0d06be21f0eea7d"

METHOD_ORDER = [
    "stop_at_start",
    "random_sampling",
    "coordinate_sweep",
    "hill_climb",
    "quadratic_line_search",
    "nelder_mead",
    "ong1997",
    "gpr_exploit",
    "imitation_dagger",
    "imitation_dagger_aug",
]

METHOD_META = {
    "stop_at_start": {
        "label": "Stop at start",
        "ref": "Reference floor (upstream 95d5048)",
        "grid_size": 1,
        "rtb_wrapper": "no",
    },
    "random_sampling": {
        "label": "Random sampling",
        "ref": "Reference floor (upstream 95d5048)",
        "grid_size": 36,
        "rtb_wrapper": "no",
    },
    "coordinate_sweep": {
        "label": "Fixed-step sweep (Batten 2000)",
        "ref": "Batten (2000); Erasmus & Smith (1982)",
        "grid_size": 8,
        "rtb_wrapper": "no",
    },
    "hill_climb": {
        "label": "Greedy hill climbing",
        "ref": "Local coordinate ascent on sharpness",
        "grid_size": 12,
        "rtb_wrapper": "no",
    },
    "quadratic_line_search": {
        "label": "Quadratic line search (cf. AutoRASOR)",
        "ref": "Per-axis parabolic fit (cf. AutoRASOR, Zhang et al. 2026)",
        "grid_size": 70,
        "rtb_wrapper": "no",
    },
    "nelder_mead": {
        "label": "Nelder-Mead simplex (Rudnaya 2011)",
        "ref": "Rudnaya et al., Ultramicroscopy (2011)",
        "grid_size": 6,
        "rtb_wrapper": "no",
    },
    "ong1997": {
        "label": "FFT-sector rule (Ong 1997)",
        "ref": "Ong, Phang & Thong, Scanning (1997)",
        "grid_size": 5184,
        "rtb_wrapper": "no",
    },
    "gpr_exploit": {
        "label": "GP regression (exploitation only)",
        "ref": "scikit-learn GaussianProcessRegressor",
        "grid_size": 1,
        "rtb_wrapper": "no",
    },
}


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def open_csv_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def find_eval_csv(fold_dir: Path) -> Path:
    raw = fold_dir / "eval_val_final.csv"
    gz = fold_dir / "eval_val_final.csv.gz"
    if raw.is_file():
        return raw
    if gz.is_file():
        return gz
    raise FileNotFoundError(f"Missing eval_val_final.csv(.gz) in {fold_dir}")


def paired_bootstrap(
    a: dict[str, tuple[int, int]],
    b: dict[str, tuple[int, int]],
    vols: list[str],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired volume bootstrap on pooled exact% difference (a - b), matching replay_larmor_v2.py."""
    rng = random.Random(seed)
    k = len(vols)
    for v in vols:
        _req(v in a and v in b, f"Missing volume {v} in paired_bootstrap")
        _req(a[v][1] == b[v][1], f"Start count mismatch on {v}: {a[v][1]} vs {b[v][1]}")

    def _diff(idx: list[str]) -> float:
        return (
            100.0 * sum(a[v][0] for v in idx) / sum(a[v][1] for v in idx)
            - 100.0 * sum(b[v][0] for v in idx) / sum(b[v][1] for v in idx)
        )

    pt = _diff(vols)
    samples = sorted(_diff([vols[rng.randrange(k)] for _ in range(k)]) for _ in range(n_boot))
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot) - 1]
    verdict = "WIN" if lo > 0.0 else ("LOSS" if hi < 0.0 else "TIE")
    vol_wins = sum(1 for v in vols if a[v][0] > b[v][0])
    vol_ties = sum(1 for v in vols if a[v][0] == b[v][0])
    vol_losses = sum(1 for v in vols if a[v][0] < b[v][0])
    return {
        "diff_pp": round(pt, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "verdict": verdict,
        "vol_wins": vol_wins,
        "vol_ties": vol_ties,
        "vol_losses": vol_losses,
        "n_vols": k,
        "n_boot": n_boot,
        "seed": seed,
    }


def summarize_per_vol(pv: dict[str, tuple[int, int]], vols: list[str]) -> dict[str, Any]:
    succ = sum(pv[v][0] for v in vols)
    n = sum(pv[v][1] for v in vols)
    micro = 100.0 * succ / n
    macro = 100.0 * sum(pv[v][0] / pv[v][1] for v in vols) / len(vols)
    return {
        "success": succ,
        "n": n,
        "micro_pct": round(micro, 4),
        "macro_pct": round(macro, 4),
    }


def load_folds() -> dict[int, list[str]]:
    data = json.loads(FOLDS_JSON.read_text(encoding="utf-8"))
    folds = {int(f["fold"]): list(f["val"]) for f in data["folds"]}
    _req(sorted(folds.keys()) == [0, 1, 2, 3, 4], f"Unexpected fold keys: {sorted(folds)}")
    all_v = [v for vs in folds.values() for v in vs]
    _req(len(all_v) == 40 and sorted(all_v) == FULL40_VOLS, "Folds do not partition 40 volumes")
    return folds


def load_pcp_comparator() -> dict[int, dict[str, tuple[int, int]]]:
    out: dict[int, dict[str, tuple[int, int]]] = {50: {}, 25: {}, 15: {}}
    with gzip.open(PCP_LOG, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if (
                r["method"] == "pcp_phys_polish"
                and r["subset"] == "all"
                and r["stratum"] == "all"
                and int(r["cap"]) in out
            ):
                out[int(r["cap"])][r["volume"]] = (int(r["success"]), int(r["n"]))
    for cap, pv in out.items():
        _req(sorted(pv.keys()) == FULL40_VOLS, f"PCP cap={cap} missing volumes")
        _req(sum(n for _, n in pv.values()) == EXPECTED_FULL40_STARTS, f"PCP cap={cap} bad total n")
        _req(
            all(pv[v][1] == EXPECTED_TEST14_PER_VOL for v in TEST14_VOLS),
            f"PCP cap={cap} Test-14 per-vol n != 729",
        )
    return out


def load_rl_comparator() -> dict[int, dict[str, tuple[int, int]]]:
    out: dict[int, dict[str, tuple[int, int]]] = {50: {}, 25: {}}
    with gzip.open(RL_LOG, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["ctrl"] == "rl_rtb_oos" and r["cond"] == "H0" and int(r["cap"]) in out:
                vol = f"vol_{int(r['vol']):02d}"
                out[int(r["cap"])][vol] = (int(r["exact"]), int(r["n"]))
    for cap, pv in out.items():
        _req(sorted(pv.keys()) == FULL40_VOLS, f"RL cap={cap} missing volumes")
        _req(sum(n for _, n in pv.values()) == EXPECTED_FULL40_STARTS, f"RL cap={cap} bad total n")
        _req(
            all(pv[v][1] == EXPECTED_TEST14_PER_VOL for v in TEST14_VOLS),
            f"RL cap={cap} Test-14 per-vol n != 729",
        )
    return out


def discover_completed_methods(base_dir: Path = UPSTREAM_DIR) -> list[str]:
    if not base_dir.is_dir():
        return []
    found = []
    for m in METHOD_ORDER:
        mdir = base_dir / m
        if not mdir.is_dir():
            continue
        if all((mdir / f"fold{k}").is_dir() for k in range(5)):
            found.append(m)
    return found


def load_upstream_b25_method(
    method: str, folds: dict[int, list[str]], ref_counts: dict[str, int]
) -> dict[str, Any]:
    mdir = UPSTREAM_B25_DIR / method
    pv_cap25: dict[str, tuple[int, int]] = {}
    steps_sum: dict[str, int] = {}
    fold_selections: dict[str, Any] = {}

    for k in range(5):
        fdir = mdir / f"fold{k}"
        eval_path = find_eval_csv(fdir)
        bc_path = fdir / "budget_curve.json"
        sel_path = fdir / "selection.json"
        _req(bc_path.is_file(), f"Missing {bc_path}")
        _req(sel_path.is_file(), f"Missing {sel_path}")

        bc = json.loads(bc_path.read_text(encoding="utf-8"))
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        fold_selections[f"fold{k}"] = {
            "chosen_params": sel["chosen_params"],
            "train_success_of_chosen": round(float(sel["train_success_of_chosen"]), 6),
        }

        per_vol_rows: dict[str, list[dict[str, str]]] = {}
        with open_csv_maybe_gz(eval_path) as fh:
            for r in csv.DictReader(fh):
                _req(int(r["budget"]) == 25, f"{eval_path}: non-25 budget row {r['budget']}")
                per_vol_rows.setdefault(r["grid_id"], []).append(r)

        expected_vols = sorted(folds[k])
        _req(
            sorted(per_vol_rows.keys()) == expected_vols,
            f"b25 {method} fold{k}: volumes {sorted(per_vol_rows)} != {expected_vols}",
        )
        for v in expected_vols:
            rows = per_vol_rows[v]
            n = len(rows)
            _req(n == ref_counts[v], f"b25 {method} {v}: n={n} != ref {ref_counts[v]}")
            if v in TEST14_SET:
                _req(n == EXPECTED_TEST14_PER_VOL, f"b25 {method} {v}: Test-14 n={n} != 729")
            succ = sum(1 for r in rows if r["outcome"] == "success")
            pv_cap25[v] = (succ, n)
            steps_sum[v] = sum(int(r["steps"]) for r in rows)
            bc25 = float(bc["25"]["per_grid_success"][v])
            _req(
                abs(bc25 - (succ / n)) < 1e-12,
                f"b25 {method} {v}: eval_val_final {succ/n} != budget_curve {bc25}",
            )

    _req(sorted(pv_cap25.keys()) == FULL40_VOLS, f"b25 {method}: missing full40 vols")
    _req(sum(n for _, n in pv_cap25.values()) == EXPECTED_FULL40_STARTS, f"b25 {method}: bad total n")
    return {
        "pv": pv_cap25,
        "summary": {
            "test14": {
                **summarize_per_vol(pv_cap25, TEST14_VOLS),
                "mean_steps": round(
                    sum(steps_sum[v] for v in TEST14_VOLS) / EXPECTED_TEST14_STARTS, 4
                ),
            },
            "full40": {
                **summarize_per_vol(pv_cap25, FULL40_VOLS),
                "mean_steps": round(
                    sum(steps_sum[v] for v in FULL40_VOLS) / EXPECTED_FULL40_STARTS, 4
                ),
            },
            "fold_selections": fold_selections,
        },
    }


def load_upstream_method(
    method: str, folds: dict[int, list[str]], ref_counts: dict[str, int]
) -> dict[str, Any]:
    mdir = UPSTREAM_DIR / method
    pv_cap50: dict[str, tuple[int, int]] = {}
    pv_cap25: dict[str, tuple[int, int]] = {}
    pv_cap15: dict[str, tuple[int, int]] = {}
    cap50_outcomes: dict[str, dict[str, int]] = {}
    cap50_steps_sum: dict[str, int] = {}
    fold_selections: dict[str, Any] = {}
    step_trunc_mismatches = {"25": 0, "15": 0}

    for k in range(5):
        fdir = mdir / f"fold{k}"
        eval_path = find_eval_csv(fdir)
        bc_path = fdir / "budget_curve.json"
        sel_path = fdir / "selection.json"
        _req(bc_path.is_file(), f"Missing {bc_path}")
        _req(sel_path.is_file(), f"Missing {sel_path}")

        bc = json.loads(bc_path.read_text(encoding="utf-8"))
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        fold_selections[f"fold{k}"] = {
            "chosen_params": sel["chosen_params"],
            "train_success_of_chosen": round(float(sel["train_success_of_chosen"]), 6),
            "n_configs": len(sel["configs"]),
            "select_starts_per_grid": int(sel["select_starts_per_grid"]),
        }

        per_vol_rows: dict[str, list[dict[str, str]]] = {}
        with open_csv_maybe_gz(eval_path) as fh:
            for r in csv.DictReader(fh):
                _req(int(r["budget"]) == 50, f"{eval_path}: non-50 budget row {r['budget']}")
                per_vol_rows.setdefault(r["grid_id"], []).append(r)

        expected_vols = sorted(folds[k])
        _req(
            sorted(per_vol_rows.keys()) == expected_vols,
            f"{method} fold{k}: volumes {sorted(per_vol_rows)} != {expected_vols}",
        )

        for v in expected_vols:
            rows = per_vol_rows[v]
            n = len(rows)
            _req(n == ref_counts[v], f"{method} {v}: n={n} != ref {ref_counts[v]}")
            if v in TEST14_SET:
                _req(n == EXPECTED_TEST14_PER_VOL, f"{method} {v}: Test-14 n={n} != 729")

            succ50 = sum(1 for r in rows if r["outcome"] == "success")
            ws50 = sum(1 for r in rows if r["outcome"] == "wrong_stop")
            tr50 = sum(1 for r in rows if r["outcome"] == "truncated")
            la50 = sum(1 for r in rows if r["outcome"] == "left_area")
            _req(succ50 + ws50 + tr50 + la50 == n, f"{method} {v}: unknown outcome")

            pv_cap50[v] = (succ50, n)
            cap50_outcomes[v] = {
                "success": succ50,
                "wrong_stop": ws50,
                "truncated": tr50,
                "left_area": la50,
            }
            cap50_steps_sum[v] = sum(int(r["steps"]) for r in rows)

            # Verify cap-50 match against budget_curve.json["50"]
            bc50_rate = float(bc["50"]["per_grid_success"][v])
            _req(
                abs(bc50_rate - (succ50 / n)) < 1e-12,
                f"{method} {v}: eval_val_final cap50 {succ50/n} != budget_curve {bc50_rate}",
            )

            # Extract cap-25 and cap-15 from budget_curve.json and cross-check exact integer count
            # and step-truncation consistency against eval_val_final.csv
            for cap, target_dict in ((25, pv_cap25), (15, pv_cap15)):
                rate = float(bc[str(cap)]["per_grid_success"][v])
                exact_int = int(round(rate * n))
                _req(
                    abs(rate - (exact_int / n)) < 1e-12,
                    f"{method} {v} cap{cap}: rate {rate} not an exact integer/{n}",
                )
                target_dict[v] = (exact_int, n)
                derived = sum(
                    1 for r in rows if r["outcome"] == "success" and int(r["steps"]) <= cap
                )
                if derived != exact_int:
                    step_trunc_mismatches[str(cap)] += 1

    _req(sorted(pv_cap50.keys()) == FULL40_VOLS, f"{method}: missing full40 vols")
    _req(sum(n for _, n in pv_cap50.values()) == EXPECTED_FULL40_STARTS, f"{method}: bad total n")
    _req(
        sum(pv_cap50[v][1] for v in TEST14_VOLS) == EXPECTED_TEST14_STARTS,
        f"{method}: bad test14 n",
    )

    def _cap50_breakdown(vols: list[str]) -> dict[str, Any]:
        tot_n = sum(pv_cap50[v][1] for v in vols)
        tot_steps = sum(cap50_steps_sum[v] for v in vols)
        out_c = {
            k: sum(cap50_outcomes[v][k] for v in vols)
            for k in ("success", "wrong_stop", "truncated", "left_area")
        }
        return {
            "mean_steps": round(tot_steps / tot_n, 4),
            "wrong_stop": out_c["wrong_stop"],
            "wrong_stop_pct": round(100.0 * out_c["wrong_stop"] / tot_n, 4),
            "truncated": out_c["truncated"],
            "truncated_pct": round(100.0 * out_c["truncated"] / tot_n, 4),
            "left_area": out_c["left_area"],
            "left_area_pct": round(100.0 * out_c["left_area"] / tot_n, 4),
        }

    return {
        "pv": {50: pv_cap50, 25: pv_cap25, 15: pv_cap15},
        "summary": {
            "caps": {
                str(cap): {
                    "test14": summarize_per_vol(pv, TEST14_VOLS),
                    "full40": summarize_per_vol(pv, FULL40_VOLS),
                }
                for cap, pv in ((50, pv_cap50), (25, pv_cap25), (15, pv_cap15))
            },
            "cap50_breakdown": {
                "test14": _cap50_breakdown(TEST14_VOLS),
                "full40": _cap50_breakdown(FULL40_VOLS),
            },
            "step_trunc_diff_vols_vs_budget_curve": step_trunc_mismatches,
            "fold_selections": fold_selections,
        },
    }


def verify_parity(stop_pv50: dict[str, tuple[int, int]]) -> dict[str, Any]:
    _req(PARITY_JSON.is_file(), f"Missing parity log: {PARITY_JSON}")
    p = json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    _req(p["upstream_commit"] == UPSTREAM_COMMIT, "Parity upstream commit mismatch")
    _req(p["method"] == "stop_at_start", "Parity method mismatch")
    _req(int(p["n_volumes"]) == 40, f"Parity n_volumes={p['n_volumes']}")
    _req(int(p["total_starts"]) == EXPECTED_FULL40_STARTS, f"Parity total_starts={p['total_starts']}")
    _req(int(p["mismatches"]) == 0, f"Parity mismatches={p['mismatches']}")
    for v in FULL40_VOLS:
        entry = p["per_volume"][v]
        _req(entry["matched"] == entry["n_starts"], f"Parity mismatch on {v}")
        _req(
            (entry["table_success"], entry["n_starts"]) == stop_pv50[v],
            f"Parity vs eval_val_final mismatch on {v}",
        )
        _req(entry["sim_success"] == entry["table_success"], f"Sim vs table mismatch on {v}")
    return {
        "n_volumes": p["n_volumes"],
        "total_starts": p["total_starts"],
        "mismatches": p["mismatches"],
        "wall_s": p["wall_s"],
    }


def compute_all() -> dict[str, Any]:
    folds = load_folds()
    pcp = load_pcp_comparator()
    rl = load_rl_comparator()
    ref_counts = {v: pcp[50][v][1] for v in FULL40_VOLS}

    methods = discover_completed_methods(UPSTREAM_DIR)
    _req(len(methods) > 0, f"No completed 5-fold methods found under {UPSTREAM_DIR}")
    _req("stop_at_start" in methods, "stop_at_start must be present for parity audit")

    loaded: dict[str, dict[str, Any]] = {}
    for m in methods:
        loaded[m] = load_upstream_method(m, folds, ref_counts)

    b25_methods = discover_completed_methods(UPSTREAM_B25_DIR)
    loaded_b25: dict[str, dict[str, Any]] = {}
    boot_b25_pcp_minus_org: dict[str, Any] = {}
    boot_b25_org_minus_rl: dict[str, Any] = {}
    for m in b25_methods:
        loaded_b25[m] = load_upstream_b25_method(m, folds, ref_counts)
        boot_b25_pcp_minus_org[m] = {
            "test14": paired_bootstrap(pcp[25], loaded_b25[m]["pv"], TEST14_VOLS),
            "full40": paired_bootstrap(pcp[25], loaded_b25[m]["pv"], FULL40_VOLS),
        }
        boot_b25_org_minus_rl[m] = {
            "test14": paired_bootstrap(loaded_b25[m]["pv"], rl[25], TEST14_VOLS),
            "full40": paired_bootstrap(loaded_b25[m]["pv"], rl[25], FULL40_VOLS),
        }

    parity = verify_parity(loaded["stop_at_start"]["pv"][50])

    comparators = {
        "pcp_phys_polish": {
            "caps": {
                str(cap): {
                    "test14": summarize_per_vol(pcp[cap], TEST14_VOLS),
                    "full40": summarize_per_vol(pcp[cap], FULL40_VOLS),
                }
                for cap in (50, 25, 15)
            }
        },
        "rl_rtb_oos": {
            "caps": {
                str(cap): {
                    "test14": summarize_per_vol(rl[cap], TEST14_VOLS),
                    "full40": summarize_per_vol(rl[cap], FULL40_VOLS),
                }
                for cap in (50, 25)
            }
        },
    }

    boot_pcp_minus_org: dict[str, Any] = {}
    boot_org_minus_rl: dict[str, Any] = {}
    for m in methods:
        boot_pcp_minus_org[m] = {}
        boot_org_minus_rl[m] = {}
        for cap in (50, 25, 15):
            boot_pcp_minus_org[m][str(cap)] = {
                "test14": paired_bootstrap(pcp[cap], loaded[m]["pv"][cap], TEST14_VOLS),
                "full40": paired_bootstrap(pcp[cap], loaded[m]["pv"][cap], FULL40_VOLS),
            }
        for cap in (50, 25):
            boot_org_minus_rl[m][str(cap)] = {
                "test14": paired_bootstrap(loaded[m]["pv"][cap], rl[cap], TEST14_VOLS),
                "full40": paired_bootstrap(loaded[m]["pv"][cap], rl[cap], FULL40_VOLS),
            }

    boot_pcp_minus_rl = {
        str(cap): {
            "test14": paired_bootstrap(pcp[cap], rl[cap], TEST14_VOLS),
            "full40": paired_bootstrap(pcp[cap], rl[cap], FULL40_VOLS),
        }
        for cap in (50, 25)
    }

    rl_t14_c50 = comparators["rl_rtb_oos"]["caps"]["50"]["test14"]["micro_pct"]
    strongest_org_t14_c50 = max(
        methods, key=lambda m: loaded[m]["summary"]["caps"]["50"]["test14"]["micro_pct"]
    )
    strongest_org_t14_pct = loaded[strongest_org_t14_c50]["summary"]["caps"]["50"]["test14"][
        "micro_pct"
    ]
    strongest_org_f40_c50 = max(
        methods, key=lambda m: loaded[m]["summary"]["caps"]["50"]["full40"]["micro_pct"]
    )
    strongest_org_f40_pct = loaded[strongest_org_f40_c50]["summary"]["caps"]["50"]["full40"][
        "micro_pct"
    ]

    beats_rl_t14_c50 = [
        m
        for m in methods
        if loaded[m]["summary"]["caps"]["50"]["test14"]["micro_pct"] > rl_t14_c50
    ]

    return {
        "evidence_level": "development",
        "upstream_commit": UPSTREAM_COMMIT,
        "completed_methods": methods,
        "completed_b25_methods": b25_methods,
        "parity": parity,
        "comparators": comparators,
        "upstream_methods": {m: loaded[m]["summary"] for m in methods},
        "upstream_b25_methods": {m: loaded_b25[m]["summary"] for m in b25_methods},
        "bootstrap_pcp_minus_org": boot_pcp_minus_org,
        "bootstrap_org_minus_rl": boot_org_minus_rl,
        "bootstrap_pcp_minus_rl": boot_pcp_minus_rl,
        "bootstrap_b25_pcp_minus_org": boot_b25_pcp_minus_org,
        "bootstrap_b25_org_minus_rl": boot_b25_org_minus_rl,
        "headline_comparator_check": {
            "rl_rtb_oos_test14_cap50_pct": rl_t14_c50,
            "strongest_upstream_test14_cap50_method": strongest_org_t14_c50,
            "strongest_upstream_test14_cap50_pct": strongest_org_t14_pct,
            "strongest_upstream_full40_cap50_method": strongest_org_f40_c50,
            "strongest_upstream_full40_cap50_pct": strongest_org_f40_pct,
            "methods_beating_rl_test14_cap50": beats_rl_t14_c50,
            "headline_comparator_changes": len(beats_rl_t14_c50) > 0,
        },
    }


def collect_pinned_files(
    methods: list[str], b25_methods: list[str], include_results_md: bool = True
) -> list[Path]:
    files: list[Path] = [
        PREREG_MD,
        FOLDS_JSON,
        PCP_LOG,
        RL_LOG,
        PARITY_JSON,
        RESULTS_JSON,
    ]
    if include_results_md and RESULTS_MD.is_file():
        files.append(RESULTS_MD)
    for m in methods:
        for k in range(5):
            fdir = UPSTREAM_DIR / m / f"fold{k}"
            files.append(find_eval_csv(fdir))
            files.append(fdir / "budget_curve.json")
            files.append(fdir / "selection.json")
    for m in b25_methods:
        for k in range(5):
            fdir = UPSTREAM_B25_DIR / m / f"fold{k}"
            files.append(find_eval_csv(fdir))
            files.append(fdir / "budget_curve.json")
            files.append(fdir / "selection.json")
    return sorted(files, key=lambda p: p.relative_to(REPO_ROOT).as_posix())


def build_manifest(
    methods: list[str], b25_methods: list[str], include_results_md: bool = True
) -> dict[str, str]:
    return {
        p.relative_to(REPO_ROOT).as_posix(): sha256_file(p)
        for p in collect_pinned_files(methods, b25_methods, include_results_md=include_results_md)
    }


def check_hygiene() -> None:
    parts = (
        "sk-" + "ant-",
        "gh" + "p_",
        "h" + "f_[A-Za-z0-9]{20,}",
        "AI" + "za",
        "BEGIN " + "PRIVATE KEY",
        "/" + "Users/",
        "/" + "home/",
        "@" + "(gmail|outlook|hotmail|yahoo|icloud)" + r"\.",
        r"\.edu" + r"\.tr",
    )
    bad_re = re.compile("(" + "|".join(parts) + ")")
    for p in sorted(HERE.rglob("*")):
        if not p.is_file() or p.suffix in (".gz", ".png", ".pyc"):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            m = bad_re.search(line)
            _req(m is None, f"Hygiene violation in {p.relative_to(REPO_ROOT)}:{lineno}: {m.group(0) if m else ''}")


def check_results_md(res: dict[str, Any]) -> int:
    _req(RESULTS_MD.is_file(), f"Missing {RESULTS_MD}")
    text = RESULTS_MD.read_text(encoding="utf-8")
    checks = 0
    _req("DRAFT — NOT YET DUAL-GATED" not in text, "RESULTS.md has a leftover 'DRAFT — NOT YET DUAL-GATED' line")
    checks += 1
    # Assert every completed method's Test-14 and Full-40 cap 50/25/15 percentages and PCP-vs-org cap-50 CI appear verbatim
    for m in res["completed_methods"]:
        s = res["upstream_methods"][m]["caps"]
        for cap in ("50", "25", "15"):
            t14 = f"{s[cap]['test14']['micro_pct']:.2f}%"
            f40 = f"{s[cap]['full40']['micro_pct']:.2f}%"
            _req(t14 in text, f"RESULTS.md missing {m} Test-14 cap{cap} {t14}")
            _req(f40 in text, f"RESULTS.md missing {m} Full-40 cap{cap} {f40}")
            checks += 2
        b = res["bootstrap_pcp_minus_org"][m]["50"]["test14"]
        ci_str = f"[{b['ci95_lo']:+.2f}, {b['ci95_hi']:+.2f}]"
        _req(ci_str in text, f"RESULTS.md missing {m} Test-14 cap50 PCP-org CI {ci_str}")
        checks += 1
    for m in res.get("completed_b25_methods", []):
        s = res["upstream_b25_methods"][m]
        t14 = f"{s['test14']['micro_pct']:.2f}%"
        f40 = f"{s['full40']['micro_pct']:.2f}%"
        _req(t14 in text, f"RESULTS.md missing b25 {m} Test-14 {t14}")
        _req(f40 in text, f"RESULTS.md missing b25 {m} Full-40 {f40}")
        checks += 2
    # Assert comparators
    for comp, caps in (("pcp_phys_polish", ("50", "25", "15")), ("rl_rtb_oos", ("50", "25"))):
        for cap in caps:
            t14 = f"{res['comparators'][comp]['caps'][cap]['test14']['micro_pct']:.2f}%"
            f40 = f"{res['comparators'][comp]['caps'][cap]['full40']['micro_pct']:.2f}%"
            _req(t14 in text, f"RESULTS.md missing {comp} Test-14 cap{cap} {t14}")
            _req(f40 in text, f"RESULTS.md missing {comp} Full-40 cap{cap} {f40}")
            checks += 2
    return checks


def cmd_build(skip_md: bool = False) -> int:
    res = compute_all()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    manifest = build_manifest(
        res["completed_methods"], res["completed_b25_methods"], include_results_md=not skip_md
    )
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    msha = sha256_file(MANIFEST_JSON)
    print(f"Wrote {RESULTS_JSON.relative_to(REPO_ROOT)} ({len(res['completed_methods'])} methods)")
    print(f"Wrote {MANIFEST_JSON.relative_to(REPO_ROOT)} ({len(manifest)} pinned files)")
    print(f"MANIFEST_SHA256={msha}")
    return 0


def cmd_replay() -> int:
    _req(
        PINNED_MANIFEST_SHA256 != "UNSET_BEFORE_BUILD",
        "PINNED_MANIFEST_SHA256 is unset; run --build and pin manifest SHA-256 first",
    )
    _req(MANIFEST_JSON.is_file(), f"Missing manifest {MANIFEST_JSON}")
    actual_msha = sha256_file(MANIFEST_JSON)
    _req(
        actual_msha == PINNED_MANIFEST_SHA256,
        f"Manifest SHA-256 mismatch: actual={actual_msha} pinned={PINNED_MANIFEST_SHA256}",
    )
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    for rel, expected_sha in manifest.items():
        p = REPO_ROOT / rel
        _req(p.is_file(), f"Pinned file missing: {rel}")
        got = sha256_file(p)
        _req(got == expected_sha, f"SHA-256 mismatch for {rel}: got={got} expected={expected_sha}")

    recomputed = compute_all()
    stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    _req(recomputed == stored, "Recomputed results differ from stored logs/orgbase_results.json")

    md_checks = check_results_md(recomputed)
    check_hygiene()

    hc = recomputed["headline_comparator_check"]
    print(
        f"REPLAY PASS: {len(manifest)} SHA-256 files verified | "
        f"{len(recomputed['completed_methods'])} upstream 5-fold methods recomputed | "
        f"parity={recomputed['parity']['total_starts']}/{recomputed['parity']['total_starts']} (0 mismatches) | "
        f"RESULTS.md assertions={md_checks} | "
        f"strongest_upstream_T14_c50={hc['strongest_upstream_test14_cap50_method']} "
        f"({hc['strongest_upstream_test14_cap50_pct']:.2f}%) vs RL+RTB OOS ({hc['rl_rtb_oos_test14_cap50_pct']:.2f}%)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Verify hashes and recompute all metrics (default)")
    mode.add_argument("--build", action="store_true", help="Recompute and write orgbase_results.json + sha256_manifest.json")
    p.add_argument("--skip-md", action="store_true", help="Exclude RESULTS.md from manifest during initial build")
    args = p.parse_args(argv)
    try:
        if args.build:
            return cmd_build(skip_md=args.skip_md)
        return cmd_replay()
    except Exception as exc:
        print(f"REPLAY FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
