#!/usr/bin/env python3
"""Pure stdlib + NumPy judge replay, live weight forward-pass, and tamper verification
for Challenge 3.25 Qwen/Qwen3.5-0.8B + Jev System-1 head sub-track.

Usage:
    python3 spikes/3.25-sem-fastgym/qwen35_jev/replay_qwen35_jev.py --replay

Guarantees:
- Uses ONLY Python standard library + NumPy (zero torch, zero transformers, zero SciPy,
  zero dataset download).
- Verifies SHA-256 checksums and byte sizes of all committed artifacts against
  ``artifacts/manifest_sha256.json`` (exits 1 loudly on any tamper or missing file).
- Checks finite values and non-zero L2 norms of the learned Stage-1 probe and physics weight
  matrices, then executes a live pure-NumPy forward pass through all 21 fold x cap weight heads in
  ``artifacts/jev_heads_7fold.npz`` on the 21 committed rows of ``artifacts/weight_parity_check.npz``
  and asserts max |diff| <= 1e-4 against the predictions in
  ``artifacts/episodes_qwen35_jev_seed0.csv.gz`` (this catches weight edits that change those 21
  fixture rows; it is not a check of every possible weight edit).
- Verifies step-budget invariants, zero-stitching arm parity, all 7,680 routing decisions and all
  76,800 binary stop flags against the thresholds stored in ``jev_heads_7fold.npz``, plus the
  parent ``979b1fe`` cross-check against ``../logs/pervolume_strata.csv.gz`` when that parent log
  file is present.
- Independently recomputes and cross-checks EVERY reported metric in ``manifest_sha256.json``
  at tight tolerance (<=1e-4 for 4-decimal metrics, <=0.011 pts for 2-decimal bootstrap CIs):
  * (c) Visual physics probe (Qwen linear, Qwen MLP-16, Classical 8D, constant; pooled,
        within-session, within-volume Spearman r & MAE)
  * (a) route_initializer (LOSO-tau, p>=0.50, 979b1fe, ee85bc8, Idea C, Oracle, all 18
        paired 40-volume bootstrap 95% CIs, discordant AUROC/Brier/ECE)
  * (b) stop_confidence (all 5 heads x 4 slices: AUROC, within-session AUROC, Brier, ECE-10,
        flag rate, precision, recall, F1 for both operating points; plus simple/trivial baselines
        and Cap-50 diagnostics).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
DEFAULT_ART_DIR = _THIS_DIR / "artifacts"
CAPS = (50, 25, 15)
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]
SESSIONS = [
    "2026-03-29",
    "2026-04-03",
    "2026-08-24",
    "2026-08-27",
    "2026-10-08",
    "2026-10-29",
    "2026-10-31",
]
TOL_4DP = 1e-4
TOL_2DP_PTS = 0.011


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def avg_ranks(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    a_sorted = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and a_sorted[j] == a_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    rx = avg_ranks(x)
    ry = avg_ranks(y)
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / denom) if denom > 1e-12 else 0.0


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = avg_ranks(s)
    return (float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_within_group_auroc(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    num = 0.0
    den = 0.0
    for g in SESSIONS:
        m = groups == g
        n_pos = int((y[m] == 1).sum())
        n_neg = int((y[m] == 0).sum())
        if n_pos > 0 and n_neg > 0:
            pairs = float(n_pos * n_neg)
            num += compute_auroc(y[m], s[m]) * pairs
            den += pairs
    return num / den if den > 0.0 else float("nan")


def compute_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)) ** 2))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    n = len(y)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (p >= edges[b]) & (p < edges[b + 1]) if b < n_bins - 1 else (p >= edges[b]) & (p <= edges[b + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def compute_prf(y_true: np.ndarray, flags: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype=np.int64)
    f = np.asarray(flags, dtype=np.int64)
    n = len(y)
    tp = int(((y == 1) & (f == 1)).sum())
    fp = int(((y == 0) & (f == 1)).sum())
    fn = int(((y == 1) & (f == 0)).sum())
    n_flag = tp + fp
    n_pos = tp + fn
    prec = tp / n_flag if n_flag > 0 else 0.0
    rec = tp / n_pos if n_pos > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"n": n, "n_pos": n_pos, "n_flag": n_flag, "tp": tp, "flag_rate": n_flag / n, "precision": prec, "recall": rec, "f1": f1}


_BOOT_IDX_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def bootstrap_diff(a: dict[str, float], b: dict[str, float], vids: list[str], n_boot: int = 10000, seed: int = 0):
    d = np.array([a[v] - b[v] for v in vids], dtype=np.float64)
    k = len(d)
    key = (k, n_boot, seed)
    if key not in _BOOT_IDX_CACHE:
        rng = random.Random(seed)
        _BOOT_IDX_CACHE[key] = np.array([[rng.randrange(k) for _ in range(k)] for _ in range(n_boot)], dtype=np.int32)
    boots = np.sort(d[_BOOT_IDX_CACHE[key]].mean(axis=1))
    return float(d.mean()), float(boots[int(0.025 * n_boot)]), float(boots[int(0.975 * n_boot) - 1])


def sigmoid(z: float) -> float:
    zc = float(np.clip(z, -30.0, 30.0))
    return float(1.0 / (1.0 + math.exp(-zc)))


def _check_close(name: str, got: float, expected: float | None, tol: float = TOL_4DP) -> None:
    if expected is None and math.isnan(got):
        return
    if expected is None or math.isnan(got):
        raise ValueError(f"Metric NaN/None mismatch for {name}: recomputed={got} vs manifest={expected}")
    if abs(got - expected) > tol:
        raise ValueError(f"Metric mismatch for {name}: recomputed={got:.6f} vs manifest={expected:.6f} (tol={tol})")


def _check_eq(name: str, got: int, expected: int) -> None:
    if int(got) != int(expected):
        raise ValueError(f"Exact count mismatch for {name}: recomputed={got} vs manifest={expected}")


def verify_live_numpy_forward_pass(w_npz, fix_npz, rows: list[dict[str, str]]) -> dict[str, float]:
    """Execute a live pure-NumPy forward pass through EVERY fold/cap head in jev_heads_7fold.npz
    and verify <1e-4 parity against episodes_qwen35_jev_seed0.csv.gz."""
    # 1. Verify every tensor is finite and every learned probe/physics weight matrix has non-zero L2 norm
    # (note: a single-class training fold such as Cap-50 route_f4_c50 legitimately yields w=0 with constant bias)
    for k in w_npz.files:
        arr = w_npz[k]
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite value in weight tensor {k}")
        if k.startswith(("s1_probe_", "stop_phys")) and k.endswith("_w") and float(np.linalg.norm(arr)) <= 1e-6:
            raise ValueError(f"Zero/degenerate weight matrix detected: {k}")

    row_indices = fix_npz["row_indices"]
    fold_idx = fix_npz["fold_idx"]
    cap_v = fix_npz["cap"]
    emb_p0 = fix_npz["emb_p0"].astype(np.float32)
    emb_p2 = fix_npz["emb_p2"].astype(np.float32)
    emb_stop = fix_npz["emb_stop"].astype(np.float32)
    phys_13 = fix_npz["phys_13"].astype(np.float32)

    if len(row_indices) != 21:
        raise ValueError(f"Expected 21 weight-parity rows (7 folds x 3 caps), got {len(row_indices)}")

    max_probe_err = 0.0
    max_route_err = 0.0
    max_stop_err = 0.0
    cap_to_slot = {50: 0, 25: 1, 15: 2}
    seen_fc = set()

    for j in range(len(row_indices)):
        ri = int(row_indices[j])
        fi = int(fold_idx[j])
        cap = int(cap_v[j])
        r = rows[ri]
        seen_fc.add((fi, cap))

        if r["session"] != SESSIONS[fi] or int(r["cap"]) != cap:
            raise ValueError(f"Fixture row {j} (csv idx {ri}) session/cap mismatch")

        # Stage-1 physics probe forward pass
        s1_mu = w_npz[f"s1_probe_f{fi}_mu"].astype(np.float32)
        s1_sd = w_npz[f"s1_probe_f{fi}_sd"].astype(np.float32)
        s1_w = w_npz[f"s1_probe_f{fi}_w"].astype(np.float32)
        s1_b = w_npz[f"s1_probe_f{fi}_b"].astype(np.float32)

        def _s1(e):
            return ((e - s1_mu) / s1_sd) @ s1_w.T + s1_b

        pr0 = _s1(emb_p0[j])
        pr2 = _s1(emb_p2[j])
        pr_st = _s1(emb_stop[j])

        max_probe_err = max(
            max_probe_err,
            abs(float(pr0[0]) - float(r["probe_pred_abs_z"])),
            abs(float(pr0[1]) - float(r["probe_pred_abs_xy"])),
            abs(float(pr0[2]) - float(r["probe_pred_l1"])),
        )

        # Stage-2 route_initializer forward pass
        cos02 = float(np.dot(emb_p0[j], emb_p2[j]))
        f_rt = np.array([pr0[0], pr0[2], pr2[0], pr2[2], pr2[0] - pr0[0], pr2[2] - pr0[2], cos02], dtype=np.float32)
        rt_mu = w_npz[f"route_f{fi}_c{cap}_mu"].astype(np.float32)
        rt_sd = w_npz[f"route_f{fi}_c{cap}_sd"].astype(np.float32)
        rt_w = w_npz[f"route_f{fi}_c{cap}_w"].astype(np.float32)
        rt_b = w_npz[f"route_f{fi}_c{cap}_b"].astype(np.float32)
        rt_a, rt_cb, rt_tau = [float(x) for x in w_npz[f"route_f{fi}_c{cap}_cal"]]
        z_rt = float((((f_rt - rt_mu) / rt_sd) @ rt_w.T + rt_b)[0])
        p_rt = sigmoid(rt_a * z_rt + rt_cb)
        max_route_err = max(max_route_err, abs(p_rt - float(r["route_p_ideac"])))
        exp_arm_l = "idea_c_pair" if p_rt >= rt_tau else "bounded_cnn_jump"
        exp_arm_b = "idea_c_pair" if p_rt >= 0.5 else "bounded_cnn_jump"
        if exp_arm_l != r["route_arm_loso"] or exp_arm_b != r["route_arm_bayes"]:
            raise ValueError(f"Live forward pass route arm mismatch at csv row {ri}")

        # Stage-2 stop_confidence forward pass (pooled heads)
        cf = np.array([cap / 50.0, float(cap == 50), float(cap == 25), float(cap == 15)], dtype=np.float32)
        x17 = np.concatenate([phys_13[j], cf], axis=0)
        ph_mu = w_npz[f"stop_phys_f{fi}_mu"].astype(np.float32)
        ph_sd = w_npz[f"stop_phys_f{fi}_sd"].astype(np.float32)
        ph_w = w_npz[f"stop_phys_f{fi}_w"].astype(np.float32)
        ph_b = w_npz[f"stop_phys_f{fi}_b"].astype(np.float32)
        z_ph_raw = float((((x17 - ph_mu) / ph_sd) @ ph_w.T + ph_b)[0])

        v_mu, v_sd, p_mu, p_sd, w_vis = [float(x) for x in w_npz[f"stop_blend_f{fi}_meta"]]
        zv = (float(pr_st[2]) - v_mu) / v_sd
        zp = (z_ph_raw - p_mu) / p_sd
        zmix = w_vis * zv + (1.0 - w_vis) * zp
        slot = cap_to_slot[cap]

        for hname, zval, pcol, focol, f15col in (
            ("vis", zv, "stop_p_fail_vis", "stop_flag_vis_opt", "stop_flag_vis_15"),
            ("visphys", zmix, "stop_p_fail_visphys", "stop_flag_visphys_opt", "stop_flag_visphys_15"),
            ("phys", zp, "stop_p_fail_phys", "stop_flag_phys_opt", "stop_flag_phys_15"),
        ):
            cal = w_npz[f"stop_{hname}_f{fi}_cal"]
            p_val = sigmoid(float(cal[0]) * zval + float(cal[1]))
            max_stop_err = max(max_stop_err, abs(p_val - float(r[pcol])))
            if int(p_val >= float(cal[2 + slot])) != int(r[focol]) or int(p_val >= float(cal[5 + slot])) != int(r[f15col]):
                raise ValueError(f"Live forward pass stop flag mismatch ({hname}) at csv row {ri}")

        # Stage-2 stop_confidence forward pass (fair per-cap heads)
        pc_mu = w_npz[f"stop_phys_pc_f{fi}_c{cap}_mu"].astype(np.float32)
        pc_sd = w_npz[f"stop_phys_pc_f{fi}_c{cap}_sd"].astype(np.float32)
        pc_w = w_npz[f"stop_phys_pc_f{fi}_c{cap}_w"].astype(np.float32)
        pc_b = w_npz[f"stop_phys_pc_f{fi}_c{cap}_b"].astype(np.float32)
        z_pc_raw = float((((phys_13[j] - pc_mu) / pc_sd) @ pc_w.T + pc_b)[0])

        vc_mu, vc_sd, pcc_mu, pcc_sd, w_vc = [float(x) for x in w_npz[f"stop_blend_pc_f{fi}_c{cap}_meta"]]
        zvc = (float(pr_st[2]) - vc_mu) / vc_sd
        zpc = (z_pc_raw - pcc_mu) / pcc_sd
        zmix_pc = w_vc * zvc + (1.0 - w_vc) * zpc

        for hname, zval, pcol, focol, f15col in (
            ("phys_pc", z_pc_raw, "stop_p_fail_phys_pc", "stop_flag_phys_pc_opt", "stop_flag_phys_pc_15"),
            ("visphys_pc", zmix_pc, "stop_p_fail_visphys_pc", "stop_flag_visphys_pc_opt", "stop_flag_visphys_pc_15"),
        ):
            cal = w_npz[f"stop_{hname}_f{fi}_c{cap}_cal"]
            p_val = sigmoid(float(cal[0]) * zval + float(cal[1]))
            max_stop_err = max(max_stop_err, abs(p_val - float(r[pcol])))
            if int(p_val >= float(cal[2])) != int(r[focol]) or int(p_val >= float(cal[3])) != int(r[f15col]):
                raise ValueError(f"Live forward pass stop flag mismatch ({hname}) at csv row {ri}")

    if len(seen_fc) != 21:
        raise ValueError(f"Fixture did not cover all 21 (fold, cap) pairs: {len(seen_fc)}")
    if max_probe_err > TOL_4DP or max_route_err > TOL_4DP or max_stop_err > TOL_4DP:
        raise ValueError(
            f"Live forward-pass parity exceeded {TOL_4DP}: "
            f"probe={max_probe_err:.6g}, route={max_route_err:.6g}, stop={max_stop_err:.6g}"
        )
    return {"max_probe_err": max_probe_err, "max_route_err": max_route_err, "max_stop_err": max_stop_err}


def replay(art_dir: Path) -> int:
    t0 = time.time()
    manifest_path = art_dir / "manifest_sha256.json"
    if not manifest_path.is_file():
        print(f"TAMPER/MISSING ERROR: missing {manifest_path}", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify pinned Hugging Face revision is present
    bb = manifest.get("backbone", {})
    if not bb.get("revision") or len(str(bb["revision"])) != 40:
        print(f"PROVENANCE ERROR: missing 40-char HF revision pin in manifest: {bb}", file=sys.stderr)
        return 1

    # 1. Strict SHA-256 + byte-size integrity checks on ALL committed artifacts
    for fname, meta in manifest["artifacts"].items():
        fpath = art_dir / fname
        if not fpath.is_file():
            print(f"TAMPER/MISSING ERROR: missing artifact {fpath}", file=sys.stderr)
            return 1
        actual_size = fpath.stat().st_size
        actual_sha = sha256_file(fpath)
        if actual_size != meta["size_bytes"] or actual_sha != meta["sha256"]:
            print(
                f"TAMPER DETECTED in {fname}: "
                f"size {actual_size} (expected {meta['size_bytes']}), "
                f"sha256 {actual_sha} (expected {meta['sha256']})",
                file=sys.stderr,
            )
            return 1

    w_path = art_dir / "jev_heads_7fold.npz"
    if w_path.stat().st_size >= 1_000_000:
        print(f"WEIGHT BUDGET VIOLATION: {w_path.stat().st_size} bytes >= 1,000,000", file=sys.stderr)
        return 1
    w_npz = np.load(w_path)
    fix_npz = np.load(art_dir / "weight_parity_check.npz")

    # 2. Load per-episode verification table
    csv_path = art_dir / "episodes_qwen35_jev_seed0.csv.gz"
    with gzip.open(csv_path, "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    _check_eq("episodes.n_rows", len(rows), manifest["artifacts"]["episodes_qwen35_jev_seed0.csv.gz"]["n_rows"])
    _check_eq("episodes.expected_7680", len(rows), 7680)

    # 3. Execute live pure-NumPy forward pass through EVERY weight head in jev_heads_7fold.npz
    fp_errs = verify_live_numpy_forward_pass(w_npz, fix_npz, rows)

    # Extract typed arrays
    vols = np.array([r["volume"] for r in rows])
    sess = np.array([r["session"] for r in rows])
    caps = np.array([int(r["cap"]) for r in rows], dtype=np.int64)
    sz = np.array([int(r["sz"]) for r in rows], dtype=np.int64)
    sx = np.array([int(r["sx"]) for r in rows], dtype=np.int64)
    sy = np.array([int(r["sy"]) for r in rows], dtype=np.int64)

    cnn_std_s = np.array([int(r["cnn_std_success"]) for r in rows], dtype=np.int64)
    ideac_std_s = np.array([int(r["ideac_std_success"]) for r in rows], dtype=np.int64)
    uni_std_s = np.array([int(r["uni_std_success"]) for r in rows], dtype=np.int64)
    cnn_pref_s = np.array([int(r["cnn_pref_success"]) for r in rows], dtype=np.int64)
    ideac_pref_s = np.array([int(r["ideac_pref_success"]) for r in rows], dtype=np.int64)

    route_p = np.array([float(r["route_p_ideac"]) for r in rows], dtype=np.float64)
    arm_loso = np.array([r["route_arm_loso"] for r in rows])
    arm_bayes = np.array([r["route_arm_bayes"] for r in rows])
    jev_loso_s = np.array([int(r["jev_loso_success"]) for r in rows], dtype=np.int64)
    jev_loso_steps = np.array([int(r["jev_loso_steps"]) for r in rows], dtype=np.int64)
    jev_loso_path = np.array([int(r["jev_loso_path_l1"]) for r in rows], dtype=np.int64)
    jev_bayes_s = np.array([int(r["jev_bayes_success"]) for r in rows], dtype=np.int64)
    jev_bayes_steps = np.array([int(r["jev_bayes_steps"]) for r in rows], dtype=np.int64)

    # Hard invariants: step budget, arm parity, and threshold consistency across ALL 7,680 rows
    for scol in ("cnn_std_steps", "ideac_std_steps", "uni_std_steps", "jev_loso_steps", "jev_bayes_steps"):
        if np.any(np.array([int(r[scol]) for r in rows], dtype=np.int64) > caps):
            raise ValueError(f"BUDGET VIOLATION in {scol}")
    if not np.array_equal(jev_loso_s, np.where(arm_loso == "idea_c_pair", ideac_pref_s, cnn_pref_s)):
        raise ValueError("PARITY VIOLATION: jev_loso_success disagrees with executed prefixed arm")
    if not np.array_equal(jev_bayes_s, np.where(arm_bayes == "idea_c_pair", ideac_pref_s, cnn_pref_s)):
        raise ValueError("PARITY VIOLATION: jev_bayes_success disagrees with executed prefixed arm")

    # Verify ALL 7,680 routing decisions and ALL 76,800 stop flags against thresholds in jev_heads_7fold.npz
    sess_to_fi = {s: i for i, s in enumerate(SESSIONS)}
    cap_to_slot = {50: 0, 25: 1, 15: 2}
    for i, r in enumerate(rows):
        fi = sess_to_fi[r["session"]]
        c = int(r["cap"])
        slot = cap_to_slot[c]
        rt_tau = float(w_npz[f"route_f{fi}_c{c}_cal"][2])
        if ("idea_c_pair" if route_p[i] >= rt_tau else "bounded_cnn_jump") != r["route_arm_loso"]:
            raise ValueError(f"Routing threshold mismatch at row {i}")
        if ("idea_c_pair" if route_p[i] >= 0.5 else "bounded_cnn_jump") != r["route_arm_bayes"]:
            raise ValueError(f"Routing p>=0.50 mismatch at row {i}")
        for hn, pc, foc, f15c in (
            ("vis", "stop_p_fail_vis", "stop_flag_vis_opt", "stop_flag_vis_15"),
            ("visphys", "stop_p_fail_visphys", "stop_flag_visphys_opt", "stop_flag_visphys_15"),
            ("phys", "stop_p_fail_phys", "stop_flag_phys_opt", "stop_flag_phys_15"),
        ):
            cal = w_npz[f"stop_{hn}_f{fi}_cal"]
            pv = float(r[pc])
            if int(pv >= float(cal[2 + slot])) != int(r[foc]) or int(pv >= float(cal[5 + slot])) != int(r[f15c]):
                raise ValueError(f"Stop threshold mismatch ({hn}) at row {i}")
        for hn, pc, foc, f15c in (
            ("phys_pc", "stop_p_fail_phys_pc", "stop_flag_phys_pc_opt", "stop_flag_phys_pc_15"),
            ("visphys_pc", "stop_p_fail_visphys_pc", "stop_flag_visphys_pc_opt", "stop_flag_visphys_pc_15"),
        ):
            cal = w_npz[f"stop_{hn}_f{fi}_c{c}_cal"]
            pv = float(r[pc])
            if int(pv >= float(cal[2])) != int(r[foc]) or int(pv >= float(cal[3])) != int(r[f15c]):
                raise ValueError(f"Stop threshold mismatch ({hn}) at row {i}")

    # Optional parent log tie check for 979b1fe when parent logs/pervolume_strata.csv.gz exists
    parent_strata = _THIS_DIR.parent / "logs" / "pervolume_strata.csv.gz"
    parent_tie_msg = "skipped (parent log not present)"
    if parent_strata.is_file():
        pv_map = {}
        with gzip.open(parent_strata, "rt", encoding="utf-8") as fh:
            for pr in csv.DictReader(fh):
                if pr["subset"] == "seed0" and pr["stratum"] == "all":
                    pv_map[(pr["method"], int(pr["cap"]), pr["volume"])] = int(pr["success"])
        cspec = np.array([r["cnn_spec"] for r in rows])
        for c in CAPS:
            for v in VIDS:
                m = (caps == c) & (vols == v)
                got_s = int(cnn_std_s[m].sum())
                exp_s = pv_map[(str(cspec[m][0]), c, v)]
                if got_s != exp_s:
                    raise ValueError(f"Parent 979b1fe log mismatch at cap {c} {v}: {got_s} vs {exp_s}")
        parent_tie_msg = "PASS (0 diffs across 40 vols x 3 caps vs logs/pervolume_strata.csv.gz)"

    print("=" * 84)
    print("Challenge 3.25 — Qwen/Qwen3.5-0.8B Frozen VLM + Jev System-1 Head Replay (v3)")
    print("=" * 84)
    print(f"Backbone revision pin: {bb['model_id']} @ {bb['revision']} ({bb['license']})")
    print(f"SHA-256 integrity: PASS (weights={w_path.stat().st_size:,} B [{len(w_npz.files)} tensors], "
          f"episodes={csv_path.stat().st_size:,} B [{len(rows):,} rows], fixture=21 rows)")
    print(f"Live NumPy forward pass (21/21 fold x cap heads): PASS "
          f"(max |diff|: probe={fp_errs['max_probe_err']:.2e}, route={fp_errs['max_route_err']:.2e}, stop={fp_errs['max_stop_err']:.2e})")
    print(f"Budget, zero-stitching & 76,800 stop-flag thresholds: PASS | Parent 979b1fe tie: {parent_tie_msg}")

    # 4. Task (c): Visual Physics Sanity Probe — ALL 4 models x ALL 3 targets!
    m50 = caps == 50
    idx50 = np.where(m50)[0]
    y_targets = {
        "defocus_abs_z": np.abs(sz[m50]).astype(np.float64),
        "astig_abs_xy": (np.abs(sx[m50]) + np.abs(sy[m50])).astype(np.float64),
        "residual_l1": (np.abs(sz[m50]) + np.abs(sx[m50]) + np.abs(sy[m50])).astype(np.float64),
    }
    s50 = sess[m50]
    v50 = vols[m50]

    # Recompute constant training-session mean baseline directly
    const_preds = {}
    for tname, yt in y_targets.items():
        cp = np.zeros_like(yt)
        for s in SESSIONS:
            cp[s50 == s] = yt[s50 != s].mean()
        const_preds[tname] = cp

    probe_models = [
        ("qwen35_l2_linear", {"defocus_abs_z": "probe_pred_abs_z", "astig_abs_xy": "probe_pred_abs_xy", "residual_l1": "probe_pred_l1"}),
        ("qwen35_mlp16", {"defocus_abs_z": "probe_pred_mlp16_abs_z", "astig_abs_xy": "probe_pred_mlp16_abs_xy", "residual_l1": "probe_pred_mlp16_l1"}),
        ("classical_physics_8d_mlp16", {"defocus_abs_z": "probe_pred_phys8d_abs_z", "astig_abs_xy": "probe_pred_phys8d_abs_xy", "residual_l1": "probe_pred_phys8d_l1"}),
        ("train_mean_constant", None),
    ]

    print("\n## (c) Visual Physics Sanity Probe (strict 7-fold LOSO, n=2,560 unique micrographs)")
    print("| Model | Target | Pooled r | Within-Sess r | Within-Vol r (>0) | MAE | Check |")
    print("|---|---|---:|---:|---:|---:|---|")
    for mkey, colmap in probe_models:
        for tname, yt in y_targets.items():
            yp = const_preds[tname] if colmap is None else np.array([float(rows[i][colmap[tname]]) for i in idx50])
            rho = spearman_r(yt, yp)
            mae = float(np.mean(np.abs(yt - yp)))
            ws_r = [spearman_r(yt[s50 == s], yp[s50 == s]) for s in SESSIONS]
            wv_r = [spearman_r(yt[v50 == v], yp[v50 == v]) for v in VIDS if np.std(yt[v50 == v]) > 0 and np.std(yp[v50 == v]) > 1e-9]
            ref = manifest["physics_probe"][mkey][tname]
            _check_close(f"probe.{mkey}.{tname}.spearman_r", rho, ref["spearman_r"])
            _check_close(f"probe.{mkey}.{tname}.mae", mae, ref["mae"])
            if colmap is not None:
                _check_close(f"probe.{mkey}.{tname}.ws_r", float(np.mean(ws_r)), ref["within_session_mean_spearman_r"])
                _check_close(f"probe.{mkey}.{tname}.wv_r", float(np.mean(wv_r)), ref["within_volume_mean_spearman_r"])
                _check_eq(f"probe.{mkey}.{tname}.wv_pos", sum(x > 0 for x in wv_r), ref["within_volume_positive_count"])
                ws_str = f"{np.mean(ws_r):+.4f}"
                wv_str = f"{np.mean(wv_r):+.4f} ({sum(x > 0 for x in wv_r)}/40)"
            else:
                ws_str = "n/a"
                wv_str = "n/a"
            print(f"| {mkey:26s} | {tname:13s} | {rho:+.4f} | {ws_str:>13s} | {wv_str:>17s} | {mae:.4f} | PASS |")

    # 5. Task (a): route_initializer — ALL baselines, oracle, both thresholds, ALL 18 bootstrap CIs!
    print("\n## (a) route_initializer: {idea_c_pair, bounded_cnn_jump} (strict 7-fold LOSO, 2,560 seed-0 starts)")
    print("| Cap | Jev(LOSO-tau) | Jev(p>=0.50) | 979b1fe | ee85bc8 | Idea C | Oracle | Disc AUROC | LOSO-tau vs 979b1fe | p>=0.50 vs 979b1fe |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    disc = cnn_pref_s != ideac_pref_s
    y_iw = (ideac_pref_s > cnn_pref_s).astype(np.int64)

    for cap in CAPS:
        mc = caps == cap
        mc_d = mc & disc
        d_auc = compute_auroc(y_iw[mc_d], route_p[mc_d])
        d_bri = compute_brier(y_iw[mc_d], route_p[mc_d])
        d_ece = compute_ece(y_iw[mc_d], route_p[mc_d])

        def _vr(vec):
            return {v: float(vec[mc & (vols == v)].mean()) for v in VIDS}

        vr_l, vr_b = _vr(jev_loso_s), _vr(jev_bayes_s)
        vr_c, vr_u, vr_i = _vr(cnn_std_s), _vr(uni_std_s), _vr(ideac_std_s)

        m_cap = manifest["route_initializer"]["by_cap"][str(cap)]
        _check_eq(f"route.cap{cap}.n_disc", int(mc_d.sum()), m_cap["n_discordant"])
        _check_close(f"route.cap{cap}.disc_auroc", d_auc, m_cap["discordant_auroc"])
        _check_close(f"route.cap{cap}.disc_brier", d_bri, m_cap["discordant_brier"])
        _check_close(f"route.cap{cap}.disc_ece", d_ece, m_cap["discordant_ece"])

        ora_s = np.maximum(cnn_pref_s[mc], ideac_pref_s[mc])
        for nm, vec in (
            ("jev_loso_tau", jev_loso_s[mc]),
            ("jev_bayes_050", jev_bayes_s[mc]),
            ("979b1fe", cnn_std_s[mc]),
            ("ee85bc8", uni_std_s[mc]),
            ("idea_c", ideac_std_s[mc]),
            ("oracle_upper_bound", ora_s),
        ):
            _check_eq(f"route.cap{cap}.succ_{nm}", int(vec.sum()), m_cap[f"succ_{nm}"])
            _check_close(f"route.cap{cap}.exact_{nm}", float(vec.mean()), m_cap[f"exact_{nm}"])

        _check_close(f"route.cap{cap}.ideac_share_loso", float((arm_loso[mc] == "idea_c_pair").mean()), m_cap["ideac_share_loso_tau"])
        _check_close(f"route.cap{cap}.ideac_share_bayes", float((arm_bayes[mc] == "idea_c_pair").mean()), m_cap["ideac_share_bayes_050"])

        # Verify ALL 6 bootstrap CIs at this cap (18 total across 3 caps!)
        boot_store = {}
        for lkey, vra in (("jev_loso_tau", vr_l), ("jev_bayes_050", vr_b)):
            for bkey, vrb in (("979b1fe", vr_c), ("ee85bc8", vr_u), ("idea_c", vr_i)):
                mn, lo, hi = bootstrap_diff(vra, vrb, VIDS)
                ref_b = m_cap["paired_bootstrap_40vol"][lkey][f"minus_{bkey}"]
                _check_close(f"boot.cap{cap}.{lkey}.minus_{bkey}.mean", mn * 100, ref_b["mean_pts"], tol=TOL_2DP_PTS)
                _check_close(f"boot.cap{cap}.{lkey}.minus_{bkey}.lo", lo * 100, ref_b["ci95_lo_pts"], tol=TOL_2DP_PTS)
                _check_close(f"boot.cap{cap}.{lkey}.minus_{bkey}.hi", hi * 100, ref_b["ci95_hi_pts"], tol=TOL_2DP_PTS)
                boot_store[(lkey, bkey)] = (mn * 100, lo * 100, hi * 100)

        bl = boot_store[("jev_loso_tau", "979b1fe")]
        bb_ = boot_store[("jev_bayes_050", "979b1fe")]
        print(
            f"| {cap:3d} | {jev_loso_s[mc].mean():.4f} ({int(jev_loso_s[mc].sum())}) | "
            f"{jev_bayes_s[mc].mean():.4f} ({int(jev_bayes_s[mc].sum())}) | "
            f"{cnn_std_s[mc].mean():.4f} | {uni_std_s[mc].mean():.4f} | {ideac_std_s[mc].mean():.4f} | "
            f"{ora_s.mean():.4f} | {d_auc:.4f} | "
            f"{bl[0]:+.2f} [{bl[1]:+.2f},{bl[2]:+.2f}] | {bb_[0]:+.2f} [{bb_[1]:+.2f},{bb_[2]:+.2f}] |"
        )

    # 6. Task (b): stop_confidence — ALL 5 heads x ALL 4 slices x ALL metrics + simple baselines!
    y_fail = 1 - jev_loso_s
    print("\n## (b) stop_confidence: {high_confidence_stop, uncertain_stop} (strict 7-fold LOSO)")
    print("| Model | Slice | Fails | AUROC | Within-Sess | Brier | ECE-10 | Flag(<=15%) | Prec | Rec | F1 | Check |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")

    variants = [
        ("qwen35_vision_only", "stop_p_fail_vis", "stop_flag_vis_opt", "stop_flag_vis_15"),
        ("qwen35_vision_plus_physics", "stop_p_fail_visphys", "stop_flag_visphys_opt", "stop_flag_visphys_15"),
        ("observable_physics_only_ablation", "stop_p_fail_phys", "stop_flag_phys_opt", "stop_flag_phys_15"),
        ("observable_physics_per_cap", "stop_p_fail_phys_pc", "stop_flag_phys_pc_opt", "stop_flag_phys_pc_15"),
        ("qwen35_vision_plus_physics_per_cap", "stop_p_fail_visphys_pc", "stop_flag_visphys_pc_opt", "stop_flag_visphys_pc_15"),
    ]
    for mkey, pcol, focol, f15col in variants:
        probs = np.array([float(r[pcol]) for r in rows], dtype=np.float64)
        f_opt = np.array([int(r[focol]) for r in rows], dtype=np.int64)
        f_15 = np.array([int(r[f15col]) for r in rows], dtype=np.int64)
        slices = [("pooled", np.ones(len(rows), dtype=bool))] + [(f"cap{c}", caps == c) for c in CAPS]
        for sname, mask in slices:
            yt, pr, fo, f15 = y_fail[mask], probs[mask], f_opt[mask], f_15[mask]
            auc = compute_auroc(yt, pr)
            ws_auc = compute_within_group_auroc(yt, pr, sess[mask])
            bri = compute_brier(yt, pr)
            ece = compute_ece(yt, pr, 10)
            prf_o = compute_prf(yt, fo)
            prf_15 = compute_prf(yt, f15)
            ref = manifest["stop_confidence"][mkey]["pooled_all_caps"] if sname == "pooled" else manifest["stop_confidence"][mkey]["by_cap"][sname[3:]]

            _check_eq(f"stop.{mkey}.{sname}.n_fail", int(yt.sum()), ref["n_fail"])
            _check_close(f"stop.{mkey}.{sname}.auroc", auc, ref["auroc"])
            _check_close(f"stop.{mkey}.{sname}.ws_auroc", ws_auc, ref["within_session_auroc"])
            _check_close(f"stop.{mkey}.{sname}.brier", bri, ref["brier"])
            _check_close(f"stop.{mkey}.{sname}.ece", ece, ref["ece_10bin"])
            for op_name, prf_got in (("op_best_f1_le15", prf_o), ("op_target_15pct", prf_15)):
                ref_op = ref[op_name]
                _check_eq(f"stop.{mkey}.{sname}.{op_name}.tp", prf_got["tp"], ref_op["tp"])
                _check_eq(f"stop.{mkey}.{sname}.{op_name}.n_flag", prf_got["n_flag"], ref_op["n_flag"])
                _check_close(f"stop.{mkey}.{sname}.{op_name}.flag_rate", prf_got["flag_rate"], ref_op["flag_rate"])
                _check_close(f"stop.{mkey}.{sname}.{op_name}.precision", prf_got["precision"], ref_op["precision"])
                _check_close(f"stop.{mkey}.{sname}.{op_name}.recall", prf_got["recall"], ref_op["recall"])
                _check_close(f"stop.{mkey}.{sname}.{op_name}.f1", prf_got["f1"], ref_op["f1"])

            print(
                f"| {mkey:34s} | {sname:6s} | {int(yt.sum()):4d}/{len(yt)} | {auc:.4f} | {ws_auc:.4f} | "
                f"{bri:.4f} | {ece:.4f} | {prf_o['flag_rate']*100:5.2f}% | {prf_o['precision']:.3f} | "
                f"{prf_o['recall']:.3f} | {prf_o['f1']:.4f} | PASS |"
            )

    # Verify simple & trivial baselines + Cap-50 diagnostics
    sb = manifest["stop_confidence"]["simple_and_trivial_baselines"]
    p_cap_rate = np.zeros(len(rows), dtype=np.float64)
    for s in SESSIONS:
        for c in CAPS:
            p_cap_rate[(sess == s) & (caps == c)] = y_fail[(sess != s) & (caps == c)].mean()
    cap_rank = np.select([caps == 50, caps == 25, caps == 15], [0.0, 1.0, 2.0])
    _check_close("base.cap_only_auroc", compute_auroc(y_fail, cap_rank), sb["cap_identity_only_pooled_auroc"])
    _check_close("base.cap_rate_brier_pooled", compute_brier(y_fail, p_cap_rate), sb["cap_rate_baseline_brier_pooled"])
    for c in CAPS:
        mc = caps == c
        _check_close(f"base.steps_auroc_c{c}", compute_auroc(y_fail[mc], jev_loso_steps[mc]), sb["steps_used_auroc_by_cap"][str(c)])
        _check_close(f"base.path_auroc_c{c}", compute_auroc(y_fail[mc], jev_loso_path[mc]), sb["path_l1_auroc_by_cap"][str(c)])
        _check_close(f"base.cap_rate_brier_c{c}", compute_brier(y_fail[mc], p_cap_rate[mc]), sb["cap_rate_baseline_brier_by_cap"][str(c)])

    c50d = manifest["stop_confidence"]["cap50_diagnostics"]
    m50_1008 = m50 & (sess == "2026-10-08")
    _check_eq("c50.n_failures", int(y_fail[m50].sum()), c50d["n_failures"])
    _check_eq("c50.1008_n_failures", int(y_fail[m50_1008].sum()), c50d["session_2026_10_08_n_failures"])
    fail_mics = {
        (rows[i]["volume"], int(rows[i]["jev_loso_stop_z"]), int(rows[i]["jev_loso_stop_x"]), int(rows[i]["jev_loso_stop_y"]))
        for i in range(len(rows))
        if caps[i] == 50 and y_fail[i] == 1
    }
    _check_eq("c50.distinct_fail_micrographs", len(fail_mics), c50d["n_distinct_failure_micrographs"])
    _check_close("c50.1008.vis", compute_auroc(y_fail[m50_1008], np.array([float(r["stop_p_fail_vis"]) for r in rows])[m50_1008]), c50d["session_2026_10_08_auroc"]["qwen35_vision_only"])
    _check_close("c50.1008.phys_pooled", compute_auroc(y_fail[m50_1008], np.array([float(r["stop_p_fail_phys"]) for r in rows])[m50_1008]), c50d["session_2026_10_08_auroc"]["observable_physics_only_pooled"])
    _check_close("c50.1008.phys_pc", compute_auroc(y_fail[m50_1008], np.array([float(r["stop_p_fail_phys_pc"]) for r in rows])[m50_1008]), c50d["session_2026_10_08_auroc"]["observable_physics_per_cap"])
    _check_close("c50.1008.steps", compute_auroc(y_fail[m50_1008], jev_loso_steps[m50_1008]), c50d["session_2026_10_08_auroc"]["steps_used_only"])

    print(f"\nSimple/trivial baselines & Cap-50 anatomy ({len(fail_mics)} distinct failure micrographs, "
          f"steps_used Cap-50 AUROC={sb['steps_used_auroc_by_cap']['50']:.4f}): PASS")
    dt = time.time() - t0
    print(f"\nALL CHECKS PASSED in {dt:.2f}s on CPU (pure stdlib + NumPy; tol <= {TOL_4DP}).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Judge replay for Challenge 3.25 Qwen3.5 Jev head")
    ap.add_argument("--replay", action="store_true", help="Run full SHA-256, live forward-pass, and metric replay")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ART_DIR)
    args = ap.parse_args()
    if not args.replay:
        ap.print_help()
        return 1
    try:
        return replay(args.artifacts_dir)
    except Exception as exc:
        print(f"REPLAY VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
