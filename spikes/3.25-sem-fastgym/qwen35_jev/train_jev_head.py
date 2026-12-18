"""Strict 7-fold LOSO training & evaluation of the lightweight Jev System-1 head
on frozen Qwen/Qwen3.5-0.8B visual embeddings for Challenge 3.25 SEM-FASTGym.

Architecture (Zero Backprop Through Qwen/Qwen3.5-0.8B; <1 MB Total Head Weights):
  Frozen Backbone: Qwen/Qwen3.5-0.8B (Qwen3_5ForConditionalGeneration,
  revision=2fc06364715b967f1860aea9cf38778875588b17, hidden_size=1024, Apache-2.0),
  visual-token mean-pooled last-layer hidden representation (L2-normalized).

  Physics-Grounded Two-Stage Jev System-1 Head (PyTorch autograd ONLY on tiny heads):
  - Stage 1 (Shared Visual Physics Bottleneck, 1024 -> 3 L2 linear head):
    Trained strictly on the 6 training sessions' real SEM micrographs to predict discrete
    (|z|, |x|+|y|, L1 = |z|+|x|+|y|).
  - Stage 2 (Nested Inner-6-Fold Cross-Fitted Typed Decision Heads):
    (a) route_initializer: {idea_c_pair, bounded_cnn_jump} + temperature-bounded score
        (min_slope=0.35) from shared start-bracket frames (p0, p0+2z) ONLY, executed live
        in FastSim with 0 budget/parity violations.
    (b) stop_confidence: {high_confidence_stop, uncertain_stop} + calibrated failure
        probability evaluated across:
          * qwen35_vision_only (stop micrograph -> Stage-1 L1 -> pooled Platt)
          * observable_physics_only_pooled (13 episode stats + cap -> pooled head)
          * qwen35_vision_plus_physics_pooled (inner-LOSO convex blend + pooled Platt)
          * observable_physics_per_cap (fair per-cap 13-stat physics head + per-cap Platt)
          * qwen35_vision_plus_physics_per_cap (fair per-cap convex blend + per-cap Platt)
          * steps_used_only_baseline & cap_rate_only_baseline (zero-fitting/trivial controls)
    (c) Visual physics sanity probe: pooled, within-session, and within-volume Spearman r
        and MAE vs classical 8D physics features and constant baseline.

Note on design iteration (schema_version qwen35_jev_v3):
  Head structure and calibration choices were refined after inspecting 7-fold LOSO results
  on these 40 volumes (v1 direct 1024-d heads -> v2 Stage-1 physics bottleneck -> v3 fair
  per-cap physics baselines and live weight-parity replay). There is no separate untouched
  holdout set beyond the 7 acquisition sessions.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arm_runner as ar  # noqa: E402

DEFAULT_CACHE_DIR = Path("/tmp/mic3-qwen35-325-cache")
DEFAULT_OUT_DIR = _THIS_DIR / "artifacts"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODEL_WEIGHTS_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
SESSIONS = [
    "2026-03-29",
    "2026-04-03",
    "2026-08-24",
    "2026-08-27",
    "2026-10-08",
    "2026-10-29",
    "2026-10-31",
]
CAPS = (50, 25, 15)


# --------------------------------------------------------------------------- #
# Metrics (exact mirrors of replay_qwen35_jev.py)
# --------------------------------------------------------------------------- #

def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return (float(ranks[y == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_within_group_auroc(y_true: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    """Pair-weighted within-group (e.g. within-session) AUROC diagnostic."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    num = 0.0
    den = 0.0
    for g in sorted(set(groups.tolist())):
        m = groups == g
        n_pos = int((y[m] == 1).sum())
        n_neg = int((y[m] == 0).sum())
        if n_pos > 0 and n_neg > 0:
            auc_g = compute_auroc(y[m], s[m])
            pairs = float(n_pos * n_neg)
            num += auc_g * pairs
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


def compute_binary_prf(y_true: np.ndarray, flags: np.ndarray) -> dict[str, float]:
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
    return {
        "n": int(n),
        "n_pos": int(n_pos),
        "n_flag": int(n_flag),
        "tp": int(tp),
        "flag_rate": n_flag / n if n > 0 else 0.0,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def bootstrap_diff(a: dict[str, float], b: dict[str, float], vids: list[str], n_boot: int = 10000, seed: int = 0):
    d = [a[v] - b[v] for v in vids]
    mean = sum(d) / len(d)
    k = len(d)
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    vols: np.ndarray,
    scores_b: np.ndarray | None = None,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Volume-cluster bootstrap 95% CI for AUROC (or AUROC_a - AUROC_b when scores_b is given)."""
    vids = sorted(set(vols.tolist()))
    idx_by_v = {v: np.where(vols == v)[0] for v in vids}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(vids), size=len(vids))
        idx = np.concatenate([idx_by_v[vids[i]] for i in pick])
        y_b = y_true[idx]
        if y_b.sum() == 0 or y_b.sum() == len(y_b):
            continue
        aa = compute_auroc(y_b, scores_a[idx])
        if scores_b is None:
            vals.append(aa)
        else:
            ab = compute_auroc(y_b, scores_b[idx])
            vals.append(aa - ab)
    vals_arr = np.asarray(vals, dtype=np.float64)
    point = compute_auroc(y_true, scores_a) if scores_b is None else (
        compute_auroc(y_true, scores_a) - compute_auroc(y_true, scores_b)
    )
    return {
        "point": round(float(point), 4),
        "ci95_lo": round(float(np.quantile(vals_arr, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(vals_arr, 0.975)), 4),
        "n_valid_boots": int(len(vals_arr)),
    }


# --------------------------------------------------------------------------- #
# Pure PyTorch Autograd Tiny Heads (ZERO backprop through Qwen3.5-0.8B)
# --------------------------------------------------------------------------- #

def standardize_fit(X_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return mu, sd


def standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu) / sd).astype(np.float32)


def fit_l2_linear_reg_torch(X_tr: np.ndarray, y_tr: np.ndarray, lam: float, seed: int = 42) -> nn.Linear:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = nn.Linear(X_tr.shape[1], y_tr.shape[1])
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    n = float(len(Xt))
    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        pred = m(Xt)
        loss = ((pred - yt) ** 2).mean() + (lam / n) * (m.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    m.eval()
    return m


def fit_l2_logistic_torch(X_tr: np.ndarray, y_tr: np.ndarray, l2_c: float = 0.5, seed: int = 42) -> nn.Linear:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = nn.Linear(X_tr.shape[1], 1)
    nn.init.zeros_(m.weight)
    nn.init.zeros_(m.bias)
    y = np.asarray(y_tr, dtype=np.float32)
    if len(np.unique(y)) < 2:
        p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        with torch.no_grad():
            m.bias.fill_(math.log(p0 / (1.0 - p0)))
        m.eval()
        return m

    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y).unsqueeze(1)
    bce = nn.BCEWithLogitsLoss(reduction="sum")
    reg_coeff = 0.5 / max(float(l2_c), 1e-6)
    opt = torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = m(Xt)
        loss = bce(logits, yt) + reg_coeff * (m.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    m.eval()
    return m


def fit_platt_torch(
    scores_oof: np.ndarray,
    y_oof: np.ndarray,
    seed: int = 42,
    min_slope: float = 0.0,
) -> tuple[float, float, bool]:
    """Fit monotonic Platt calibration p = sigmoid(a * z + b). Returns (a, b, hit_floor)."""
    y = np.asarray(y_oof, dtype=np.float32)
    z = np.asarray(scores_oof, dtype=np.float32).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
        return 0.0, float(math.log(p0 / (1.0 - p0))), True
    m = fit_l2_logistic_torch(z, y, l2_c=10.0, seed=seed)
    a = float(m.weight[0, 0].item())
    b = float(m.bias[0].item())
    hit_floor = False
    if a < min_slope:
        hit_floor = True
        a = float(min_slope)
        if a <= 0.0:
            p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
            return 0.0, float(math.log(p0 / (1.0 - p0))), True
        torch.manual_seed(seed)
        b_param = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        zt = torch.from_numpy((a * z).astype(np.float32))
        yt = torch.from_numpy(y).unsqueeze(1)
        bce = nn.BCEWithLogitsLoss(reduction="sum")
        opt = torch.optim.LBFGS([b_param], lr=1.0, max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = bce(zt + b_param, yt)
            loss.backward()
            return loss

        opt.step(closure)
        b = float(b_param.item())
    return a, b, hit_floor


def apply_platt(scores: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * np.asarray(scores, dtype=np.float64) + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_mlp_regressor_torch(X_tr: np.ndarray, y_tr: np.ndarray, hidden: int = 16, seed: int = 42) -> nn.Sequential:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    m = nn.Sequential(
        nn.Linear(X_tr.shape[1], hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(hidden, y_tr.shape[1]),
    )
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    Xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(80):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(m(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    m.eval()
    return m


def select_flag_threshold_under_budget(
    probs_oof: np.ndarray,
    y_oof: np.ndarray,
    max_flag_rate: float = 0.15,
) -> tuple[float, float]:
    p = np.asarray(probs_oof, dtype=np.float64)
    y = np.asarray(y_oof, dtype=np.int64)
    cands = np.unique(np.concatenate([np.quantile(p, np.linspace(0.80, 1.0, 201)), [1.01]]))
    best_f1 = -1.0
    best_tau = float(np.quantile(p, 1.0 - max_flag_rate))
    for tau in cands:
        fl = (p >= tau).astype(np.int64)
        if float(fl.mean()) <= max_flag_rate + 1e-9:
            prf = compute_binary_prf(y, fl)
            if prf["f1"] > best_f1:
                best_f1 = prf["f1"]
                best_tau = float(tau)
    p_sorted = np.sort(p)[::-1]
    k = int(math.floor(max_flag_rate * len(p)))
    if k <= 0:
        tau_15 = 1.01
    elif k >= len(p):
        tau_15 = 0.0
    else:
        tau_15 = float(p_sorted[k - 1])
        if float((p >= tau_15).mean()) > max_flag_rate + 1e-9:
            higher = p_sorted[p_sorted > tau_15]
            tau_15 = float(higher[-1]) if len(higher) else 1.01
    return best_tau, tau_15


# --------------------------------------------------------------------------- #
# Frozen Qwen3.5-0.8B Embedding Store & Observable Telemetry
# --------------------------------------------------------------------------- #

class EmbeddingStore:
    def __init__(self, cache_dir: Path, pool_key: str = "emb_img") -> None:
        self.cache_dir = Path(cache_dir)
        self.pool_key = pool_key
        self.maps: dict[str, dict[tuple[int, int, int], np.ndarray]] = {}
        for vid in ar.VIDS:
            d = np.load(self.cache_dir / f"{vid}.npz")
            offs = [tuple(int(v) for v in o) for o in d["offsets"]]
            embs = d[pool_key].astype(np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            embs = embs / np.maximum(norms, 1e-6)
            self.maps[vid] = {o: embs[i] for i, o in enumerate(offs)}

    def get(self, vid: str, pos: tuple[int, int, int]) -> np.ndarray:
        return self.maps[vid][tuple(int(x) for x in pos)]


def cap_features(cap: int) -> np.ndarray:
    return np.array([cap / 50.0, float(cap == 50), float(cap == 25), float(cap == 15)], dtype=np.float32)


def episode_physics_features(ep: dict[str, Any], cap: int) -> np.ndarray:
    """Strictly observable episode-paid physics telemetry vector (13 dims)."""
    ml = float(ep["model_l1"])
    has_ml = 1.0 if ml >= 0 else 0.0
    ml_val = max(0.0, min(ml, 15.0)) / 15.0
    return np.array(
        [
            float(ep["steps"]) / float(cap),
            float(ep["peak_unverified"]),
            float(ep["n_acq_nb"]) / 6.0,
            float(np.clip(ep["min_nb_drop"], -2.0, 2.0)),
            has_ml,
            ml_val,
            float(ep["stop_score"]),
            float(ep["start_score"]),
            float(ep["score_gain"]),
            float(ep["stop_coarse_score"]),
            float(ep["stop_lmax_score"]),
            float(ep["stop_ellipticity"]),
            float(ep["stop_scale_s2"]),
        ],
        dtype=np.float32,
    )


# --------------------------------------------------------------------------- #
# Stage 1: Visual Physics Bottleneck & Sanity Probe (strict 7-fold LOSO)
# --------------------------------------------------------------------------- #

def fit_stage1_physics_bottleneck(
    records: list[dict],
    store: EmbeddingStore,
    env: ar.FastArmEnvironment,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    s0_recs = [r for r in records if r["cap"] == 50]
    assert len(s0_recs) == 2560

    X_s0 = np.stack([store.get(r["volume"], tuple(r["start"])) for r in s0_recs], axis=0)
    X_phys_s0 = np.stack([
        env.tables[r["volume"]].phys[env.tables[r["volume"]].index[tuple(r["start"])]]
        for r in s0_recs
    ], axis=0).astype(np.float32)
    y_s0 = np.array(
        [[abs(r["start"][0]), abs(r["start"][1]) + abs(r["start"][2]), sum(abs(v) for v in r["start"])] for r in s0_recs],
        dtype=np.float32,
    )
    sess_s0 = np.array([r["session"] for r in s0_recs])
    vol_s0 = np.array([r["volume"] for r in s0_recs])

    lam_grid = (5000.0, 15000.0, 30000.0, 50000.0)
    preds_l2 = np.zeros_like(y_s0)
    preds_mlp = np.zeros_like(y_s0)
    preds_phys = np.zeros_like(y_s0)
    preds_const = np.zeros_like(y_s0)

    weights_export: dict[str, np.ndarray] = {}
    stage1_models: dict[str, Any] = {"outer": {}, "inner": {}, "chosen_lam": {}}

    for fi, held in enumerate(SESSIONS):
        tr = sess_s0 != held
        te = sess_s0 == held
        tr_sessions = [s for s in SESSIONS if s != held]

        best_lam = lam_grid[0]
        best_mae = float("inf")
        best_inner_models: dict[str, tuple[np.ndarray, np.ndarray, nn.Linear]] = {}

        for lam in lam_grid:
            oof_p = np.zeros_like(y_s0)
            cur_inner = {}
            for ji, inner_s in enumerate(tr_sessions):
                in_tr = tr & (sess_s0 != inner_s)
                in_val = tr & (sess_s0 == inner_s)
                mu_i, sd_i = standardize_fit(X_s0[in_tr])
                m_i = fit_l2_linear_reg_torch(standardize_apply(X_s0[in_tr], mu_i, sd_i), y_s0[in_tr], lam=lam, seed=100 + fi * 10 + ji)
                with torch.no_grad():
                    oof_p[in_val] = m_i(torch.from_numpy(standardize_apply(X_s0[in_val], mu_i, sd_i))).numpy()
                cur_inner[inner_s] = (mu_i, sd_i, m_i)
            mae_l1 = float(np.mean(np.abs(y_s0[tr, 2] - oof_p[tr, 2])))
            if mae_l1 < best_mae:
                best_mae = mae_l1
                best_lam = lam
                best_inner_models = cur_inner

        stage1_models["inner"][held] = best_inner_models
        stage1_models["chosen_lam"][held] = best_lam

        mu_o, sd_o = standardize_fit(X_s0[tr])
        m_o = fit_l2_linear_reg_torch(standardize_apply(X_s0[tr], mu_o, sd_o), y_s0[tr], lam=best_lam, seed=200 + fi)
        stage1_models["outer"][held] = (mu_o, sd_o, m_o)
        with torch.no_grad():
            preds_l2[te] = m_o(torch.from_numpy(standardize_apply(X_s0[te], mu_o, sd_o))).numpy()

        m_mlp = fit_mlp_regressor_torch(standardize_apply(X_s0[tr], mu_o, sd_o), y_s0[tr], hidden=16, seed=300 + fi)
        with torch.no_grad():
            preds_mlp[te] = m_mlp(torch.from_numpy(standardize_apply(X_s0[te], mu_o, sd_o))).numpy()

        mu_p, sd_p = standardize_fit(X_phys_s0[tr])
        m_ph = fit_mlp_regressor_torch(standardize_apply(X_phys_s0[tr], mu_p, sd_p), y_s0[tr], hidden=16, seed=400 + fi)
        with torch.no_grad():
            preds_phys[te] = m_ph(torch.from_numpy(standardize_apply(X_phys_s0[te], mu_p, sd_p))).numpy()

        preds_const[te] = y_s0[tr].mean(axis=0, keepdims=True)

        # Store full float32 weights for exact live NumPy forward-pass parity (still <180 KB total!)
        weights_export[f"s1_probe_f{fi}_mu"] = mu_o.astype(np.float32)
        weights_export[f"s1_probe_f{fi}_sd"] = sd_o.astype(np.float32)
        weights_export[f"s1_probe_f{fi}_w"] = m_o.weight.detach().numpy().astype(np.float32)
        weights_export[f"s1_probe_f{fi}_b"] = m_o.bias.detach().numpy().astype(np.float32)

    def _eval(P: np.ndarray) -> dict[str, Any]:
        out = {}
        for j, name in enumerate(("defocus_abs_z", "astig_abs_xy", "residual_l1")):
            yt, yp = y_s0[:, j], P[:, j]
            rho = float(spearmanr(yt, yp).statistic) if np.std(yp) > 1e-9 else 0.0
            pr = float(pearsonr(yt, yp).statistic) if np.std(yp) > 1e-9 else 0.0
            mae = float(np.mean(np.abs(yt - yp)))
            r2 = float(1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))
            per_sess = {}
            ws_rhos = []
            for s in SESSIONS:
                m = sess_s0 == s
                sr = float(spearmanr(yt[m], yp[m]).statistic) if np.std(yp[m]) > 1e-9 else 0.0
                ws_rhos.append(sr)
                per_sess[s] = {"spearman_r": round(sr, 4), "mae": round(float(np.mean(np.abs(yt[m] - yp[m]))), 4)}
            wv_rhos = []
            for v in ar.VIDS:
                m = vol_s0 == v
                if np.std(yt[m]) > 0 and np.std(yp[m]) > 1e-9:
                    wv_rhos.append(float(spearmanr(yt[m], yp[m]).statistic))
            out[name] = {
                "spearman_r": round(rho, 4),
                "within_session_mean_spearman_r": round(float(np.mean(ws_rhos)), 4),
                "within_volume_mean_spearman_r": round(float(np.mean(wv_rhos)), 4) if wv_rhos else 0.0,
                "within_volume_positive_count": int(sum(r > 0 for r in wv_rhos)),
                "pearson_r": round(pr, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
                "per_session": per_sess,
            }
        return out

    probe_pred_map = {}
    for i, r in enumerate(s0_recs):
        probe_pred_map[(r["volume"], tuple(r["start"]))] = {
            "pred_abs_z": float(preds_l2[i, 0]),
            "pred_abs_xy": float(preds_l2[i, 1]),
            "pred_l1": float(preds_l2[i, 2]),
            "pred_mlp16_abs_z": float(preds_mlp[i, 0]),
            "pred_mlp16_abs_xy": float(preds_mlp[i, 1]),
            "pred_mlp16_l1": float(preds_mlp[i, 2]),
            "pred_phys8d_abs_z": float(preds_phys[i, 0]),
            "pred_phys8d_abs_xy": float(preds_phys[i, 1]),
            "pred_phys8d_l1": float(preds_phys[i, 2]),
        }

    summary = {
        "n_unique_start_micrographs": len(s0_recs),
        "chosen_l2_lambda_per_fold": stage1_models["chosen_lam"],
        "qwen35_l2_linear": _eval(preds_l2),
        "qwen35_mlp16": _eval(preds_mlp),
        "classical_physics_8d_mlp16": _eval(preds_phys),
        "train_mean_constant": _eval(preds_const),
    }
    stage1_models["probe_pred_map"] = probe_pred_map
    return summary, weights_export, stage1_models


def _predict_stage1(model_tuple: tuple[np.ndarray, np.ndarray, nn.Linear], E: np.ndarray) -> np.ndarray:
    mu, sd, m = model_tuple
    with torch.no_grad():
        return m(torch.from_numpy(standardize_apply(E, mu, sd))).numpy()


# --------------------------------------------------------------------------- #
# Task (a): route_initializer (strict 7-fold LOSO + nested cross-fit + live FastSim)
# --------------------------------------------------------------------------- #

def run_route_initializer(
    records: list[dict],
    store: EmbeddingStore,
    env: ar.FastArmEnvironment,
    stage1_models: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    n = len(records)
    sess_arr = np.array([r["session"] for r in records])
    cap_arr = np.array([r["cap"] for r in records], dtype=np.int64)
    s_cnn = np.array([r["cnn_prefixed"]["success"] for r in records], dtype=np.int64)
    s_ideac = np.array([r["ideac_prefixed"]["success"] for r in records], dtype=np.int64)
    disc = s_cnn != s_ideac
    y_iw = (s_ideac > s_cnn).astype(np.int64)

    for r in records:
        assert 2 in r["prefix_dzs"], f"Unpaid +2z frame for {r['volume']} cap {r['cap']}"
    E_p0 = np.stack([store.get(r["volume"], tuple(r["start"])) for r in records], axis=0)
    E_p2 = np.stack([store.get(r["volume"], (r["start"][0] + 2, r["start"][1], r["start"][2])) for r in records], axis=0)
    cos_02 = np.sum(E_p0 * E_p2, axis=1, keepdims=True).astype(np.float32)

    p_ideac_cal = np.zeros(n, dtype=np.float64)
    raw_logits = np.zeros(n, dtype=np.float64)
    route_bayes = np.zeros(n, dtype=np.int64)
    route_loso = np.zeros(n, dtype=np.int64)
    fold_meta: dict[str, Any] = {}
    weights_export: dict[str, np.ndarray] = {}
    n_cal_at_floor = 0

    def _build_feats(pr0: np.ndarray, pr2: np.ndarray, c02: np.ndarray) -> np.ndarray:
        return np.concatenate([pr0[:, [0, 2]], pr2[:, [0, 2]], (pr2 - pr0)[:, [0, 2]], c02], axis=1).astype(np.float32)

    for fi, held in enumerate(SESSIONS):
        tr_all = sess_arr != held
        te_all = sess_arr == held
        tr_sessions = [s for s in SESSIONS if s != held]

        pr0_tr_oof = np.zeros((n, 3), dtype=np.float32)
        pr2_tr_oof = np.zeros((n, 3), dtype=np.float32)
        for ss in tr_sessions:
            m_val = sess_arr == ss
            pr0_tr_oof[m_val] = _predict_stage1(stage1_models["inner"][held][ss], E_p0[m_val])
            pr2_tr_oof[m_val] = _predict_stage1(stage1_models["inner"][held][ss], E_p2[m_val])

        pr0_te = _predict_stage1(stage1_models["outer"][held], E_p0[te_all])
        pr2_te = _predict_stage1(stage1_models["outer"][held], E_p2[te_all])

        F_tr_oof = _build_feats(pr0_tr_oof, pr2_tr_oof, cos_02)
        F_te = _build_feats(pr0_te, pr2_te, cos_02[te_all])

        te_idx = np.where(te_all)[0]
        tau_by_cap: dict[int, float] = {}
        platt_by_cap: dict[int, tuple[float, float]] = {}

        for ci, cap in enumerate(CAPS):
            oof_z_c = np.zeros(n, dtype=np.float64)
            for ji, inner_s in enumerate(tr_sessions):
                in_tr_d = tr_all & (sess_arr != inner_s) & disc & (cap_arr == cap)
                in_val_c = tr_all & (sess_arr == inner_s) & (cap_arr == cap)
                mu_i, sd_i = standardize_fit(F_tr_oof[in_tr_d])
                m_i = fit_l2_logistic_torch(standardize_apply(F_tr_oof[in_tr_d], mu_i, sd_i), y_iw[in_tr_d], l2_c=0.2, seed=1000 + fi * 30 + ci * 10 + ji)
                with torch.no_grad():
                    oof_z_c[in_val_c] = m_i(torch.from_numpy(standardize_apply(F_tr_oof[in_val_c], mu_i, sd_i))).squeeze(1).numpy()

            tr_disc_c = tr_all & disc & (cap_arr == cap)
            tr_c = tr_all & (cap_arr == cap)
            a_c, b_c, hit_fl = fit_platt_torch(oof_z_c[tr_disc_c], y_iw[tr_disc_c], seed=1500 + fi * 10 + ci, min_slope=0.35)
            if hit_fl:
                n_cal_at_floor += 1
            platt_by_cap[cap] = (a_c, b_c)
            p_oof_c = apply_platt(oof_z_c[tr_c], a_c, b_c)

            sc_c = s_cnn[tr_c]
            si_c = s_ideac[tr_c]
            cands = [1.01, 0.0] + [float(t) for t in np.linspace(0.25, 0.75, 51)]
            best_u = -1
            best_t = 0.5
            for t in cands:
                u = int(np.where(p_oof_c >= t, si_c, sc_c).sum())
                if u > best_u:
                    best_u = u
                    best_t = t
            tau_by_cap[cap] = float(best_t)

            mu_o, sd_o = standardize_fit(F_tr_oof[tr_disc_c])
            m_o = fit_l2_logistic_torch(standardize_apply(F_tr_oof[tr_disc_c], mu_o, sd_o), y_iw[tr_disc_c], l2_c=0.2, seed=2000 + fi * 10 + ci)
            loc_c = cap_arr[te_all] == cap
            with torch.no_grad():
                z_te_c = m_o(torch.from_numpy(standardize_apply(F_te[loc_c], mu_o, sd_o))).squeeze(1).numpy()
            p_te_c = apply_platt(z_te_c, a_c, b_c)

            g_idx = te_idx[loc_c]
            raw_logits[g_idx] = z_te_c
            p_ideac_cal[g_idx] = p_te_c
            route_bayes[g_idx] = (p_te_c >= 0.5).astype(np.int64)
            route_loso[g_idx] = (p_te_c >= best_t).astype(np.int64)

            weights_export[f"route_f{fi}_c{cap}_mu"] = mu_o.astype(np.float32)
            weights_export[f"route_f{fi}_c{cap}_sd"] = sd_o.astype(np.float32)
            weights_export[f"route_f{fi}_c{cap}_w"] = m_o.weight.detach().numpy().astype(np.float32)
            weights_export[f"route_f{fi}_c{cap}_b"] = m_o.bias.detach().numpy().astype(np.float32)
            weights_export[f"route_f{fi}_c{cap}_cal"] = np.array([a_c, b_c, best_t], dtype=np.float32)

        fold_meta[held] = {
            "platt_by_cap": {str(c): [round(platt_by_cap[c][0], 4), round(platt_by_cap[c][1], 4)] for c in CAPS},
            "tau_by_cap": {str(c): round(tau_by_cap[c], 4) for c in CAPS},
            "held_out_ideac_rate_bayes": {str(c): round(float(route_bayes[te_all & (cap_arr == c)].mean()), 4) for c in CAPS},
            "held_out_ideac_rate_loso_tau": {str(c): round(float(route_loso[te_all & (cap_arr == c)].mean()), 4) for c in CAPS},
        }

    routed_episodes: list[dict[str, Any]] = []
    parity_checks = {"checked": 0, "mismatches": 0, "budget_violations": 0}
    for i, r in enumerate(records):
        vid = r["volume"]
        st = tuple(r["start"])
        cap = int(r["cap"])
        pref = tuple(r["prefix_dzs"])

        arm_l = "idea_c_pair" if route_loso[i] == 1 else "bounded_cnn_jump"
        spec_l = r["ideac_spec"] if arm_l == "idea_c_pair" else r["cnn_spec"]
        ep_l = env.run_episode(vid, st, cap, spec_l, prefix_dzs=pref)

        exp_l = r["ideac_prefixed"] if arm_l == "idea_c_pair" else r["cnn_prefixed"]
        parity_checks["checked"] += 1
        if ep_l["steps"] > cap:
            parity_checks["budget_violations"] += 1
        if (
            ep_l["outcome"] != exp_l["outcome"]
            or ep_l["steps"] != exp_l["steps"]
            or ep_l["path_l1"] != exp_l["path_l1"]
            or tuple(ep_l["final_pos"]) != tuple(exp_l["final_pos"])
        ):
            parity_checks["mismatches"] += 1

        arm_b = "idea_c_pair" if route_bayes[i] == 1 else "bounded_cnn_jump"
        spec_b = r["ideac_spec"] if arm_b == "idea_c_pair" else r["cnn_spec"]
        ep_b = ep_l if arm_b == arm_l else env.run_episode(vid, st, cap, spec_b, prefix_dzs=pref)
        assert ep_b["steps"] <= cap

        routed_episodes.append({
            "idx": i,
            "p_ideac": float(p_ideac_cal[i]),
            "raw_logit": float(raw_logits[i]),
            "arm_loso": arm_l,
            "spec_loso": spec_l,
            "ep_loso": ep_l,
            "arm_bayes": arm_b,
            "spec_bayes": spec_b,
            "ep_bayes": ep_b,
        })

    assert parity_checks["mismatches"] == 0, f"Routing parity mismatch: {parity_checks}"
    assert parity_checks["budget_violations"] == 0, f"Budget violation: {parity_checks}"

    vols_arr = np.array([r["volume"] for r in records])

    def _vol_rates(succ_vec: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        return {v: float(succ_vec[mask & (vols_arr == v)].mean()) for v in ar.VIDS}

    s_loso = np.array([re["ep_loso"]["success"] for re in routed_episodes], dtype=np.int64)
    s_bayes = np.array([re["ep_bayes"]["success"] for re in routed_episodes], dtype=np.int64)
    s_cnn_std = np.array([r["cnn_standalone"]["success"] for r in records], dtype=np.int64)
    s_ideac_std = np.array([r["ideac_standalone"]["success"] for r in records], dtype=np.int64)
    s_uni_std = np.array([r["unified_standalone"]["success"] for r in records], dtype=np.int64)
    s_oracle = np.maximum(s_cnn, s_ideac)

    cap_results: dict[str, Any] = {}
    for cap in CAPS:
        mc = cap_arr == cap
        mc_d = mc & disc
        d_auc = compute_auroc(y_iw[mc_d], p_ideac_cal[mc_d])
        d_bri = compute_brier(y_iw[mc_d], p_ideac_cal[mc_d])
        d_ece = compute_ece(y_iw[mc_d], p_ideac_cal[mc_d])

        vr_l = _vol_rates(s_loso, mc)
        vr_b = _vol_rates(s_bayes, mc)
        vr_c = _vol_rates(s_cnn_std, mc)
        vr_i = _vol_rates(s_ideac_std, mc)
        vr_u = _vol_rates(s_uni_std, mc)

        comps = {}
        for label, vr_a in (("jev_loso_tau", vr_l), ("jev_bayes_050", vr_b)):
            comps[label] = {}
            for bname, vr_ref in (("979b1fe", vr_c), ("ee85bc8", vr_u), ("idea_c", vr_i)):
                mn, lo, hi = bootstrap_diff(vr_a, vr_ref, ar.VIDS)
                comps[label][f"minus_{bname}"] = {
                    "mean_pts": round(mn * 100, 2),
                    "ci95_lo_pts": round(lo * 100, 2),
                    "ci95_hi_pts": round(hi * 100, 2),
                }

        cap_results[str(cap)] = {
            "n_episodes": int(mc.sum()),
            "n_discordant": int(mc_d.sum()),
            "discordant_auroc": round(d_auc, 4) if not math.isnan(d_auc) else None,
            "discordant_brier": round(d_bri, 4) if not math.isnan(d_bri) else None,
            "discordant_ece": round(d_ece, 4) if not math.isnan(d_ece) else None,
            "exact_jev_loso_tau": round(float(s_loso[mc].mean()), 4),
            "succ_jev_loso_tau": int(s_loso[mc].sum()),
            "ideac_share_loso_tau": round(float(route_loso[mc].mean()), 4),
            "exact_jev_bayes_050": round(float(s_bayes[mc].mean()), 4),
            "succ_jev_bayes_050": int(s_bayes[mc].sum()),
            "ideac_share_bayes_050": round(float(route_bayes[mc].mean()), 4),
            "exact_979b1fe": round(float(s_cnn_std[mc].mean()), 4),
            "succ_979b1fe": int(s_cnn_std[mc].sum()),
            "exact_ee85bc8": round(float(s_uni_std[mc].mean()), 4),
            "succ_ee85bc8": int(s_uni_std[mc].sum()),
            "exact_idea_c": round(float(s_ideac_std[mc].mean()), 4),
            "succ_idea_c": int(s_ideac_std[mc].sum()),
            "exact_oracle_upper_bound": round(float(s_oracle[mc].mean()), 4),
            "succ_oracle_upper_bound": int(s_oracle[mc].sum()),
            "paired_bootstrap_40vol": comps,
        }

    return {
        "parity_checks": parity_checks,
        "calibration_min_slope_floor": 0.35,
        "calibrators_at_floor": f"{n_cal_at_floor}/21",
        "folds": fold_meta,
        "by_cap": cap_results,
    }, weights_export, routed_episodes


# --------------------------------------------------------------------------- #
# Task (b): stop_confidence (strict 7-fold LOSO, pooled + fair per-cap baselines)
# --------------------------------------------------------------------------- #

def run_stop_confidence(
    records: list[dict],
    routed_episodes: list[dict],
    store: EmbeddingStore,
    stage1_models: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Strict 7-fold LOSO stop_confidence on the routed controller's actual stop micrographs:
      1. qwen35_vision_only: stop micrograph -> Stage-1 L1 -> pooled Platt
      2. observable_physics_only_pooled: 13 episode stats + cap(4) -> pooled linear head -> pooled Platt
      3. qwen35_vision_plus_physics_pooled: inner-LOSO convex blend of (1) & (2) -> pooled Platt
      4. observable_physics_per_cap: fair per-cap 13-stat linear head (separate per cap 50/25/15) -> per-cap Platt
      5. qwen35_vision_plus_physics_per_cap: fair per-cap convex blend of (1) & (4) -> per-cap Platt
    """
    n = len(records)
    sess_arr = np.array([r["session"] for r in records])
    vol_arr = np.array([r["volume"] for r in records])
    cap_arr = np.array([r["cap"] for r in records], dtype=np.int64)
    y_fail = np.array([1 - re["ep_loso"]["success"] for re in routed_episodes], dtype=np.int64)
    steps_arr = np.array([re["ep_loso"]["steps"] for re in routed_episodes], dtype=np.float64)
    path_arr = np.array([re["ep_loso"]["path_l1"] for re in routed_episodes], dtype=np.float64)

    E_stop = np.stack([store.get(r["volume"], tuple(re["ep_loso"]["stop_img_pos"])) for r, re in zip(records, routed_episodes)], axis=0)
    X_phys_13 = np.stack([episode_physics_features(re["ep_loso"], int(r["cap"])) for r, re in zip(records, routed_episodes)], axis=0)
    X_phys_17 = np.stack([
        np.concatenate([X_phys_13[i], cap_features(int(r["cap"]))], axis=0)
        for i, r in enumerate(records)
    ], axis=0)

    out_arrays = {
        k: np.zeros(n, dtype=np.float64 if k.startswith("p_") else np.int64)
        for k in (
            "p_fail_vis", "flag_vis_opt", "flag_vis_15",
            "p_fail_visphys", "flag_visphys_opt", "flag_visphys_15",
            "p_fail_phys", "flag_phys_opt", "flag_phys_15",
            "p_fail_phys_pc", "flag_phys_pc_opt", "flag_phys_pc_15",
            "p_fail_visphys_pc", "flag_visphys_pc_opt", "flag_visphys_pc_15",
            "p_cap_rate",
        )
    }
    weights_export: dict[str, np.ndarray] = {}
    fold_info: dict[str, Any] = {}

    for fi, held in enumerate(SESSIONS):
        tr = sess_arr != held
        te = sess_arr == held
        te_idx = np.where(te)[0]
        tr_sessions = [s for s in SESSIONS if s != held]
        y_tr = y_fail[tr]
        c_tr = cap_arr[tr]

        # Trivial LOSO cap-rate baseline (predict training failure rate of that cap)
        for cap in CAPS:
            out_arrays["p_cap_rate"][te & (cap_arr == cap)] = float(y_fail[tr & (cap_arr == cap)].mean())

        # Inner-6-fold OOF signals: vision L1, pooled physics (17D), and fair per-cap physics (13D)
        vis_oof = np.zeros(n, dtype=np.float64)
        phys_oof = np.zeros(n, dtype=np.float64)
        phys_pc_oof = np.zeros(n, dtype=np.float64)
        for ji, inner_s in enumerate(tr_sessions):
            m_val = sess_arr == inner_s
            vis_oof[m_val] = _predict_stage1(stage1_models["inner"][held][inner_s], E_stop[m_val])[:, 2]

            in_tr = tr & (sess_arr != inner_s)
            mu_i, sd_i = standardize_fit(X_phys_17[in_tr])
            m_ph_i = fit_l2_logistic_torch(standardize_apply(X_phys_17[in_tr], mu_i, sd_i), y_fail[in_tr], l2_c=0.5, seed=3000 + fi * 10 + ji)
            with torch.no_grad():
                phys_oof[m_val] = m_ph_i(torch.from_numpy(standardize_apply(X_phys_17[m_val], mu_i, sd_i))).squeeze(1).numpy()

            # Fair per-cap physics head (13 observable stats, trained strictly on cap c of inner training sessions)
            for ci, cap in enumerate(CAPS):
                in_tr_c = in_tr & (cap_arr == cap)
                val_c = m_val & (cap_arr == cap)
                mu_ic, sd_ic = standardize_fit(X_phys_13[in_tr_c])
                m_pc_i = fit_l2_logistic_torch(standardize_apply(X_phys_13[in_tr_c], mu_ic, sd_ic), y_fail[in_tr_c], l2_c=0.5, seed=6000 + fi * 30 + ci * 10 + ji)
                with torch.no_grad():
                    phys_pc_oof[val_c] = m_pc_i(torch.from_numpy(standardize_apply(X_phys_13[val_c], mu_ic, sd_ic))).squeeze(1).numpy()

        # Outer models strictly on all 6 training sessions
        vis_te = _predict_stage1(stage1_models["outer"][held], E_stop[te])[:, 2].astype(np.float64)
        mu_ph, sd_ph = standardize_fit(X_phys_17[tr])
        m_ph_o = fit_l2_logistic_torch(standardize_apply(X_phys_17[tr], mu_ph, sd_ph), y_fail[tr], l2_c=0.5, seed=3500 + fi)
        with torch.no_grad():
            phys_te = m_ph_o(torch.from_numpy(standardize_apply(X_phys_17[te], mu_ph, sd_ph))).squeeze(1).numpy().astype(np.float64)

        # Standardize pooled OOF signals strictly on tr
        v_mu, v_sd = float(vis_oof[tr].mean()), max(float(vis_oof[tr].std()), 1e-6)
        p_mu, p_sd = float(phys_oof[tr].mean()), max(float(phys_oof[tr].std()), 1e-6)
        zv_tr = (vis_oof[tr] - v_mu) / v_sd
        zp_tr = (phys_oof[tr] - p_mu) / p_sd
        zv_te = (vis_te - v_mu) / v_sd
        zp_te = (phys_te - p_mu) / p_sd

        best_w = 0.35
        best_score = -1.0
        for w_cand in np.linspace(0.0, 1.0, 21):
            zm = w_cand * zv_tr + (1.0 - w_cand) * zp_tr
            sc_val = compute_auroc(y_tr, zm)
            if not math.isnan(sc_val) and sc_val > best_score:
                best_score = sc_val
                best_w = float(w_cand)
        zmix_tr = best_w * zv_tr + (1.0 - best_w) * zp_tr
        zmix_te = best_w * zv_te + (1.0 - best_w) * zp_te

        # Fit pooled Platt + per-cap <=15% thresholds for the 3 pooled heads
        fold_cal_info: dict[str, Any] = {"chosen_w_vis_pooled": round(best_w, 3), "chosen_w_vis_per_cap": {}}
        for hi, (hname, z_tr_h, z_te_h, pkey, fopt_key, f15_key) in enumerate([
            ("vis", zv_tr, zv_te, "p_fail_vis", "flag_vis_opt", "flag_vis_15"),
            ("visphys", zmix_tr, zmix_te, "p_fail_visphys", "flag_visphys_opt", "flag_visphys_15"),
            ("phys", zp_tr, zp_te, "p_fail_phys", "flag_phys_opt", "flag_phys_15"),
        ]):
            a_h, b_h, _ = fit_platt_torch(z_tr_h, y_tr, seed=4000 + fi * 10 + hi)
            p_oof_h = apply_platt(z_tr_h, a_h, b_h)
            p_te_h = apply_platt(z_te_h, a_h, b_h)
            out_arrays[pkey][te] = p_te_h

            taus_opt, taus_15 = {}, {}
            for cap in CAPS:
                m_tr_c = c_tr == cap
                t_opt, t_15 = select_flag_threshold_under_budget(p_oof_h[m_tr_c], y_tr[m_tr_c], max_flag_rate=0.15)
                taus_opt[cap] = t_opt
                taus_15[cap] = t_15
                loc_c = cap_arr[te] == cap
                out_arrays[fopt_key][te_idx[loc_c]] = (p_te_h[loc_c] >= t_opt).astype(np.int64)
                out_arrays[f15_key][te_idx[loc_c]] = (p_te_h[loc_c] >= t_15).astype(np.int64)

            weights_export[f"stop_{hname}_f{fi}_cal"] = np.array(
                [a_h, b_h, taus_opt[50], taus_opt[25], taus_opt[15], taus_15[50], taus_15[25], taus_15[15]],
                dtype=np.float32,
            )
            fold_cal_info[hname] = {"platt": [round(a_h, 4), round(b_h, 4)], "tau_opt": {str(c): round(taus_opt[c], 4) for c in CAPS}}

        # Outer fair per-cap physics (13D) & per-cap vision+physics heads
        for ci, cap in enumerate(CAPS):
            tr_c = tr & (cap_arr == cap)
            loc_c = cap_arr[te] == cap
            g_c = te_idx[loc_c]

            mu_pc, sd_pc = standardize_fit(X_phys_13[tr_c])
            m_pc_o = fit_l2_logistic_torch(standardize_apply(X_phys_13[tr_c], mu_pc, sd_pc), y_fail[tr_c], l2_c=0.5, seed=6500 + fi * 10 + ci)
            with torch.no_grad():
                pc_te_c = m_pc_o(torch.from_numpy(standardize_apply(X_phys_13[g_c], mu_pc, sd_pc))).squeeze(1).numpy().astype(np.float64)

            # Standardize per-cap vision & per-cap physics strictly on tr_c
            vc_mu, vc_sd = float(vis_oof[tr_c].mean()), max(float(vis_oof[tr_c].std()), 1e-6)
            pc_mu, pc_sd = float(phys_pc_oof[tr_c].mean()), max(float(phys_pc_oof[tr_c].std()), 1e-6)
            zvc_tr = (vis_oof[tr_c] - vc_mu) / vc_sd
            zpc_tr = (phys_pc_oof[tr_c] - pc_mu) / pc_sd
            zvc_te = (vis_te[loc_c] - vc_mu) / vc_sd
            zpc_te = (pc_te_c - pc_mu) / pc_sd

            best_wc = 0.5
            best_sc = -1.0
            y_tr_c = y_fail[tr_c]
            for w_cand in np.linspace(0.0, 1.0, 21):
                zmc = w_cand * zvc_tr + (1.0 - w_cand) * zpc_tr
                sc_c = compute_auroc(y_tr_c, zmc)
                if not math.isnan(sc_c) and sc_c > best_sc:
                    best_sc = sc_c
                    best_wc = float(w_cand)
            fold_cal_info["chosen_w_vis_per_cap"][str(cap)] = round(best_wc, 3)

            zmix_pc_tr = best_wc * zvc_tr + (1.0 - best_wc) * zpc_tr
            zmix_pc_te = best_wc * zvc_te + (1.0 - best_wc) * zpc_te

            # Fair per-cap physics uses direct logistic probability sigmoid(z) (no redundant inner-fold Platt
            # clamp that zeros out slope on 0-positive inner Cap-50 folds); thresholds still fit strictly on OOF!
            p_pc_oof = apply_platt(phys_pc_oof[tr_c], 1.0, 0.0)
            p_pc_te = apply_platt(pc_te_c, 1.0, 0.0)
            t_opt_pc, t_15_pc = select_flag_threshold_under_budget(p_pc_oof, y_tr_c, max_flag_rate=0.15)
            out_arrays["p_fail_phys_pc"][g_c] = p_pc_te
            out_arrays["flag_phys_pc_opt"][g_c] = (p_pc_te >= t_opt_pc).astype(np.int64)
            out_arrays["flag_phys_pc_15"][g_c] = (p_pc_te >= t_15_pc).astype(np.int64)
            weights_export[f"stop_phys_pc_f{fi}_c{cap}_cal"] = np.array([1.0, 0.0, t_opt_pc, t_15_pc], dtype=np.float32)

            # Per-cap vision+physics convex blend calibrated with positive-slope Platt (min_slope=0.35)
            a_vc, b_vc, _ = fit_platt_torch(zmix_pc_tr, y_tr_c, seed=7000 + fi * 20 + ci * 5 + 1, min_slope=0.35)
            p_vc_oof = apply_platt(zmix_pc_tr, a_vc, b_vc)
            p_vc_te = apply_platt(zmix_pc_te, a_vc, b_vc)
            t_opt_vc, t_15_vc = select_flag_threshold_under_budget(p_vc_oof, y_tr_c, max_flag_rate=0.15)
            out_arrays["p_fail_visphys_pc"][g_c] = p_vc_te
            out_arrays["flag_visphys_pc_opt"][g_c] = (p_vc_te >= t_opt_vc).astype(np.int64)
            out_arrays["flag_visphys_pc_15"][g_c] = (p_vc_te >= t_15_vc).astype(np.int64)
            weights_export[f"stop_visphys_pc_f{fi}_c{cap}_cal"] = np.array([a_vc, b_vc, t_opt_vc, t_15_vc], dtype=np.float32)

            weights_export[f"stop_phys_pc_f{fi}_c{cap}_mu"] = mu_pc.astype(np.float32)
            weights_export[f"stop_phys_pc_f{fi}_c{cap}_sd"] = sd_pc.astype(np.float32)
            weights_export[f"stop_phys_pc_f{fi}_c{cap}_w"] = m_pc_o.weight.detach().numpy().astype(np.float32)
            weights_export[f"stop_phys_pc_f{fi}_c{cap}_b"] = m_pc_o.bias.detach().numpy().astype(np.float32)
            weights_export[f"stop_blend_pc_f{fi}_c{cap}_meta"] = np.array([vc_mu, vc_sd, pc_mu, pc_sd, best_wc], dtype=np.float32)

        weights_export[f"stop_phys_f{fi}_mu"] = mu_ph.astype(np.float32)
        weights_export[f"stop_phys_f{fi}_sd"] = sd_ph.astype(np.float32)
        weights_export[f"stop_phys_f{fi}_w"] = m_ph_o.weight.detach().numpy().astype(np.float32)
        weights_export[f"stop_phys_f{fi}_b"] = m_ph_o.bias.detach().numpy().astype(np.float32)
        weights_export[f"stop_blend_f{fi}_meta"] = np.array([v_mu, v_sd, p_mu, p_sd, best_w], dtype=np.float32)
        fold_info[held] = fold_cal_info

    def _summarize(pkey: str, fopt_key: str, f15_key: str) -> dict[str, Any]:
        pr = out_arrays[pkey]
        fo = out_arrays[fopt_key]
        f15 = out_arrays[f15_key]

        def _sl(m: np.ndarray) -> dict[str, Any]:
            yt = y_fail[m]
            ws_auc = compute_within_group_auroc(yt, pr[m], sess_arr[m])
            return {
                "n": int(m.sum()),
                "n_fail": int(yt.sum()),
                "fail_rate": round(float(yt.mean()), 4),
                "auroc": round(compute_auroc(yt, pr[m]), 4),
                "within_session_auroc": round(ws_auc, 4) if not math.isnan(ws_auc) else None,
                "brier": round(compute_brier(yt, pr[m]), 4),
                "ece_10bin": round(compute_ece(yt, pr[m], 10), 4),
                "op_best_f1_le15": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in compute_binary_prf(yt, fo[m]).items()},
                "op_target_15pct": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in compute_binary_prf(yt, f15[m]).items()},
            }

        return {
            "pooled_all_caps": _sl(np.ones(n, dtype=bool)),
            "by_cap": {str(c): _sl(cap_arr == c) for c in CAPS},
        }

    # Zero-fitting single-observable & trivial cap baselines
    cap_rank = np.select([cap_arr == 50, cap_arr == 25, cap_arr == 15], [0.0, 1.0, 2.0])
    steps_baseline = {
        "steps_used_auroc_by_cap": {str(c): round(compute_auroc(y_fail[cap_arr == c], steps_arr[cap_arr == c]), 4) for c in CAPS},
        "path_l1_auroc_by_cap": {str(c): round(compute_auroc(y_fail[cap_arr == c], path_arr[cap_arr == c]), 4) for c in CAPS},
        "cap_identity_only_pooled_auroc": round(compute_auroc(y_fail, cap_rank), 4),
        "cap_rate_baseline_brier_pooled": round(compute_brier(y_fail, out_arrays["p_cap_rate"]), 4),
        "cap_rate_baseline_brier_by_cap": {
            str(c): round(compute_brier(y_fail[cap_arr == c], out_arrays["p_cap_rate"][cap_arr == c]), 4) for c in CAPS
        },
    }

    # Cap-50 diagnostic anatomy (36 failures, 6 distinct micrographs in 4 volumes, 2026-10-08 holds 31/36)
    m50 = cap_arr == 50
    m50_1008 = m50 & (sess_arr == "2026-10-08")
    fail_stop_micrographs = sorted({
        (r["volume"], tuple(re["ep_loso"]["stop_img_pos"]))
        for r, re in zip(records, routed_episodes)
        if r["cap"] == 50 and re["ep_loso"]["success"] == 0
    })
    fail_vols = sorted({v for v, _ in fail_stop_micrographs})
    vis_flag_false_vols = sorted({
        r["volume"]
        for i, r in enumerate(records)
        if r["cap"] == 50 and y_fail[i] == 0 and out_arrays["flag_vis_opt"][i] == 1
    })
    cap50_diagnostics = {
        "n_failures": int(y_fail[m50].sum()),
        "n_distinct_failure_micrographs": len(fail_stop_micrographs),
        "n_failing_volumes": len(fail_vols),
        "failing_volumes": fail_vols,
        "vision_false_alarm_count": int(((y_fail == 0) & (out_arrays["flag_vis_opt"] == 1) & m50).sum()),
        "vision_false_alarm_volumes": vis_flag_false_vols,
        "session_2026_10_08_n_failures": int(y_fail[m50_1008].sum()),
        "session_2026_10_08_auroc": {
            "qwen35_vision_only": round(compute_auroc(y_fail[m50_1008], out_arrays["p_fail_vis"][m50_1008]), 4),
            "observable_physics_only_pooled": round(compute_auroc(y_fail[m50_1008], out_arrays["p_fail_phys"][m50_1008]), 4),
            "observable_physics_per_cap": round(compute_auroc(y_fail[m50_1008], out_arrays["p_fail_phys_pc"][m50_1008]), 4),
            "qwen35_vision_plus_physics_per_cap": round(compute_auroc(y_fail[m50_1008], out_arrays["p_fail_visphys_pc"][m50_1008]), 4),
            "steps_used_only": round(compute_auroc(y_fail[m50_1008], steps_arr[m50_1008]), 4),
        },
        "volume_bootstrap_ci95_cap50_vis_auroc": bootstrap_auroc_ci(y_fail[m50], out_arrays["p_fail_vis"][m50], vol_arr[m50], seed=0),
        "volume_bootstrap_ci95_cap50_steps_minus_vis": bootstrap_auroc_ci(y_fail[m50], steps_arr[m50], vol_arr[m50], out_arrays["p_fail_vis"][m50], seed=0),
        "volume_bootstrap_ci95_pooled_visphys_minus_phys": bootstrap_auroc_ci(y_fail, out_arrays["p_fail_visphys"], vol_arr, out_arrays["p_fail_phys"], seed=0),
        "volume_bootstrap_ci95_pooled_visphys_pc_minus_phys_pc": bootstrap_auroc_ci(y_fail, out_arrays["p_fail_visphys_pc"], vol_arr, out_arrays["p_fail_phys_pc"], seed=0),
    }

    summary = {
        "qwen35_vision_only": _summarize("p_fail_vis", "flag_vis_opt", "flag_vis_15"),
        "qwen35_vision_plus_physics": _summarize("p_fail_visphys", "flag_visphys_opt", "flag_visphys_15"),
        "observable_physics_only_ablation": _summarize("p_fail_phys", "flag_phys_opt", "flag_phys_15"),
        "observable_physics_per_cap": _summarize("p_fail_phys_pc", "flag_phys_pc_opt", "flag_phys_pc_15"),
        "qwen35_vision_plus_physics_per_cap": _summarize("p_fail_visphys_pc", "flag_visphys_pc_opt", "flag_visphys_pc_15"),
        "simple_and_trivial_baselines": steps_baseline,
        "cap50_diagnostics": cap50_diagnostics,
        "folds": fold_info,
    }
    return summary, weights_export, out_arrays


def export_weight_parity_fixture(
    records: list[dict],
    routed_episodes: list[dict],
    store: EmbeddingStore,
    out_path: Path,
) -> dict[str, Any]:
    """Export 21 real held-out episodes (1 per fold x cap = all 7 folds x all 3 caps)
    so replay_qwen35_jev.py executes a live pure-NumPy forward pass through EVERY weight tensor
    in jev_heads_7fold.npz and verifies exact parity against episodes_qwen35_jev_seed0.csv.gz."""
    picked_indices: list[int] = []
    for fi, held in enumerate(SESSIONS):
        for cap in CAPS:
            # Prefer a failure episode if available so both classes are exercised; else first row in (fold, cap)
            cands = [i for i, r in enumerate(records) if r["session"] == held and int(r["cap"]) == cap]
            fails = [i for i in cands if routed_episodes[i]["ep_loso"]["success"] == 0]
            picked_indices.append(fails[0] if fails else cands[0])

    k = len(picked_indices)
    assert k == 21
    fold_idx = np.array([SESSIONS.index(records[i]["session"]) for i in picked_indices], dtype=np.int8)
    cap_v = np.array([int(records[i]["cap"]) for i in picked_indices], dtype=np.int8)
    emb_p0 = np.stack([store.get(records[i]["volume"], tuple(records[i]["start"])) for i in picked_indices], axis=0).astype(np.float32)
    emb_p2 = np.stack([
        store.get(records[i]["volume"], (records[i]["start"][0] + 2, records[i]["start"][1], records[i]["start"][2]))
        for i in picked_indices
    ], axis=0).astype(np.float32)
    emb_stop = np.stack([
        store.get(records[i]["volume"], tuple(routed_episodes[i]["ep_loso"]["stop_img_pos"]))
        for i in picked_indices
    ], axis=0).astype(np.float32)
    phys_13 = np.stack([
        episode_physics_features(routed_episodes[i]["ep_loso"], int(records[i]["cap"]))
        for i in picked_indices
    ], axis=0).astype(np.float32)

    np.savez_compressed(
        out_path,
        row_indices=np.asarray(picked_indices, dtype=np.int32),
        fold_idx=fold_idx,
        cap=cap_v,
        emb_p0=emb_p0,
        emb_p2=emb_p2,
        emb_stop=emb_stop,
        phys_13=phys_13,
    )
    return {"size_bytes": out_path.stat().st_size, "sha256": sha256_file(out_path), "n_rows": k}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & strictly 7-fold LOSO evaluate Qwen3.5-0.8B Jev System-1 heads")
    ap.add_argument("--repo", type=Path, default=ar.DEFAULT_REPO)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--pool", type=str, default="emb_img", choices=("emb_img", "emb_all"))
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records_blob = json.loads((args.cache_dir / "seed0_arm_records.json").read_text(encoding="utf-8"))
    records = records_blob["records"]
    parity_arm = records_blob["parity"]
    print(f"Loaded {len(records)} seed-0 episode records (40 vols x 64 starts x 3 caps)", flush=True)

    env = ar.FastArmEnvironment(args.repo)
    store = EmbeddingStore(args.cache_dir, pool_key=args.pool)
    print(f"Loaded frozen Qwen3.5-0.8B embeddings ({args.pool}, rev={MODEL_REVISION[:12]})", flush=True)

    # (c) Stage-1 Visual Physics Sanity Probe
    t_c = time.time()
    probe_summary, w_probe, stage1_models = fit_stage1_physics_bottleneck(records, store, env)
    probe_pred_map = stage1_models["probe_pred_map"]
    print(f"\n=== (c) Visual Physics Sanity Probe ({time.time() - t_c:.1f}s) ===", flush=True)
    for mkey in ("qwen35_l2_linear", "qwen35_mlp16", "classical_physics_8d_mlp16", "train_mean_constant"):
        d = probe_summary[mkey]
        print(
            f"  {mkey:28s}: |z| r={d['defocus_abs_z']['spearman_r']:+.4f} (ws={d['defocus_abs_z']['within_session_mean_spearman_r']:+.3f}) | "
            f"|xy| r={d['astig_abs_xy']['spearman_r']:+.4f} (ws={d['astig_abs_xy']['within_session_mean_spearman_r']:+.3f}) | "
            f"L1 r={d['residual_l1']['spearman_r']:+.4f} (ws={d['residual_l1']['within_session_mean_spearman_r']:+.3f}, MAE={d['residual_l1']['mae']:.3f})",
            flush=True,
        )

    # (a) route_initializer + honest live FastSim execution
    t_a = time.time()
    route_summary, w_route, routed_episodes = run_route_initializer(records, store, env, stage1_models)
    print(f"\n=== (a) route_initializer ({time.time() - t_a:.1f}s; floor={route_summary['calibrators_at_floor']}) ===", flush=True)
    for cap in CAPS:
        c = route_summary["by_cap"][str(cap)]
        print(
            f"  Cap {cap:2d}: Jev(LOSO-tau)={c['exact_jev_loso_tau']:.4f} ({c['succ_jev_loso_tau']}) | "
            f"Jev(p>=0.5)={c['exact_jev_bayes_050']:.4f} ({c['succ_jev_bayes_050']}) | "
            f"979b1fe={c['exact_979b1fe']:.4f} ({c['succ_979b1fe']}) | ee85bc8={c['exact_ee85bc8']:.4f} ({c['succ_ee85bc8']}) | "
            f"IdeaC={c['exact_idea_c']:.4f} ({c['succ_idea_c']}) | disc_AUROC={c['discordant_auroc']}",
            flush=True,
        )

    # (b) stop_confidence (pooled + fair per-cap baselines + cap-50 diagnostics)
    t_b = time.time()
    stop_summary, w_stop, stop_arrays = run_stop_confidence(records, routed_episodes, store, stage1_models)
    print(f"\n=== (b) stop_confidence ({time.time() - t_b:.1f}s) ===", flush=True)
    for mkey in (
        "qwen35_vision_only",
        "qwen35_vision_plus_physics",
        "observable_physics_only_ablation",
        "observable_physics_per_cap",
        "qwen35_vision_plus_physics_per_cap",
    ):
        p_all = stop_summary[mkey]["pooled_all_caps"]
        print(
            f"  {mkey:35s} [POOLED]: AUROC={p_all['auroc']:.4f} (ws={p_all['within_session_auroc']:.4f}) "
            f"Brier={p_all['brier']:.4f} ECE={p_all['ece_10bin']:.4f} F1={p_all['op_best_f1_le15']['f1']:.4f}",
            flush=True,
        )
        for cap in CAPS:
            pc = stop_summary[mkey]["by_cap"][str(cap)]
            print(
                f"    cap {cap:2d}: AUROC={pc['auroc']:.4f} (ws={pc['within_session_auroc']:.4f}) "
                f"Brier={pc['brier']:.4f} ECE={pc['ece_10bin']:.4f} F1={pc['op_best_f1_le15']['f1']:.4f} "
                f"(flag={pc['op_best_f1_le15']['flag_rate']*100:.1f}%, P={pc['op_best_f1_le15']['precision']:.3f}, R={pc['op_best_f1_le15']['recall']:.3f})",
                flush=True,
            )
    print("  Simple/trivial baselines:", json.dumps(stop_summary["simple_and_trivial_baselines"]), flush=True)
    print("  Cap-50 diagnostics:", json.dumps(stop_summary["cap50_diagnostics"]), flush=True)

    # Export <1 MB trained 7-fold head weights (full float32!)
    all_weights: dict[str, np.ndarray] = {}
    all_weights.update(w_probe)
    all_weights.update(w_route)
    all_weights.update(w_stop)
    weights_path = args.out_dir / "jev_heads_7fold.npz"
    np.savez_compressed(weights_path, **all_weights)
    w_bytes = weights_path.stat().st_size
    print(f"\nSaved 7-fold Jev head weights to {weights_path} ({w_bytes:,} bytes = {w_bytes / 1024:.1f} KB)", flush=True)
    assert w_bytes < 1_000_000, f"Trained head weights exceeded 1 MB limit: {w_bytes} bytes"

    # Export live weight-parity verification fixture (21 rows covering all 7 folds x all 3 caps)
    fixture_path = args.out_dir / "weight_parity_check.npz"
    fixture_meta = export_weight_parity_fixture(records, routed_episodes, store, fixture_path)
    print(f"Saved weight parity fixture to {fixture_path} ({fixture_meta['size_bytes']:,} bytes = {fixture_meta['size_bytes']/1024:.1f} KB)", flush=True)

    # Export compact per-episode verification table (CSV.gz) with ALL recomputable columns
    csv_path = args.out_dir / "episodes_qwen35_jev_seed0.csv.gz"
    header = [
        "volume", "session", "cap", "sz", "sx", "sy", "is_interior",
        "prefix_dzs", "cnn_spec", "ideac_spec", "unified_spec",
        "cnn_std_success", "cnn_std_steps", "cnn_std_final_l1",
        "ideac_std_success", "ideac_std_steps", "ideac_std_final_l1",
        "uni_std_success", "uni_std_steps", "uni_std_final_l1",
        "cnn_pref_success", "ideac_pref_success",
        "route_p_ideac", "route_arm_loso", "route_arm_bayes",
        "jev_loso_outcome", "jev_loso_success", "jev_loso_steps", "jev_loso_path_l1", "jev_loso_final_l1",
        "jev_loso_peak_unverified", "jev_loso_model_l1",
        "jev_loso_stop_z", "jev_loso_stop_x", "jev_loso_stop_y",
        "jev_bayes_success", "jev_bayes_steps", "jev_bayes_final_l1",
        "stop_p_fail_vis", "stop_flag_vis_opt", "stop_flag_vis_15",
        "stop_p_fail_visphys", "stop_flag_visphys_opt", "stop_flag_visphys_15",
        "stop_p_fail_phys", "stop_flag_phys_opt", "stop_flag_phys_15",
        "stop_p_fail_phys_pc", "stop_flag_phys_pc_opt", "stop_flag_phys_pc_15",
        "stop_p_fail_visphys_pc", "stop_flag_visphys_pc_opt", "stop_flag_visphys_pc_15",
        "probe_pred_abs_z", "probe_pred_abs_xy", "probe_pred_l1",
        "probe_pred_mlp16_abs_z", "probe_pred_mlp16_abs_xy", "probe_pred_mlp16_l1",
        "probe_pred_phys8d_abs_z", "probe_pred_phys8d_abs_xy", "probe_pred_phys8d_l1",
    ]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for i, (r, re) in enumerate(zip(records, routed_episodes)):
        st = tuple(r["start"])
        pp = probe_pred_map[(r["volume"], st)]
        ep_l = re["ep_loso"]
        ep_b = re["ep_bayes"]
        sz_s, sx_s, sy_s = ep_l["stop_img_pos"]
        w.writerow([
            r["volume"], r["session"], r["cap"], st[0], st[1], st[2], r["is_interior"],
            ",".join(str(x) for x in r["prefix_dzs"]),
            r["cnn_spec"], r["ideac_spec"], r["unified_spec"],
            r["cnn_standalone"]["success"], r["cnn_standalone"]["steps"], r["cnn_standalone"]["final_l1"],
            r["ideac_standalone"]["success"], r["ideac_standalone"]["steps"], r["ideac_standalone"]["final_l1"],
            r["unified_standalone"]["success"], r["unified_standalone"]["steps"], r["unified_standalone"]["final_l1"],
            r["cnn_prefixed"]["success"], r["ideac_prefixed"]["success"],
            f"{re['p_ideac']:.6f}", re["arm_loso"], re["arm_bayes"],
            ep_l["outcome"], ep_l["success"], ep_l["steps"], ep_l["path_l1"], ep_l["final_l1"],
            ep_l["peak_unverified"], ep_l["model_l1"],
            sz_s, sx_s, sy_s,
            ep_b["success"], ep_b["steps"], ep_b["final_l1"],
            f"{stop_arrays['p_fail_vis'][i]:.6f}", int(stop_arrays["flag_vis_opt"][i]), int(stop_arrays["flag_vis_15"][i]),
            f"{stop_arrays['p_fail_visphys'][i]:.6f}", int(stop_arrays["flag_visphys_opt"][i]), int(stop_arrays["flag_visphys_15"][i]),
            f"{stop_arrays['p_fail_phys'][i]:.6f}", int(stop_arrays["flag_phys_opt"][i]), int(stop_arrays["flag_phys_15"][i]),
            f"{stop_arrays['p_fail_phys_pc'][i]:.6f}", int(stop_arrays["flag_phys_pc_opt"][i]), int(stop_arrays["flag_phys_pc_15"][i]),
            f"{stop_arrays['p_fail_visphys_pc'][i]:.6f}", int(stop_arrays["flag_visphys_pc_opt"][i]), int(stop_arrays["flag_visphys_pc_15"][i]),
            f"{pp['pred_abs_z']:.5f}", f"{pp['pred_abs_xy']:.5f}", f"{pp['pred_l1']:.5f}",
            f"{pp['pred_mlp16_abs_z']:.5f}", f"{pp['pred_mlp16_abs_xy']:.5f}", f"{pp['pred_mlp16_l1']:.5f}",
            f"{pp['pred_phys8d_abs_z']:.5f}", f"{pp['pred_phys8d_abs_xy']:.5f}", f"{pp['pred_phys8d_l1']:.5f}",
        ])
    with gzip.open(csv_path, "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())
    c_bytes = csv_path.stat().st_size
    print(f"Saved per-episode verification table to {csv_path} ({c_bytes:,} bytes = {c_bytes / 1024:.1f} KB)", flush=True)

    ext_meta_path = args.cache_dir / "extraction_meta.json"
    ext_meta = json.loads(ext_meta_path.read_text(encoding="utf-8")) if ext_meta_path.is_file() else {}
    manifest = {
        "schema_version": "qwen35_jev_v3",
        "backbone": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "weights_sha256": MODEL_WEIGHTS_SHA256,
            "architecture": "Qwen3_5ForConditionalGeneration",
            "license": "Apache-2.0",
            "hidden_size": 1024,
            "frozen": True,
            "pooling": args.pool,
            "img_size": ext_meta.get("img_size", 256),
            "prompt": ext_meta.get("prompt", "SEM autofocus step, budget=cap"),
            "n_unique_frames_cached": ext_meta.get("n_unique_frames", 7438),
        },
        "eval_protocol": {
            "split": "strict_7fold_leave_one_session_out",
            "nested_cross_fit": "inner_6fold_loso_stage1_and_platt",
            "start_set": "seed0_2560 (40 volumes x 64 starts, all 7 sessions)",
            "caps": list(CAPS),
            "zero_leakage": True,
            "design_iteration_disclosure": "Head architecture refined across v1->v2->v3 after viewing 7-fold LOSO results; no separate untouched holdout set.",
        },
        "artifacts": {
            "jev_heads_7fold.npz": {
                "size_bytes": w_bytes,
                "sha256": sha256_file(weights_path),
            },
            "episodes_qwen35_jev_seed0.csv.gz": {
                "size_bytes": c_bytes,
                "sha256": sha256_file(csv_path),
                "n_rows": len(records),
            },
            "weight_parity_check.npz": fixture_meta,
        },
        "arm_parity": parity_arm,
        "physics_probe": probe_summary,
        "route_initializer": route_summary,
        "stop_confidence": stop_summary,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    manifest_path = args.out_dir / "manifest_sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved SHA-256 provenance manifest to {manifest_path} (total wall {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
