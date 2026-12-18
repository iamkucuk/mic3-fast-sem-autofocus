#!/usr/bin/env python3
"""Open-source System-1 Typed Decision Head (GBDT + calibrated logistic over Idea C /
physics features) for Challenge 3.25 (SEM-FASTGym).

100% open-source, zero external API keys, zero privileged inputs (never reads label
tables, acquisition dates, lattice dimensions, image counts, internal simulator buffers,
optimum coordinates, or absolute lattice positions at inference).

Matches the better static controller at every cap (50 / 25 / 15) with one unified
routing mechanism, removing the cap-25 dip of the static 61-candidate pool (ee85bc8)
while providing calibrated per-episode stop-confidence estimates.

Typed Decision Schema (System-1 decision head alone runs in ~0.08 ms CPU; upstream
CNN/Idea C ONNX encoding and OpenCV phase-correlation feature extraction are additional
and are already paid for by the underlying controllers):
1. ``route_initializer``: ``{idea_c_pair, bounded_cnn_jump}`` + temperature-calibrated probability
   - Standard regime (``steps_remaining >= 18``, caps 50 & 25): acquires ``(p0, p0-2z, p0+2z)``
     (exact ``-2z`` before ``+2z`` order shared by both arms) and routes on 55 observable start
     features (``START3_FEATURE_NAMES``).
   - Tight regime (``steps_remaining < 18``, cap 15): acquires ``(p0, p0+2z)`` first and routes
     on 31 observable features (``START2_FEATURE_NAMES``) BEFORE paying for ``-2z``; if
     ``bounded_cnn_jump`` is chosen, it acquires ``p0-2z`` at step 3 with zero wasted moves.
2. ``drift_seam_alert``: ``bool`` + calibrated probability from read-only DoG band-pass
   Hann-windowed phase-correlation shift between already-acquired L1=1 neighbours.
   Caveat (carrying RESULTS.md §14-15): registering acquired neighbours reads specimen drift
   across shell-ordered recording boundaries indirectly; on a live microscope acquired in
   the agent's own order this signal may not exist, so the 40-feature zero-seam ablation
   (``stop_no_seam``) is always trained, bundled, and reported alongside ``stop_full``.
3. ``stop_confidence``: ``{high_confidence_stop, uncertain_stop}`` + calibrated failure
   probability (``stop_full`` 45 features + ``stop_no_seam`` 40 features), trained strictly
   inside each 7-fold LOSO split with inner 6-fold LOSO positive-slope Platt calibration
   and train-only flag thresholds. Second-order stacking caveats (audit §4.4): base CNN
   and Idea C networks are out-of-fold stacked across sessions, and stop-head training
   trajectories come from the outer-fold routed episodes (no held-out labels enter training).

Subcommands:
    python3 jev_system1.py build-cache  --repo DIR --out DIR [--workers 4] [--only VOL]
    python3 jev_system1.py train-eval   --repo DIR --cache DIR [--workers 4]
    python3 jev_system1.py bench-latency [--bundle PATH] [--iters 10000]
    python3 jev_system1.py live-check   --repo DIR [--bundle PATH] [--n-per-vol 8]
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
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Literal  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
LOGS = _THIS_DIR / "logs"
MODELS = _THIS_DIR / "models"
DEFAULT_BUNDLE = MODELS / "jev_system1_loso.json.gz"
DEFAULT_REPO = Path(os.environ.get("SEMFG_REPO", "/tmp/mic3-spike-325"))
CAPS = (50, 25, 15)
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]
COUNT_COLS = [
    "n", "success", "wrong_stop", "truncated", "left_area",
    "sum_steps", "sum_path_l1", "sum_final_l1", "sum_fail_l1", "within1", "harness_stops",
]
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}

# Fixed tree/linear hyperparameters across all 3 budget regimes; structural probe regime
# switches at steps_remaining < 18 (standard_pm2 3-frame vs tight_p2 2-frame).
ROUTE_HGB_KW = dict(
    max_iter=40, max_depth=3, learning_rate=0.05,
    min_samples_leaf=50, l2_regularization=5.0, random_state=0,
)
STOP_HGB_KW = dict(
    max_iter=30, max_depth=2, learning_rate=0.05,
    min_samples_leaf=50, l2_regularization=5.0, random_state=0,
)
LR_ALPHA = 10.0  # L2 penalty (passed as C=1.0/LR_ALPHA for cross-version sklearn compatibility)

# Explicit ordered feature schemas (recorded verbatim in models/jev_system1_loso.json.gz)
START3_FEATURE_NAMES: list[str] = [
    "p0_score", "p0_coarse_score", "p0_lmax_score", "p0_ellipticity",
    "p0_scale_slope", "p0_fine_minus_coarse", "p0_lmax_minus_fine",
    "dzp_score_diff", "dzm_score_diff", "dz_score_asym_abs", "dz_score_curv",
    "dzp_coarse_diff", "dzm_coarse_diff", "dz_coarse_curv",
    "dz_max_score_gain", "dz_min_score_gain",
    "st0_log_sd", "st0_log_grad", "st0_log_lap", "st0_log_coarse_grad",
    "dzp_log_grad_diff", "dzm_log_grad_diff", "dzp_log_lap_diff", "dzm_log_lap_diff",
    "ic3_abs_dz", "ic3_abs_dx", "ic3_abs_dy", "ic3_l1", "ic3_l2", "ic3_linf",
    "ic3_post_var_z", "ic3_post_var_x", "ic3_post_var_y",
    "ic3_pair_std_mean", "ic3_pair_max_l1",
    "ic3_rot_std_mean", "ic3_rot_std_max", "ic3_order_diff_mean", "ic3_raw_pair_var_mean",
    "cnn_abs_dz", "cnn_abs_dx", "cnn_abs_dy", "cnn_l1", "cnn_l2", "cnn_linf",
    "cnn_excess_clip2", "cnn_excess_clip3",
    "diff_cnn_ic3_abs_z", "diff_cnn_ic3_abs_x", "diff_cnn_ic3_abs_y",
    "diff_cnn_ic3_l1", "diff_cnn_ic3_l2", "cos_sim_cnn_ic3", "sign_agree_cnn_ic3", "norm_ratio_cnn_ic3",
]

START2_FEATURE_NAMES: list[str] = [
    "p0_score", "p0_coarse_score", "p0_lmax_score", "p0_ellipticity",
    "p0_scale_slope", "p0_fine_minus_coarse", "p0_lmax_minus_fine",
    "dzp_score_diff", "dzp_coarse_diff", "dzp_lmax_diff", "dzp_ellip_diff",
    "st0_log_sd", "st0_log_grad", "st0_log_lap", "st0_log_coarse_grad",
    "dzp_log_sd_diff", "dzp_log_grad_diff", "dzp_log_lap_diff", "dzp_log_coarse_grad_diff",
    "ic2_abs_dz", "ic2_abs_dx", "ic2_abs_dy", "ic2_l1", "ic2_linf",
    "ic2_var_z", "ic2_var_x", "ic2_var_y",
    "ic2_rot_std_z", "ic2_rot_std_x", "ic2_rot_std_y",
    "ic2_order_diff_mean",
]

STOP_NO_SEAM_FEATURE_NAMES: list[str] = [
    "peak_unverified", "n_acq_neighbors", "n_lower_neighbors",
    "min_neighbor_margin", "mean_neighbor_margin", "max_neighbor_margin",
    "min_axis_curv", "mean_axis_curv", "max_axis_asym", "max_nb_coarse_gain",
    "max_nb_lmax_gain", "final_score", "final_coarse_score", "final_lmax_score", "final_ellipticity",
    "final_scale_slope", "final_fine_minus_coarse",
    "episode_score_gain", "episode_coarse_gain", "episode_ellip_change",
    "final_score_minus_ep_mean", "episode_score_range",
    "steps_used", "steps_remaining", "frac_budget_used", "budget_exhausted_flag",
    "n_unique_acquired", "dist_from_start_l1", "path_l1",
    "hit_left_area", "did_restart", "has_model_target", "model_target_l1", "model_target_l2",
    "cnn_init_implied_l1", "ic3_init_implied_l1",
    "ic_stop_zero_probe_l1", "ic_stop_zero_probe_l2", "ic_stop_zero_probe_var", "ic_stop_zero_probe_spread",
]

DRIFT_SEAM_FEATURE_NAMES: list[str] = [
    "max_nb_shift_r03_px", "max_nb_shift_r05_px", "mean_nb_shift_r03_px",
    "resp_at_max_nb_shift", "n_nb_shift_r03",
]

STOP_FULL_FEATURE_NAMES: list[str] = STOP_NO_SEAM_FEATURE_NAMES + DRIFT_SEAM_FEATURE_NAMES

assert len(START3_FEATURE_NAMES) == 55
assert len(START2_FEATURE_NAMES) == 31
assert len(STOP_NO_SEAM_FEATURE_NAMES) == 40
assert len(DRIFT_SEAM_FEATURE_NAMES) == 5
assert len(STOP_FULL_FEATURE_NAMES) == 45

SPEC_CAPS: list[tuple[str, int]] = [
    ("restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2", 50),
    ("ideac:rst1j:pm2:g2:c2:me3", 50),
    ("ideac:rst2j:pm2:g2:c2:me3", 50),
    ("ideac:rst4j:pm2:g2:c2:me3", 50),
    ("restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2", 25),
    ("restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip3", 25),
    ("ideac:rst4j:pm2:g2:c2:me3", 25),
    ("ideac:rst3j:pm2:g2:c3:me3", 25),
    ("ideac:3j:pm2:g1:c4:def", 25),
    ("ideac:rst4j:p2:g2:c3:me3", 25),
    ("jump:cnn_pm2:pm2:clip3", 15),
    ("ideac:6j:p2:g1:c4:def", 15),
    ("ideac:5j:p2:g1:c4:def", 15),
    ("ideac:5j:p2:g1:c3:def", 15),
    ("ideac:5j:pm2:g1:c4:def", 15),
]
SC_IDX = {k: i for i, k in enumerate(SPEC_CAPS)}

IDEAC_SPEC_PARAMS: dict[str, tuple[tuple[int, ...], int, int, int, int, dict[str, Any], int | None]] = {
    "ideac:rst1j:pm2:g2:c2:me3": ((-2, 0, 2), 1, 99, 2, 2, {"max_excursion": 3}, 2),
    "ideac:rst2j:pm2:g2:c2:me3": ((-2, 0, 2), 2, 1, 2, 4, {"max_excursion": 3}, 2),
    "ideac:rst4j:pm2:g2:c2:me3": ((-2, 0, 2), 4, 1, 2, 4, {"max_excursion": 3}, 2),
    "ideac:rst3j:pm2:g2:c3:me3": ((-2, 0, 2), 3, 1, 3, 4, {"max_excursion": 3}, 2),
    "ideac:3j:pm2:g1:c4:def": ((-2, 0, 2), 3, 1, 4, 6, {}, None),
    "ideac:rst4j:p2:g2:c3:me3": ((0, 2), 4, 1, 3, 6, {"max_excursion": 3}, 2),
    "ideac:6j:p2:g1:c4:def": ((0, 2), 6, 1, 4, 6, {}, None),
    "ideac:5j:p2:g1:c4:def": ((0, 2), 5, 1, 4, 6, {}, None),
    "ideac:5j:p2:g1:c3:def": ((0, 2), 5, 1, 3, 6, {}, None),
    "ideac:5j:pm2:g1:c4:def": ((-2, 0, 2), 5, 1, 4, 6, {}, None),
}


# --------------------------------------------------------------------------- #
# 1. Typed Decision Schema
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class RouteDecision:
    choice: Literal["idea_c_pair", "bounded_cnn_jump"]
    prob_idea_c: float
    budget_regime: Literal["standard_pm2", "tight_p2"]


@dataclass(frozen=True)
class DriftSeamAlert:
    alert: bool
    prob_seam_trap: float
    max_shift_px: float
    max_response: float


@dataclass(frozen=True)
class StopConfidenceDecision:
    label: Literal["high_confidence_stop", "uncertain_stop"]
    prob_fail: float
    prob_fail_no_seam: float
    flag_no_seam: bool


@dataclass(frozen=True)
class System1Decision:
    route: RouteDecision
    drift_seam: DriftSeamAlert
    stop_confidence: StopConfidenceDecision

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# 2. Pure-Array Runtime (< 0.1 ms per System-1 head call)
# --------------------------------------------------------------------------- #

def _sigmoid_scalar(x: float) -> float:
    if x >= 30.0:
        return 1.0 - 1e-13
    if x <= -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-x))


def _sigmoid_vec(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fit_logreg(X: np.ndarray, y: np.ndarray):
    """Cross-version scikit-learn LogisticRegression fit (works on sklearn 1.0 through 1.10+)."""
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        clf = LogisticRegression(C=1.0 / LR_ALPHA, max_iter=500)
        clf.fit(X, y)
    return clf


def _export_hgb(clf) -> dict[str, Any]:
    trees = []
    for pred in clf._predictors:
        nd = pred[0].nodes
        t_nodes = []
        for row in nd:
            if int(row["is_leaf"]):
                t_nodes.append([1, -1, round(float(row["value"]), 6), 0, 0])
            else:
                t_nodes.append([
                    0,
                    int(row["feature_idx"]),
                    round(float(row["num_threshold"]), 6),
                    int(row["left"]),
                    int(row["right"]),
                ])
        trees.append(t_nodes)
    return {"base": round(float(clf._baseline_prediction[0, 0]), 6), "trees": trees}


def _eval_hgb_single(model: dict[str, Any], x: np.ndarray) -> float:
    s = float(model["base"])
    for nodes in model["trees"]:
        idx = 0
        while True:
            n = nodes[idx]
            if n[0]:
                s += n[2]
                break
            idx = n[3] if x[n[1]] <= n[2] else n[4]
    return s


def _eval_hgb_batch(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    out = np.full(len(X), float(model["base"]), dtype=np.float64)
    for nodes in model["trees"]:
        stack = [(0, np.arange(len(X), dtype=np.int64))]
        while stack:
            idx, rows = stack.pop()
            if len(rows) == 0:
                continue
            n = nodes[idx]
            if n[0]:
                out[rows] += n[2]
            else:
                m = X[rows, n[1]] <= n[2]
                stack.append((n[3], rows[m]))
                stack.append((n[4], rows[~m]))
    return out


def _export_linear(scaler, lr) -> dict[str, Any]:
    scale = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    w = (lr.coef_[0] / scale).astype(np.float64)
    b = float(lr.intercept_[0] - np.dot(scaler.mean_, w))
    return {"w": [round(float(v), 6) for v in w], "b": round(b, 6)}


def _eval_linear_single(model: dict[str, Any], x: np.ndarray) -> float:
    return float(np.dot(model["w_arr"], x) + model["b"])


def _eval_linear_batch(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    return X @ model["w_arr"] + model["b"]


class JevSystem1Head:
    """Fast CPU System-1 Typed Decision Head loaded from a compact gzip-JSON bundle."""

    def __init__(self, bundle: dict[str, Any], fold_key: str) -> None:
        if fold_key not in bundle["folds"]:
            raise KeyError(f"Unknown fold_key {fold_key!r}; expected one of {sorted(bundle['folds'])}")
        self.fold_key = fold_key
        self.meta = bundle["meta"]
        self.caps_data: dict[int, dict[str, Any]] = {}
        for cap_s, cfg in bundle["folds"][fold_key].items():
            cap = int(cap_s)
            c = json.loads(json.dumps(cfg))
            for head_name in ("drift_seam", "stop_full", "stop_no_seam"):
                if head_name in c:
                    lin = c[head_name]["lr"]
                    lin["w_arr"] = np.asarray(lin["w"], dtype=np.float64)
            self.caps_data[cap] = c

    @classmethod
    def load(cls, path: Path = DEFAULT_BUNDLE, fold_key: str = "2026-03-29") -> "JevSystem1Head":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            bundle = json.load(fh)
        return cls(bundle, fold_key)

    @staticmethod
    def _cap_bucket(steps_remaining: int, decision_step: int = 3) -> int:
        total_est = int(steps_remaining) + int(decision_step)
        if total_est >= 38:
            return 50
        if total_est >= 20:
            return 25
        return 15

    def route_initializer(self, x_start: np.ndarray, steps_remaining: int) -> RouteDecision:
        regime: Literal["standard_pm2", "tight_p2"] = "tight_p2" if steps_remaining < 18 else "standard_pm2"
        cap = self._cap_bucket(steps_remaining, decision_step=2 if regime == "tight_p2" else 3)
        cfg = self.caps_data[cap]["route"]
        raw = _eval_hgb_single(cfg["hgb"], x_start)
        p_ic = _sigmoid_scalar(cfg["temp_a"] * raw)
        choice: Literal["idea_c_pair", "bounded_cnn_jump"] = "idea_c_pair" if raw >= 0.0 else "bounded_cnn_jump"
        return RouteDecision(choice=choice, prob_idea_c=float(p_ic), budget_regime=regime)

    def drift_seam_alert(self, x_seam5: np.ndarray, cap_hint: int) -> DriftSeamAlert:
        cfg = self.caps_data[cap_hint]["drift_seam"]
        raw = _eval_linear_single(cfg["lr"], x_seam5)
        prob = _sigmoid_scalar(cfg["platt_a"] * raw + cfg["platt_b"])
        return DriftSeamAlert(
            alert=bool(prob >= cfg["threshold"]),
            prob_seam_trap=float(prob),
            max_shift_px=float(x_seam5[0]),
            max_response=float(x_seam5[3]),
        )

    def stop_confidence(self, x_stop45: np.ndarray, cap_hint: int) -> StopConfidenceDecision:
        c_full = self.caps_data[cap_hint]["stop_full"]
        raw_full = 0.5 * _eval_linear_single(c_full["lr"], x_stop45) + 0.5 * _eval_hgb_single(c_full["hgb"], x_stop45)
        p_full = _sigmoid_scalar(c_full["platt_a"] * raw_full + c_full["platt_b"])

        x40 = x_stop45[:40]
        c_ns = self.caps_data[cap_hint]["stop_no_seam"]
        raw_ns = 0.5 * _eval_linear_single(c_ns["lr"], x40) + 0.5 * _eval_hgb_single(c_ns["hgb"], x40)
        p_ns = _sigmoid_scalar(c_ns["platt_a"] * raw_ns + c_ns["platt_b"])

        label: Literal["high_confidence_stop", "uncertain_stop"] = (
            "uncertain_stop" if p_full >= c_full["threshold"] else "high_confidence_stop"
        )
        return StopConfidenceDecision(
            label=label,
            prob_fail=float(p_full),
            prob_fail_no_seam=float(p_ns),
            flag_no_seam=bool(p_ns >= c_ns["threshold"]),
        )

    def decide_episode(self, x_start: np.ndarray, x_stop45: np.ndarray, steps_remaining_at_start: int) -> System1Decision:
        rt = self.route_initializer(x_start, steps_remaining_at_start)
        cap = self._cap_bucket(steps_remaining_at_start, decision_step=2 if rt.budget_regime == "tight_p2" else 3)
        dsa = self.drift_seam_alert(x_stop45[40:45], cap)
        sc = self.stop_confidence(x_stop45, cap)
        return System1Decision(route=rt, drift_seam=dsa, stop_confidence=sc)


# --------------------------------------------------------------------------- #
# 3. Calibration & Evaluation Helpers
# --------------------------------------------------------------------------- #

def fit_positive_platt(logits: np.ndarray, y: np.ndarray, fit_bias: bool = True) -> tuple[float, float]:
    """Fit monotone positive-slope Platt scaling sigmoid(a * z + b), a > 0, via L-BFGS-B."""
    from scipy.optimize import minimize

    z = np.asarray(logits, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if len(np.unique(yv)) < 2:
        p = float(np.clip(yv.mean(), 1e-4, 1.0 - 1e-4))
        return 1e-3, (float(math.log(p / (1.0 - p))) if fit_bias else 0.0)

    if not fit_bias:
        def loss_t(params):
            log_a = float(params[0])
            a = math.exp(log_a)
            s = a * z
            p = _sigmoid_vec(s)
            bce = float(np.mean(np.logaddexp(0.0, s) - yv * s))
            reg = 1e-3 * (log_a ** 2)
            g = float(np.mean((p - yv) * z) * a) + 2e-3 * log_a
            return bce + reg, np.array([g], dtype=np.float64)

        res = minimize(loss_t, x0=np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-3.0, 2.5)])
        return float(math.exp(res.x[0])), 0.0

    def loss_ab(params):
        log_a, b = float(params[0]), float(params[1])
        a = math.exp(log_a)
        s = a * z + b
        p = _sigmoid_vec(s)
        bce = float(np.mean(np.logaddexp(0.0, s) - yv * s))
        reg = 1e-3 * (log_a ** 2) + 1e-4 * (b ** 2)
        diff = (p - yv) / len(yv)
        g_b = float(np.sum(diff)) + 2e-4 * b
        g_la = float(np.sum(diff * z) * a) + 2e-3 * log_a
        return bce + reg, np.array([g_la, g_b], dtype=np.float64)

    res = minimize(loss_ab, x0=np.array([0.0, 0.0]), jac=True, method="L-BFGS-B",
                   bounds=[(-4.0, 3.0), (-15.0, 15.0)])
    return float(math.exp(res.x[0])), float(res.x[1])


def ece_score(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (p >= b0) & (p <= b1 if b1 == 1.0 else p < b1)
        if m.any():
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(p[m].mean()))
    return float(ece)


def prf_metrics(y_true: np.ndarray, flagged: np.ndarray) -> dict[str, Any]:
    n = len(y_true)
    n_pos = int(y_true.sum())
    n_fl = int(flagged.sum())
    tp = int((flagged & (y_true == 1)).sum())
    prec = tp / n_fl if n_fl else 0.0
    rec = tp / n_pos if n_pos else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "flag_rate": round(n_fl / n, 4),
        "flagged": n_fl,
        "tp": tp,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def choose_train_threshold_le15(inner_p: np.ndarray, y_tr: np.ndarray, max_flag_rate: float = 0.14) -> float:
    best_f1 = -1.0
    best_thr = float(np.quantile(inner_p, 1.0 - max_flag_rate))
    for q in np.linspace(1.0 - max_flag_rate, 0.995, 56):
        tc = float(np.quantile(inner_p, q))
        fm = inner_p >= tc
        if fm.mean() > max_flag_rate + 1e-6:
            continue
        tp = int((fm & (y_tr == 1)).sum())
        n_fl = int(fm.sum())
        n_pos = int(y_tr.sum())
        pr = tp / n_fl if n_fl else 0.0
        rc = tp / n_pos if n_pos else 0.0
        f1 = 2.0 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, tc
    return best_thr


# --------------------------------------------------------------------------- #
# 4. Canonical Observable Feature Extractors (Shared by Cache, FastSim & Live)
# --------------------------------------------------------------------------- #

def predict_pairs_sym8_detailed(head, emb_i, emb_j, stat_i, stat_j, dp):
    """Exact mirror of NumpyPairHead.predict_pairs_sym8 returning (mu, var, rot_std, ord_diff)."""
    B = dp.shape[0]
    zs, svecs = [], []
    for k, sgn in enumerate((1.0, -1.0, 1.0, -1.0)):
        sv = np.array([[1.0, sgn, sgn]], dtype=np.float32)
        dp_k = (dp * sv) / 5.0
        ei, ej = emb_i[:, k, :], emb_j[:, k, :]
        zs.append(np.concatenate([ei, ej, ej - ei, stat_i, stat_j, stat_j - stat_i, dp_k], axis=1))
        svecs.append(sv)
        zs.append(np.concatenate([ej, ei, ei - ej, stat_j, stat_i, stat_i - stat_j, -dp_k], axis=1))
        svecs.append(sv)
    Z = np.concatenate(zs, axis=0)
    out = head.forward(Z).reshape(8, B, 6)
    sv_arr = np.stack([s[0] for s in svecs], axis=0)[:, None, :]
    mu_8 = out[:, :, :3] * sv_arr
    var_8 = np.exp(np.clip(out[:, :, 3:], -3.0, 4.0))
    mu = mu_8.mean(axis=0)
    var = var_8.mean(axis=0)
    mu_rot = 0.5 * (mu_8[0::2] + mu_8[1::2])
    rot_std = mu_rot.std(axis=0)
    ord_diff = np.abs(mu_8[0::2] - mu_8[1::2]).mean(axis=0)
    return mu, var, rot_std, ord_diff


def compute_start2_features_single(m0, mp, st0, stp, head, emb0, embp) -> np.ndarray:
    """Strictly observable 31-dim feature vector at step 2 after acquiring (p0, p0+2z)."""
    dp = np.array([[2.0, 0.0, 0.0]], dtype=np.float32)
    mu_0p, var_0p, rstd_0p, odiff_0p = predict_pairs_sym8_detailed(
        head, emb0[None], embp[None], st0[None], stp[None], dp
    )
    est_ic2 = np.array([1.0, 0.0, 0.0], dtype=np.float64) + mu_0p[0].astype(np.float64)
    return np.array([
        m0.score, m0.coarse_score, m0.lmax_score, m0.ellipticity,
        m0.scale_scores[0] - m0.scale_scores[2], m0.score - m0.coarse_score, m0.lmax_score - m0.score,
        mp.score - m0.score, mp.coarse_score - m0.coarse_score, mp.lmax_score - m0.lmax_score, mp.ellipticity - m0.ellipticity,
        float(st0[0]), float(st0[1]), float(st0[2]), float(st0[3]),
        float(stp[0] - st0[0]), float(stp[1] - st0[1]), float(stp[2] - st0[2]), float(stp[3] - st0[3]),
        abs(est_ic2[0]), abs(est_ic2[1]), abs(est_ic2[2]),
        float(np.sum(np.abs(est_ic2))), float(np.max(np.abs(est_ic2))),
        float(var_0p[0, 0]), float(var_0p[0, 1]), float(var_0p[0, 2]),
        float(rstd_0p[0, 0]), float(rstd_0p[0, 1]), float(rstd_0p[0, 2]),
        float(np.mean(odiff_0p[0])),
    ], dtype=np.float32)


def compute_start3_features_single(mm, m0, mp, stm, st0, stp, head, embm, emb0, embp, pred_cnn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly observable 55-dim feature vector at step 3 after (p0-2z, p0, p0+2z), plus est_ic3."""
    dp2 = np.array([[2.0, 0.0, 0.0]], dtype=np.float32)
    dp4 = np.array([[4.0, 0.0, 0.0]], dtype=np.float32)
    mu_m0, var_m0, rstd_m0, odiff_m0 = predict_pairs_sym8_detailed(
        head, embm[None], emb0[None], stm[None], st0[None], dp2
    )
    mu_0p, var_0p, rstd_0p, odiff_0p = predict_pairs_sym8_detailed(
        head, emb0[None], embp[None], st0[None], stp[None], dp2
    )
    mu_mp, var_mp, rstd_mp, odiff_mp = predict_pairs_sym8_detailed(
        head, embm[None], embp[None], stm[None], stp[None], dp4
    )
    opt_m0 = np.array([-1.0, 0.0, 0.0]) + mu_m0[0].astype(np.float64)
    opt_0p = np.array([+1.0, 0.0, 0.0]) + mu_0p[0].astype(np.float64)
    opt_mp = mu_mp[0].astype(np.float64)
    w_m0 = 1.0 / (var_m0[0].astype(np.float64) + 0.05)
    w_0p = 1.0 / (var_0p[0].astype(np.float64) + 0.05)
    w_mp = 1.0 / (var_mp[0].astype(np.float64) + 0.05)
    w_tot = w_m0 + w_0p + w_mp
    est_ic3 = (w_m0 * opt_m0 + w_0p * opt_0p + w_mp * opt_mp) / w_tot
    var_ic3 = 1.0 / w_tot
    pair_std = np.std(np.stack([opt_m0, opt_0p, opt_mp], axis=0), axis=0)
    pair_max_l1 = max(
        float(np.sum(np.abs(opt_m0 - opt_0p))),
        float(np.sum(np.abs(opt_m0 - opt_mp))),
        float(np.sum(np.abs(opt_0p - opt_mp))),
    )
    rstd_mean = (rstd_m0[0] + rstd_0p[0] + rstd_mp[0]) / 3.0
    odiff_mean = (odiff_m0[0] + odiff_0p[0] + odiff_mp[0]) / 3.0

    pred_cnn = np.asarray(pred_cnn, dtype=np.float64)
    diff_ci = pred_cnn - est_ic3
    cnn_l1, cnn_l2 = float(np.sum(np.abs(pred_cnn))), float(np.linalg.norm(pred_cnn))
    ic3_l1, ic3_l2 = float(np.sum(np.abs(est_ic3))), float(np.linalg.norm(est_ic3))
    diff_l1, diff_l2 = float(np.sum(np.abs(diff_ci))), float(np.linalg.norm(diff_ci))
    cos_sim = float(np.dot(pred_cnn, est_ic3) / (cnn_l2 * ic3_l2 + 1e-6))
    sign_agree = float(np.mean(np.sign(pred_cnn) == np.sign(est_ic3)))
    cnn_linf = float(np.max(np.abs(pred_cnn)))

    feat = np.array([
        m0.score, m0.coarse_score, m0.lmax_score, m0.ellipticity,
        m0.scale_scores[0] - m0.scale_scores[2], m0.score - m0.coarse_score, m0.lmax_score - m0.score,
        mp.score - m0.score, mm.score - m0.score, abs(mp.score - mm.score), 2 * m0.score - mp.score - mm.score,
        mp.coarse_score - m0.coarse_score, mm.coarse_score - m0.coarse_score, 2 * m0.coarse_score - mp.coarse_score - mm.coarse_score,
        max(mp.score, mm.score) - m0.score, min(mp.score, mm.score) - m0.score,
        float(st0[0]), float(st0[1]), float(st0[2]), float(st0[3]),
        float(stp[1] - st0[1]), float(stm[1] - st0[1]), float(stp[2] - st0[2]), float(stm[2] - st0[2]),
        abs(est_ic3[0]), abs(est_ic3[1]), abs(est_ic3[2]), ic3_l1, ic3_l2, float(np.max(np.abs(est_ic3))),
        float(var_ic3[0]), float(var_ic3[1]), float(var_ic3[2]),
        float(np.mean(pair_std)), pair_max_l1,
        float(np.mean(rstd_mean)), float(np.max(rstd_mean)), float(np.mean(odiff_mean)),
        float(np.mean(var_m0[0] + var_0p[0] + var_mp[0]) / 3.0),
        abs(pred_cnn[0]), abs(pred_cnn[1]), abs(pred_cnn[2]), cnn_l1, cnn_l2, cnn_linf,
        max(0.0, cnn_linf - 2.0), max(0.0, cnn_linf - 3.0),
        abs(diff_ci[0]), abs(diff_ci[1]), abs(diff_ci[2]),
        diff_l1, diff_l2, cos_sim, sign_agree, cnn_l2 / (ic3_l2 + 0.5),
    ], dtype=np.float32)
    return feat, est_ic3


def extract_stop_features_episode(
    *,
    imgs: dict[tuple[int, int, int], Any],
    metrics_fn,
    pair_shift_fn,
    pair_eval_fn,
    p0: tuple[int, int, int],
    rel_final: tuple[int, int, int],
    hit_oob: bool,
    steps_used: int,
    steps_remaining: int,
    max_steps: int,
    path_l1: int,
    did_restart: int,
    last_target: tuple[int, int, int] | None,
    start_cnn_pred: np.ndarray | None,
    start_ic_est: np.ndarray | None,
) -> np.ndarray:
    """Compute all 45 strictly observable stop-time features purely from the episode's own
    acquired relative-position ``imgs`` store (zero absolute coordinates or lattice bounds)."""
    m0 = metrics_fn(imgs[p0])
    if hit_oob or rel_final not in imgs:
        mf = m0
        peak_unver = 1.0
        n_acq_nb = n_lower_nb = 0.0
        min_margin = mean_margin = max_margin = -1.0
        min_curv = mean_curv = 0.0
        max_asym = 0.5
        max_nb_coarse_gain = max_nb_lmax_gain = 1.0
        max_seam_r03 = max_seam_r05 = mean_seam_r03 = resp_at_max = -1.0
        n_seam_r03 = 0.0
        ic_stop_l1 = ic_stop_l2 = -1.0
        ic_stop_var = ic_stop_spread = 10.0
    else:
        mf = metrics_fn(imgs[rel_final])
        sq, cq, lq = mf.score, mf.coarse_score, mf.lmax_score
        margins, coarse_gains, lmax_gains = [], [], []
        curvs, asyms = [], []
        shifts_r03, shifts_r05 = [], []
        n_acq = n_low = 0
        best_sh = best_rs = -1.0
        img_f = imgs[rel_final]

        for ax in range(3):
            vp = vm = None
            for sg in (-1, 1):
                nb = list(rel_final)
                nb[ax] += sg
                nb_t = (nb[0], nb[1], nb[2])
                if nb_t in imgs:
                    n_acq += 1
                    mnb = metrics_fn(imgs[nb_t])
                    marg = sq - mnb.score
                    margins.append(marg)
                    if marg > 0:
                        n_low += 1
                    coarse_gains.append(mnb.coarse_score - cq)
                    lmax_gains.append(mnb.lmax_score - lq)
                    if sg == 1:
                        vp = mnb.score
                    else:
                        vm = mnb.score
                    sh, rs, ok = pair_shift_fn(img_f, imgs[nb_t])
                    if ok:
                        if rs >= 0.3:
                            shifts_r03.append(sh)
                            if sh > best_sh:
                                best_sh, best_rs = sh, rs
                        if rs >= 0.5:
                            shifts_r05.append(sh)
            if vp is not None and vm is not None:
                cv = 2.0 * sq - vp - vm
                curvs.append(cv)
                asyms.append(float(np.clip(abs(vp - vm) / (2.0 * cv), 0.0, 0.5)) if cv > 1e-9 else 0.5)

        peak_unver = 0.0 if (n_acq == 6 and n_low == 6) else 1.0
        n_acq_nb, n_lower_nb = float(n_acq), float(n_low)
        min_margin = float(min(margins)) if margins else -1.0
        mean_margin = float(np.mean(margins)) if margins else -1.0
        max_margin = float(max(margins)) if margins else -1.0
        min_curv = float(min(curvs)) if curvs else 0.0
        mean_curv = float(np.mean(curvs)) if curvs else 0.0
        max_asym = float(max(asyms)) if asyms else 0.5
        max_nb_coarse_gain = float(max(coarse_gains)) if coarse_gains else 0.0
        max_nb_lmax_gain = float(max(lmax_gains)) if lmax_gains else 0.0
        max_seam_r03 = float(best_sh)
        max_seam_r05 = float(max(shifts_r05)) if shifts_r05 else -1.0
        mean_seam_r03 = float(np.mean(shifts_r03)) if shifts_r03 else -1.0
        resp_at_max = float(best_rs)
        n_seam_r03 = float(len(shifts_r03))

        # Zero-extra-acquisition Idea C second opinion using up to 2 already-acquired anchor frames
        other_rel = [q for q in imgs if q != rel_final]
        if other_rel:
            other_rel.sort(key=lambda q: (sum(abs(q[a] - rel_final[a]) for a in range(3)), q))
            close_cands = [q for q in other_rel if sum(abs(q[a] - rel_final[a]) for a in range(3)) >= 2]
            a1 = close_cands[0] if close_cands else other_rel[0]
            a2 = other_rel[-1]
            anchors = [a1] if a2 == a1 else [a1, a2]
            opts, ws = [], []
            for aq in anchors:
                mu_v, var_v = pair_eval_fn(aq, imgs[aq], rel_final, img_f)
                opt_e = 0.5 * (np.asarray(aq, dtype=np.float64) + np.asarray(rel_final, dtype=np.float64)) + mu_v
                opts.append(opt_e)
                ws.append(1.0 / (var_v + 0.05))
            opts_a = np.stack(opts, axis=0)
            ws_a = np.stack(ws, axis=0)
            w_sum = ws_a.sum(axis=0)
            est_stop = (ws_a * opts_a).sum(axis=0) / w_sum
            disp = est_stop - np.asarray(rel_final, dtype=np.float64)
            ic_stop_l1 = float(np.sum(np.abs(disp)))
            ic_stop_l2 = float(np.linalg.norm(disp))
            ic_stop_var = float(np.mean(1.0 / w_sum))
            ic_stop_spread = float(np.mean(np.std(opts_a, axis=0))) if len(anchors) >= 2 else 0.0
        else:
            ic_stop_l1 = ic_stop_l2 = -1.0
            ic_stop_var = ic_stop_spread = 10.0

    ep_scores = [metrics_fn(im).score for im in imgs.values()]
    ep_mean_score = float(np.mean(ep_scores)) if ep_scores else mf.score
    ep_min_score = float(min(ep_scores)) if ep_scores else mf.score
    ep_max_score = float(max(ep_scores)) if ep_scores else mf.score

    if last_target is None:
        model_l1 = model_l2 = -1.0
        model_has = 0.0
    else:
        diff_m = np.array([rel_final[a] - last_target[a] for a in range(3)], dtype=np.float64)
        model_l1 = float(np.sum(np.abs(diff_m)))
        model_l2 = float(np.linalg.norm(diff_m))
        model_has = 1.0

    rel_arr = np.array(rel_final, dtype=np.float64)
    cnn_init_l1 = float(np.sum(np.abs(rel_arr - start_cnn_pred))) if start_cnn_pred is not None else -1.0
    ic_init_l1 = float(np.sum(np.abs(rel_arr - start_ic_est))) if start_ic_est is not None else -1.0

    frac_used = float(steps_used) / float(max_steps)
    budget_hit = 1.0 if steps_remaining <= 1 else 0.0
    dist_start_l1 = float(sum(abs(v) for v in rel_final))
    scale_slope_f = float(mf.scale_scores[0] - mf.scale_scores[2])

    return np.array([
        peak_unver, n_acq_nb, n_lower_nb, min_margin, mean_margin, max_margin,
        min_curv, mean_curv, max_asym, max_nb_coarse_gain,
        max_nb_lmax_gain, mf.score, mf.coarse_score, mf.lmax_score, mf.ellipticity,
        scale_slope_f, mf.score - mf.coarse_score, mf.score - m0.score,
        mf.coarse_score - m0.coarse_score, mf.ellipticity - m0.ellipticity,
        mf.score - ep_mean_score, ep_max_score - ep_min_score, float(steps_used), float(steps_remaining),
        frac_used, budget_hit, float(len(imgs)), dist_start_l1, float(path_l1),
        1.0 if hit_oob else 0.0, float(did_restart), model_has, model_l1, model_l2,
        cnn_init_l1, ic_init_l1,
        ic_stop_l1, ic_stop_l2, ic_stop_var, ic_stop_spread,
        max_seam_r03, max_seam_r05, mean_seam_r03, resp_at_max, n_seam_r03,
    ], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 5. Single Unified Routed Controller (Runs Identically on FastSim & Live Sim)
# --------------------------------------------------------------------------- #

class _HoldStopSim:
    """Proxy holding stop() and optionally reserving steps for restart return."""

    def __init__(self, sim, imgs: dict, reserve: int = 0) -> None:
        self._sim, self._imgs, self._reserve = sim, imgs, reserve
        self.stop_requested = False

    def __getattr__(self, k):
        return getattr(self._sim, k)

    @property
    def steps_remaining(self):
        return max(0, self._sim.steps_remaining - self._reserve)

    @property
    def done(self):
        return self._sim.done or self.stop_requested

    def move_to(self, rz, rx, ry):
        if self._reserve and self._sim.steps_remaining <= self._reserve:
            return self._sim.image, True, {}
        out = self._sim.move_to(rz, rx, ry)
        if not out[1]:
            self._imgs[self._sim.rel_pos] = out[0]
        return out

    def stop(self):
        self.stop_requested = True


class _OnlineVoter:
    """Online precision-weighted Idea C voter backed by an arbitrary pair_eval_fn."""

    def __init__(self, pair_eval_fn, var_floor: float = 0.05) -> None:
        self.pair_eval_fn = pair_eval_fn
        self.var_floor = var_floor
        self.items: list[tuple[tuple[int, int, int], Any]] = []
        self.seen: set[tuple[int, int, int]] = set()
        self.prec = np.zeros(3, dtype=np.float64)
        self.info = np.zeros(3, dtype=np.float64)

    def add_frame(self, rel_pos: tuple[int, int, int], img: Any) -> None:
        if rel_pos in self.seen:
            return
        self.seen.add(rel_pos)
        p_cur = np.asarray(rel_pos, dtype=np.float64)
        for p_pr, im_pr in self.items:
            mu, var = self.pair_eval_fn(p_pr, im_pr, rel_pos, img)
            opt_est = 0.5 * (np.asarray(p_pr, dtype=np.float64) + p_cur) + mu
            w = 1.0 / (var + self.var_floor)
            self.prec += w
            self.info += w * opt_est
        self.items.append((rel_pos, img))

    @property
    def estimate(self):
        if float(self.prec.min()) <= 0.0:
            return None
        return self.info / self.prec


def _parse_cnn_spec(spec: str) -> tuple[bool, int, dict[str, Any], int]:
    """Parse a 979b1fe CNN spec -> (is_restart, restart_gate, phys_kwargs, jump_clip)."""
    sys.path.insert(0, str(_THIS_DIR))
    import experiments as ex

    parts, clip = ex._split_clip(spec.split(":"))
    if parts[0] == "restart":
        gate = int(parts[3])
        kw = ex.physics_configs()[parts[4]] if len(parts) > 4 else {}
        return True, gate, kw, clip
    if parts[0] == "jump":
        kw = ex.physics_configs()[parts[3]] if len(parts) > 3 else {}
        return False, 0, kw, clip
    raise ValueError(f"Unsupported CNN spec: {spec}")


def run_unified_jev_episode(
    sim: Any,
    *,
    jev_head: JevSystem1Head,
    arm_cnn_spec: str,
    arm_ideac_spec: str,
    cap: int,
    cnn_predict_fn,
    encode_fn,
    pair_head,
    pair_eval_fn,
    pair_shift_fn,
    compute_stop_heads: bool = True,
) -> dict[str, Any]:
    """Execute ONE unified routed controller from start to stop with exact causal probe order.

    - Standard regime (steps_remaining >= 18, caps 50 & 25): acquires (-2z) then (+2z)
      matching both arms exactly, routes on 55 observable start features, and continues
      directly from the already-acquired 3 frames without re-acquiring or stitching.
    - Tight regime (steps_remaining < 18, cap 15): acquires (+2z) first, routes on 31
      observable features before spending a step on (-2z); acquires (-2z) at step 3 only
      if bounded_cnn_jump is chosen.
    """
    sys.path.insert(0, str(_THIS_DIR))
    import controller as ctl

    p0 = tuple(int(v) for v in sim.rel_pos)
    img0 = sim.image
    imgs: dict[tuple[int, int, int], Any] = {p0: img0}
    m0 = ctl.compute_physics_metrics(img0)
    emb0, st0 = encode_fn(img0)

    def _acq(pos: tuple[int, int, int]):
        if pos in imgs:
            return imgs[pos], False
        im, done, _ = sim.move_to(*pos)
        if not done:
            imgs[pos] = im
        return im, done

    tight_regime = sim.steps_remaining < 18
    pred_cnn_start: np.ndarray | None = None
    est_ic_start: np.ndarray | None = None
    route_dec: RouteDecision | None = None

    if not tight_regime:
        # Exact (-2z, 0, +2z) order shared by both arms
        pm_pos = (p0[0] - 2, p0[1], p0[2])
        pp_pos = (p0[0] + 2, p0[1], p0[2])
        imgm, done = _acq(pm_pos)
        if not done:
            imgp, done = _acq(pp_pos)
        if done:
            if not sim.done:
                sim.stop()
            return {"early_exit": True}
        mm = ctl.compute_physics_metrics(imgm)
        mp = ctl.compute_physics_metrics(imgp)
        embm, stm = encode_fn(imgm)
        embp, stp = encode_fn(imgp)
        pred_cnn_start = np.asarray(cnn_predict_fn([imgm, img0, imgp], sim), dtype=np.float64)
        x_start, est_ic_start = compute_start3_features_single(
            mm, m0, mp, stm, st0, stp, pair_head, embm, emb0, embp, pred_cnn_start
        )
        route_dec = jev_head.route_initializer(x_start, sim.steps_remaining)
    else:
        # Tight budget: acquire (+2z) FIRST, decide before spending a step on (-2z)
        pp_pos = (p0[0] + 2, p0[1], p0[2])
        imgp, done = _acq(pp_pos)
        if done:
            if not sim.done:
                sim.stop()
            return {"early_exit": True}
        mp = ctl.compute_physics_metrics(imgp)
        embp, stp = encode_fn(imgp)
        x_start = compute_start2_features_single(m0, mp, st0, stp, pair_head, emb0, embp)
        route_dec = jev_head.route_initializer(x_start, sim.steps_remaining)
        # Estimate initial Idea C implied optimum from (0, +2z) for stop-time tracking
        mu_0p, _var_0p = pair_eval_fn(p0, img0, pp_pos, imgp)
        est_ic_start = np.array([1.0, 0.0, 0.0], dtype=np.float64) + mu_0p

    last_target: tuple[int, int, int] | None = None
    did_restart = 0

    if route_dec.choice == "bounded_cnn_jump":
        is_restart, restart_gate, phys_kw, jump_clip = _parse_cnn_spec(arm_cnn_spec)
        c = ctl.PhysicsAFASController(**phys_kw)
        pm_pos = (p0[0] - 2, p0[1], p0[2])
        pp_pos = (p0[0] + 2, p0[1], p0[2])
        if pm_pos not in imgs:
            imgm, done = _acq(pm_pos)
            if done:
                pred_cnn_start = None
        if not sim.done:
            if pred_cnn_start is None:
                pred_cnn_start = np.asarray(cnn_predict_fn([imgs[pm_pos], imgs[p0], imgs[pp_pos]], sim), dtype=np.float64)
            j = [int(np.clip(round(float(v)), -jump_clip, jump_clip)) for v in pred_cnn_start]
            last_target = (p0[0] + j[0], p0[1] + j[1], p0[2] + j[2])
            if any(j):
                _, done = _acq(last_target)
            if not sim.done:
                prior = {q: ctl.compute_physics_metrics(im) for q, im in imgs.items()}
                if not is_restart:
                    proxy = _HoldStopSim(sim, imgs, reserve=0)
                    c(proxy, prior=prior)
                    if not sim.done:
                        sim.stop()
                else:
                    proxy = _HoldStopSim(sim, imgs, reserve=0)
                    c(proxy, prior=prior)
                    if not sim.done:
                        q1 = tuple(int(v) for v in sim.rel_pos)
                        s1 = ctl.compute_physics_metrics(imgs[q1]).score
                        need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in (-2, 0, 2)) + 4
                        if sim.steps_remaining >= need:
                            restarted = False
                            frames_q = []
                            aborted = False
                            for d in (-2, 0, 2):
                                im_q, done_q = _acq((q1[0] + d, q1[1], q1[2]))
                                if done_q:
                                    aborted = True
                                    break
                                frames_q.append(im_q)
                            if not aborted:
                                pr_q = cnn_predict_fn(frames_q, sim)
                                if pr_q is not None:
                                    jq = [int(np.clip(round(float(v)), -6, 6)) for v in pr_q]
                                    last_target = (q1[0] + jq[0], q1[1] + jq[1], q1[2] + jq[2])
                                    if sum(abs(v) for v in jq) >= restart_gate:
                                        did_restart = 1
                                        _, done_t = _acq(last_target)
                                        if not done_t:
                                            proxy2 = _HoldStopSim(sim, imgs, reserve=1)
                                            c(proxy2, prior={last_target: ctl.compute_physics_metrics(imgs[last_target])})
                                            if not sim.done:
                                                q2 = tuple(int(v) for v in sim.rel_pos)
                                                s2 = ctl.compute_physics_metrics(imgs[q2]).score
                                                if s1 >= s2 and q2 != q1:
                                                    sim.move_to(*q1)
                                            restarted = True
                            if not aborted and not restarted and not sim.done and tuple(int(v) for v in sim.rel_pos) != q1:
                                sim.move_to(*q1)
                        if not sim.done:
                            sim.stop()
    else:
        init_dzs, n_jumps, j_gate, clip1, clip_later, phys_kw, restart_gate = IDEAC_SPEC_PARAMS[arm_ideac_spec]
        c = ctl.PhysicsAFASController(**phys_kw)
        voter = _OnlineVoter(pair_eval_fn)
        # Seed voter in the exact arm order (0, then init_dzs != 0) from already-acquired frames
        voter.add_frame(p0, imgs[p0])
        for d in init_dzs:
            if d == 0:
                continue
            pos = (p0[0] + d, p0[1], p0[2])
            im, done = _acq(pos)
            if done:
                break
            voter.add_frame(pos, im)
        if not sim.done:
            est = voter.estimate
            if est is not None:
                last_target = tuple(int(round(float(v))) for v in est)
            cur_ref = p0
            if est is not None and sim.steps_remaining >= 1:
                j1 = [int(np.clip(round(float(est[a] - p0[a])), -clip1, clip1)) for a in range(3)]
                if any(j1):
                    tgt1 = (p0[0] + j1[0], p0[1] + j1[1], p0[2] + j1[2])
                    im1, done1 = _acq(tgt1)
                    if not done1:
                        voter.add_frame(tgt1, im1)
                        cur_ref = tgt1
            for _ in range(max(0, n_jumps - 1)):
                if sim.done or sim.steps_remaining < 2:
                    break
                est_k = voter.estimate
                if est_k is None:
                    break
                last_target = tuple(int(round(float(v))) for v in est_k)
                tgt_k = tuple(
                    int(p0[a] + np.clip(round(float(est_k[a] - p0[a])), -clip_later, clip_later))
                    for a in range(3)
                )
                if sum(abs(tgt_k[a] - cur_ref[a]) for a in range(3)) < j_gate or tgt_k in imgs:
                    break
                imk, donek = _acq(tgt_k)
                if donek:
                    break
                voter.add_frame(tgt_k, imk)
                cur_ref = tgt_k

            if not sim.done:
                prior = {q: ctl.compute_physics_metrics(im) for q, im in imgs.items()}
                if restart_gate is None:
                    proxy = _HoldStopSim(sim, imgs, reserve=0)
                    c(proxy, prior=prior)
                    if not sim.done:
                        sim.stop()
                else:
                    proxy = _HoldStopSim(sim, imgs, reserve=0)
                    c(proxy, prior=prior)
                    if not sim.done:
                        q1 = tuple(int(v) for v in sim.rel_pos)
                        s1 = ctl.compute_physics_metrics(imgs[q1]).score
                        need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in (-2, 0, 2)) + 4
                        if sim.steps_remaining >= need:
                            restarted = False
                            aborted = False
                            for d in (-2, 0, 2):
                                _, done_q = _acq((q1[0] + d, q1[1], q1[2]))
                                if done_q:
                                    aborted = True
                                    break
                            if not aborted:
                                loc_v = _OnlineVoter(pair_eval_fn)
                                for d in (-2, 0, 2):
                                    pq = (q1[0] + d, q1[1], q1[2])
                                    loc_v.add_frame(pq, imgs[pq])
                                pred_q1 = loc_v.estimate - np.asarray(q1, dtype=np.float64)
                                last_target = tuple(int(round(float(q1[a] + pred_q1[a]))) for a in range(3))
                                jq = [int(np.clip(round(float(pred_q1[a])), -6, 6)) for a in range(3)]
                                if sum(abs(v) for v in jq) >= restart_gate:
                                    did_restart = 1
                                    tgt_r = (q1[0] + jq[0], q1[1] + jq[1], q1[2] + jq[2])
                                    _, done_r = _acq(tgt_r)
                                    if not done_r:
                                        proxy2 = _HoldStopSim(sim, imgs, reserve=1)
                                        c(proxy2, prior={tgt_r: ctl.compute_physics_metrics(imgs[tgt_r])})
                                        if not sim.done:
                                            q2 = tuple(int(v) for v in sim.rel_pos)
                                            s2 = ctl.compute_physics_metrics(imgs[q2]).score
                                            if s1 >= s2 and q2 != q1:
                                                sim.move_to(*q1)
                                        restarted = True
                            if not aborted and not restarted and not sim.done and tuple(int(v) for v in sim.rel_pos) != q1:
                                sim.move_to(*q1)
                        if not sim.done:
                            sim.stop()

    harness_stop = 0
    if not sim.done:
        sim.stop()
        harness_stop = 1

    # For cap 15 when idea_c_pair was chosen, start_cnn_pred was never queried (-1 sentinel)
    x_stop45 = extract_stop_features_episode(
        imgs=imgs,
        metrics_fn=ctl.compute_physics_metrics,
        pair_shift_fn=pair_shift_fn,
        pair_eval_fn=pair_eval_fn,
        p0=p0,
        rel_final=tuple(int(v) for v in sim.rel_pos),
        hit_oob=(sim.outcome == "left_area"),
        steps_used=int(sim.steps),
        steps_remaining=int(sim.steps_remaining),
        max_steps=cap,
        path_l1=int(getattr(sim, "path_l1", 0)),
        did_restart=did_restart,
        last_target=last_target,
        start_cnn_pred=pred_cnn_start,
        start_ic_est=est_ic_start,
    )

    decision = None
    if compute_stop_heads:
        dsa = jev_head.drift_seam_alert(x_stop45[40:45], cap)
        sc_dec = jev_head.stop_confidence(x_stop45, cap)
        decision = System1Decision(route=route_dec, drift_seam=dsa, stop_confidence=sc_dec)

    return {
        "route": route_dec,
        "decision": decision,
        "x_stop45": x_stop45,
        "harness_stop": harness_stop,
        "outcome": sim.outcome,
        "steps": int(sim.steps),
        "path_l1": int(getattr(sim, "path_l1", 0)),
        "final_pos": tuple(int(v) for v in sim._pos) if hasattr(sim, "_pos") else tuple(int(v) for v in sim.rel_pos),
    }


# --------------------------------------------------------------------------- #
# 6. Subcommand: build-cache (100% reproducible feature/arm extraction, B1)
# --------------------------------------------------------------------------- #

def _build_cache_volume(task: tuple[str, str, str]) -> str:
    vid, repo_s, out_s = task
    sys.path.insert(0, str(_THIS_DIR))
    sys.path.insert(0, str(Path(repo_s) / "scripts"))
    sys.path.insert(0, repo_s)
    import controller as ctl
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs

    t0 = time.time()
    repo = Path(repo_s)
    man = fs.load_manifest(repo / "data" / "sem_fastgym_v1")
    sess = man[vid]["acquired_date"]
    tab = fs.VolumeTable(vid, repo / "cache" / "frames_v1", man[vid])
    fs.install_patches()

    emb_d = np.load(repo / "w4" / "ideac" / "emb_cache" / f"{vid}.npz")
    emb_offs = [tuple(int(v) for v in o) for o in emb_d["offsets"]]
    emb_map = {o: i for i, o in enumerate(emb_offs)}
    perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
    emb_arr = emb_d["emb"][perm].astype(np.float32)
    stat_arr = emb_d["stats"][perm].astype(np.float32)
    head = eg.NumpyPairHead(repo / "w4" / "ideac" / f"pair_head_{sess}.npz")

    if "cnn_pm2" not in ex._PRED_TABLES:
        ex.load_pred_table("cnn_pm2", repo / "runs" / "pred_cnn_pm2.csv")
    cnn_tab = ex._PRED_TABLES["cnn_pm2"]

    starts = tab.lattice_starts()
    B = len(starts)
    rad_z = (int(round(B ** (1.0 / 3.0))) - 1) // 2
    is_interior = np.array([abs(s[0]) <= rad_z - 2 for s in starts], dtype=np.bool_)

    # Batched start-time features (identical equations to compute_start3/2_features_single)
    idx_m = np.array([tab.index[(s[0] - 2, s[1], s[2])] for s in starts], dtype=np.int64)
    idx_0 = np.array([tab.index[s] for s in starts], dtype=np.int64)
    idx_p = np.array([tab.index[(s[0] + 2, s[1], s[2])] for s in starts], dtype=np.int64)

    dp_2 = np.tile(np.array([[2.0, 0.0, 0.0]], dtype=np.float32), (B, 1))
    dp_4 = np.tile(np.array([[4.0, 0.0, 0.0]], dtype=np.float32), (B, 1))
    mu_m0, var_m0, rstd_m0, odiff_m0 = predict_pairs_sym8_detailed(
        head, emb_arr[idx_m], emb_arr[idx_0], stat_arr[idx_m], stat_arr[idx_0], dp_2
    )
    mu_0p, var_0p, rstd_0p, odiff_0p = predict_pairs_sym8_detailed(
        head, emb_arr[idx_0], emb_arr[idx_p], stat_arr[idx_0], stat_arr[idx_p], dp_2
    )
    mu_mp, var_mp, rstd_mp, odiff_mp = predict_pairs_sym8_detailed(
        head, emb_arr[idx_m], emb_arr[idx_p], stat_arr[idx_m], stat_arr[idx_p], dp_4
    )

    opt_m0 = np.array([-1.0, 0.0, 0.0]) + mu_m0.astype(np.float64)
    opt_0p = np.array([+1.0, 0.0, 0.0]) + mu_0p.astype(np.float64)
    opt_mp = mu_mp.astype(np.float64)
    w_m0 = 1.0 / (var_m0.astype(np.float64) + 0.05)
    w_0p = 1.0 / (var_0p.astype(np.float64) + 0.05)
    w_mp = 1.0 / (var_mp.astype(np.float64) + 0.05)
    w_tot = w_m0 + w_0p + w_mp
    est_ic3 = (w_m0 * opt_m0 + w_0p * opt_0p + w_mp * opt_mp) / w_tot
    var_ic3 = 1.0 / w_tot
    est_ic2 = opt_0p
    pair_std = np.stack([opt_m0, opt_0p, opt_mp], axis=0).std(axis=0)
    pair_max_l1 = np.maximum.reduce([
        np.sum(np.abs(opt_m0 - opt_0p), axis=1),
        np.sum(np.abs(opt_m0 - opt_mp), axis=1),
        np.sum(np.abs(opt_0p - opt_mp), axis=1),
    ])
    rstd_mean = (rstd_m0 + rstd_0p + rstd_mp) / 3.0
    odiff_mean = (odiff_m0 + odiff_0p + odiff_mp) / 3.0
    pred_cnn = np.array([cnn_tab[(vid, s)] for s in starts], dtype=np.float64)

    p0, pm, pp = tab.phys[idx_0], tab.phys[idx_m], tab.phys[idx_p]
    st0, stm, stp = stat_arr[idx_0], stat_arr[idx_m], stat_arr[idx_p]
    diff_ci = pred_cnn - est_ic3
    cnn_l1, cnn_l2 = np.sum(np.abs(pred_cnn), axis=1), np.linalg.norm(pred_cnn, axis=1)
    ic3_l1, ic3_l2 = np.sum(np.abs(est_ic3), axis=1), np.linalg.norm(est_ic3, axis=1)
    ic2_l1 = np.sum(np.abs(est_ic2), axis=1)
    diff_l1, diff_l2 = np.sum(np.abs(diff_ci), axis=1), np.linalg.norm(diff_ci, axis=1)
    cos_sim = np.sum(pred_cnn * est_ic3, axis=1) / (cnn_l2 * ic3_l2 + 1e-6)
    sign_agree = (np.sign(pred_cnn) == np.sign(est_ic3)).mean(axis=1)

    X_start3 = np.column_stack([
        p0[:, 0], p0[:, 1], p0[:, 2], p0[:, 3], p0[:, 5] - p0[:, 7], p0[:, 0] - p0[:, 1], p0[:, 2] - p0[:, 0],
        pp[:, 0] - p0[:, 0], pm[:, 0] - p0[:, 0], np.abs(pp[:, 0] - pm[:, 0]), 2 * p0[:, 0] - pp[:, 0] - pm[:, 0],
        pp[:, 1] - p0[:, 1], pm[:, 1] - p0[:, 1], 2 * p0[:, 1] - pp[:, 1] - pm[:, 1],
        np.maximum(pp[:, 0], pm[:, 0]) - p0[:, 0], np.minimum(pp[:, 0], pm[:, 0]) - p0[:, 0],
        st0[:, 0], st0[:, 1], st0[:, 2], st0[:, 3],
        stp[:, 1] - st0[:, 1], stm[:, 1] - st0[:, 1], stp[:, 2] - st0[:, 2], stm[:, 2] - st0[:, 2],
        np.abs(est_ic3[:, 0]), np.abs(est_ic3[:, 1]), np.abs(est_ic3[:, 2]), ic3_l1, ic3_l2, np.max(np.abs(est_ic3), axis=1),
        var_ic3[:, 0], var_ic3[:, 1], var_ic3[:, 2],
        np.mean(pair_std, axis=1), pair_max_l1,
        np.mean(rstd_mean, axis=1), np.max(rstd_mean, axis=1), np.mean(odiff_mean, axis=1),
        np.mean(var_m0 + var_0p + var_mp, axis=1) / 3.0,
        np.abs(pred_cnn[:, 0]), np.abs(pred_cnn[:, 1]), np.abs(pred_cnn[:, 2]), cnn_l1, cnn_l2, np.max(np.abs(pred_cnn), axis=1),
        np.maximum(0.0, np.max(np.abs(pred_cnn), axis=1) - 2.0),
        np.maximum(0.0, np.max(np.abs(pred_cnn), axis=1) - 3.0),
        np.abs(diff_ci[:, 0]), np.abs(diff_ci[:, 1]), np.abs(diff_ci[:, 2]),
        diff_l1, diff_l2, cos_sim, sign_agree, cnn_l2 / (ic3_l2 + 0.5),
    ]).astype(np.float32)

    X_start2 = np.column_stack([
        p0[:, 0], p0[:, 1], p0[:, 2], p0[:, 3], p0[:, 5] - p0[:, 7], p0[:, 0] - p0[:, 1], p0[:, 2] - p0[:, 0],
        pp[:, 0] - p0[:, 0], pp[:, 1] - p0[:, 1], pp[:, 2] - p0[:, 2], pp[:, 3] - p0[:, 3],
        st0[:, 0], st0[:, 1], st0[:, 2], st0[:, 3],
        stp[:, 0] - st0[:, 0], stp[:, 1] - st0[:, 1], stp[:, 2] - st0[:, 2], stp[:, 3] - st0[:, 3],
        np.abs(est_ic2[:, 0]), np.abs(est_ic2[:, 1]), np.abs(est_ic2[:, 2]), ic2_l1, np.max(np.abs(est_ic2), axis=1),
        var_0p[:, 0], var_0p[:, 1], var_0p[:, 2],
        rstd_0p[:, 0], rstd_0p[:, 1], rstd_0p[:, 2],
        np.mean(odiff_0p, axis=1),
    ]).astype(np.float32)

    # Pre-populate canonical pair cache for Idea C arm simulation
    offsets_arr = np.asarray(tab.offsets, dtype=np.float32)
    pair_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for ia_arr, ib_arr, mu_a, var_a in (
        (idx_m, idx_0, mu_m0, var_m0),
        (idx_0, idx_p, mu_0p, var_0p),
        (idx_m, idx_p, mu_mp, var_mp),
    ):
        for k in range(B):
            a_i, b_i = int(ia_arr[k]), int(ib_arr[k])
            key = (a_i, b_i) if a_i <= b_i else (b_i, a_i)
            pair_cache[key] = (mu_a[k].astype(np.float64), var_a[k].astype(np.float64))

    def _pair_eval_cached(_pa, ima, _pb, imb):
        _, ia = fs._resolve(ima)
        _, ib = fs._resolve(imb)
        key = (ia, ib) if ia <= ib else (ib, ia)
        got = pair_cache.get(key)
        if got is not None:
            return got
        dp = (offsets_arr[key[1]] - offsets_arr[key[0]])[None, :]
        mu_m, var_m = head.predict_pairs_sym8(
            emb_arr[key[0]:key[0] + 1], emb_arr[key[1]:key[1] + 1],
            stat_arr[key[0]:key[0] + 1], stat_arr[key[1]:key[1] + 1], dp,
        )
        mv = (mu_m[0].astype(np.float64), var_m[0].astype(np.float64))
        pair_cache[key] = mv
        return mv

    outcomes = np.zeros((len(SPEC_CAPS), B, 4), dtype=np.int16)
    for sc_idx, (spec, cap) in enumerate(SPEC_CAPS):
        is_cnn = not spec.startswith("ideac:")
        if is_cnn:
            fn = ex.build_method(spec, cap, tab)
        else:
            init_dzs, n_jumps, j_gate, clip1, clip_later, phys_kw, restart_gate = IDEAC_SPEC_PARAMS[spec]
            c = ctl.PhysicsAFASController(**phys_kw)

            def _make_ic(init_dzs=init_dzs, n_jumps=n_jumps, j_gate=j_gate, clip1=clip1,
                         clip_later=clip_later, restart_gate=restart_gate, c=c):
                def _run(sim):
                    voter = _OnlineVoter(_pair_eval_cached)
                    p_s = tuple(int(v) for v in sim.rel_pos)
                    imgs_loc = {p_s: sim.image}
                    voter.add_frame(p_s, sim.image)
                    for d in init_dzs:
                        if d == 0:
                            continue
                        pos = (p_s[0] + d, p_s[1], p_s[2])
                        im, done, _ = sim.move_to(*pos)
                        if done:
                            return
                        imgs_loc[pos] = im
                        voter.add_frame(pos, im)
                    est = voter.estimate
                    cur_ref = p_s
                    if est is not None and sim.steps_remaining >= 1:
                        j1 = [int(np.clip(round(float(est[a] - p_s[a])), -clip1, clip1)) for a in range(3)]
                        if any(j1):
                            tgt1 = (p_s[0] + j1[0], p_s[1] + j1[1], p_s[2] + j1[2])
                            if tgt1 not in imgs_loc:
                                im, done, _ = sim.move_to(*tgt1)
                                if done:
                                    return
                                imgs_loc[tgt1] = im
                                voter.add_frame(tgt1, im)
                            cur_ref = tgt1
                    for _ in range(max(0, n_jumps - 1)):
                        if sim.done or sim.steps_remaining < 2:
                            break
                        ek = voter.estimate
                        if ek is None:
                            break
                        tk = tuple(int(p_s[a] + np.clip(round(float(ek[a] - p_s[a])), -clip_later, clip_later)) for a in range(3))
                        if sum(abs(tk[a] - cur_ref[a]) for a in range(3)) < j_gate or tk in imgs_loc:
                            break
                        im, done, _ = sim.move_to(*tk)
                        if done:
                            return
                        imgs_loc[tk] = im
                        voter.add_frame(tk, im)
                        cur_ref = tk
                    prior = {q: ctl.compute_physics_metrics(im) for q, im in imgs_loc.items()}
                    if restart_gate is None:
                        c(sim, prior=prior)
                        return
                    proxy = _HoldStopSim(sim, imgs_loc, reserve=0)
                    c(proxy, prior=prior)
                    if sim.done:
                        return
                    q1 = tuple(int(v) for v in sim.rel_pos)
                    s1 = ctl.compute_physics_metrics(imgs_loc[q1]).score
                    need = sum((q1[0] + d, q1[1], q1[2]) not in imgs_loc for d in (-2, 0, 2)) + 4
                    if sim.steps_remaining >= need:
                        restarted = False
                        for d in (-2, 0, 2):
                            pq = (q1[0] + d, q1[1], q1[2])
                            if pq not in imgs_loc:
                                im, done, _ = sim.move_to(*pq)
                                if done:
                                    return
                                imgs_loc[pq] = im
                        lv = _OnlineVoter(_pair_eval_cached)
                        for d in (-2, 0, 2):
                            pq = (q1[0] + d, q1[1], q1[2])
                            lv.add_frame(pq, imgs_loc[pq])
                        pr_q = lv.estimate - np.asarray(q1, dtype=np.float64)
                        jq = [int(np.clip(round(float(pr_q[a])), -6, 6)) for a in range(3)]
                        if sum(abs(v) for v in jq) >= restart_gate:
                            tr_p = (q1[0] + jq[0], q1[1] + jq[1], q1[2] + jq[2])
                            if tr_p not in imgs_loc:
                                im, done, _ = sim.move_to(*tr_p)
                                if done:
                                    return
                                imgs_loc[tr_p] = im
                            proxy2 = _HoldStopSim(sim, imgs_loc, reserve=1)
                            c(proxy2, prior={tr_p: ctl.compute_physics_metrics(imgs_loc[tr_p])})
                            if sim.done:
                                return
                            q2 = tuple(int(v) for v in sim.rel_pos)
                            if s1 >= ctl.compute_physics_metrics(imgs_loc[q2]).score and q2 != q1:
                                sim.move_to(*q1)
                            restarted = True
                        if not restarted and not sim.done and tuple(int(v) for v in sim.rel_pos) != q1:
                            sim.move_to(*q1)
                    if not sim.done:
                        sim.stop()
                return _run
            fn = _make_ic()

        for k, st in enumerate(starts):
            sim = fs.FastSim(tab, cap)
            sim.reset(st)
            fn(sim)
            if not sim.done:
                sim.stop()
            r = sim.result_row()
            outcomes[sc_idx, k] = (OUT_MAP[r["outcome"]], r["steps"], r["path_l1"], r["final_l1"])

    out_dir = Path(out_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"{vid}.npz",
        vid=vid,
        session=sess,
        is_interior=is_interior,
        X_start3=X_start3,
        X_start2=X_start2,
        outcomes=outcomes,
    )
    print(f"[{time.time()-t0:5.1f}s] built cache {vid} ({sess}, B={B})", flush=True)
    return vid


def build_cache(repo: Path, out_dir: Path, workers: int, only: str = "") -> None:
    t0 = time.time()
    if only:
        _build_cache_volume((only, str(repo), str(out_dir)))
        return
    vids = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
    with ProcessPoolExecutor(max_workers=min(workers, 4)) as pool:
        for _ in pool.map(_build_cache_volume, [(v, str(repo), str(out_dir)) for v in vids]):
            pass
    print(f"Built 40-volume cache in {out_dir} ({time.time()-t0:.1f}s)", flush=True)


# --------------------------------------------------------------------------- #
# 7. End-to-End Unified Routed Execution Worker (No Stitching! B3)
# --------------------------------------------------------------------------- #

def _execute_unified_volume(task):
    """Execute ONE unified routed controller end-to-end across all starts x 3 caps of one volume."""
    vid, repo_s, fold_bundle_json = task
    sys.path.insert(0, str(_THIS_DIR))
    sys.path.insert(0, str(Path(repo_s) / "scripts"))
    sys.path.insert(0, repo_s)
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs

    repo = Path(repo_s)
    man = fs.load_manifest(repo / "data" / "sem_fastgym_v1")
    sess = man[vid]["acquired_date"]
    tab = fs.VolumeTable(vid, repo / "cache" / "frames_v1", man[vid])
    fs.install_patches()

    emb_d = np.load(repo / "w4" / "ideac" / "emb_cache" / f"{vid}.npz")
    emb_offs = [tuple(int(v) for v in o) for o in emb_d["offsets"]]
    emb_map = {o: i for i, o in enumerate(emb_offs)}
    perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
    emb_arr = emb_d["emb"][perm].astype(np.float32)
    stat_arr = emb_d["stats"][perm].astype(np.float32)
    head = eg.NumpyPairHead(repo / "w4" / "ideac" / f"pair_head_{sess}.npz")
    offsets_arr = np.asarray(tab.offsets, dtype=np.float32)
    pair_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    if "cnn_pm2" not in ex._PRED_TABLES:
        ex.load_pred_table("cnn_pm2", repo / "runs" / "pred_cnn_pm2.csv")
    cnn_pred_fn = ex.table_predictor("cnn_pm2", (-2, 0, 2))

    def _encode_cached(tok):
        _, idx = fs._resolve(tok)
        return emb_arr[idx], stat_arr[idx]

    def _pair_eval_cached(_pa, ima, _pb, imb):
        _, ia = fs._resolve(ima)
        _, ib = fs._resolve(imb)
        key = (ia, ib) if ia <= ib else (ib, ia)
        got = pair_cache.get(key)
        if got is not None:
            return got
        dp = (offsets_arr[key[1]] - offsets_arr[key[0]])[None, :]
        mu_m, var_m = head.predict_pairs_sym8(
            emb_arr[key[0]:key[0] + 1], emb_arr[key[1]:key[1] + 1],
            stat_arr[key[0]:key[0] + 1], stat_arr[key[1]:key[1] + 1], dp,
        )
        mv = (mu_m[0].astype(np.float64), var_m[0].astype(np.float64))
        pair_cache[key] = mv
        return mv

    fold_bundle = json.loads(fold_bundle_json)
    jev_head = JevSystem1Head({"meta": {}, "folds": {sess: fold_bundle}}, fold_key=sess)

    starts = tab.lattice_starts()
    B = len(starts)
    res_by_cap: dict[int, dict[str, np.ndarray]] = {}

    for cap in CAPS:
        arm_cnn = fold_bundle[str(cap)]["arm_cnn"]
        arm_ic = fold_bundle[str(cap)]["arm_ideac"]
        oc_arr = np.zeros((B, 5), dtype=np.int16)  # oc, steps, path_l1, final_l1, hstop
        final_pos_arr = np.zeros((B, 3), dtype=np.int16)
        route_arr = np.zeros(B, dtype=np.int8)
        p_route_arr = np.zeros(B, dtype=np.float32)
        sf_arr = np.zeros((B, 45), dtype=np.float32)

        for k, st in enumerate(starts):
            sim = fs.FastSim(tab, cap)
            sim.reset(st)
            ep = run_unified_jev_episode(
                sim,
                jev_head=jev_head,
                arm_cnn_spec=arm_cnn,
                arm_ideac_spec=arm_ic,
                cap=cap,
                cnn_predict_fn=cnn_pred_fn,
                encode_fn=_encode_cached,
                pair_head=head,
                pair_eval_fn=_pair_eval_cached,
                pair_shift_fn=ex.table_pair_shift,
                compute_stop_heads=False,
            )
            r = sim.result_row()
            oc_arr[k] = (OUT_MAP[r["outcome"]], r["steps"], r["path_l1"], r["final_l1"], ep["harness_stop"])
            final_pos_arr[k] = r["final"]
            rt = ep["route"]
            route_arr[k] = 1 if rt.choice == "idea_c_pair" else 0
            p_route_arr[k] = float(rt.prob_idea_c)
            sf_arr[k] = ep["x_stop45"]

        res_by_cap[cap] = {
            "oc": oc_arr,
            "final_pos": final_pos_arr,
            "route": route_arr,
            "p_route": p_route_arr,
            "sf": sf_arr,
        }
    return vid, starts, res_by_cap


# --------------------------------------------------------------------------- #
# 8. Strict 7-Fold LOSO Training, Unified Execution & Bundle/Log Export
# --------------------------------------------------------------------------- #

def _strict_loso_arm_picks():
    sys.path.insert(0, str(_THIS_DIR))
    import replay as rp

    with (LOGS / "volumes_meta.csv").open(encoding="utf-8") as fh:
        vols = {r["volume_id"]: r for r in csv.DictReader(fh)}
    sess_of = {v: vols[v]["acquired_date"] for v in VIDS}
    sessions = sorted(set(sess_of.values()))

    agg: dict[tuple[str, int], dict[str, dict[str, int]]] = defaultdict(dict)
    for fn in ("pervolume_all_configs.csv.gz", "pervolume_ideac.csv.gz"):
        with gzip.open(LOGS / fn, "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                agg[(r["method"], int(r["cap"]))][r["volume"]] = {
                    k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")
                }

    v35 = rp.CNN_H4_C + rp.RESTART_ME3_ + rp.CLIPPED_
    ic_all = sorted({m for m, _ in agg if m.startswith("ideac:") and not m.startswith("ideac:pure:")})
    ic_pm2 = [m for m in ic_all if ":pm2:" in m]

    def _pick(pool, cap):
        out = {}
        for s in sessions:
            tr = [v for v in VIDS if sess_of[v] != s]
            out[s] = max(pool, key=lambda m: (sum(agg[(m, cap)][v]["success"] for v in tr), -pool.index(m)))
        return out

    return sess_of, sessions, {c: _pick(v35, c) for c in CAPS}, {c: _pick(ic_pm2, c) for c in CAPS}, {c: _pick(ic_all, c) for c in CAPS}


def _counts_row(arr: np.ndarray) -> list[int]:
    if len(arr) == 0:
        return [0] * len(COUNT_COLS)
    oc = arr[:, 0]
    fail = oc != 0
    return [
        len(arr),
        int((oc == 0).sum()),
        int((oc == 1).sum()),
        int((oc == 2).sum()),
        int((oc == 3).sum()),
        int(arr[:, 1].sum()),
        int(arr[:, 2].sum()),
        int(arr[:, 3].sum()),
        int(arr[fail, 3].sum()),
        int((arr[:, 3] <= 1).sum()),
        int(arr[:, 4].sum()) if arr.shape[1] >= 5 else 0,
    ]


def train_and_eval(repo: Path, cache_dir: Path, workers: int) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    sys.path.insert(0, str(repo))
    from sem_fastgym.benchmark import _sample_starts

    t0 = time.time()
    sess_of, sessions, picks_cnn, picks_ic_pm2, picks_ic_all = _strict_loso_arm_picks()

    X3_l, X2_l, oc_l, int_l, s0_l, vid_l, sess_l, st_l = [], [], [], [], [], [], [], []
    for vi, vid in enumerate(VIDS):
        p = cache_dir / f"{vid}.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing cache {p}; run `jev_system1.py build-cache` first.")
        d = np.load(p)
        B = len(d["is_interior"])
        X3_l.append(d["X_start3"])
        X2_l.append(d["X_start2"])
        oc_l.append(d["outcomes"])
        int_l.append(d["is_interior"])
        side = int(round(B ** (1.0 / 3.0)))
        rad = (side - 1) // 2
        starts = [(z, x, y) for z in range(-rad, rad + 1) for x in range(-rad, rad + 1) for y in range(-rad, rad + 1)]
        s0_set = set(_sample_starts(starts, 64, np.random.default_rng(0)))
        s0_l.append(np.array([st in s0_set for st in starts], dtype=np.bool_))
        st_l.append(np.asarray(starts, dtype=np.int16))
        vid_l.append(np.full(B, vi, dtype=np.int32))
        sess_l.append(np.full(B, str(d["session"])))

    X3 = np.concatenate(X3_l, axis=0)
    X2 = np.concatenate(X2_l, axis=0)
    oc_arm = np.concatenate(oc_l, axis=1)
    is_int = np.concatenate(int_l, axis=0)
    is_s0 = np.concatenate(s0_l, axis=0)
    starts_all = np.concatenate(st_l, axis=0)
    vid_idx = np.concatenate(vid_l, axis=0)
    sess = np.concatenate(sess_l, axis=0)
    N = len(sess)
    print(f"[{time.time()-t0:5.1f}s] Loaded {N:,} starts from {cache_dir}", flush=True)

    bundle: dict[str, Any] = {
        "meta": {
            "name": "System1TypedDecisionHead",
            "description": "System-1 Typed Decision Head (GBDT + calibrated logistic over Idea C / physics features)",
            "version": "1.1",
            "protocol": "strict_7fold_loso",
            "route_model": "HGB(40,d3,lr0.05,disc)+inner_LOSO_temp",
            "drift_model": "LogReg(C=0.1)+inner_LOSO_pos_Platt",
            "stop_model": "Blend(LogReg(C=0.1)+HGB(30,d2,lr0.05))+inner_LOSO_pos_Platt",
            "privileged_inputs": "none",
            "feature_names": {
                "start3": START3_FEATURE_NAMES,
                "start2": START2_FEATURE_NAMES,
                "stop_no_seam": STOP_NO_SEAM_FEATURE_NAMES,
                "drift_seam": DRIFT_SEAM_FEATURE_NAMES,
                "stop_full": STOP_FULL_FEATURE_NAMES,
            },
        },
        "folds": {s: {} for s in sessions},
    }

    # --- Step A: Fit 7-fold LOSO route_initializer heads ---
    expected_pick: dict[int, np.ndarray] = {}
    expected_oc: dict[int, np.ndarray] = {}
    for cap in CAPS:
        ic_picks = picks_ic_pm2 if cap >= 25 else picks_ic_all
        use_X = X3 if cap >= 25 else X2
        pick_ic = np.zeros(N, dtype=np.bool_)
        max_export_diff = 0.0
        for s in sessions:
            tr = sess != s
            te = sess == s
            c_spec = picks_cnn[cap][s]
            i_spec = ic_picks[cap][s]
            yc_tr = oc_arm[SC_IDX[(c_spec, cap)], tr, 0] == 0
            yi_tr = oc_arm[SC_IDX[(i_spec, cap)], tr, 0] == 0
            disc_tr = yc_tr != yi_tr

            tr_sessions = [s2 for s2 in sessions if s2 != s]
            in_logits = np.zeros(tr.sum(), dtype=np.float64)
            for s2 in tr_sessions:
                in_tr = (sess != s) & (sess != s2)
                in_va = sess == s2
                in_va_loc = np.where(sess[tr] == s2)[0]
                yc_it = oc_arm[SC_IDX[(c_spec, cap)], in_tr, 0] == 0
                yi_it = oc_arm[SC_IDX[(i_spec, cap)], in_tr, 0] == 0
                d_it = yc_it != yi_it
                clf_in = HistGradientBoostingClassifier(**ROUTE_HGB_KW)
                clf_in.fit(use_X[in_tr][d_it], yi_it[d_it].astype(int))
                in_logits[in_va_loc] = clf_in.decision_function(use_X[in_va])

            temp_a, _ = fit_positive_platt(in_logits[disc_tr], yi_tr[disc_tr].astype(int), fit_bias=False)

            clf = HistGradientBoostingClassifier(**ROUTE_HGB_KW)
            clf.fit(use_X[tr][disc_tr], yi_tr[disc_tr].astype(int))
            exp_hgb = _export_hgb(clf)
            raw_sk = clf.decision_function(use_X[te])
            raw_exp = _eval_hgb_batch(exp_hgb, use_X[te])
            max_export_diff = max(max_export_diff, float(np.abs(raw_sk - raw_exp).max()))
            pick_ic[te] = raw_exp >= 0.0

            bundle["folds"][s][str(cap)] = {
                "arm_cnn": c_spec,
                "arm_ideac": i_spec,
                "route": {
                    "regime": "standard_pm2" if cap >= 25 else "tight_p2",
                    "hgb": exp_hgb,
                    "temp_a": round(temp_a, 6),
                },
            }
        if max_export_diff > 1e-4:
            raise RuntimeError(f"Route export mismatch at cap {cap}: {max_export_diff}")
        expected_pick[cap] = pick_ic
        e_oc = np.zeros((N, 4), dtype=np.int16)
        for s in sessions:
            m = sess == s
            ci = SC_IDX[(picks_cnn[cap][s], cap)]
            ii = SC_IDX[(ic_picks[cap][s], cap)]
            e_oc[m] = np.where(pick_ic[m][:, None], oc_arm[ii, m], oc_arm[ci, m])
        expected_oc[cap] = e_oc
        print(f"[{time.time()-t0:5.1f}s] Fitted cap {cap:2d} route heads (export_diff={max_export_diff:.2e})", flush=True)

    # --- Step B: Execute ONE unified routed controller end-to-end across all 25,346 starts x 3 caps (B3!) ---
    print(f"[{time.time()-t0:5.1f}s] Executing ONE unified routed controller end-to-end across all 76,038 episodes ({min(workers,4)} workers)...", flush=True)
    tasks = [(vid, str(repo), json.dumps(bundle["folds"][sess_of[vid]])) for vid in VIDS]
    exec_oc: dict[int, np.ndarray] = {c: np.zeros((N, 5), dtype=np.int16) for c in CAPS}
    exec_route: dict[int, np.ndarray] = {c: np.zeros(N, dtype=np.int8) for c in CAPS}
    exec_proute: dict[int, np.ndarray] = {c: np.zeros(N, dtype=np.float32) for c in CAPS}
    exec_sf: dict[int, np.ndarray] = {c: np.zeros((N, 45), dtype=np.float32) for c in CAPS}

    with ProcessPoolExecutor(max_workers=min(workers, 4)) as pool:
        for vid, _sts, rbc in pool.map(_execute_unified_volume, tasks):
            vi = VIDS.index(vid)
            m = vid_idx == vi
            for cap in CAPS:
                exec_oc[cap][m] = rbc[cap]["oc"]
                exec_route[cap][m] = rbc[cap]["route"]
                exec_proute[cap][m] = rbc[cap]["p_route"]
                exec_sf[cap][m] = rbc[cap]["sf"]

    # Verify exact parity between end-to-end unified execution and per-arm simulation!
    parity_report: dict[str, Any] = {}
    for cap in CAPS:
        route_diffs = int((exec_route[cap].astype(bool) != expected_pick[cap]).sum())
        oc_diffs = int((exec_oc[cap][:, 0] != expected_oc[cap][:, 0]).sum())
        step_diffs = int((exec_oc[cap][:, 1] != expected_oc[cap][:, 1]).sum())
        l1_diffs = int((exec_oc[cap][:, 3] != expected_oc[cap][:, 3]).sum())
        parity_report[str(cap)] = {
            "route_diffs": route_diffs,
            "outcome_diffs": oc_diffs,
            "step_diffs": step_diffs,
            "final_l1_diffs": l1_diffs,
        }
        print(f"[{time.time()-t0:5.1f}s] Unified exec cap {cap:2d}: {int((exec_oc[cap][:,0]==0).sum()):5d}/{N} "
              f"({(exec_oc[cap][:,0]==0).mean():.4f}) | parity diffs route={route_diffs} oc={oc_diffs} steps={step_diffs} l1={l1_diffs}", flush=True)
        if route_diffs != 0 or oc_diffs != 0 or step_diffs != 0 or l1_diffs != 0:
            raise RuntimeError(f"Unified execution parity failed at cap {cap}: {parity_report[str(cap)]}")

    # Build routing summary (reporting exact FP16 bundle_ideac arm counts honestly for B4!)
    routing_summary: dict[str, Any] = {}
    for cap in CAPS:
        ic_picks = picks_ic_pm2 if cap >= 25 else picks_ic_all
        y_r = exec_oc[cap][:, 0] == 0
        fold_stats = []
        for s in sessions:
            m = sess == s
            c_spec = picks_cnn[cap][s]
            i_spec = ic_picks[cap][s]
            yc_te = oc_arm[SC_IDX[(c_spec, cap)], m, 0] == 0
            yi_te = oc_arm[SC_IDX[(i_spec, cap)], m, 0] == 0
            fold_stats.append({
                "session": s,
                "n": int(m.sum()),
                "arm_cnn": c_spec,
                "arm_ideac_fp16": i_spec,
                "frac_ideac": round(float(exec_route[cap][m].mean()), 4),
                "cnn_hits": int(yc_te.sum()),
                "cnn_exact": round(float(yc_te.mean()), 4),
                "ideac_fp16_hits": int(yi_te.sum()),
                "ideac_fp16_exact": round(float(yi_te.mean()), 4),
                "jev_hits": int(y_r[m].sum()),
                "jev_exact": round(float(y_r[m].mean()), 4),
                "temp_a": bundle["folds"][s][str(cap)]["route"]["temp_a"],
            })
        routing_summary[str(cap)] = {
            "exact": round(float(y_r.mean()), 4),
            "success": int(y_r.sum()),
            "n": N,
            "interior_exact": round(float(y_r[is_int].mean()), 4),
            "interior_success": int(y_r[is_int].sum()),
            "interior_n": int(is_int.sum()),
            "frac_ideac": round(float(exec_route[cap].mean()), 4),
            "ideac_arm_fp16_total_hits": sum(f["ideac_fp16_hits"] for f in fold_stats),
            "folds": fold_stats,
        }

    # --- Step C: Fit 7-fold LOSO drift_seam_alert, stop_no_seam, and stop_full on executed trajectories ---
    stop_preds: dict[int, dict[str, np.ndarray]] = {c: {} for c in CAPS}
    stop_summary: dict[str, Any] = {}

    for cap in CAPS:
        y_fail = (exec_oc[cap][:, 0] != 0).astype(int)
        y_far = (exec_oc[cap][:, 3] >= 2).astype(int)
        X_sf = exec_sf[cap]
        cap_rep: dict[str, Any] = {
            "n": N,
            "fails": int(y_fail.sum()),
            "fail_rate": round(float(y_fail.mean()), 4),
            "far_fails": int(y_far.sum()),
            "heads": {},
        }

        head_specs = [
            ("drift_seam", list(range(40, 45)), "lr", 0.125),
            ("stop_no_seam", list(range(40)), "blend", 0.14),
            ("stop_full", list(range(45)), "blend", 0.14),
        ]

        for hname, cols, kind, max_fr in head_specs:
            p_oof = np.zeros(N, dtype=np.float64)
            fl_oof = np.zeros(N, dtype=np.bool_)
            max_diff = 0.0

            for s in sessions:
                tr = sess != s
                te = sess == s
                tr_sessions = [s2 for s2 in sessions if s2 != s]

                inner_raw = np.zeros(tr.sum(), dtype=np.float64)
                for s2 in tr_sessions:
                    in_tr = (sess != s) & (sess != s2)
                    in_va = sess == s2
                    in_va_loc = np.where(sess[tr] == s2)[0]
                    sc_in = StandardScaler()
                    X_itr = sc_in.fit_transform(X_sf[in_tr][:, cols])
                    X_iva = sc_in.transform(X_sf[in_va][:, cols])
                    lr_in = _fit_logreg(X_itr, y_fail[in_tr])
                    r_lr = lr_in.decision_function(X_iva)
                    if kind == "lr":
                        inner_raw[in_va_loc] = r_lr
                    else:
                        gb_in = HistGradientBoostingClassifier(**STOP_HGB_KW)
                        gb_in.fit(X_sf[in_tr][:, cols], y_fail[in_tr])
                        inner_raw[in_va_loc] = 0.5 * r_lr + 0.5 * gb_in.decision_function(X_sf[in_va][:, cols])

                a_p, b_p = fit_positive_platt(inner_raw, y_fail[tr], fit_bias=True)
                inner_p = _sigmoid_vec(a_p * inner_raw + b_p)
                thr = choose_train_threshold_le15(inner_p, y_fail[tr], max_flag_rate=max_fr)

                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_sf[tr][:, cols])
                X_te_s = sc.transform(X_sf[te][:, cols])
                lr = _fit_logreg(X_tr_s, y_fail[tr])
                exp_lr = _export_linear(sc, lr)
                exp_lr_eval = dict(exp_lr, w_arr=np.asarray(exp_lr["w"], dtype=np.float64))
                r_lr_sk = lr.decision_function(X_te_s)
                r_lr_ex = _eval_linear_batch(exp_lr_eval, X_sf[te][:, cols])

                if kind == "lr":
                    r_sk, r_ex = r_lr_sk, r_lr_ex
                    exp_obj = {"lr": exp_lr, "platt_a": round(a_p, 6), "platt_b": round(b_p, 6), "threshold": round(thr, 6)}
                else:
                    gb = HistGradientBoostingClassifier(**STOP_HGB_KW)
                    gb.fit(X_sf[tr][:, cols], y_fail[tr])
                    exp_gb = _export_hgb(gb)
                    r_gb_sk = gb.decision_function(X_sf[te][:, cols])
                    r_gb_ex = _eval_hgb_batch(exp_gb, X_sf[te][:, cols])
                    r_sk = 0.5 * r_lr_sk + 0.5 * r_gb_sk
                    r_ex = 0.5 * r_lr_ex + 0.5 * r_gb_ex
                    exp_obj = {"lr": exp_lr, "hgb": exp_gb, "platt_a": round(a_p, 6), "platt_b": round(b_p, 6), "threshold": round(thr, 6)}

                p_sk = _sigmoid_vec(a_p * r_sk + b_p)
                p_ex = _sigmoid_vec(a_p * r_ex + b_p)
                max_diff = max(max_diff, float(np.abs(p_sk - p_ex).max()))
                p_oof[te] = p_ex
                fl_oof[te] = p_ex >= thr
                bundle["folds"][s][str(cap)][hname] = exp_obj

            if max_diff > 1e-3:
                raise RuntimeError(f"Stop head {hname}@{cap} export mismatch: {max_diff}")

            stop_preds[cap][f"p_{hname}"] = p_oof
            stop_preds[cap][f"f_{hname}"] = fl_oof
            auc = float(roc_auc_score(y_fail, p_oof))
            brier = float(brier_score_loss(y_fail, p_oof))
            ece = ece_score(y_fail, p_oof)
            prf = prf_metrics(y_fail, fl_oof)
            cap_rep["heads"][hname] = {
                "auroc": round(auc, 4),
                "brier": round(brier, 4),
                "ece": round(ece, 4),
                "export_max_abs_diff": float(max_diff),
                "fail_at_le15": prf,
            }
            print(f"  Cap {cap:2d} {hname:15s}: AUROC={auc:.4f} Brier={brier:.4f} ECE={ece:.4f} "
                  f"| flag={prf['flag_rate']:.3f} P={prf['precision']:.3f} R={prf['recall']:.3f} F1={prf['f1']:.3f}", flush=True)
        stop_summary[str(cap)] = cap_rep

    # --- Step D: Write compact <200 KB bundle & verify JevSystem1Head on ALL 76,038 episodes ---
    MODELS.mkdir(parents=True, exist_ok=True)
    raw_json = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    with gzip.open(DEFAULT_BUNDLE, "wb", compresslevel=9) as fh:
        fh.write(raw_json)
    bundle_bytes = DEFAULT_BUNDLE.stat().st_size
    bundle_kb = bundle_bytes / 1024.0
    print(f"\n[{time.time()-t0:5.1f}s] Wrote bundle {DEFAULT_BUNDLE} ({bundle_kb:.2f} KB compressed)", flush=True)
    if bundle_kb >= 200.0:
        raise RuntimeError(f"Bundle size {bundle_kb:.2f} KB exceeds 200 KB limit!")

    # Verify loaded JevSystem1Head matches batch predictions across all 7 folds x 3 caps
    max_rt_diff = 0.0
    for s in sessions:
        jh = JevSystem1Head.load(DEFAULT_BUNDLE, fold_key=s)
        idxs = np.where(sess == s)[0][:64]
        for cap in CAPS:
            for idx in idxs:
                sc_d = jh.stop_confidence(exec_sf[cap][idx], cap)
                ds_d = jh.drift_seam_alert(exec_sf[cap][idx, 40:45], cap)
                max_rt_diff = max(
                    max_rt_diff,
                    abs(sc_d.prob_fail - float(stop_preds[cap]["p_stop_full"][idx])),
                    abs(sc_d.prob_fail_no_seam - float(stop_preds[cap]["p_stop_no_seam"][idx])),
                    abs(ds_d.prob_seam_trap - float(stop_preds[cap]["p_drift_seam"][idx])),
                )
    if max_rt_diff > 1e-5:
        raise RuntimeError(f"Loaded JevSystem1Head parity failed: max_rt_diff={max_rt_diff}")
    print(f"[{time.time()-t0:5.1f}s] Loaded bundle runtime parity ok (max_diff={max_rt_diff:.2e})", flush=True)

    # --- Step E: Write compact per-episode table logs/jev_episodes.csv.gz (B2!) ---
    LOGS.mkdir(parents=True, exist_ok=True)
    ep_path = LOGS / "jev_episodes.csv.gz"
    ep_header = [
        "cap", "vol", "sz", "sx", "sy", "route", "p_route",
        "oc", "steps", "path_l1", "final_l1",
        "p_full", "p_ns", "p_seam", "f_full", "f_ns", "f_seam",
        "max_sh", "unver", "mod_l1",
    ]
    with gzip.open(ep_path, "wt", encoding="utf-8", compresslevel=9) as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(ep_header)
        for cap in CAPS:
            oc_c = exec_oc[cap]
            rt_c = exec_route[cap]
            pr_c = exec_proute[cap]
            sf_c = exec_sf[cap]
            pf_c = stop_preds[cap]["p_stop_full"]
            pn_c = stop_preds[cap]["p_stop_no_seam"]
            ps_c = stop_preds[cap]["p_drift_seam"]
            ff_c = stop_preds[cap]["f_stop_full"]
            fn_c = stop_preds[cap]["f_stop_no_seam"]
            fs_c = stop_preds[cap]["f_drift_seam"]
            for i in range(N):
                st = starts_all[i]
                w.writerow([
                    cap, int(vid_idx[i]) + 1, int(st[0]), int(st[1]), int(st[2]),
                    int(rt_c[i]), f"{pr_c[i]:.4f}",
                    int(oc_c[i, 0]), int(oc_c[i, 1]), int(oc_c[i, 2]), int(oc_c[i, 3]),
                    f"{pf_c[i]:.4f}", f"{pn_c[i]:.4f}", f"{ps_c[i]:.4f}",
                    int(ff_c[i]), int(fn_c[i]), int(fs_c[i]),
                    f"{sf_c[i, 40]:.2f}", int(round(float(sf_c[i, 0]))), int(round(float(sf_c[i, 32]))),
                ])
    ep_kb = ep_path.stat().st_size / 1024.0
    print(f"[{time.time()-t0:5.1f}s] Wrote {ep_path} ({ep_kb:.1f} KB compressed; 76,038 episodes)", flush=True)

    # --- Step F: Write per-volume, strata, latency & summary JSON logs ---
    rows_all, rows_strata = [], []
    method_name = "jev:system1:unified"
    for cap in CAPS:
        arr = exec_oc[cap]
        for vi, vid in enumerate(VIDS):
            m = vid_idx == vi
            rows_all.append([method_name, cap, vid] + _counts_row(arr[m]))
            for sub, strat, mask in (
                ("all", "interior", m & is_int),
                ("seed0", "all", m & is_s0),
                ("seed0", "interior", m & is_s0 & is_int),
            ):
                rows_strata.append([method_name, cap, vid, sub, strat] + _counts_row(arr[mask]))

    def _write_gz(path: Path, header: list[str], rows: list[list]) -> None:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
            fh.write(buf.getvalue())

    pv_path = LOGS / "pervolume_jev_system1.csv.gz"
    pvs_path = LOGS / "pervolume_jev_system1_strata.csv.gz"
    _write_gz(pv_path, ["method", "cap", "volume"] + COUNT_COLS, rows_all)
    _write_gz(pvs_path, ["method", "cap", "volume", "subset", "stratum"] + COUNT_COLS, rows_strata)

    lat_stats = bench_latency(DEFAULT_BUNDLE, iters=10000)
    checksums = {
        "models/jev_system1_loso.json.gz": _sha256_file(DEFAULT_BUNDLE),
        "logs/jev_episodes.csv.gz": _sha256_file(ep_path),
        "logs/pervolume_jev_system1.csv.gz": _sha256_file(pv_path),
        "logs/pervolume_jev_system1_strata.csv.gz": _sha256_file(pvs_path),
    }

    results_doc = {
        "meta": bundle["meta"],
        "bundle_path": "models/jev_system1_loso.json.gz",
        "bundle_bytes": bundle_bytes,
        "bundle_kb": round(bundle_kb, 2),
        "episodes_log_kb": round(ep_kb, 2),
        "sha256": checksums,
        "unified_execution_parity": parity_report,
        "cpu_latency_head_only": lat_stats,
        "routing": routing_summary,
        "stop_confidence": stop_summary,
        "notes": {
            "scope_of_claim": "Matches the better static controller at every cap with one unified routing mechanism; fixes ee85bc8 cap-25 dip without claiming statistically significant gains over per-cap static oracles.",
            "ideac_weights_b4": "Executed with the committed FP16 ONNX bundle (bundle_ideac/, matching ideac_stopflag.py), which differs from the earlier float32 GPU logs/pervolume_ideac.csv.gz by 1-12 episodes in 8/21 fold x cap cells (-11 net at cap 15); both FP32 reference and same-weights FP16 arm counts are reported and any +5 cap-15 margin claim is dropped.",
            "drift_seam_caveat": "Carries RESULTS.md §14-15 caveat: acquired-neighbour phase correlation indirectly reads specimen drift across shell-ordered recording boundaries and may not exist on live-ordered acquisitions; stop_no_seam (40 features, zero phase correlation) is always reported alongside stop_full.",
            "latency_scope": "cpu_latency_head_only times the System-1 decision head forward pass alone (tree + linear + calibration), excluding upstream CNN/Idea C ONNX encoders and OpenCV phase-correlation feature extraction (~300-400 ms on 1 CPU thread, most of which the underlying arms already pay for).",
            "stacking_caveat": "Base CNN/Idea C networks are out-of-fold stacked across sessions, and stop-head training trajectories come from outer-fold routed episodes; no held-out labels enter any fit.",
        },
    }
    (LOGS / "jev_system1_results.json").write_text(json.dumps(results_doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[{time.time()-t0:5.1f}s] Done! SHA-256 checksums:\n{json.dumps(checksums, indent=1)}", flush=True)


def bench_latency(bundle_path: Path = DEFAULT_BUNDLE, iters: int = 10000) -> dict[str, float]:
    """Measure single-episode CPU latency of the System-1 decision head ALONE (1 CPU thread)."""
    jh = JevSystem1Head.load(bundle_path, fold_key="2026-10-08")
    rng = np.random.default_rng(0)
    xs3 = rng.normal(size=(256, 55)).astype(np.float32)
    xs2 = rng.normal(size=(256, 31)).astype(np.float32)
    xst = rng.normal(size=(256, 45)).astype(np.float32)

    for i in range(200):
        jh.decide_episode(xs3[i & 255], xst[i & 255], 22)

    times_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        idx = i & 255
        t_a = time.perf_counter()
        if i % 3 == 0:
            jh.decide_episode(xs2[idx], xst[idx], 13)
        else:
            jh.decide_episode(xs3[idx], xst[idx], 22 if (i % 3 == 1) else 47)
        times_ms[i] = (time.perf_counter() - t_a) * 1000.0

    return {
        "scope": "System-1 decision head alone (excludes upstream ONNX encoding & phase correlation)",
        "iters": iters,
        "mean_ms": round(float(times_ms.mean()), 4),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 4),
        "max_ms": round(float(times_ms.max()), 4),
    }


# --------------------------------------------------------------------------- #
# 9. End-to-End Live SEMSimulator Verification (Raw Micrographs to Stop! B3)
# --------------------------------------------------------------------------- #

def live_check(repo: Path, bundle_path: Path = DEFAULT_BUNDLE, n_per_vol: int = 8) -> dict[str, Any]:
    """Run ONE unified routed controller end-to-end on real SEMSimulator raw uint8 micrographs
    (exact -2z before +2z at caps 50 & 25, +2z first at cap 15) all the way to sim.stop()
    including drift_seam_alert & stop_confidence, and compare against FastSim parity."""
    import onnxruntime as ort

    sys.path.insert(0, str(_THIS_DIR))
    sys.path.insert(0, str(repo))
    import cnn_jump as cj
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs
    import ideac_stopflag as isf
    import seam_cache as sc
    from sem_fastgym import SEMSimulator
    from sem_fastgym.benchmark import _sample_starts

    man = fs.load_manifest(repo / "data" / "sem_fastgym_v1")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1

    with gzip.open(bundle_path, "rt", encoding="utf-8") as fh:
        bundle = json.load(fh)

    test_vols = ("vol_01", "vol_14", "vol_16", "vol_25")
    starts_pool = [(z, x, y) for z in (-2, -1, 0, 1, 2) for x in (-2, 0, 2) for y in (-2, 0, 2)]
    chosen = _sample_starts(starts_pool, min(n_per_vol, len(starts_pool)), np.random.default_rng(7))
    top = (388 - 320) // 2

    checked = 0
    outcome_matches = 0
    route_matches = 0
    stop_prob_diffs: list[float] = []
    samples = []
    t0 = time.time()

    # Load FastSim reference rows from logs/jev_episodes.csv.gz for direct parity check
    ep_ref: dict[tuple[int, int, int, int, int], tuple[int, int, int, float]] = {}
    ep_path = LOGS / "jev_episodes.csv.gz"
    if ep_path.is_file():
        with gzip.open(ep_path, "rt", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                ep_ref[(int(r["cap"]), int(r["vol"]), int(r["sz"]), int(r["sx"]), int(r["sy"]))] = (
                    int(r["route"]), int(r["oc"]), int(r["steps"]), float(r["p_full"])
                )

    for vid in test_vols:
        vi_num = int(vid.split("_")[1])
        sess = man[vid]["acquired_date"]
        jh = JevSystem1Head(bundle, fold_key=sess)
        cnn_ort = ort.InferenceSession(str(_THIS_DIR / "bundle" / f"cnn_pm2_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
        enc_ort = ort.InferenceSession(str(_THIS_DIR / "bundle_ideac" / f"idea_c_enc_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
        head_np = eg.NumpyPairHead(repo / "w4" / "ideac" / f"pair_head_{sess}.npz")

        enc_memo: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

        def _encode_live(img_u8: np.ndarray):
            key = img_u8.tobytes()
            got = enc_memo.get(key)
            if got is not None:
                return got
            crop = img_u8[top:top + 320, top:top + 320].astype(np.float32)[None, None]
            st = isf._stats(crop)[0]
            mu = crop.mean(axis=(2, 3), keepdims=True)
            sd = crop.std(axis=(2, 3), keepdims=True)
            x0 = ((crop - mu) / (sd + 1.0)).astype(np.float32)
            embs = np.empty((4, 128), dtype=np.float32)
            for k in range(4):
                xk = np.ascontiguousarray(np.rot90(x0, k, axes=(2, 3))) if k else x0
                embs[k] = enc_ort.run(None, {"frame": xk})[0][0]
            enc_memo[key] = (embs, st)
            return embs, st

        def _cnn_live(frames, _sim):
            x_cnn = cj.preprocess(frames)[None]
            return cnn_ort.run(None, {"x": x_cnn})[0][0]

        def _pair_eval_live(pa, ima, pb, imb):
            ea, sa = _encode_live(ima)
            eb, sb = _encode_live(imb)
            dp = np.array([[float(pb[0] - pa[0]), float(pb[1] - pa[1]), float(pb[2] - pa[2])]], dtype=np.float32)
            mu_m, var_m = head_np.predict_pairs_sym8(ea[None], eb[None], sa[None], sb[None], dp)
            return mu_m[0].astype(np.float64), var_m[0].astype(np.float64)

        def _shift_live(ima, imb):
            sh, rs, _dx, _dy, ok = sc.shift_px(ima, imb)
            return sh, rs, ok

        for cap in CAPS:
            arm_cnn = bundle["folds"][sess][str(cap)]["arm_cnn"]
            arm_ic = bundle["folds"][sess][str(cap)]["arm_ideac"]
            sim = SEMSimulator(repo / "data" / "sem_fastgym_v1", volume_ids=[vid], max_steps=cap, open_world_margin=2)
            for st in chosen:
                sim.reset(volume_id=vid, start=st)
                ep = run_unified_jev_episode(
                    sim,
                    jev_head=jh,
                    arm_cnn_spec=arm_cnn,
                    arm_ideac_spec=arm_ic,
                    cap=cap,
                    cnn_predict_fn=_cnn_live,
                    encode_fn=_encode_live,
                    pair_head=head_np,
                    pair_eval_fn=_pair_eval_live,
                    pair_shift_fn=_shift_live,
                    compute_stop_heads=True,
                )
                dec: System1Decision = ep["decision"]
                assert dec is not None
                assert dec.route.choice in ("idea_c_pair", "bounded_cnn_jump")
                assert 0.0 <= dec.route.prob_idea_c <= 1.0
                assert dec.stop_confidence.label in ("high_confidence_stop", "uncertain_stop")
                assert 0.0 <= dec.stop_confidence.prob_fail <= 1.0
                assert 0.0 <= dec.stop_confidence.prob_fail_no_seam <= 1.0
                checked += 1

                ref = ep_ref.get((cap, vi_num, st[0], st[1], st[2]))
                if ref is not None:
                    r_rt, r_oc, _r_st, r_pf = ref
                    live_rt = 1 if dec.route.choice == "idea_c_pair" else 0
                    live_oc = OUT_MAP[ep["outcome"]]
                    if live_rt == r_rt:
                        route_matches += 1
                    if live_oc == r_oc:
                        outcome_matches += 1
                    stop_prob_diffs.append(abs(dec.stop_confidence.prob_fail - r_pf))
                if len(samples) < 4:
                    samples.append({
                        "vid": vid, "cap": cap, "start": list(st),
                        "outcome": ep["outcome"], "steps": ep["steps"],
                        "decision": dec.to_dict(),
                    })

    rep = {
        "live_episodes_checked": checked,
        "volumes": list(test_vols),
        "wall_sec": round(time.time() - t0, 1),
        "route_parity_vs_fastsim": f"{route_matches}/{checked}",
        "outcome_parity_vs_fastsim": f"{outcome_matches}/{checked}",
        "median_abs_stop_prob_diff_vs_fastsim": round(float(np.median(stop_prob_diffs)), 5) if stop_prob_diffs else None,
        "all_end_to_end_invariants_ok": checked == len(test_vols) * len(CAPS) * len(chosen),
        "sample": samples[:2],
    }
    print(json.dumps(rep, indent=1))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bc = sub.add_parser("build-cache", help="Build per-volume observable feature & arm-outcome cache")
    p_bc.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    p_bc.add_argument("--out", type=Path, required=True)
    p_bc.add_argument("--workers", type=int, default=4)
    p_bc.add_argument("--only", type=str, default="")

    p_te = sub.add_parser("train-eval", help="Strict 7-fold LOSO train, end-to-end unified execution & export")
    p_te.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    p_te.add_argument("--cache", type=Path, required=True)
    p_te.add_argument("--workers", type=int, default=4)

    p_bl = sub.add_parser("bench-latency", help="Benchmark System-1 decision head CPU latency (head alone)")
    p_bl.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p_bl.add_argument("--iters", type=int, default=10000)

    p_lc = sub.add_parser("live-check", help="End-to-end live SEMSimulator check (raw micrographs to stop)")
    p_lc.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    p_lc.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    p_lc.add_argument("--n-per-vol", type=int, default=8)

    a = ap.parse_args(argv)
    if a.cmd == "build-cache":
        build_cache(a.repo, a.out, min(a.workers, 4), a.only)
    elif a.cmd == "train-eval":
        train_and_eval(a.repo, a.cache, min(a.workers, 4))
    elif a.cmd == "bench-latency":
        print(json.dumps(bench_latency(a.bundle, a.iters), indent=1))
    elif a.cmd == "live-check":
        live_check(a.repo, a.bundle, a.n_per_vol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
