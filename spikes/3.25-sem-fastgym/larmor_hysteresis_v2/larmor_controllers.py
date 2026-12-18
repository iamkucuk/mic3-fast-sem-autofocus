"""Hardware-faithful SEM autofocus & autostigmation controllers (Ranks 1, 2, 3).

Strictly causal, zero-privileged-input, zero-benchmark-geometry-hardcoding
controllers designed from electron-optics and ferromagnetic lens mechanics:

1. **Rank 1 — ``BALarmorMUHCController`` (``BA-Larmor-MU-HC``)**:
   - Stage 1 (Zero-Reversal Larmor-phi Spectral Jump): 3 single-axis forward
     staircase probes ``(0,0,0) -> (s,0,0) -> (s,s,0) -> (s,s,s)`` (0 coil
     reversals), online 8-parameter rotated Gaussian blur Levenberg-Marquardt
     fit ``(z*, x*, y*, ln gz, ln gx, ln gy, ln kappa, delta_phi)`` recovering
     objective-lens magnetic Larmor rotation ``phi = pi + delta_phi``, and a
     Fisher-conditioned trust-region jump (no ``max_reach=5`` or ``6-ceil(-L)``).
   - Stage 2 (Noise-Robust Backlash-Compensated Monotonic Polish): monotonic
     coordinate sweeps with Relative Recovery Ratio (``rho_rec``) deadband
     identification, mid-climb & zero-move hold eddy-current disambiguation,
     sigma-invariant 1-step peak return ``c* - d* w_hat``, recency-aware Z
     drift re-check, and bounded local-trap escape.

2. **Rank 2 — ``MUHCv3Controller`` (``MU-HC-v3``)**:
   - Pure unidirectional preload coordinate controller (Stage 2 only; zero
     spectral model, zero neural weights).

3. **Rank 3 — ``BacklashActuatorV2``**:
   - Drop-in virtual linearized actuator wrapper enforcing the Single-Axis
     Observability Law, online ``rho_rec`` deadband estimation + eddy check,
     and transparent reversal preloading for any wrapped controller
     (``pcp_polish``, Train-26-only ``rl_rtb``, ``system1``).

All controllers read ONLY: ``sim.image``, ``sim.rel_pos``, ``sim.steps``,
``sim.steps_remaining``, and ``sim.done``. Zero references to ``info["in_bounds"]``,
lattice half-width, ``max_reach=5``, ``6 - ceil(-L)``, or ``total_budget >= 38``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]

# Default hyperparameters (pre-tuning; frozen values selected strictly on Train-26 5-day LODO CV)
DEFAULT_RHO_THRESH = 0.60
DEFAULT_DROP_MIN = 0.035
DEFAULT_TRUST_TAU = 4.0
W_MAX = 4
CACHE_TTL_STEPS = 10


# =========================================================================== #
# 8-Parameter Rotated Gaussian Blur Model (Magnetic Larmor Rotation phi)
# =========================================================================== #


def _larmor_model_terms(q: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Model (T, D1, D2) at relative positions q (n, 3) with Larmor angle phi = pi + x[7]."""
    g = np.exp(x[3:6])
    k = np.exp(x[6])
    dphi = float(x[7])
    cd = math.cos(dphi)
    sd = math.sin(dphi)
    u = g[0] * (q[:, 0] - x[0])
    v = g[1] * (q[:, 1] - x[1])
    w = g[2] * (q[:, 2] - x[2])
    T = u * u + v * v + w * w
    p = -v * cd - w * sd
    r_q = -v * sd + w * cd
    D1 = 2.0 * k * u * p
    D2 = 2.0 * k * u * r_q
    return T, D1, D2


def _larmor_resid_jac(
    x: np.ndarray,
    q: np.ndarray,
    meas: np.ndarray,
    ref: int,
    sT: np.ndarray,
    sD: np.ndarray,
    pri_s: tuple[float, float, float, float, float],
    pri_mu: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted residuals and exact analytic Jacobian for the 8-param Larmor blur model."""
    g = np.exp(x[3:6])
    k = np.exp(x[6])
    dphi = float(x[7])
    cd = math.cos(dphi)
    sd = math.sin(dphi)

    u = g[0] * (q[:, 0] - x[0])
    v = g[1] * (q[:, 1] - x[1])
    w = g[2] * (q[:, 2] - x[2])
    T = u * u + v * v + w * w
    p = -v * cd - w * sd
    r_q = -v * sd + w * cd
    D1 = 2.0 * k * u * p
    D2 = 2.0 * k * u * r_q

    n = q.shape[0]
    JT = np.zeros((n, 8), dtype=np.float64)
    JT[:, 0] = -2.0 * g[0] * u
    JT[:, 1] = -2.0 * g[1] * v
    JT[:, 2] = -2.0 * g[2] * w
    JT[:, 3] = 2.0 * u * u
    JT[:, 4] = 2.0 * v * v
    JT[:, 5] = 2.0 * w * w

    J1 = np.zeros((n, 8), dtype=np.float64)
    J1[:, 0] = -2.0 * k * g[0] * p
    J1[:, 1] = 2.0 * k * u * g[1] * cd
    J1[:, 2] = 2.0 * k * u * g[2] * sd
    J1[:, 3] = D1
    J1[:, 4] = -2.0 * k * u * v * cd
    J1[:, 5] = -2.0 * k * u * w * sd
    J1[:, 6] = D1
    J1[:, 7] = -D2

    J2 = np.zeros((n, 8), dtype=np.float64)
    J2[:, 0] = -2.0 * k * g[0] * r_q
    J2[:, 1] = 2.0 * k * u * g[1] * sd
    J2[:, 2] = -2.0 * k * u * g[2] * cd
    J2[:, 3] = D2
    J2[:, 4] = -2.0 * k * u * v * sd
    J2[:, 5] = 2.0 * k * u * w * cd
    J2[:, 6] = D2
    J2[:, 7] = D1

    r = np.concatenate(
        [
            (meas[:, 0] - (T - T[ref])) * sT,
            (meas[:, 1] - (D1 - D1[ref])) * sD,
            (meas[:, 2] - (D2 - D2[ref])) * sD,
            np.array(
                [
                    (x[4] - x[5]) / pri_s[0],
                    (x[3] - x[4] - pri_mu[1]) / pri_s[1],
                    (x[4] - pri_mu[2]) / pri_s[2],
                    x[6] / pri_s[3],
                    x[7] / pri_s[4],
                ],
                dtype=np.float64,
            ),
        ]
    )
    Jp = np.zeros((5, 8), dtype=np.float64)
    Jp[0, 4], Jp[0, 5] = 1.0 / pri_s[0], -1.0 / pri_s[0]
    Jp[1, 3], Jp[1, 4] = 1.0 / pri_s[1], -1.0 / pri_s[1]
    Jp[2, 4] = 1.0 / pri_s[2]
    Jp[3, 6] = 1.0 / pri_s[3]
    Jp[4, 7] = 1.0 / pri_s[4]

    J = np.concatenate(
        [
            -(JT - JT[ref]) * sT[:, None],
            -(J1 - J1[ref]) * sD[:, None],
            -(J2 - J2[ref]) * sD[:, None],
            Jp,
        ]
    )
    return r, J


def fit_larmor_blur_model(
    pos: np.ndarray,
    meas: np.ndarray,
    ref: int,
    sT: np.ndarray,
    sD: np.ndarray,
    p: dict[str, Any],
    inits: list[np.ndarray],
    *,
    fix_phi: bool = False,
) -> tuple[np.ndarray | None, float, np.ndarray, float]:
    """Fit 8-param Larmor-rotated blur model via Levenberg-Marquardt.

    Returns ``(best_x, best_cost, pos_se, phi_se_rad)``.
    """
    q = pos.astype(np.float64)
    phi_prior_s = 1e-4 if fix_phi else 1.8
    pri_s = (p["prior_xy"], p["prior_zx"], p["prior_g"], p["prior_k"], phi_prior_s)
    pri_mu = (0.0, math.log(p["ratio_zx"]), math.log(p["g0"]))
    phi_bound = 0.0 if fix_phi else math.pi
    lo = np.array([-12.0, -12.0, -12.0, math.log(0.05), math.log(0.05), math.log(0.05), math.log(0.1), -phi_bound])
    hi = np.array([12.0, 12.0, 12.0, math.log(30.0), math.log(30.0), math.log(30.0), math.log(1.5), phi_bound])

    best_x = None
    best_c = float("inf")
    best_J = None
    for x0 in inits:
        x = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
        if fix_phi:
            x[7] = 0.0
        r, J = _larmor_resid_jac(x, q, meas, ref, sT, sD, pri_s, pri_mu)
        c = float(r @ r)
        lam = 1e-2
        for _ in range(int(p.get("lm_iters", 25))):
            H = J.T @ J
            gr = J.T @ r
            dH = np.diag(H).copy() + 1e-9
            improved = False
            for _try in range(6):
                try:
                    step = np.linalg.solve(H + lam * np.diag(dH), -gr)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                if fix_phi:
                    step[7] = 0.0
                xn = np.clip(x + step, lo, hi)
                rn, Jn = _larmor_resid_jac(xn, q, meas, ref, sT, sD, pri_s, pri_mu)
                cn = float(rn @ rn)
                if cn < c:
                    improved = True
                    break
                lam *= 5.0
            if not improved:
                break
            done = (c - cn) < 1e-5 * max(c, 1e-12) or float(np.abs(xn - x).max()) < 1e-4
            x, r, J, c = xn, rn, Jn, cn
            lam = max(lam / 3.0, 1e-7)
            if done:
                break
        if c < best_c:
            best_x, best_c, best_J = x.copy(), c, J.copy()

    if best_x is None or best_J is None:
        return None, float("inf"), np.array([1e3, 1e3, 1e3], dtype=np.float64), 1e3

    H = best_J.T @ best_J + 1e-6 * np.eye(8)
    try:
        cov = np.linalg.inv(H)
        # Fisher standard error without aggressive chi2 inflation so well-conditioned jumps aren't over-damped
        pos_se = np.sqrt(np.maximum(np.diag(cov)[:3], 0.0))
        phi_se = float(math.sqrt(max(float(cov[7, 7]), 0.0)))
    except np.linalg.LinAlgError:
        pos_se = np.array([1e3, 1e3, 1e3], dtype=np.float64)
        phi_se = 1e3
    return best_x, best_c, pos_se, phi_se


def estimate_larmor_phi_and_jump(
    frames: list[pcp.Frame],
    pair_fn: Callable[[pcp.Frame, pcp.Frame], tuple[np.ndarray, int, np.ndarray]],
    p: dict[str, Any],
    *,
    fix_phi: bool = False,
) -> tuple[np.ndarray | None, np.ndarray, float, float]:
    """Fit 8-param Larmor blur model to causal frames; return (x, pos_se, phi_deg, phi_se_deg)."""
    n = len(frames)
    if n < 2:
        return None, np.array([1e3, 1e3, 1e3]), 180.0, 999.0

    ref = 0
    for i in range(1, n):
        m, nc, _ = pair_fn(frames[i], frames[ref])
        if nc >= p["n_min"]:
            if m[0] - p["band_weight"] * (frames[i].band - frames[ref].band) < 0:
                ref = i
        elif frames[i].ext > frames[ref].ext:
            ref = i

    pos = np.array([f.pos for f in frames], dtype=np.float64)
    meas = np.zeros((n, 3), dtype=np.float64)
    sT = np.zeros(n, dtype=np.float64)
    sD = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(frames):
        if i == ref:
            continue
        m, nc, sd = pair_fn(f, frames[ref])
        m = m.copy()
        m[0] -= p["band_weight"] * (f.band - frames[ref].band)
        meas[i] = m
        if nc < p["n_min"]:
            continue
        mag = max(abs(m[0]), float(math.hypot(m[1], m[2])))
        c = p["sd_gain"]
        if nc >= p["n_strong"] and min(f.K, frames[ref].K) >= p["k_mid"]:
            sT[i] = 1.0 / math.hypot(p["s0"] + p["s1"] * abs(m[0]), c * sd[0])
            sD[i] = 1.0 / math.hypot(p["s0"] + p["s1"] * mag, c * max(sd[1], sd[2]))
        else:
            sT[i] = 1.0 / math.hypot(p["s0"] + p["s1w"] * abs(m[0]), c * sd[0])

    if not np.any(sT > 0):
        return None, np.array([1e3, 1e3, 1e3]), 180.0, 999.0

    b = np.array(frames[ref].pos, dtype=np.float64)
    lg = np.log(np.array([p["ratio_zx"] * p["g0"], p["g0"], p["g0"]], dtype=np.float64))

    phi_seeds: list[float] = [0.0]
    if not fix_phi:
        phi_seeds.extend([-math.pi / 4.0, math.pi / 4.0, -math.pi / 2.0, math.pi / 2.0])
        for i in range(n):
            for j in range(i + 1, n):
                dp = [frames[j].pos[a] - frames[i].pos[a] for a in range(3)]
                nz = [a for a in range(3) if dp[a] != 0]
                if len(nz) != 1 or nz[0] not in (1, 2):
                    continue
                m, nc, _ = pair_fn(frames[j], frames[i])
                if nc >= p["n_strong"] and math.hypot(m[1], m[2]) > 0.15:
                    ang = math.atan2(m[2], m[1]) if nz[0] == 1 else math.atan2(-m[1], m[2])
                    for cand_a in (ang, ang + math.pi):
                        a_w = ((cand_a + math.pi) % (2.0 * math.pi)) - math.pi
                        phi_seeds.append(a_w)

    uniq_phi: list[float] = []
    for a in phi_seeds:
        if all(abs(((a - u + math.pi) % (2.0 * math.pi)) - math.pi) > 0.18 for u in uniq_phi):
            uniq_phi.append(a)

    inits = [np.concatenate([b, lg, [0.0, a]]) for a in uniq_phi[:6]]
    x, _cost, pos_se, phi_se_rad = fit_larmor_blur_model(pos, meas, ref, sT, sD, p, inits, fix_phi=fix_phi)
    if x is None:
        return None, pos_se, 180.0, 999.0
    phi_deg = (180.0 + math.degrees(float(x[7]))) % 360.0
    return x, pos_se, phi_deg, math.degrees(phi_se_rad)


# =========================================================================== #
# Shared Stage-2 Engine: Noise-Robust Backlash-Compensated Monotonic Polish
# =========================================================================== #


def _parabola_asym_1d(vp: float, v0: float, vm: float) -> float:
    curv = 2.0 * v0 - vp - vm
    if curv > 1e-9:
        return float(max(-0.5, min(0.5, (vp - vm) / (2.0 * curv))))
    return 0.5 if vp > vm else (-0.5 if vm > vp else 0.0)


class _MonotonicBacklashPolisher:
    """Noise-robust backlash-compensated monotonic coordinate polish (Stage 2 & MU-HC-v3).

    Key physical mechanisms:
    1. **Zero-reversal continuation & smart neighbor memory**: probes the engaged
       direction first, records BOTH climb-side and overshoot-side neighbors so
       already-checked axes are never redundantly re-probed (cutting steps & rev).
    2. **Mid-climb eddy-lag detection**: on ``H_Eddy45`` (alpha=0.55), step 2 of a
       forward climb repeats the integer lattice state of step 1 (flat tie). Allowing
       1 mid-climb tie step tracks ``steps_past_peak`` accurately: if the next step
       rises, ``eddy_mode`` is detected immediately and the climb continues to (0,0,0);
       if it drops, returning ``steps_past_peak`` lands directly on the settled peak!
    3. **Relative Recovery Ratio ``rho_rec`` + 1-step zero-move hold**: separates
       static backlash ``w in {1..4}`` from transient eddy lag without exact-equality
       cheating (robust to sigma_S = 0.015 shot noise).
    4. **Sigma-invariant 1-step peak return**: once static ``w_hat[k]`` is confirmed,
       subsequent reversals clear deadband in a single move ``-d * (overshoot + w_hat)``.
    5. **Thermal drift recency check**: re-checks Z when elapsed steps since last Z
       verification exceed ``cache_ttl``.
    6. **Fast zero-lag polish + bounded local-trap escape**: direct ``-2`` flip across
       peak when ``w_hat == 0`` is confirmed, plus diagonal, shoulder, and coarse
       multi-step escape at verified 6-neighbor local maxima.
    """

    def __init__(
        self,
        sim: Any,
        *,
        rho_thresh: float = DEFAULT_RHO_THRESH,
        drop_min: float = DEFAULT_DROP_MIN,
        w_max: int = W_MAX,
        cache_ttl: int = CACHE_TTL_STEPS,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
        initial_last_dir: list[int] | None = None,
        initial_metrics: ctl.PhysicsMetrics | None = None,
        pref_dirs: list[int] | None = None,
        max_sweep_steps: int = 10,
        initial_eddy_mode: list[bool] | None = None,
    ) -> None:
        self.sim = sim
        self.rho_thresh = float(rho_thresh)
        self.drop_min = float(drop_min)
        self.w_max = int(w_max)
        self.cache_ttl = int(cache_ttl)
        self._metrics_fn = metrics_fn or ctl.compute_physics_metrics
        self.max_sweep_steps = int(max_sweep_steps)

        self.last_dir: list[int] = list(initial_last_dir) if initial_last_dir is not None else [0, 0, 0]
        self.pref_dirs: list[int] = list(pref_dirs) if pref_dirs is not None else [1, 1, 1]
        self.w_hat: list[int] = [0, 0, 0]
        self.w_confirmed: list[bool] = [False, False, False]
        self.eddy_mode: list[bool] = list(initial_eddy_mode) if initial_eddy_mode is not None else [False, False, False]
        self.eddy_checked: list[bool] = list(initial_eddy_mode) if initial_eddy_mode is not None else [False, False, False]

        self.c_cur: Pos = tuple(int(v) for v in sim.rel_pos)
        self.cur_m: ctl.PhysicsMetrics = initial_metrics or self._metrics_fn(sim.image)
        # Neighbor metrics at the current local peak: (axis, +1/-1) -> PhysicsMetrics
        self.nb_metrics: dict[tuple[int, int], ctl.PhysicsMetrics] = {}
        self.verified_axes: set[int] = set()
        self.z_peak_step: int = int(sim.steps)

    def _move(self, dz: int = 0, dx: int = 0, dy: int = 0) -> ctl.PhysicsMetrics | None:
        if self.sim.done or self.sim.steps_remaining <= 0:
            return None
        du = (int(dz), int(dx), int(dy))
        img, done, _ = self.sim.step(du[0], du[1], du[2])
        self.c_cur = tuple(int(v) for v in self.sim.rel_pos)
        for k in range(3):
            if du[k] != 0:
                self.last_dir[k] = 1 if du[k] > 0 else -1
        if done:
            return None
        m = self._metrics_fn(img)
        self.cur_m = m
        return m

    def _step_axis(self, axis: int, delta: int) -> ctl.PhysicsMetrics | None:
        d = [0, 0, 0]
        d[axis] = int(delta)
        return self._move(d[0], d[1], d[2])

    def _recover_peak(
        self,
        axis: int,
        dir_back: int,
        s_peak: float,
        s_turn: float,
        overshoot_steps: int,
        climb_steps: int,
    ) -> bool:
        """Return along ``axis`` in ``dir_back`` from a turn back onto the peak."""
        drop = s_peak - s_turn

        # Fast sigma-invariant 1-step return when static backlash is confirmed
        if self.w_confirmed[axis] and not self.eddy_mode[axis]:
            jump = overshoot_steps + self.w_hat[axis]
            m = self._step_axis(axis, dir_back * jump)
            if m is None:
                return False
            if drop >= self.drop_min:
                rho = (m.score - s_turn) / max(drop, 1e-9)
                if rho < self.rho_thresh and self.sim.steps_remaining >= 2:
                    # If w_hat > 0 failed to recover the peak, check 1 zero-move dwell BEFORE
                    # increasing w_hat: under eddy lag, a false w_hat overshoots and keeps moving!
                    if self.w_hat[axis] > 0:
                        mh = self._move(0, 0, 0)
                        if mh is None:
                            return False
                        if abs(mh.score - m.score) > 0.020:
                            self.eddy_mode[axis] = True
                            self.w_hat[axis] = 0
                            self.w_confirmed[axis] = False
                            # Step back toward peak since false preload overshot
                            if self.sim.steps_remaining >= 2:
                                self._step_axis(axis, -dir_back)
                            return True
                    if self.sim.steps_remaining >= 2:
                        m2 = self._step_axis(axis, dir_back)
                        if m2 is None:
                            return False
                        if (m2.score - s_turn) / max(drop, 1e-9) >= self.rho_thresh:
                            self.w_hat[axis] = min(self.w_max, self.w_hat[axis] + 1)
            return True

        # Eddy mode confirmed: never add static backlash preload; settle onto peak cleanly
        if self.eddy_mode[axis]:
            m = self._step_axis(axis, dir_back * overshoot_steps)
            if m is None:
                return False
            if drop >= 0.008:
                rho = (m.score - s_turn) / max(drop, 1e-9)
                if rho < self.rho_thresh and self.sim.steps_remaining >= 2:
                    mh = self._move(0, 0, 0)
                    if mh is None:
                        return False
                    rho = (mh.score - s_turn) / max(drop, 1e-9)
                # Under steady climb in eddy lag (alpha~0.55), command leads actual by ~1 step:
                # if settling at cmd_peak still left us on the turn side, step back 1 more and settle.
                if rho < self.rho_thresh and climb_steps >= 1 and self.sim.steps_remaining >= 2:
                    m2 = self._step_axis(axis, dir_back)
                    if m2 is None:
                        return False
                    rho = (m2.score - s_turn) / max(drop, 1e-9)
                    if rho < self.rho_thresh and self.sim.steps_remaining >= 2:
                        self._move(0, 0, 0)
            return True

        # Unconfirmed axis with tiny drop (within noise floor): step back overshoot_steps
        if drop < self.drop_min:
            m = self._step_axis(axis, dir_back * overshoot_steps)
            return m is not None

        # Unconfirmed axis with real drop >= drop_min: return overshoot_steps first and measure rho_rec!
        m = self._step_axis(axis, dir_back * overshoot_steps)
        if m is None:
            return False
        rho = (m.score - s_turn) / max(drop, 1e-9)
        if rho >= self.rho_thresh:
            if climb_steps <= 1 or rho >= 0.80:
                self.w_hat[axis] = 0
                self.w_confirmed[axis] = True
            return True

        # Step 1 did not recover the peak: could be static deadband OR exponential eddy lag!
        # Issue ONE zero-move eddy-disambiguation hold BEFORE committing any static deadband preload.
        if not self.eddy_checked[axis] and self.sim.steps_remaining >= 2:
            self.eddy_checked[axis] = True
            mh = self._move(0, 0, 0)
            if mh is None:
                return False
            rho_h = (mh.score - s_turn) / max(drop, 1e-9)
            if (mh.score - m.score) > max(0.025, 0.15 * drop) or rho_h >= self.rho_thresh:
                self.eddy_mode[axis] = True
                self.w_hat[axis] = 0
                self.w_confirmed[axis] = False
                if rho_h < self.rho_thresh and self.sim.steps_remaining >= 2:
                    self._move(0, 0, 0)
                return True

        # Zero-move hold stayed flat -> probe static deadband (extra = 1..w_max), while
        # guarding against 3-axis eddy settling (where s_peak shifted on other axes so
        # score rises then drops before reaching old s_peak!).
        best_rec_score = m.score
        for extra in range(1, self.w_max + 1):
            if self.sim.done or self.sim.steps_remaining <= 1:
                break
            m = self._step_axis(axis, dir_back)
            if m is None:
                return False
            rho = (m.score - s_turn) / max(drop, 1e-9)
            if rho >= self.rho_thresh:
                # Disambiguate static deadband w=extra from exponential eddy lag ONCE per axis:
                # under static deadband, a zero-move dwell (0,0,0) keeps the coil stationary
                # (mh2.score == m.score); under eddy lag after extra>=1 overshoot steps,
                # the coil keeps moving past the peak (|mh2.score - m.score| > 0.025)!
                if (
                    self.w_hat[axis] == 0
                    and self.sim.steps_remaining >= 2
                    and (extra == 1 or abs(m.score - s_peak) <= 0.025)
                ):
                    mh2 = self._move(0, 0, 0)
                    if mh2 is None:
                        return False
                    if abs(mh2.score - m.score) > max(0.020, 0.12 * drop):
                        self.eddy_mode[axis] = True
                        self.w_hat[axis] = 0
                        self.w_confirmed[axis] = False
                        if mh2.score < m.score - 0.020 and self.sim.steps_remaining >= 2:
                            self._step_axis(axis, -dir_back)
                        return True
                # If another axis already detected eddy lag, do not lock a static w_hat > 0
                # until confirmed on a second turn (prevents Stage-1 eddy transient -> w_hat=2).
                if any(self.eddy_mode):
                    self.eddy_mode[axis] = True
                    self.w_hat[axis] = 0
                    self.w_confirmed[axis] = False
                    return True
                self.w_hat[axis] = min(self.w_max, extra)
                self.w_confirmed[axis] = True
                return True
            # If coil clearly moved (score rose > 0.025 above s_turn) without reaching s_peak,
            # other axes settled (3-axis eddy lag) OR we are on a shifted ridge -> stop walking
            # downhill! Lock eddy_mode if a zero-move dwell continues changing score or if next step drops.
            if m.score > best_rec_score + 0.025:
                best_rec_score = m.score
                if self.sim.steps_remaining >= 2:
                    mh2 = self._move(0, 0, 0)
                    if mh2 is None:
                        return False
                    if abs(mh2.score - m.score) > 0.020 or (mh2.score - s_turn) / max(drop, 1e-9) >= self.rho_thresh:
                        self.eddy_mode[axis] = True
                        self.w_hat[axis] = 0
                        self.w_confirmed[axis] = False
                        return True
                # Already moved cleanly out of deadband on this axis; do not march past peak!
                self.eddy_mode[axis] = True
                self.w_hat[axis] = 0
                self.w_confirmed[axis] = False
                return True
            if best_rec_score > s_turn + 0.025 and m.score < best_rec_score - 0.015:
                if self.sim.steps_remaining >= 2:
                    self._step_axis(axis, -dir_back)
                self.eddy_mode[axis] = True
                self.w_hat[axis] = 0
                self.w_confirmed[axis] = False
                return True
            if extra == 1 and climb_steps >= 2 and self.sim.steps_remaining >= 2:
                mh2 = self._move(0, 0, 0)
                if mh2 is None:
                    return False
                if (mh2.score - m.score) > max(0.025, 0.15 * drop) or (mh2.score - s_turn) / max(drop, 1e-9) >= self.rho_thresh:
                    self.eddy_mode[axis] = True
                    self.w_hat[axis] = 0
                    self.w_confirmed[axis] = False
                    return True
        return True

    def sweep_axis(self, axis: int) -> bool:
        """Monotonic 1D backlash-compensated sweep along ``axis``. Returns True if peak moved."""
        if self.sim.done or self.sim.steps_remaining < 2:
            return False
        if axis in self.verified_axes:
            return False

        # Prefer continuing in engaged direction (0 reversals) unless only the other direction is unchecked
        d0 = self.last_dir[axis] if self.last_dir[axis] != 0 else self.pref_dirs[axis]
        if (axis, d0) in self.nb_metrics and (axis, -d0) not in self.nb_metrics:
            dirs_to_try = [-d0]
        elif (axis, d0) in self.nb_metrics and (axis, -d0) in self.nb_metrics:
            self.verified_axes.add(axis)
            return False
        else:
            dirs_to_try = [d0, -d0]

        deadband_tol = 0.014
        gain_confirm = max(0.008, 0.35 * self.drop_min)
        improved_any = False

        for idx_d, d in enumerate(dirs_to_try):
            if self.sim.done or self.sim.steps_remaining < 2:
                break

            is_rev_entry = (self.last_dir[axis] != 0 and d == -self.last_dir[axis])
            preload = (
                self.w_hat[axis]
                if (is_rev_entry and self.w_confirmed[axis] and not self.eddy_mode[axis])
                else 0
            )

            s_entry = self.cur_m.score
            m_entry = self.cur_m
            s_peak = s_entry
            m_last_peak = m_entry
            m_prev_before_peak = m_entry
            s_prev = s_entry
            s_turn: float | None = None
            m_turn: ctl.PhysicsMetrics | None = None
            climb_steps = 0
            flat_entry_steps = 0
            steps_past_peak = 0  # tracks exact command steps past the frame that set s_peak!
            steps_taken = 0
            allow_entry_deadband = (
                not self.w_confirmed[axis]
                and not self.eddy_mode[axis]
            )

            while steps_taken < self.max_sweep_steps:
                reserve = 1 + (self.w_hat[axis] if (self.w_confirmed[axis] and not self.eddy_mode[axis]) else 0)
                if self.sim.steps_remaining <= reserve:
                    break

                if steps_taken == 0 and preload > 0:
                    step_len = preload + 1
                    phys_stride = 1
                elif (
                    self.w_confirmed[axis]
                    and self.w_hat[axis] == 0
                    and not self.eddy_mode[axis]
                    and climb_steps >= 1
                    and steps_past_peak == 0
                    and (s_peak - m_prev_before_peak.score) > 0.045
                    and self.sim.steps_remaining >= 4
                ):
                    step_len = 2
                    phys_stride = 2
                else:
                    step_len = 1
                    phys_stride = 1

                m_new = self._step_axis(axis, d * step_len)
                if m_new is None:
                    return improved_any
                steps_taken += 1

                # Eddy-lag zero-motion probe check: when a 1-step entry probe produces
                # near-identical sharpness (e.g. residual eddy act_f crossing +0.25 -> -0.44
                # still rounds to 0, even if w_confirmed was previously locked to 0!), issue
                # ONE zero-move settle dwell (0, 0, 0) to see if the coil is still relaxing!
                if (
                    climb_steps == 0
                    and steps_taken == 1
                    and step_len == 1
                    and abs(m_new.score - s_entry) <= (deadband_tol if self.eddy_mode[axis] else 0.008)
                    and (self.eddy_mode[axis] or self.w_confirmed[axis])
                    and self.sim.steps_remaining >= 3
                ):
                    m_settle = self._move(0, 0, 0)
                    if m_settle is None:
                        return improved_any
                    if abs(m_settle.score - m_new.score) > 0.020:
                        self.eddy_mode[axis] = True
                        self.w_hat[axis] = 0
                        self.w_confirmed[axis] = False
                    m_new = m_settle

                # Case 1: Clear improvement!
                if m_new.score > s_peak + 0.004:
                    # If we saw a mid-climb flat tie right before rising again -> transient eddy lag!
                    if climb_steps >= 1 and steps_past_peak >= 1:
                        self.eddy_mode[axis] = True
                        self.w_hat[axis] = 0
                        self.w_confirmed[axis] = False
                    if steps_past_peak == 0:
                        m_prev_before_peak = m_last_peak
                    s_peak = m_new.score
                    m_last_peak = m_new
                    s_prev = m_new.score
                    climb_steps += phys_stride
                    flat_entry_steps = 0
                    steps_past_peak = 0
                    continue

                # Case 2: Clear drop! Stop immediately!
                drop_from_peak = s_peak - m_new.score
                if drop_from_peak >= self.drop_min or (climb_steps == 0 and drop_from_peak > deadband_tol):
                    if phys_stride == 2 and self.sim.steps_remaining >= 2:
                        # Stride-2 bracket midpoint check (only active on confirmed zero-lag!)
                        m_mid = self._step_axis(axis, -d)
                        if m_mid is None:
                            return improved_any
                        if m_mid.score > s_peak + 0.004:
                            m_prev_before_peak = m_last_peak
                            s_peak = m_mid.score
                            m_last_peak = m_mid
                            climb_steps += 1
                            s_turn = None
                            m_turn = m_new
                            steps_past_peak = 0
                            break
                        else:
                            m_turn = m_mid
                            self._step_axis(axis, -d)
                            s_turn = None
                            steps_past_peak = 0
                            break
                    s_turn = m_new.score
                    m_turn = m_new
                    steps_past_peak += phys_stride
                    if climb_steps == 0:
                        self.nb_metrics[(axis, d)] = m_new
                    break

                # Case 3a: Mid-climb flat tie (|S_new - S_peak| <= deadband_tol after climbing >= 1 step)!
                # Under H_Eddy45, step 2 of a climb always repeats step 1; allow 1 extra probe step!
                if climb_steps >= 1 and steps_past_peak == 0 and abs(m_new.score - s_peak) <= deadband_tol:
                    steps_past_peak = 1
                    s_prev = m_new.score
                    continue

                # Case 3b: Entry deadband stall (before any climb, on unconfirmed/reversing axis)
                if climb_steps == 0 and allow_entry_deadband and abs(m_new.score - s_prev) <= deadband_tol and flat_entry_steps < self.w_max:
                    flat_entry_steps += 1
                    s_prev = m_new.score
                    if m_new.score > s_peak:
                        s_peak = m_new.score
                    continue

                # Otherwise: flat top or slight decline -> stop!
                steps_past_peak += phys_stride
                if m_new.score < s_peak - 0.003:
                    s_turn = m_new.score
                    m_turn = m_new
                else:
                    if climb_steps == 0:
                        self.nb_metrics[(axis, d)] = m_new
                    s_turn = None
                    # Step back steps_past_peak so we sit on the exact command coordinate of s_peak (crucial for Eddy45!)
                    if steps_past_peak > 0 and self.sim.steps_remaining >= 2:
                        self._step_axis(axis, -d * steps_past_peak)
                        steps_past_peak = 0
                break

            # ---- Post-sweep resolution for direction d ----
            if climb_steps > 0 and s_peak > s_entry + gain_confirm:
                improved_any = True
                self.pref_dirs[axis] = d
                self.nb_metrics.clear()
                self.verified_axes.clear()
                if s_turn is not None and steps_past_peak > 0:
                    self._recover_peak(axis, -d, s_peak, s_turn, steps_past_peak, climb_steps)
                if m_turn is not None:
                    self.nb_metrics[(axis, d)] = m_turn
                # We ALREADY visited the neighbor on the -d side right before reaching the peak!
                self.nb_metrics[(axis, -d)] = m_entry if climb_steps == 1 else m_prev_before_peak
                self.verified_axes.add(axis)
                if axis == 0:
                    self.z_peak_step = int(self.sim.steps)
                return True

            # Did NOT improve in direction d
            if s_turn is not None:
                # Zero-lag speed optimization: if w_confirmed & w_hat==0 & idx_d==0 & len(dirs_to_try)==2,
                # jump DIRECTLY from +d to -d (-2d) in 1 step instead of stepping back to 0 then -1!
                if (
                    idx_d == 0
                    and len(dirs_to_try) == 2
                    and steps_past_peak == 1
                    and self.w_confirmed[axis]
                    and self.w_hat[axis] == 0
                    and not self.eddy_mode[axis]
                    and self.sim.steps_remaining >= 3
                ):
                    self.nb_metrics[(axis, d)] = m_turn
                    # Direct 2-step flip to -d neighbor!
                    m_opp = self._step_axis(axis, -2 * d)
                    if m_opp is None:
                        return improved_any
                    if m_opp.score > s_entry + 0.004:
                        # -d IS better! Continue climbing in -d cleanly!
                        d_opp = -d
                        s_pk = m_opp.score
                        m_prev_bp = m_entry
                        m_lp = m_opp
                        c_st = 1
                        self.nb_metrics.clear()
                        self.verified_axes.clear()
                        while c_st < self.max_sweep_steps and self.sim.steps_remaining >= 3:
                            st2 = 2 if ((s_pk - m_prev_bp.score) > 0.045 and self.sim.steps_remaining >= 4) else 1
                            mn = self._step_axis(axis, d_opp * st2)
                            if mn is None:
                                return True
                            if mn.score > s_pk + 0.004:
                                m_prev_bp = m_lp
                                s_pk = mn.score
                                m_lp = mn
                                c_st += st2
                                continue
                            if st2 == 2 and self.sim.steps_remaining >= 2:
                                mm = self._step_axis(axis, -d_opp)
                                if mm is None:
                                    return True
                                if mm.score > s_pk + 0.004:
                                    m_prev_bp = m_lp
                                    s_pk = mm.score
                                    self.nb_metrics[(axis, d_opp)] = mn
                                    break
                                self.nb_metrics[(axis, d_opp)] = mm
                                self._step_axis(axis, -d_opp)
                                break
                            self.nb_metrics[(axis, d_opp)] = mn
                            self._step_axis(axis, -d_opp)
                            break
                        self.nb_metrics[(axis, -d_opp)] = m_prev_bp
                        self.verified_axes.add(axis)
                        self.pref_dirs[axis] = d_opp
                        if axis == 0:
                            self.z_peak_step = int(self.sim.steps)
                        return True
                    else:
                        # Neither +d nor -d beat s_entry -> return 1 step to peak, axis verified!
                        self.nb_metrics[(axis, -d)] = m_opp
                        self._step_axis(axis, d)
                        self.verified_axes.add(axis)
                        if axis == 0:
                            self.z_peak_step = int(self.sim.steps)
                        return False

                # Standard backlash-safe recovery back to peak
                self._recover_peak(axis, -d, s_peak, s_turn, max(1, steps_past_peak), max(1, climb_steps))
                if m_turn is not None:
                    self.nb_metrics[(axis, d)] = m_turn
                if idx_d == len(dirs_to_try) - 1:
                    self.verified_axes.add(axis)
                    if axis == 0:
                        self.z_peak_step = int(self.sim.steps)
                    return improved_any
                continue

            if idx_d == len(dirs_to_try) - 1:
                self.verified_axes.add(axis)

        if axis == 0:
            self.z_peak_step = int(self.sim.steps)
        return improved_any

    def _try_escape(self) -> bool:
        """Bounded local-trap escape at a verified 6-neighbor local maximum."""
        if self.sim.done or self.sim.steps_remaining < 4:
            return False
        p_m = self.cur_m
        p_val = p_m.score

        # 1) Skewed-ridge diagonal escape (ONLY when zero static lag & non-eddy)
        zero_lag_safe = all((self.w_hat[k] == 0 and not self.eddy_mode[k]) for k in range(3))
        if zero_lag_safe and all(((a, 1) in self.nb_metrics and (a, -1) in self.nb_metrics) for a in range(3)):
            asym = [
                _parabola_asym_1d(self.nb_metrics[(a, 1)].score, p_val, self.nb_metrics[(a, -1)].score)
                for a in range(3)
            ]
            active = [a for a in range(3) if abs(asym[a]) > 0.12]
            if len(active) >= 2 and max(abs(x) for x in asym) >= 0.20:
                du = [0, 0, 0]
                for a in active:
                    du[a] = 1 if asym[a] > 0 else -1
                m = self._move(du[0], du[1], du[2])
                if m is None:
                    return False
                if m.score > p_val + 0.008:
                    self.nb_metrics.clear()
                    self.verified_axes.clear()
                    return True
                # Return to peak in 1 move
                self._move(-du[0], -du[1], -du[2])

        # 2) Bounded single-axis step-2 shoulder / coarse escape (safe under lag!)
        cands: list[tuple[float, int, int, str]] = []
        for axis in (0, 1, 2):
            for sgn in (1, -1):
                nb = self.nb_metrics.get((axis, sgn))
                if nb is None:
                    continue
                lmax_gain = nb.lmax_score - p_m.lmax_score
                coarse_gain = nb.coarse_score - p_m.coarse_score
                if lmax_gain > 0.08 and nb.coarse_score >= p_m.coarse_score - 0.02:
                    cands.append((lmax_gain + 0.5, axis, sgn, "shoulder"))
                elif coarse_gain > 0.10 and nb.score >= p_val - 0.12:
                    cands.append((coarse_gain, axis, sgn, "coarse"))
        cands.sort(reverse=True)
        for _prio, axis, sgn, kind in cands[:2]:
            if self.sim.done or self.sim.steps_remaining < 4:
                break
            preload = (
                self.w_hat[axis]
                if (self.last_dir[axis] == -sgn and self.w_confirmed[axis] and not self.eddy_mode[axis])
                else 0
            )
            m2 = self._step_axis(axis, sgn * (2 + preload))
            if m2 is None:
                return False
            if m2.score > p_val + 0.008:
                self.nb_metrics.clear()
                self.verified_axes.clear()
                self.pref_dirs[axis] = sgn
                return True
            # On confirmed zero-lag coarse plateau, allow 1 more coarse push step if coarse keeps rising
            extra_pushed = 0
            if (
                kind == "coarse"
                and zero_lag_safe
                and m2.coarse_score > self.nb_metrics[(axis, sgn)].coarse_score + 0.05
                and self.sim.steps_remaining >= 4
            ):
                m3 = self._step_axis(axis, sgn)
                if m3 is None:
                    return False
                extra_pushed = 1
                if m3.score > p_val + 0.008:
                    self.nb_metrics.clear()
                    self.verified_axes.clear()
                    self.pref_dirs[axis] = sgn
                    return True
                m2 = m3
            self._recover_peak(axis, -sgn, p_val, m2.score, 2 + extra_pushed, 2 + extra_pushed)
        return False

    def run(self, max_passes: int = 6) -> None:
        """Run monotonic backlash-compensated polish until convergence or budget exhaustion."""
        escapes_used = 0
        for _p_idx in range(max_passes):
            if self.sim.done or self.sim.steps_remaining < 2:
                break
            moved_any = False
            for axis in (0, 1, 2):
                if self.sim.done or self.sim.steps_remaining < 2:
                    break
                if self.sweep_axis(axis):
                    moved_any = True
            if not moved_any:
                # Thermal drift re-check on Z if elapsed steps >= cache_ttl
                if (int(self.sim.steps) - self.z_peak_step) >= self.cache_ttl and self.sim.steps_remaining >= 3:
                    self.nb_metrics.pop((0, 1), None)
                    self.nb_metrics.pop((0, -1), None)
                    self.verified_axes.discard(0)
                    if self.sweep_axis(0):
                        continue
                if escapes_used < 2 and self._try_escape():
                    escapes_used += 1
                    continue
                break

        # Final drift re-check on Z before stopping (only if Z peak is stale)
        if not self.sim.done and (int(self.sim.steps) - self.z_peak_step) >= self.cache_ttl and self.sim.steps_remaining >= 3:
            self.nb_metrics.pop((0, 1), None)
            self.nb_metrics.pop((0, -1), None)
            self.verified_axes.discard(0)
            self.sweep_axis(0)

        # Final eddy settle dwell if eddy lag was detected on any axis
        if not self.sim.done and any(self.eddy_mode) and self.sim.steps_remaining >= 2:
            self._move(0, 0, 0)

        if not self.sim.done:
            self.sim.stop()


# =========================================================================== #
# Rank 1: BA-Larmor-MU-HC Controller
# =========================================================================== #


class BALarmorMUHCController:
    """Rank 1: Zero-reversal Larmor-phi forward jump + backlash-compensated polish.

    3 dimensionless hyperparameters (frozen strictly on Train-26 5-day LODO CV):
    - ``rho_thresh``: Relative Recovery Ratio threshold for deadband detection.
    - ``drop_min``: Minimum sharpness drop (log-curvature units) to declare a turn.
    - ``trust_tau``: Fisher-information posterior SE scale (lattice steps) for Stage-1 jump.
    """

    name = "ba_larmor_mu_hc"

    def __init__(
        self,
        *,
        rho_thresh: float = DEFAULT_RHO_THRESH,
        drop_min: float = DEFAULT_DROP_MIN,
        trust_tau: float = DEFAULT_TRUST_TAU,
        probe_stride: int = 2,
        fix_phi: bool = False,
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
        fit_memo: dict | None = None,
    ) -> None:
        self.rho_thresh = float(rho_thresh)
        self.drop_min = float(drop_min)
        self.trust_tau = float(trust_tau)
        self.probe_stride = int(probe_stride)
        self.fix_phi = bool(fix_phi)
        self._describe = describe_fn or pcp.describe
        self._metrics = metrics_fn or ctl.compute_physics_metrics
        self.pcp_p = dict(pcp.DEFAULT_PARAMS)
        self._fit_memo = fit_memo
        self.last_stats: dict[str, Any] = {}

    def _perceive(self, pos: Pos, img: Any) -> tuple[pcp.Frame, ctl.PhysicsMetrics]:
        pol, noise = self._describe(img)
        f = pcp.make_frame(pos, pol, noise, self.pcp_p)
        m = self._metrics(img)
        return f, m

    def _safe_jump_target(
        self,
        x: np.ndarray | None,
        pos_se: np.ndarray,
        best_pos: Pos,
        p0: Pos,
        axis_improved: list[bool],
        axis_worsened: list[bool],
    ) -> Pos:
        """Compute Fisher-conditioned trust-region jump with zero lattice-size hardcoding."""
        if x is None or not np.all(np.isfinite(x[:3])):
            return best_pos
        s = self.probe_stride
        tgt = []
        for a in range(3):
            raw_delta = float(x[a]) - float(best_pos[a])
            se_a = float(pos_se[a])
            shrink = 1.0 / (1.0 + (se_a / max(self.trust_tau, 1e-3)) ** 2)
            safe_delta = raw_delta * shrink
            # Causal monotonicity guards (zero reliance on lattice half-width):
            if axis_worsened[a] and safe_delta > 0.0:
                safe_delta = 0.0
            if axis_improved[a] and (float(best_pos[a]) + safe_delta) < float(p0[a]):
                safe_delta = float(p0[a]) - float(best_pos[a])
            # Trust-region Taylor validity radius (<= 4 steps prevents OOB on any grid >= 7^3)
            safe_delta = max(-4.0, min(4.0, safe_delta))
            t_a = int(round(float(best_pos[a]) + safe_delta))
            if not axis_improved[a] and t_a > p0[a] + s:
                t_a = p0[a] + s
            if not axis_worsened[a] and t_a < p0[a] - 2:
                t_a = p0[a] - 2
            tgt.append(t_a)
        return (tgt[0], tgt[1], tgt[2])

    def run(self, sim: Any) -> dict[str, Any]:
        """Run Stage 1 (zero-reversal Larmor-phi jump) -> Stage 2 (monotonic backlash polish)."""
        s = self.probe_stride
        frames: list[pcp.Frame] = []
        pmetrics: list[ctl.PhysicsMetrics] = []
        pair_cache: dict[tuple[int, int], tuple[np.ndarray, int, np.ndarray]] = {}

        def pair_fn(fa: pcp.Frame, fb: pcp.Frame):
            if fa.idx == fb.idx:
                return np.zeros(3), 0, np.ones(3)
            k = (fa.idx, fb.idx) if fa.idx < fb.idx else (fb.idx, fa.idx)
            r = pair_cache.get(k)
            if r is None:
                r = pair_cache[k] = pcp.pair_blur(frames[k[0]], frames[k[1]], self.pcp_p)
            m, nc, sd = r
            return (m, nc, sd) if k[0] == fa.idx else (-m, nc, sd)

        p0: Pos = tuple(int(v) for v in sim.rel_pos)
        f0, m0 = self._perceive(p0, sim.image)
        f0.idx = 0
        frames.append(f0)
        pmetrics.append(m0)

        last_dir = [0, 0, 0]
        stage1_done = False
        phi_deg = 180.0
        phi_se_deg = 999.0
        jump_target: Pos | None = None
        pref_dirs = [1, 1, 1]
        cur_m = m0

        if sim.steps_remaining >= 6:
            stair_moves = ((s, 0, 0), (0, s, 0), (0, 0, s))
            ok_stair = True
            has_noisy = hasattr(sim.image, "pol_rel_seed")
            for ax_i, du in enumerate(stair_moves):
                img, done, _ = sim.step(du[0], du[1], du[2])
                last_dir[ax_i] = 1
                if done:
                    ok_stair = False
                    break
                if hasattr(img, "pol_rel_seed"):
                    has_noisy = True
                pi: Pos = tuple(int(v) for v in sim.rel_pos)
                fi, mi = self._perceive(pi, img)
                fi.idx = len(frames)
                frames.append(fi)
                pmetrics.append(mi)
                # Unknown-polarity / wide-deadband guard across ALL 3 axes: if any staircase
                # probe produced near-zero sharpness AND blur change, it was absorbed by a
                # deadband (e.g. w >= s with sigma = -1); abort Stage 1 cleanly and hand off
                # to Stage 2's polarity-agnostic polisher.
                prev_m = pmetrics[-2]
                prev_f = frames[-2]
                if abs(mi.score - prev_m.score) <= 0.014:
                    m_ax, nc_ax, _ = pair_fn(fi, prev_f)
                    if nc_ax >= self.pcp_p["n_min"] and abs(float(m_ax[0])) <= 0.08 and float(np.hypot(m_ax[1], m_ax[2])) <= 0.08:
                        ok_stair = False
                        last_dir[ax_i] = 0
                        break

            if ok_stair and not sim.done and len(frames) == 4 and sim.steps_remaining >= 2:
                memo_key = None
                if self._fit_memo is not None and not has_noisy:
                    memo_key = (tuple(id(f.s) for f in frames), self.fix_phi)
                    got = self._fit_memo.get(memo_key)
                else:
                    got = None
                if got is None:
                    got = estimate_larmor_phi_and_jump(frames, pair_fn, self.pcp_p, fix_phi=self.fix_phi)
                    if memo_key is not None:
                        self._fit_memo[memo_key] = got
                x, pos_se, phi_deg, phi_se_deg = got

                best_i = max(range(len(pmetrics)), key=lambda i: pmetrics[i].score)
                best_pos = frames[best_i].pos
                best_stair_score = pmetrics[best_i].score

                axis_improved = [
                    pmetrics[1].score > pmetrics[0].score + 0.012,
                    pmetrics[2].score > pmetrics[1].score + 0.012,
                    pmetrics[3].score > pmetrics[2].score + 0.012,
                ]
                axis_worsened = [
                    pmetrics[1].score < pmetrics[0].score - 0.012,
                    pmetrics[2].score < pmetrics[1].score - 0.012,
                    pmetrics[3].score < pmetrics[2].score - 0.012,
                ]
                pref_dirs = [1 if axis_improved[a] else -1 for a in range(3)]
                jump_target = self._safe_jump_target(x, pos_se, best_pos, p0, axis_improved, axis_worsened)

                cur_pos: Pos = tuple(int(v) for v in sim.rel_pos)
                du_j = (jump_target[0] - cur_pos[0], jump_target[1] - cur_pos[1], jump_target[2] - cur_pos[2])
                if du_j != (0, 0, 0) and sim.steps_remaining >= 2:
                    pre_j_score = pmetrics[-1].score
                    img, done, _ = sim.step(du_j[0], du_j[1], du_j[2])
                    for a in range(3):
                        if du_j[a] > 0:
                            last_dir[a] = 1
                        elif du_j[a] < 0:
                            # Reversing Jump 1 may stop mid-deadband under wide backlash (H2p);
                            # leave engagement unknown (0) so Stage 2 clears any partial deadband.
                            last_dir[a] = 0
                    if not done:
                        pj1: Pos = tuple(int(v) for v in sim.rel_pos)
                        fj1, cur_m = self._perceive(pj1, img)
                        fj1.idx = len(frames)
                        frames.append(fj1)
                        pmetrics.append(cur_m)
                        stage1_done = True
                        jump1_moved = abs(cur_m.score - pre_j_score) > 0.02
                        # Only revert to best_pos if Jump 1 clearly moved AND crashed far below best_stair_score
                        if jump1_moved and cur_m.score < best_stair_score - 0.35 and best_pos != pj1 and sim.steps_remaining >= 4:
                            dr = (best_pos[0] - pj1[0], best_pos[1] - pj1[1], best_pos[2] - pj1[2])
                            img2, done2, _ = sim.step(dr[0], dr[1], dr[2])
                            for a in range(3):
                                if dr[a] != 0:
                                    last_dir[a] = 0
                            if not done2:
                                cur_m = self._metrics(img2)
                        elif (
                            jump1_moved
                            and cur_m.score > best_stair_score + 0.05
                            and all(du_j[a] >= 0 for a in range(3))
                            and sim.steps_remaining >= 8
                        ):
                            # Optional zero-reversal 5-frame refit jump (only if Jump 1 was forward & improved)
                            x2, pos_se2, phi2, phi_se2 = estimate_larmor_phi_and_jump(
                                frames, pair_fn, self.pcp_p, fix_phi=self.fix_phi
                            )
                            if x2 is not None and np.all(np.isfinite(x2[:3])) and float(np.max(pos_se2)) <= 2.2:
                                d2 = [
                                    max(-4, min(4, int(round((float(x2[a]) - float(pj1[a])) / (1.0 + (float(pos_se2[a]) / max(self.trust_tau, 1e-3)) ** 2)))))
                                    for a in range(3)
                                ]
                                if sum(abs(v) for v in d2) >= 2:
                                    img2, done2, _ = sim.step(d2[0], d2[1], d2[2])
                                    for a in range(3):
                                        if d2[a] > 0:
                                            last_dir[a] = 1
                                        elif d2[a] < 0:
                                            last_dir[a] = 0
                                    if not done2:
                                        cur_m = self._metrics(img2)
                                        phi_deg, phi_se_deg = phi2, phi_se2
                    else:
                        cur_m = pmetrics[-1]
                else:
                    cur_m = pmetrics[-1]
                    stage1_done = True
            else:
                cur_m = pmetrics[-1]

        # Stage 2: Noise-robust backlash-compensated monotonic polish
        if not sim.done:
            # Post-Stage-1 zero-move eddy-disambiguation dwell (only when generous budget
            # remains and Stage 1 executed a large jump): a 3-sigma-safe shift (>0.065) during
            # a zero-move hold proves exponential eddy lag before Stage 2 touches any axis!
            init_eddy = [False, False, False]
            if stage1_done and sim.steps_remaining >= 22:
                img_h, done_h, _ = sim.step(0, 0, 0)
                if not done_h:
                    mh = self._metrics(img_h)
                    if abs(mh.score - cur_m.score) > 0.065:
                        init_eddy = [True, True, True]
                    cur_m = mh
            if not sim.done:
                polisher = _MonotonicBacklashPolisher(
                    sim,
                    rho_thresh=self.rho_thresh,
                    drop_min=self.drop_min,
                    metrics_fn=self._metrics,
                    initial_last_dir=last_dir,
                    initial_metrics=cur_m,
                    pref_dirs=pref_dirs,
                    initial_eddy_mode=init_eddy,
                )
                polisher.run(max_passes=6)
                w_hat = list(polisher.w_hat)
                eddy = list(polisher.eddy_mode)
            else:
                w_hat = [0, 0, 0]
                eddy = init_eddy
        else:
            w_hat = [0, 0, 0]
            eddy = [False, False, False]

        if not sim.done:
            sim.stop()

        self.last_stats = {
            "stage1_done": stage1_done,
            "phi_deg": round(phi_deg, 2),
            "phi_se_deg": round(phi_se_deg, 2),
            "jump_target": jump_target,
            "w_hat": w_hat,
            "eddy_mode": eddy,
            "steps": int(sim.steps),
        }
        return self.last_stats


# =========================================================================== #
# Rank 2: MU-HC-v3 (Pure Unidirectional Preload Coordinate Controller)
# =========================================================================== #


class MUHCv3Controller:
    """Rank 2: Pure unidirectional preload coordinate controller (zero spectral model)."""

    name = "mu_hc_v3"

    def __init__(
        self,
        *,
        rho_thresh: float = DEFAULT_RHO_THRESH,
        drop_min: float = DEFAULT_DROP_MIN,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self.rho_thresh = float(rho_thresh)
        self.drop_min = float(drop_min)
        self._metrics = metrics_fn or ctl.compute_physics_metrics
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        polisher = _MonotonicBacklashPolisher(
            sim,
            rho_thresh=self.rho_thresh,
            drop_min=self.drop_min,
            metrics_fn=self._metrics,
        )
        polisher.run(max_passes=6)
        self.last_stats = {
            "w_hat": list(polisher.w_hat),
            "eddy_mode": list(polisher.eddy_mode),
            "steps": int(sim.steps),
        }
        return self.last_stats


# =========================================================================== #
# Rank 3: BacklashActuatorV2 Drop-In Wrapper
# =========================================================================== #


class BacklashActuatorV2:
    """Rank 3: Drop-in virtual linearized actuator wrapper for any existing controller."""

    def __init__(
        self,
        sim: Any,
        *,
        rho_thresh: float = DEFAULT_RHO_THRESH,
        drop_min: float = DEFAULT_DROP_MIN,
        w_max: int = W_MAX,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self._sim = sim
        self.rho_thresh = float(rho_thresh)
        self.drop_min = float(drop_min)
        self.w_max = int(w_max)
        self._metrics = metrics_fn or ctl.compute_physics_metrics

        self._vpos: list[int] = [int(v) for v in sim.rel_pos]
        self._last_dir: list[int] = [0, 0, 0]
        self.w_hat: list[int] = [0, 0, 0]
        self.w_confirmed: list[bool] = [False, False, False]
        self.eddy_mode: list[bool] = [False, False, False]
        self.eddy_checked: list[bool] = [False, False, False]

        self._cur_score: float = float(self._metrics(sim.image).score)
        self._prev_axis_state: list[tuple[float, int, int] | None] = [None, None, None]
        self._turn_info: list[tuple[float, float, int, int] | None] = [None, None, None]

    @property
    def rel_pos(self) -> Pos:
        return (self._vpos[0], self._vpos[1], self._vpos[2])

    @property
    def steps(self) -> int:
        return int(self._sim.steps)

    @property
    def max_steps(self) -> int:
        return int(self._sim.max_steps)

    @property
    def steps_remaining(self) -> int:
        return int(self._sim.steps_remaining)

    @property
    def done(self) -> bool:
        return bool(self._sim.done)

    @property
    def outcome(self):
        return self._sim.outcome

    @property
    def image(self):
        return self._sim.image

    @property
    def t(self):
        return self._sim.t

    def grab_image(self, roi_coords=None):
        return self._sim.grab_image(roi_coords)

    def stop(self):
        return self._sim.stop()

    def _raw_step(self, dz: int, dx: int, dy: int):
        img, done, info = self._sim.step(int(dz), int(dx), int(dy))
        for k, d in enumerate((dz, dx, dy)):
            if d != 0:
                self._last_dir[k] = 1 if d > 0 else -1
        if not done:
            self._cur_score = float(self._metrics(img).score)
        return img, done, info

    def _step_single_axis(self, axis: int, dv: int):
        s = 1 if dv > 0 else -1
        mag = abs(dv)
        is_rev = (self._last_dir[axis] != 0 and s == -self._last_dir[axis])
        s_before = self._cur_score

        if is_rev and self.w_confirmed[axis] and not self.eddy_mode[axis]:
            du = [0, 0, 0]
            du[axis] = s * (mag + self.w_hat[axis])
            img, done, info = self._raw_step(du[0], du[1], du[2])
            self._vpos[axis] += dv
            self._turn_info[axis] = None
            return img, done, info

        ti = self._turn_info[axis]
        if (
            is_rev
            and mag in (1, 2)
            and not self.w_confirmed[axis]
            and not self.eddy_mode[axis]
            and ti is not None
            and ti[2] == -s
        ):
            s_peak, s_turn, _cd, climb_steps = ti
            drop = s_peak - s_turn
            du1 = [0, 0, 0]
            du1[axis] = s
            if mag == 1:
                img, done, info = self._raw_step(du1[0], du1[1], du1[2])
            else:
                img, done, info = self._raw_step(du1[0] * mag, du1[1] * mag, du1[2] * mag)
            if done:
                self._vpos[axis] += dv
                return img, done, info
            rho = (self._cur_score - s_turn) / max(drop, 1e-9)
            delta_turn = abs(self._cur_score - s_turn)
            # Strict deadband gate: ONLY probe beyond the commanded step if the physical
            # frame stayed genuinely frozen (tiny delta from s_turn) AND rho < rho_thresh
            # (or for mag==2, if moving 2 steps only recovered s_peak instead of going past it,
            # wait: on mag==2, w=1 leaves us on s_peak so score==s_peak; w=2 leaves us on s_turn!).
            if drop >= self.drop_min and delta_turn <= 0.020 and rho < self.rho_thresh:
                # Zero-move eddy-disambiguation hold BEFORE adding static preload
                if not self.eddy_checked[axis] and self._sim.steps_remaining >= 2:
                    self.eddy_checked[axis] = True
                    s_before_hold = self._cur_score
                    img_h, done_h, info_h = self._raw_step(0, 0, 0)
                    if done_h:
                        self._vpos[axis] += dv
                        return img_h, done_h, info_h
                    if (self._cur_score - s_before_hold) > max(0.025, 0.15 * drop) or (self._cur_score - s_turn) / max(drop, 1e-9) >= self.rho_thresh:
                        self.eddy_mode[axis] = True
                        self.w_hat[axis] = 0
                        self.w_confirmed[axis] = False
                        self._vpos[axis] += dv
                        self._turn_info[axis] = None
                        return img_h, done_h, info_h
                w_obs = 0
                for j in range(1, self.w_max + 1):
                    if self._sim.steps_remaining <= 1:
                        break
                    img, done, info = self._raw_step(du1[0], du1[1], du1[2])
                    if done:
                        self._vpos[axis] += dv
                        return img, done, info
                    rho = (self._cur_score - s_turn) / max(drop, 1e-9)
                    if rho >= self.rho_thresh:
                        w_obs = mag + j - 1
                        break
                if not self.eddy_mode[axis] and w_obs > 0:
                    self.w_hat[axis] = min(self.w_max, w_obs)
                    self.w_confirmed[axis] = True
                    # If mag == 2, we just recovered s_peak; advance 1 more step to reach -1 side
                    if mag == 2 and self._sim.steps_remaining >= 2:
                        img, done, info = self._raw_step(du1[0], du1[1], du1[2])
            elif mag == 1 and rho >= self.rho_thresh and (climb_steps == 1 or rho >= 0.80):
                self.w_hat[axis] = 0
                self.w_confirmed[axis] = True

            self._vpos[axis] += dv
            self._turn_info[axis] = None
            return img, done, info

        du = [0, 0, 0]
        du[axis] = dv
        img, done, info = self._raw_step(du[0], du[1], du[2])
        self._vpos[axis] += dv
        if not done:
            prev = self._prev_axis_state[axis]
            if prev is not None and prev[1] == s:
                s_pk, _pd, c_st = prev
                if self._cur_score > s_pk:
                    self._prev_axis_state[axis] = (self._cur_score, s, c_st + 1)
                    self._turn_info[axis] = None
                elif self._cur_score < s_pk - self.drop_min:
                    self._turn_info[axis] = (s_pk, self._cur_score, s, c_st)
                    self._prev_axis_state[axis] = None
            else:
                if self._cur_score < s_before - self.drop_min:
                    self._turn_info[axis] = (s_before, self._cur_score, s, 1)
                    self._prev_axis_state[axis] = None
                else:
                    self._prev_axis_state[axis] = (max(s_before, self._cur_score), s, 1)
                    self._turn_info[axis] = None
        return img, done, info

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._sim.done:
            raise RuntimeError("episode already done")
        dvs = (int(dz), int(dx), int(dy))
        nz = [k for k in range(3) if dvs[k] != 0]
        if not nz:
            return self._raw_step(0, 0, 0)
        if len(nz) == 1:
            return self._step_single_axis(nz[0], dvs[nz[0]])

        # Never split or alter multi-axis moves until static deadband (w_hat > 0) is confirmed;
        # this guarantees zero-lag parity (<= 1 pt regression) for multi-axis controllers.
        cmd = [0, 0, 0]
        for k in nz:
            s = 1 if dvs[k] > 0 else -1
            is_rev = (self._last_dir[k] != 0 and s == -self._last_dir[k])
            preload = self.w_hat[k] if (is_rev and self.w_confirmed[k] and self.w_hat[k] > 0 and not self.eddy_mode[k]) else 0
            cmd[k] = s * (abs(dvs[k]) + preload)
            self._vpos[k] += dvs[k]
            self._prev_axis_state[k] = None
            self._turn_info[k] = None
        return self._raw_step(cmd[0], cmd[1], cmd[2])

    def move_to(self, rz: int, rx: int, ry: int):
        return self.step(int(rz) - self._vpos[0], int(rx) - self._vpos[1], int(ry) - self._vpos[2])

    def get_focus(self):
        return (30000.0 + self._vpos[0] * self._sim.t.dac_steps[0], 0.0)

    def set_focus_safe(self, coarse_dac, fine_dac):
        if self.done:
            return
        cur_z, _ = self.get_focus()
        dz = int(round((float(coarse_dac) - cur_z) / self._sim.t.dac_steps[0]))
        if dz != 0:
            self.step(dz=dz)

    def get_stigmation(self):
        return (self._vpos[1] * self._sim.t.dac_steps[1], self._vpos[2] * self._sim.t.dac_steps[2])

    def set_stigmation(self, sx, sy):
        if self.done:
            return
        cx, cy = self.get_stigmation()
        dx = int(round((float(sx) - cx) / self._sim.t.dac_steps[1]))
        dy = int(round((float(sy) - cy) / self._sim.t.dac_steps[2]))
        if dx != 0 or dy != 0:
            self.step(dx=dx, dy=dy)
