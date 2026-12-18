"""Pixel Code Policy for SEM autofocus + autostigmation (SEM-FASTGym, challenge 3.25).

A plain-Python, non-neural controller (numpy + scipy only) organised as
Perceive -> Move -> Plan, after the Pixel Code Policy methodology
(Jiang et al., arXiv:2611.40331). No learned weights, no pretrained model.

PERCEIVE  Every 388x388 uint8 micrograph is reduced to a polar power spectrum
          (47 rings x 12 orientations of a Hann-windowed 384x384 FFT) in units of
          the frame's own noise floor. Two frames of the same field of view are
          compared through the ratio of their spectra, which cancels the unknown
          sample and leaves the difference of the beam's blur covariance
          (three numbers, in pixel^2):
              dT  = isotropic blur difference,
              dD1 = 0/90 degree elongation difference,
              dD2 = 45/135 degree elongation difference.
          Frame a is sharper than frame b when
              dT(a, b) - band_weight * (band_a - band_b) < 0,
          where band is the log mid-band spectral energy: blur decides whenever
          it differs clearly, mid-band energy decides between equally sharp frames.

MOVE      The blur covariance follows the astigmatic-defocus law
              Sigma = sigma0^2 I + M^2,   M = u I + [[-v, w], [w, v]],
              u = gz (z - z*),  v = gx (x - x*),  w = gy (y - y*),
          so  T = u^2 + v^2 + w^2  is a separable bowl with its minimum at the
          optimum, and D1 = -2 u v, D2 = +2 u w flip sign across focus. One focus
          probe therefore reveals the direction of all three axes at once, and a
          least-squares fit of (z*, x*, y*, gz, gx, gy, coupling) to all frames
          seen so far gives the jump target.

PLAN      Episode memory (visited map, pairwise comparisons, sharpest frame);
          moves of more than two steps from the start only inside a per-axis
          range certified by direction evidence (so the stage stays inside the
          recorded area); verification of the six lattice neighbours before
          stop(), with diagonal and second-neighbour checks on flat axes; and a
          reserve of one move so the episode always ends with stop() on the
          sharpest frame seen.

The controller reads only: the current micrograph, the episode-relative position,
``steps_remaining`` and ``done``. It never reads volume ids, magnification, DAC
values, ``info`` flags or start offsets.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.fft as sfft

__all__ = ["PixelCodeSEMController", "describe", "make_frame", "pair_blur", "DEFAULT_PARAMS"]

# --------------------------------------------------------------------------- #
# PERCEIVE: polar power spectrum in noise units
# --------------------------------------------------------------------------- #

_N = 384                      # analysed crop (388 -> central 384, FFT-friendly)
_A = 12                       # orientation bins over 180 degrees
_EDGES = np.concatenate(
    [np.arange(1, 47, 2), np.arange(47, 95, 4), np.arange(95, 192, 8)]
).astype(np.float64)          # ring edges in FFT pixels (fine at low frequency)
_R = len(_EDGES) - 1          # 47 rings
_RC = 0.5 * (_EDGES[:-1] + _EDGES[1:]) / _N          # ring centres, cycles / pixel

_win = np.outer(np.hanning(_N), np.hanning(_N)).astype(np.float32)
_win /= np.sqrt((_win.astype(np.float64) ** 2).mean())
_ky = np.fft.fftfreq(_N)[:, None] * _N
_kx = np.fft.rfftfreq(_N)[None, :] * _N
_rad = np.sqrt(_ky**2 + _kx**2).ravel()
_th = np.mod(np.arctan2(_ky, _kx + 0 * _ky), np.pi).ravel()
_rb = np.searchsorted(_EDGES, _rad, side="right") - 1
_ab = np.minimum((_th / np.pi * _A).astype(int), _A - 1)
_IDX = np.where((_rb >= 0) & (_rb < _R), _rb * _A + _ab, _R * _A)
_CNT = np.bincount(_IDX, minlength=_R * _A + 1)[: _R * _A].reshape(_R, _A).astype(np.float64)
_CNTC = np.maximum(_CNT, 1.0)
_HAS = _CNT > 0
_RINGW = _CNT.sum(1)
_NOISE_MASK = _rad > 150      # outermost frequencies: detector noise only

_TH = (np.arange(_A) + 0.5) / _A * np.pi
_C2, _S2 = np.cos(2 * _TH), np.sin(2 * _TH)
_Q = -4 * np.pi**2 * (_RC**2)[:, None] * np.ones((1, _A))
_X3 = np.stack([_Q, _Q * _C2[None, :], _Q * _S2[None, :]], -1)      # (R, A, 3)

# Noise-floor shape relative to the outermost ring. It was measured on the
# blurriest recorded frames of the 26 training volumes and is the same in all 5
# training sessions (1.43 +/- 0.04 at 0.13 cycles/pixel in every volume).
_NU_RHO = np.array([0.0, 0.11, 0.16, 0.19, 0.22, 0.26, 0.32, 0.38, 0.445, 0.5])
_NU_VAL = np.array([1.47, 1.45, 1.40, 1.35, 1.30, 1.26, 1.18, 1.12, 1.07, 1.03])
_NU1 = np.interp(_RC, _NU_RHO, _NU_VAL)
_NU = _NU1[:, None] * np.ones((1, _A))

_BAND = slice(8, 23)          # rings 0.044-0.122 cycles/pixel: mid-band tie-break energy

DEFAULT_PARAMS: dict[str, Any] = {
    # perceive
    "kappa_lo": 0.5,          # ring S/N below which a frame has no signal
    "kappa_hi": 4.0,          # with `steep`: end of a defocus main lobe
    "steep": 4.0,
    "lmax": 2.5,              # largest log attenuation treated as "main lobe"
    "eps": 0.08,              # relative model error per spectral cell
    "init_snr": 2.0,
    "gn_iters": 6,
    "tie": 0.15,              # |dT| [px^2] below which a neighbour counts as tied (plateau checks)
    "band_weight": 6.0,       # px^2 of blur that one unit of log mid-band energy is worth (0: hard tie rule)
    "n_min": 8,               # fewer common cells than this: pair carries no blur information
    "n_strong": 40,           # cells needed to trust the elongation (D) part of a pair
    "k_mid": 6,               # main-lobe rings needed for a well-resolved frame
    "k_rich": 8,              # main-lobe rings needed to read stigmator direction from one focus step
    # evidence for long moves
    "z_T": 4.0,               # significance of a blur difference along one axis
    "z_D": 6.0,               # significance of an elongation change across a focus step
    "ev_min": 0.2,            # smallest blur difference [px^2] used as evidence
    "d_min": 0.1,             # smallest elongation change [px^2] used as evidence
    "ext_min": 0.5,           # spectral-extent agreement required for poorly resolved pairs
    # move
    "s0": 0.05, "s1": 0.15,   # measurement error model: s0 + s1 * |value|
    "s1w": 0.4,               # same, for poorly resolved pairs
    "sd_gain": 3.0,           # weight of a pair's own fit uncertainty in the error model
    "prior_xy": 0.15,         # ln(gx/gy) prior width
    "prior_zx": 0.5,          # ln(gz/gx) prior width
    "ratio_zx": 1.8,          # prior gz/gx
    "prior_g": 1.0,           # ln gx prior width
    "g0": 1.0,                # prior gx [px / step]
    "prior_k": 0.7,           # ln kappa prior width (defocus-astigmatism coupling)
    "lm_iters": 25,
    "first_dz": 2,            # first probe: focus steps
    "max_first": 2,           # first jump limit per axis
    "max_reach": 5,           # the optimum is at most this far from the start per axis
    "max_jump": 5,            # per-jump limit per axis, from the current best
    # plan
    "max_fail_jumps": 2,      # jumps that did not improve the best frame before verifying
    "rearm": True,            # a better frame found by a neighbour probe re-arms one model jump
    "max_escapes": 2,
    "escape_gain": 0.3,       # predicted blur gain [px^2] needed to leave a verified optimum
    "second_ring": True,      # also check second neighbours along each axis when budget allows
    "second_min_rem": 4,
    "second_dT": 0.6,         # neighbour blur excess [px^2] below which the axis counts as flat
    "second_free_rem": 10,    # with at least this many steps left, check second neighbours on every axis
}


class Frame:
    """One perceived micrograph: signal spectrum in noise units and derived scalars."""

    __slots__ = ("pos", "s", "var", "K", "lnn", "band", "ext", "idx")

    def __init__(self, pos, s, var, K, lnn, band, ext):
        self.pos = pos
        self.s = s
        self.var = var
        self.K = K
        self.lnn = lnn
        self.band = band            # log mid-band energy (tie-break between equally sharp frames)
        self.ext = ext              # spectral extent: sum over rings of log(1 + S/N)
        self.idx = -1


def describe(img: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """uint8 (388, 388) micrograph -> (polar mean power (47, 12) float32, noise power float32)."""
    arr = np.asarray(img)
    if arr.ndim != 2 or arr.shape[0] < _N or arr.shape[1] < _N:
        raise ValueError(f"pcp.describe expects 2-D image >= ({_N}, {_N}), got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("pcp.describe received non-finite (NaN/Inf) pixel values")
    o0 = (arr.shape[0] - _N) // 2
    o1 = (arr.shape[1] - _N) // 2
    x = arr[o0 : o0 + _N, o1 : o1 + _N].astype(np.float32)
    if float(x.max() - x.min()) == 0.0:
        raise ValueError("pcp.describe received a constant or all-zero frame (zero variance)")
    x = (x - x.mean()) * _win
    F = sfft.rfft2(x)
    P = (F.real**2 + F.imag**2).ravel()
    pol = np.bincount(_IDX, weights=P, minlength=_R * _A + 1)[: _R * _A].reshape(_R, _A) / _CNTC
    noise = np.mean(P[_NOISE_MASK])
    return pol.astype(np.float32), np.float32(noise)


def make_frame(pos, pol: np.ndarray, noise, p: dict[str, Any] = DEFAULT_PARAMS) -> Frame:
    """Derive per-frame quantities used by every pairwise comparison."""
    pol = pol.astype(np.float64)
    noise = float(noise)
    s = pol / (noise * _NU) - 1.0                                  # signal / noise per cell
    rs = (pol * _CNT).sum(1) / _RINGW / (noise * _NU1) - 1.0       # ring-averaged S/N
    sm = rs.copy()
    sm[1:-1] = (rs[:-2] + rs[1:-1] + rs[2:]) / 3
    K = _R
    lo, hi, steep = p["kappa_lo"], p["kappa_hi"], p["steep"]
    for k in range(2, _R):
        if sm[k] < lo:
            K = k
            break
        if sm[k] < hi and sm[k - 2] > steep * max(sm[k], 1e-6):
            K = k                                                  # end of defocus main lobe
            break
    K = max(K, 3)
    sp = np.maximum(s, 0.0)
    var = (2 * sp + 1.0) / _CNTC + (p["eps"] * sp) ** 2
    band = float(np.log((pol[_BAND] * _CNT[_BAND]).sum()))
    ext = float(np.log1p(np.maximum(rs, 0.0)).sum())
    return Frame(tuple(int(v) for v in pos), s, var, K, float(np.log(noise)), band, ext)


def pair_blur(fa: Frame, fb: Frame, p: dict[str, Any] = DEFAULT_PARAMS) -> tuple[np.ndarray, int, np.ndarray]:
    """Blur-covariance difference Sigma_a - Sigma_b as (dT, dD1, dD2) in pixel^2.

    Gauss-Newton on the errors-in-variables objective
        sum_cells (Sa e^-h - Sb e^h)^2 / (var_a e^-2h + var_b e^2h),   h = X beta / 2,
    over the cells inside both frames' main lobes. Working in linear power (not
    log power) keeps low-S/N cells unbiased, which decides near-ties at focus.
    """
    K = min(fa.K, fb.K)
    sa = fa.s[:K]
    va = fa.var[:K]
    g = np.exp(fa.lnn - fb.lnn)
    sb = fb.s[:K] / g
    vb = fb.var[:K] / g**2
    Xk = _X3[:K]
    Xf = Xk.reshape(-1, 3)
    has = _HAS[:K]
    lmax = p["lmax"]
    beta = np.zeros(3)
    hi = has & (sa > p["init_snr"]) & (sb > p["init_snr"])
    if hi.sum() >= 5:
        y = np.log(np.where(hi, sa, 1.0) / np.where(hi, sb, 1.0))
        w = np.where(hi, 1.0 / (va / np.maximum(sa, 1e-9) ** 2 + vb / np.maximum(sb, 1e-9) ** 2), 0.0)
        wf = w.ravel()
        beta = np.linalg.solve(Xf.T @ (Xf * wf[:, None]) + 1e-12 * np.eye(3), Xf.T @ (wf * y.ravel()))
    n_used = 0
    Hn = np.eye(3) * 1e-12
    chi = 1.0
    for _ in range(p["gn_iters"]):
        L = Xk @ beta
        ok = has & (np.abs(L) < lmax)
        n_used = int(ok.sum())
        if n_used < 5:
            break
        h = 0.5 * np.clip(L, -lmax, lmax)
        ea = np.exp(-h)
        eb = np.exp(h)
        d = np.sqrt(va * ea**2 + vb * eb**2)
        r = np.where(ok, (sa * ea - sb * eb) / d, 0.0)
        J = np.where(ok, -(sa * ea + sb * eb) / d * 0.5, 0.0)
        Jf = J.ravel()[:, None] * Xf
        Hn = Jf.T @ Jf + 1e-12 * np.eye(3)
        chi = float((r * r).sum()) / max(n_used - 3, 1)
        step = np.linalg.solve(Hn, -Jf.T @ r.ravel())
        beta = beta + step
        if np.abs(step).max() < 1e-4:
            break
    sd = np.sqrt(np.maximum(np.diag(np.linalg.inv(Hn)), 0.0) * max(chi, 1.0))
    return beta, n_used, sd


# --------------------------------------------------------------------------- #
# MOVE: astigmatic-defocus blur-matrix model
# --------------------------------------------------------------------------- #


def _model_terms(q: np.ndarray, x: np.ndarray):
    """Model (T, D1, D2) at lattice positions q (n, 3), up to the common sigma0^2."""
    g = np.exp(x[3:6])
    k = np.exp(x[6])
    u = g[0] * (q[:, 0] - x[0])
    v = g[1] * (q[:, 1] - x[1])
    w = g[2] * (q[:, 2] - x[2])
    return u * u + v * v + w * w, -2 * k * u * v, 2 * k * u * w


def _resid_jac(x, q, meas, ref, sT, sD, pri_s, pri_mu):
    """Weighted residuals and analytic Jacobian of the blur-matrix model.

    sT, sD: per-frame inverse error scales (0 switches a measurement off).
    """
    g = np.exp(x[3:6])
    k = np.exp(x[6])
    u = g[0] * (q[:, 0] - x[0])
    v = g[1] * (q[:, 1] - x[1])
    w = g[2] * (q[:, 2] - x[2])
    T = u * u + v * v + w * w
    D1 = -2 * k * u * v
    D2 = 2 * k * u * w
    n = q.shape[0]
    JT = np.zeros((n, 7))
    JT[:, 0] = -2 * g[0] * u
    JT[:, 1] = -2 * g[1] * v
    JT[:, 2] = -2 * g[2] * w
    JT[:, 3] = 2 * u * u
    JT[:, 4] = 2 * v * v
    JT[:, 5] = 2 * w * w
    J1 = np.zeros((n, 7))
    J1[:, 0] = 2 * k * g[0] * v
    J1[:, 1] = 2 * k * g[1] * u
    J1[:, 3] = D1
    J1[:, 4] = D1
    J1[:, 6] = D1
    J2 = np.zeros((n, 7))
    J2[:, 0] = -2 * k * g[0] * w
    J2[:, 2] = -2 * k * g[2] * u
    J2[:, 3] = D2
    J2[:, 5] = D2
    J2[:, 6] = D2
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
                ]
            ),
        ]
    )
    Jp = np.zeros((4, 7))
    Jp[0, 4], Jp[0, 5] = 1 / pri_s[0], -1 / pri_s[0]
    Jp[1, 3], Jp[1, 4] = 1 / pri_s[1], -1 / pri_s[1]
    Jp[2, 4] = 1 / pri_s[2]
    Jp[3, 6] = 1 / pri_s[3]
    J = np.concatenate(
        [
            -(JT - JT[ref]) * sT[:, None],
            -(J1 - J1[ref]) * sD[:, None],
            -(J2 - J2[ref]) * sD[:, None],
            Jp,
        ]
    )
    return r, J


def fit_blur_model(pos, meas, ref, sT, sD, p: dict[str, Any], inits: list[np.ndarray]):
    """Fit x = (z*, x*, y*, ln gz, ln gx, ln gy, ln kappa) to measurements relative to frame `ref`.

    pos (n, 3) lattice positions; meas (n, 3) = Sigma_i - Sigma_ref as (T, D1, D2);
    sT, sD (n,) inverse error scales. Levenberg-Marquardt with an analytic Jacobian
    from every init; the lowest-cost solution wins. Weak priors (gx ~ gy,
    gz ~ 1.8 gx, gx ~ 1 px/step, kappa ~ 1) keep the fit well-posed while fewer
    than four frames have been seen.
    """
    q = pos.astype(np.float64)
    pri_s = (p["prior_xy"], p["prior_zx"], p["prior_g"], p["prior_k"])
    pri_mu = (0.0, np.log(p["ratio_zx"]), np.log(p["g0"]))
    lo = np.array([-9.0, -9.0, -9.0, np.log(0.05), np.log(0.05), np.log(0.05), np.log(0.1)])
    hi = np.array([9.0, 9.0, 9.0, np.log(30.0), np.log(30.0), np.log(30.0), np.log(1.5)])
    best_x, best_c = None, np.inf
    for x0 in inits:
        x = np.clip(np.asarray(x0, dtype=np.float64), lo, hi)
        r, J = _resid_jac(x, q, meas, ref, sT, sD, pri_s, pri_mu)
        c = float(r @ r)
        lam = 1e-2
        for _ in range(p["lm_iters"]):
            H = J.T @ J
            gr = J.T @ r
            dH = np.diag(H).copy() + 1e-9
            improved = False
            for _try in range(6):
                try:
                    step = np.linalg.solve(H + lam * np.diag(dH), -gr)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                xn = np.clip(x + step, lo, hi)
                rn, Jn = _resid_jac(xn, q, meas, ref, sT, sD, pri_s, pri_mu)
                cn = float(rn @ rn)
                if cn < c:
                    improved = True
                    break
                lam *= 5
            if not improved:
                break
            done = (c - cn) < 1e-5 * max(c, 1e-12) or np.abs(xn - x).max() < 1e-4
            x, r, J, c = xn, rn, Jn, cn
            lam = max(lam / 3, 1e-7)
            if done:
                break
        if c < best_c:
            best_x, best_c = x, c
    return best_x, best_c


# --------------------------------------------------------------------------- #
# PLAN: episode memory, safety, verification, budget
# --------------------------------------------------------------------------- #

_AXES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
_INF = float("inf")


class _SimEnv:
    """Adapter exposing only what the controller may read from ``SEMSimulator``.

    CPU time spent inside the simulator (rendering the next micrograph) is
    booked separately from the controller's own perceive time.
    """

    def __init__(self, sim, params):
        self.sim = sim
        self.p = params
        self.perceive_cpu = 0.0
        self.sim_cpu = 0.0

    @property
    def remaining(self) -> int:
        return int(self.sim.steps_remaining)

    @property
    def pos(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.sim.rel_pos)

    def _frame(self, img) -> Frame:
        t = time.process_time()
        pol, noise = describe(img)
        f = make_frame(self.pos, pol, noise, self.p)
        self.perceive_cpu += time.process_time() - t
        return f

    def current(self) -> Frame:
        t = time.process_time()
        img = self.sim.image
        self.sim_cpu += time.process_time() - t
        return self._frame(img)

    def goto(self, target) -> Frame | None:
        t = time.process_time()
        img, done, _info = self.sim.move_to(int(target[0]), int(target[1]), int(target[2]))
        self.sim_cpu += time.process_time() - t
        if done:
            return None
        return self._frame(img)

    def stop(self):
        return self.sim.stop()


class PixelCodeSEMController:
    """Perceive -> Move -> Plan controller for ``sem_fastgym.SEMSimulator``.

    Usage::

        sim = SEMSimulator(root, volume_id=..., max_steps=15)
        sim.reset(volume_id=..., start=...)          # harness chooses the episode
        result = PixelCodeSEMController(max_steps=15).run(sim)

    ``run`` uses the episode that is active on ``sim``; if none is active (never
    reset, or already finished) it calls ``sim.reset()`` itself. It always ends
    with ``sim.stop()`` and returns the simulator's ``EpisodeResult``. All memory
    is rebuilt on every call. ``max_steps`` is informational: the live budget is
    always read from ``sim.steps_remaining``.
    """

    name = "blur_matrix"
    use_elongation = True       # read the astigmatism direction from the elongation terms (D1, D2)

    def __init__(self, max_steps: int = 50, params: dict[str, Any] | None = None):
        self.max_steps = int(max_steps)
        self.p = dict(DEFAULT_PARAMS)
        if params:
            self.p.update(params)
        self.last_stats: dict[str, Any] = {}

    # ------------------------------ public ------------------------------ #

    def run(self, sim):
        active = True
        try:
            _ = sim.image
            if sim.done:
                active = False
        except RuntimeError:
            active = False
        if not active:
            sim.reset()
        env = _SimEnv(sim, self.p)
        return self.run_env(env)

    # ------------------------------ memory ------------------------------ #

    def _reset_memory(self):
        self.frames: list[Frame] = []
        self.by_pos: dict[tuple[int, int, int], Frame] = {}
        self._pairs: dict[tuple[int, int], tuple[np.ndarray, int, np.ndarray]] = {}
        self.best: Frame | None = None
        self.start: Frame | None = None
        self.x: np.ndarray | None = None
        self.n_calls = 0
        self.escapes = 0
        self.fail_jumps = 0
        self._last_jump = None
        self.trace: list[tuple[int, int, int]] = []
        # per-axis certified interval for the optimum: (bound, strength)
        self.L = [(-_INF, 0.0)] * 3
        self.U = [(_INF, 0.0)] * 3
        self._ev_seen: set[tuple[int, int]] = set()
        self.cert_tried: set[tuple[int, int]] = set()
        self.queue: list[tuple[int, int, int]] = []
        self.verified_at: set[tuple[int, int, int]] = set()
        self.n_design = 0

    def _add(self, f: Frame, prev: Frame | None):
        f.idx = len(self.frames)
        self.frames.append(f)
        self.by_pos[f.pos] = f
        self.trace.append(f.pos)
        if self.start is None:
            self.start = f
            self.best = f
            return
        for g in (self.start, self.best, prev):
            if g is not None and g is not f:
                self._evidence(f, g)
        if self._sharper(f, self.best):
            self.best = f

    def _pair(self, fa: Frame, fb: Frame):
        """Cached (Sigma_a - Sigma_b, cells used, standard deviations)."""
        if fa.idx == fb.idx:
            return np.zeros(3), 0, np.ones(3)
        key = (fa.idx, fb.idx) if fa.idx < fb.idx else (fb.idx, fa.idx)
        r = self._pairs.get(key)
        if r is None:
            r = pair_blur(self.frames[key[0]], self.frames[key[1]], self.p)
            self._pairs[key] = r
        m, n, sd = r
        return (m, n, sd) if key[0] == fa.idx else (-m, n, sd)

    def _sharper(self, fa: Frame, fb: Frame) -> bool:
        """True if frame a is sharper than frame b.

        Blur difference minus `band_weight` times the mid-band energy difference;
        pairs with no common signal are ranked by spectral extent.
        """
        m, n, _sd = self._pair(fa, fb)
        if n < self.p["n_min"]:
            return fa.ext > fb.ext
        lam = self.p["band_weight"]
        if lam > 0:
            return m[0] - lam * (fa.band - fb.band) < 0
        if abs(m[0]) <= self.p["tie"]:
            return fa.band > fb.band
        return m[0] < 0

    # ----------------------------- evidence ----------------------------- #

    def _set_bound(self, axis: int, lower: bool, value: float, strength: float):
        """Tighten the certified interval of the optimum on one axis.

        On contradiction the stronger cue is kept; strength ranks the pair's
        resolution (main-lobe rings of its blurrier frame) before significance,
        because well-resolved frames follow the blur model and blurred ones may not.
        """
        if lower:
            if value > self.L[axis][0]:
                self.L[axis] = (value, strength)
        else:
            if value < self.U[axis][0]:
                self.U[axis] = (value, strength)
        if self.L[axis][0] >= self.U[axis][0]:
            if self.L[axis][1] >= self.U[axis][1]:
                self.U[axis] = (_INF, 0.0)
            else:
                self.L[axis] = (-_INF, 0.0)

    def _evidence(self, f: Frame, g: Frame):
        """Use an axis-aligned pair of frames as direction evidence.

        Blur is unimodal along every axis, so if the frame with the larger
        coordinate is significantly sharper the optimum lies above the midpoint
        (and vice versa). A focus-only pair of well-resolved frames also tells on
        which side the stigmator optimum lies, through the sign of the
        elongation change (D1 for X, D2 for Y).
        """
        key = (f.idx, g.idx) if f.idx < g.idx else (g.idx, f.idx)
        if key in self._ev_seen:
            return
        self._ev_seen.add(key)
        d = [f.pos[a] - g.pos[a] for a in range(3)]
        nz = [a for a in range(3) if d[a] != 0]
        if len(nz) != 1:
            return
        a = nz[0]
        lo_f, hi_f = (g, f) if d[a] > 0 else (f, g)
        m, n, sd = self._pair(hi_f, lo_f)
        p = self.p
        if n < p["n_min"]:
            return
        kmin = min(f.K, g.K)
        zT = abs(m[0]) / max(sd[0], 1e-9)
        if zT >= p["z_T"] and abs(m[0]) >= p["ev_min"]:
            ok = True
            if kmin < p["k_mid"]:
                dext = hi_f.ext - lo_f.ext
                ok = (dext * (-np.sign(m[0]))) >= p["ext_min"]
            if ok:
                mid = 0.5 * (lo_f.pos[a] + hi_f.pos[a])
                self._set_bound(a, lower=(m[0] < 0), value=mid, strength=kmin + min(zT, 99.0) / 100.0)
        if self.use_elongation and a == 0 and kmin >= p["k_rich"]:
            z1 = abs(m[1]) / max(sd[1], 1e-9)
            if z1 >= p["z_D"] and abs(m[1]) >= p["d_min"]:
                self._set_bound(1, lower=(m[1] > 0), value=float(f.pos[1]), strength=kmin + min(z1, 99.0) / 100.0)
            z2 = abs(m[2]) / max(sd[2], 1e-9)
            if z2 >= p["z_D"] and abs(m[2]) >= p["d_min"]:
                self._set_bound(2, lower=(m[2] < 0), value=float(f.pos[2]), strength=kmin + min(z2, 99.0) / 100.0)

    def _reach(self, axis: int) -> tuple[int, int]:
        """Certified range of safe coordinates on one axis, relative to the start.

        The recorded lattice is centred on the optimum and has half-width >= 3,
        and 2 extra steps are allowed, so +/-2 is always inside. If the optimum
        is certified to lie above L, the start is at most ceil(-L)-1 steps above
        the centre and coordinates up to 6-ceil(-L) are inside (capped at
        `max_reach`, the largest distance the optimum can be from the start).
        """
        R = self.p["max_reach"]
        L, U = self.L[axis][0], self.U[axis][0]
        hi = 2 if L == -_INF else max(2, min(R, 6 - int(np.ceil(-L))))
        lo = -2 if U == _INF else min(-2, -min(R, 6 - int(np.ceil(U))))
        return lo, hi

    def _in_reach(self, q) -> bool:
        for a in range(3):
            lo, hi = self._reach(a)
            if q[a] < lo or q[a] > hi:
                return False
        return True

    # ------------------------------- move ------------------------------- #

    def _fit(self):
        n = len(self.frames)
        if n < 2:
            return
        p = self.p
        ref = self.best.idx
        pos = np.array([f.pos for f in self.frames], dtype=np.float64)
        meas = np.zeros((n, 3))
        sT = np.zeros(n)
        sD = np.zeros(n)
        for f in self.frames:
            if f.idx == ref:
                continue
            m, nc, sd = self._pair(f, self.best)
            m = m.copy()
            m[0] -= p["band_weight"] * (f.band - self.best.band)
            meas[f.idx] = m
            if nc < p["n_min"]:
                continue
            mag = max(abs(m[0]), float(np.hypot(m[1], m[2])))
            c = p["sd_gain"]
            if nc >= p["n_strong"] and min(f.K, self.best.K) >= p["k_mid"]:
                sT[f.idx] = 1.0 / np.hypot(p["s0"] + p["s1"] * abs(m[0]), c * sd[0])
                if self.use_elongation:
                    sD[f.idx] = 1.0 / np.hypot(p["s0"] + p["s1"] * mag, c * max(sd[1], sd[2]))
            else:
                sT[f.idx] = 1.0 / np.hypot(p["s0"] + p["s1w"] * abs(m[0]), c * sd[0])
        if not np.any(sT > 0):
            return
        b = np.array(self.best.pos, dtype=np.float64)
        lg = np.log(np.array([p["ratio_zx"] * p["g0"], p["g0"], p["g0"]]))
        inits = [np.concatenate([b, lg, [0.0]])]
        if self.x is not None:
            inits.insert(0, self.x.copy())
        far = int(np.argmax(meas[:, 0] * (sT > 0)))
        if far != ref and meas[far, 0] > 0:
            guess = b - np.sign(pos[far] - b) * 0.5
            inits.append(np.concatenate([guess, lg, [0.0]]))
        x, _cost = fit_blur_model(pos, meas, ref, sT, sD, p, inits)
        if x is not None:
            self.x = x

    def _predicted_gain(self, q) -> float:
        """Model blur at q minus model blur at the best frame (negative = q predicted sharper)."""
        if self.x is None:
            return 0.0
        qq = np.array([q, self.best.pos], dtype=np.float64)
        T, _, _ = _model_terms(qq, self.x)
        return float(T[0] - T[1])

    def _model_target(self):
        """Rounded fitted optimum clipped to the certified reach; also the axes that were clipped."""
        p = self.p
        raw = [int(round(v)) for v in self.x[:3]]
        if len(self.frames) <= self.n_design + 1:
            raw = [max(-p["max_first"], min(p["max_first"], v)) for v in raw]
        b = self.best.pos
        tgt, blocked = [], []
        for a in range(3):
            t = max(b[a] - p["max_jump"], min(b[a] + p["max_jump"], raw[a]))
            lo, hi = self._reach(a)
            if t > hi:
                blocked.append((a, 1))
                t = hi
            elif t < lo:
                blocked.append((a, -1))
                t = lo
            tgt.append(t)
        return tuple(tgt), blocked

    # ------------------------------- plan ------------------------------- #

    def _design(self, f0: Frame) -> list[tuple[int, int, int]]:
        """Opening probes, chosen from the start frame alone.

        A well-resolved start needs a single focus probe: the blur change gives
        the focus direction and the elongation change gives both stigmator
        directions. A featureless start gets one two-step probe per axis.
        """
        p = self.p
        z, x, y = f0.pos
        if f0.K >= p["k_rich"]:
            return [(z + p["first_dz"], x, y)]
        return [(z + 2, x, y), (z, x + 2, y), (z, x, y + 2)]

    def run_env(self, env):
        """Run one episode on an environment adapter (see ``_SimEnv``) and stop."""
        self._reset_memory()
        t_cpu = time.process_time()
        f0 = env.current()
        self._add(f0, None)
        self.n_calls = 1
        cur = f0
        self.queue = list(self._design(f0))
        self.n_design = len(self.queue)

        while True:
            rem = env.remaining
            if rem <= 0:
                break
            if rem == 1 and cur.pos != self.best.pos:
                target = self.best.pos                     # reserve move: return to the best frame
            else:
                target = self._next(rem)
                if target is None:
                    if cur.pos == self.best.pos:
                        break
                    target = self.best.pos
                elif rem == 1:
                    break                                  # no budget to probe and come back
            if target == cur.pos:
                break
            f = env.goto(target)
            self.n_calls += 1
            if f is None:                                  # episode ended (left area / truncated)
                break
            if f.pos in self.by_pos:
                cur = self.by_pos[f.pos]                   # revisit (return to best)
                self.trace.append(f.pos)
            else:
                old_best = self.best
                self._add(f, cur)
                cur = f
                if self._last_jump == f.pos:
                    self.fail_jumps = 0 if self.best is f else self.fail_jumps + 1
                elif self.best is f and self.p["rearm"]:
                    self.fail_jumps = max(0, self.fail_jumps - 1)
                self._last_jump = None
                if self.best is not old_best or not self.queue:
                    self._fit()
        total_cpu = time.process_time() - t_cpu
        res = env.stop()
        sim_cpu = getattr(env, "sim_cpu", 0.0)
        perceive_cpu = getattr(env, "perceive_cpu", 0.0)
        self.last_stats = {
            "calls": self.n_calls,                         # micrographs perceived = decisions taken
            "policy_cpu_s": total_cpu - sim_cpu,           # perceive + move + plan, simulator excluded
            "perceive_cpu_s": perceive_cpu,
            "plan_s": total_cpu - sim_cpu - perceive_cpu,
            "trace": list(self.trace),
            "best": self.best.pos if self.best is not None else None,
        }
        return res

    def _next(self, rem: int) -> tuple[int, int, int] | None:
        """Next lattice position to acquire, or None to stop on the best frame."""
        p = self.p
        while self.queue:
            t = self.queue.pop(0)
            if t not in self.by_pos:
                return t
        b = self.best.pos
        s0 = self.start.pos

        # 1) jump to the fitted optimum while it is an unvisited lattice point
        if self.x is not None and b not in self.verified_at and self.fail_jumps < p["max_fail_jumps"]:
            tgt, blocked = self._model_target()
            for a, sg in blocked:                      # ask for a certificate before a long move
                lo, hi = self._reach(a)
                if (a, sg) in self.cert_tried or (hi if sg > 0 else -lo) >= p["max_reach"]:
                    continue
                self.cert_tried.add((a, sg))
                q = list(s0)
                q[a] += 2 * sg
                q = tuple(q)
                if q not in self.by_pos:
                    return q
            if tgt not in self.by_pos:
                self._last_jump = tgt
                return tgt

        # 2) verify the six lattice neighbours of the best frame, most doubtful first
        todo = []
        for d in _AXES:
            q = (b[0] + d[0], b[1] + d[1], b[2] + d[2])
            if q not in self.by_pos and self._in_reach(q):
                todo.append((self._predicted_gain(q), q))
        if todo:
            todo.sort()
            return todo[0][1]
        self.verified_at.add(b)
        # a frame seen earlier may beat the best frame in a direct comparison
        for d in _AXES:
            fq = self.by_pos.get((b[0] + d[0], b[1] + d[1], b[2] + d[2]))
            if fq is not None and fq.pos not in self.verified_at and self._sharper(fq, self.best):
                self.best = fq
                self._fit()
                return self._next(rem)

        # 3) plateau: two tied neighbours on different axes -> look at the diagonal between them
        tied = []
        for d in _AXES:
            fq = self.by_pos.get((b[0] + d[0], b[1] + d[1], b[2] + d[2]))
            if fq is not None:
                m, n, _sd = self._pair(fq, self.best)
                if n >= p["n_min"] and abs(m[0]) <= p["tie"]:
                    tied.append(d)
        for i in range(len(tied)):
            for j in range(i + 1, len(tied)):
                di, dj = tied[i], tied[j]
                if any(di[a] != 0 and dj[a] != 0 for a in range(3)):
                    continue
                q = (b[0] + di[0] + dj[0], b[1] + di[1] + dj[1], b[2] + di[2] + dj[2])
                if q not in self.by_pos and self._in_reach(q):
                    return q
        if len(tied) >= 3:                             # three tied axes -> the corner between them
            for dz in [d for d in tied if d[0]]:
                for dx in [d for d in tied if d[1]]:
                    for dy in [d for d in tied if d[2]]:
                        q = (b[0] + dz[0], b[1] + dx[1], b[2] + dy[2])
                        if q not in self.by_pos and self._in_reach(q):
                            return q

        # 4) second neighbours along each axis (double minima, e.g. two focal planes)
        if p["second_ring"] and rem >= p["second_min_rem"]:
            for d in _AXES:
                fq = self.by_pos.get((b[0] + d[0], b[1] + d[1], b[2] + d[2]))
                if fq is None:
                    continue
                m, n, _sd = self._pair(fq, self.best)
                if rem < p["second_free_rem"] and (n < p["n_min"] or m[0] > p["second_dT"]):
                    continue                           # tight budget: only axes that look flat
                q = (b[0] + 2 * d[0], b[1] + 2 * d[1], b[2] + 2 * d[2])
                if q not in self.by_pos and self._in_reach(q):
                    return q

        # 5) one more jump if the fitted model still predicts a clearly sharper, unvisited point
        if self.x is not None and self.escapes < p["max_escapes"] and rem >= 3:
            tgt, _blocked = self._model_target()
            if (
                tgt not in self.by_pos
                and max(abs(tgt[a] - b[a]) for a in range(3)) >= 2
                and self._predicted_gain(tgt) < -p["escape_gain"]
            ):
                self.escapes += 1
                return tgt
        return None
