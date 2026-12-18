"""Physics-grounded SEM autofocus and autostigmation (AFAS) controller (no training).

Implements closed-loop 3D focus (Z) and stigmation (X, Y) optimization directly on
raw grayscale SEM micrographs. At run time it reads only episode-relative positions
and images (no grid size, volume id or optimum). Its design and default thresholds
were, however, chosen while looking at all 40 benchmark volumes (audit finding H1);
RESULTS.md reports leave-session-out, sensitivity and ablation results for that.

Physics basis (the score is our own derivation; Guan et al. 2026, arXiv:2610.11414,
is background only: they fit autocorrelation FWHM with Bayesian optimisation, which
this controller does not do):
1. Multi-scale structure-tensor score (Wiener-Khinchin):
   The negative Hessian of the Gaussian-smoothed 2D autocorrelation peak at zero lag
   equals the 2x2 gradient structure tensor J_sigma = E[grad I_sigma grad I_sigma^T].
   Its smaller eigenvalue lambda_min(J_sigma) measures the inverse-squared width along
   the *major (blurriest)* axis of the electron probe PSF. Under the Gaussian MTF
   beam model (as implemented in upstream ``sem_fastgym/oob_synth.py``), the major-axis blur scales as
   (|a| + sqrt(b^2 + c^2))^2, which has a unique global minimum at (0, 0, 0) with no
   astigmatic line-focus false maxima *for that model*; real volumes do show false
   maxima (see RESULTS.md failure audit). Averaging log(lambda_min) equally across
   three scales sigma in {1.5, 2.0, 2.5} px handles varying magnifications (3.5k-40kx)
   and shot-noise levels without any fitted weights.
2. Open-World-Safe Adaptive Quadratic Coordinate Search + Skewed-Ridge Diagonal Escape:
   - Never re-acquires cached coordinates during search.
   - Uses safe step-1 initial directional probes (avoiding open-world OOB exits),
     upgrading to trust-region stride-2 with 3-point parabolic bracketing only on
     confirmed ascent above the noise floor.
   - At a verified 6-neighbor local maximum, uses exact 1D sub-lattice parabolic
     asymmetries to probe the single predicted skewed-ridge diagonal (resolving
     Z/X/Y astigmatic cross-coupling in 1 step) and checks inward stride-2 escape
     only when peak curvature indicates a flat far-defocused noise-floor plateau.
   - Strictly reserves 1 acquisition step when off-peak so the controller always
     returns to and stops on the sharpest discovered setpoint (zero truncations).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

Pos = tuple[int, int, int]
_SCALES: tuple[float, ...] = (1.5, 2.0, 2.5)
_COARSE_SCALES: tuple[float, ...] = (6.0, 10.0)


@dataclass(frozen=True)
class PhysicsMetrics:
    """Per-frame physics diagnostics computed from a single grayscale micrograph."""

    score: float
    coarse_score: float
    lmax_score: float
    ellipticity: float
    major_angle_rad: float
    scale_scores: tuple[float, ...]


def _structure_tensor_eigs(src: np.ndarray) -> tuple[float, float, float, float]:
    """Return (lam_min, lam_max, a - c, 2*b) of E[grad I grad I^T]."""
    gx = cv2.Sobel(src, cv2.CV_32F, 1, 0, ksize=3).astype(np.float64)
    gy = cv2.Sobel(src, cv2.CV_32F, 0, 1, ksize=3).astype(np.float64)
    a = float((gx * gx).mean())
    b = float((gx * gy).mean())
    c = float((gy * gy).mean())
    tr = a + c
    gap = float(np.hypot(a - c, 2.0 * b))
    return max(0.5 * (tr - gap), 1e-12), max(0.5 * (tr + gap), 1e-12), a - c, 2.0 * b


def compute_physics_metrics(
    img: np.ndarray,
    scales: tuple[float, ...] = _SCALES,
    coarse_scales: tuple[float, ...] = _COARSE_SCALES,
) -> PhysicsMetrics:
    """Compute fine & coarse multi-scale 2D autocorrelation-peak curvature and beam ellipticity.

    For each Gaussian scale sigma, forms the 2x2 gradient structure tensor
    J_sigma = E[grad I_sigma grad I_sigma^T] = -Hessian(ACF(I_sigma))|_{0}.
    - Fine scales (1.5, 2.0, 2.5 px): exact optimum localization across 3.5k-40kx mag.
    - Coarse scales (6.0, 10.0 px, computed on 2x-downsampled image for speed):
      preserves strong monotonic macro-structure SNR when far out of focus where
      fine spatial frequencies are suppressed below the detector shot-noise floor.
    - lambda_max tracks the sharpest principal axis (which surges across astigmatic
      line-focus shoulders).
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.ndim != 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError(f"compute_physics_metrics expects 2-D image >= (16, 16), got shape={arr.shape}")
    f32 = arr.astype(np.float32)
    if not np.all(np.isfinite(f32)):
        raise ValueError("compute_physics_metrics received non-finite (NaN/Inf) pixel values")
    if float(f32.max() - f32.min()) == 0.0:
        raise ValueError("compute_physics_metrics received a constant or all-zero frame (zero variance)")

    scale_logs: list[float] = []
    lmax_logs: list[float] = []
    mid_ellip = 0.0
    mid_angle = 0.0
    mid_idx = len(scales) // 2

    for idx, sigma in enumerate(scales):
        src = cv2.GaussianBlur(f32, (0, 0), sigma) if sigma > 0 else f32
        lam_min, lam_max, ac, b2 = _structure_tensor_eigs(src)
        scale_logs.append(float(np.log(lam_min)))
        lmax_logs.append(float(np.log(lam_max)))

        if idx == mid_idx:
            s_max = float(np.sqrt(lam_max))
            s_min = float(np.sqrt(lam_min))
            mid_ellip = (s_max - s_min) / (s_max + s_min + 1e-12)
            mid_angle = 0.5 * float(np.arctan2(b2, ac)) + 0.5 * np.pi

    # Fast 2x downsampled coarse pyramid for far-defocus noise-floor escape
    h, w = f32.shape
    half_img = cv2.resize(f32, (max(w // 2, 16), max(h // 2, 16)), interpolation=cv2.INTER_AREA)
    coarse_logs: list[float] = []
    for c_sigma in coarse_scales:
        src = cv2.GaussianBlur(half_img, (0, 0), 0.5 * c_sigma)
        lam_min, _, _, _ = _structure_tensor_eigs(src)
        coarse_logs.append(float(np.log(lam_min)))

    score = float(sum(scale_logs) / len(scale_logs))
    coarse_score = float(sum(coarse_logs) / len(coarse_logs))
    lmax_score = float(sum(lmax_logs) / len(lmax_logs))
    return PhysicsMetrics(
        score=score,
        coarse_score=coarse_score,
        lmax_score=lmax_score,
        ellipticity=mid_ellip,
        major_angle_rad=mid_angle,
        scale_scores=tuple(scale_logs),
    )


def acf_curvature_score(img: np.ndarray, scales: tuple[float, ...] = _SCALES) -> float:
    """Scalar equal-weight multi-scale log autocorrelation curvature along the blurriest axis."""
    return compute_physics_metrics(img, scales=scales).score


class _BudgetExhausted(Exception):
    """Internal control-flow signal when remaining budget must be reserved to stop at best_pos."""


def _parabola_vertex_1d(xs: list[int], ys: list[float]) -> float | None:
    """Return vertex of the quadratic through 3 distinct x points if strictly concave."""
    x0, x1, x2 = float(xs[0]), float(xs[1]), float(xs[2])
    y0, y1, y2 = float(ys[0]), float(ys[1]), float(ys[2])
    d01 = x0 - x1
    d02 = x0 - x2
    d12 = x1 - x2
    if d01 == 0.0 or d02 == 0.0 or d12 == 0.0:
        return None
    a = y0 / (d01 * d02) - y1 / (d01 * d12) + y2 / (d02 * d12)
    if a >= -1e-12:
        return None
    b = (
        -y0 * (x1 + x2) / (d01 * d02)
        + y1 * (x0 + x2) / (d01 * d12)
        - y2 * (x0 + x1) / (d02 * d12)
    )
    return -b / (2.0 * a)


def _shift(pos: Pos, axis: int, delta: int) -> Pos:
    out = list(pos)
    out[axis] += int(delta)
    return (out[0], out[1], out[2])


class PhysicsAFASController:
    """Closed-loop SEM autofocus/autostigmation controller (no training; design and
    default thresholds were chosen by looking at all 40 volumes - see RESULTS.md).

    Callable directly as ``controller(sim)`` with ``sem_fastgym.evaluate_controller``.
    """

    def __init__(
        self,
        *,
        scales: tuple[float, ...] = _SCALES,
        coarse_scales: tuple[float, ...] = _COARSE_SCALES,
        stride2_gain_thresh: float = 0.04,
        diag_asym_thresh: float = 0.12,
        diag_peak_asym_thresh: float = 0.20,
        lmax_shoulder_thresh: float = 0.08,
        coarse_pull_thresh: float = 0.10,
        max_passes: int = 8,
        max_excursion: int = 6,
        coarse_push_steps: int = 3,
        coarse_climb_gain: float = 0.05,
        diag2_asym_thresh: float = 0.14,
        shoulder_coarse_tol: float = 0.02,
        coarse_fine_drop_tol: float = 0.12,
        use_diagonal_escape: bool = True,
        use_shoulder_escape: bool = True,
        use_coarse_escape: bool = True,
    ) -> None:
        # Every threshold is a constructor argument so sensitivity sweeps and
        # ablations can change it. Defaults reproduce the Day-0 controller exactly
        # (coarse_pull_thresh was stored as 0.08 but the code used a literal 0.10;
        # the literal is now this argument, default 0.10, so behaviour is unchanged).
        self.scales = scales
        self.coarse_scales = coarse_scales
        self.stride2_gain_thresh = float(stride2_gain_thresh)
        self.diag_asym_thresh = float(diag_asym_thresh)
        self.diag_peak_asym_thresh = float(diag_peak_asym_thresh)
        self.lmax_shoulder_thresh = float(lmax_shoulder_thresh)
        self.coarse_pull_thresh = float(coarse_pull_thresh)
        self.max_passes = int(max_passes)
        self.max_excursion = int(max_excursion)
        self.coarse_push_steps = int(coarse_push_steps)
        self.coarse_climb_gain = float(coarse_climb_gain)
        self.diag2_asym_thresh = float(diag2_asym_thresh)
        self.shoulder_coarse_tol = float(shoulder_coarse_tol)
        self.coarse_fine_drop_tol = float(coarse_fine_drop_tol)
        self.use_diagonal_escape = bool(use_diagonal_escape)
        self.use_shoulder_escape = bool(use_shoulder_escape)
        self.use_coarse_escape = bool(use_coarse_escape)

    def __call__(self, sim: Any, prior: dict[Pos, PhysicsMetrics] | None = None) -> None:
        """Drive ``sim`` (a ``SEMSimulator``) to optimal focus/stigmation and call ``sim.stop()``.

        ``prior`` optionally holds metrics of frames already acquired in this episode
        (episode-relative position -> metrics), e.g. by a coarse-jump initializer. They
        seed the cache and the best-so-far point; the search starts at ``sim.rel_pos``.
        """
        cache: dict[Pos, PhysicsMetrics] = dict(prior or {})
        start_pos: Pos = tuple(int(v) for v in sim.rel_pos)
        start_m = cache.get(start_pos) or compute_physics_metrics(
            sim.image, scales=self.scales, coarse_scales=self.coarse_scales
        )
        cache[start_pos] = start_m
        best_pos: Pos = start_pos
        best_score: float = start_m.score
        for _pp, _pm in cache.items():
            if _pm.score > best_score:
                best_pos, best_score = _pp, _pm.score

        def probe(target: Pos) -> PhysicsMetrics:
            nonlocal best_pos, best_score
            if target in cache:
                return cache[target]
            if sim.done:
                raise _BudgetExhausted
            # Reserve at least 1 step to return to best_pos if this probe is worse.
            if sim.steps_remaining <= 1:
                raise _BudgetExhausted
            img, done, _info = sim.move_to(target[0], target[1], target[2])
            if done:
                raise _BudgetExhausted
            m = compute_physics_metrics(
                img, scales=self.scales, coarse_scales=self.coarse_scales
            )
            cache[target] = m
            if m.score > best_score:
                best_score = m.score
                best_pos = target
            return m

        def optimize_axis(axis: int, pref_dir: int, *, exact_bracket: bool) -> tuple[bool, int]:
            """1D directional + trust-region quadratic line search along ``axis``."""
            nonlocal best_pos
            center = best_pos
            c_val = cache[center].score

            p_plus = _shift(center, axis, pref_dir)
            p_minus = _shift(center, axis, -pref_dir)

            # Reuse already-cached neighbor information first (0 extra steps).
            direction = 0
            if p_plus in cache and cache[p_plus].score > c_val:
                direction = pref_dir
            elif p_minus in cache and cache[p_minus].score > c_val:
                direction = -pref_dir
            else:
                v_plus = probe(p_plus).score
                if v_plus > c_val:
                    direction = pref_dir
                else:
                    v_minus = probe(p_minus).score
                    if v_minus > c_val:
                        direction = -pref_dir
                    else:
                        return False, pref_dir

            # Ascend in confirmed improving direction with adaptive stride-2 + parabolic jump.
            prev_pos = center
            prev_val = c_val
            cur_pos = _shift(center, axis, direction)
            cur_val = cache[cur_pos].score
            prev_stride = 1
            gain = cur_val - prev_val

            while True:
                # Prevent runaway excursion along a single axis before orthogonal axes are tuned.
                if abs(cur_pos[axis] - center[axis]) >= self.max_excursion:
                    break
                stride = 2 if (gain > self.stride2_gain_thresh and sim.steps_remaining >= 4) else 1
                if abs(cur_pos[axis] + stride * direction - center[axis]) > self.max_excursion:
                    stride = 1
                nxt_pos = _shift(cur_pos, axis, stride * direction)
                nxt_val = probe(nxt_pos).score

                if nxt_val > cur_val:
                    prev_pos, prev_val = cur_pos, cur_val
                    cur_pos, cur_val = nxt_pos, nxt_val
                    gain = cur_val - prev_val
                    prev_stride = stride
                    continue

                # Peak is bracketed between prev_pos and nxt_pos around cur_pos.
                if stride == 2:
                    xs = [prev_pos[axis], cur_pos[axis], nxt_pos[axis]]
                    ys = [prev_val, cur_val, nxt_val]
                    vertex = _parabola_vertex_1d(xs, ys)
                    mid_fwd = _shift(cur_pos, axis, direction)
                    mid_bwd = _shift(cur_pos, axis, -direction)

                    if not exact_bracket:
                        # Coarse pass: take at most 1 parabolic vertex refinement step.
                        if vertex is not None:
                            v_idx = int(round(vertex))
                            if v_idx == mid_fwd[axis]:
                                probe(mid_fwd)
                            elif v_idx == mid_bwd[axis] and mid_bwd not in cache:
                                probe(mid_bwd)
                        else:
                            probe(mid_fwd)
                    else:
                        prefer_bwd = (
                            vertex is not None
                            and prev_stride == 2
                            and (vertex - cur_pos[axis]) * direction < -0.25
                            and mid_bwd not in cache
                        )
                        if prefer_bwd:
                            v_bwd = probe(mid_bwd).score
                            if v_bwd > cur_val:
                                cur_pos, cur_val = mid_bwd, v_bwd
                                break
                            v_fwd = probe(mid_fwd).score
                            if v_fwd > cur_val:
                                cur_pos, cur_val = mid_fwd, v_fwd
                        else:
                            v_fwd = probe(mid_fwd).score
                            if v_fwd > cur_val:
                                cur_pos, cur_val = mid_fwd, v_fwd
                                break
                            if mid_bwd not in cache:
                                v_bwd = probe(mid_bwd).score
                                if v_bwd > cur_val:
                                    cur_pos, cur_val = mid_bwd, v_bwd
                elif exact_bracket:
                    mid_bwd = _shift(cur_pos, axis, -direction)
                    if mid_bwd not in cache:
                        probe(mid_bwd)
                break

            return (best_pos != center), direction

        def climb_coarse_escape(start_p: Pos, axis: int, direction: int, fine_target: float) -> bool:
            """Climb coarse macro-sharpness out of a far-defocused noise floor until fine_score improves."""
            cur = _shift(start_p, axis, direction)
            cur_c = cache[cur].coarse_score
            # Cap single-axis coarse push to <= 3 steps to avoid walking past open-world walls
            # when astigmatism tilts the coarse focus plane; coordinate loop alternates axes.
            for _ in range(self.coarse_push_steps):
                if sim.steps_remaining < 3:
                    break
                nxt = _shift(cur, axis, direction)
                m_nxt = cache[nxt] if nxt in cache else probe(nxt)
                if m_nxt.score > fine_target:
                    return True
                if m_nxt.coarse_score > cur_c + self.coarse_climb_gain:
                    cur = nxt
                    cur_c = m_nxt.coarse_score
                    continue
                break
            return best_score > fine_target

        pref_dirs = [1, 1, 1]
        try:
            for outer in range(self.max_passes):
                # Phase 1: Coarse pass on outer==0 avoids wasting bracket steps on Z/X
                # while other axes are still far from optimum; exact polish follows.
                for coord_pass in range(self.max_passes):
                    moved_any = False
                    coarse = outer == 0 and coord_pass == 0
                    for axis in (0, 1, 2):
                        moved, new_dir = optimize_axis(
                            axis,
                            pref_dirs[axis],
                            exact_bracket=(not coarse) or (axis == 2),
                        )
                        pref_dirs[axis] = new_dir
                        if moved:
                            moved_any = True
                    if not moved_any:
                        break

                # Ensure all 6 cardinal neighbors of best_pos are cached.
                p = best_pos
                p_m = cache[p]
                p_val = p_m.score
                improved_nb = False
                for axis in (0, 1, 2):
                    for sgn in (pref_dirs[axis], -pref_dirs[axis]):
                        nb = _shift(p, axis, sgn)
                        if nb not in cache:
                            if probe(nb).score > p_val:
                                improved_nb = True
                                break
                    if improved_nb:
                        break
                if improved_nb:
                    continue

                # Compute exact 1D parabolic asymmetries and curvatures from the 6 cached neighbors.
                asym = []
                curvs = []
                for axis in (0, 1, 2):
                    vp = cache[_shift(p, axis, 1)].score
                    vm = cache[_shift(p, axis, -1)].score
                    curv = 2.0 * p_val - vp - vm
                    curvs.append(curv)
                    if curv > 1e-9:
                        delta = (vp - vm) / (2.0 * curv)
                    else:
                        delta = 0.5 if vp > vm else (-0.5 if vm > vp else 0.0)
                    asym.append(float(np.clip(delta, -0.5, 0.5)))

                # Phase 3: Skewed-ridge diagonal escape (1 step, highest efficiency).
                active_axes = [a for a in (0, 1, 2) if abs(asym[a]) > self.diag_asym_thresh]
                max_asym = max(abs(x) for x in asym)
                escaped = False
                if (
                    self.use_diagonal_escape
                    and len(active_axes) >= 2
                    and max_asym >= self.diag_peak_asym_thresh
                ):
                    diag = [0, 0, 0]
                    for a in active_axes:
                        diag[a] = 1 if asym[a] > 0 else -1
                    cand = (p[0] + diag[0], p[1] + diag[1], p[2] + diag[2])
                    if cand not in cache and probe(cand).score > p_val:
                        escaped = True
                    elif len(active_axes) == 3:
                        top2 = sorted(active_axes, key=lambda a: abs(asym[a]), reverse=True)[:2]
                        if abs(asym[top2[1]]) > self.diag2_asym_thresh:
                            diag2 = [0, 0, 0]
                            for a in top2:
                                diag2[a] = 1 if asym[a] > 0 else -1
                            cand2 = (p[0] + diag2[0], p[1] + diag2[1], p[2] + diag2[2])
                            if cand2 not in cache and probe(cand2).score > p_val:
                                escaped = True
                if escaped:
                    continue

                # Phase 4: Astigmatic line-focus shoulder escape (uses lmax_score, 0 extra compute).
                # Only triggers when coarse macro-sharpness is non-decreasing (never outward OOB).
                shoulder_cands: list[tuple[float, int, int]] = []
                for axis in (0, 1, 2):
                    for sgn in (1, -1):
                        nb = _shift(p, axis, sgn)
                        nb_m = cache[nb]
                        lmax_gain = nb_m.lmax_score - p_m.lmax_score
                        if (
                            lmax_gain > self.lmax_shoulder_thresh
                            and nb_m.coarse_score >= p_m.coarse_score - self.shoulder_coarse_tol
                        ):
                            shoulder_cands.append((lmax_gain, axis, sgn))
                if self.use_shoulder_escape and shoulder_cands and sim.steps_remaining >= 3:
                    shoulder_cands.sort(reverse=True)
                    for _gain, axis, sgn in shoulder_cands:
                        cand2 = _shift(p, axis, 2 * sgn)
                        if cand2 not in cache and probe(cand2).score > p_val:
                            pref_dirs[axis] = sgn
                            escaped = True
                            break
                    if escaped:
                        continue

                # Phase 5: Coarse-scale macro-structure escape when coarse scales still rise
                # strongly in a neighbor direction whose fine score has NOT dropped steeply
                # (escapes flat noise-floor corners and small fine-scale jitter dips while
                # avoiding wasted probes off sharp true optima).
                if self.use_coarse_escape and sim.steps_remaining >= 3:
                    coarse_cands: list[tuple[float, int, int]] = []
                    for axis in (0, 1, 2):
                        for sgn in (1, -1):
                            nb = _shift(p, axis, sgn)
                            nb_m = cache[nb]
                            c_gain = nb_m.coarse_score - p_m.coarse_score
                            if (
                                c_gain > self.coarse_pull_thresh
                                and nb_m.score >= p_val - self.coarse_fine_drop_tol
                            ):
                                coarse_cands.append((c_gain, axis, sgn))
                    if coarse_cands:
                        coarse_cands.sort(reverse=True)
                        for _cg, axis, sgn in coarse_cands:
                            if climb_coarse_escape(p, axis, sgn, p_val):
                                pref_dirs[axis] = sgn
                                escaped = True
                                break
                        if escaped:
                            continue

                # Converged at verified optimum.
                break
        except _BudgetExhausted:
            pass

        if not sim.done:
            if tuple(int(v) for v in sim.rel_pos) != best_pos and sim.steps_remaining >= 1:
                sim.move_to(best_pos[0], best_pos[1], best_pos[2])
            if not sim.done:
                sim.stop()


def physics_afas_controller(sim: Any) -> None:
    """Default PhysicsAFAS controller callable for ``evaluate_controller``."""
    PhysicsAFASController()(sim)
