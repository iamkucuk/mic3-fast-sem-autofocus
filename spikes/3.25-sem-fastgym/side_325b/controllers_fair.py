"""Fair lag-aware baselines and candidate controllers for Side Study 3.25-B.

Implements on exact equal footing (same ``compute_physics_metrics`` / ``pcp.describe``,
same step budget and harness ``stop()``):
1. ``BALarmorV22Controller``: bug-fixed ``_fit_memo`` (keyed by ``_cache_idx``, never
   ``id(f.s)``) + configurable ``dwell_mode in {"off", "gated", "always"}`` +
   nested-LODO-tuned ``(rho_thresh, drop_min)``.
2. ``VendorOneWaySweepController``: standard FE-SEM vendor lens-normalization
   reset-below + strictly unidirectional ``+1`` coordinate sweep with 2-move
   one-way peak re-approach (exact for any static backlash ``w <= preload_clear``
   and both polarities ``sigma in {-1, +1}``, 0 neural weights, 0 spectral model).
3. ``NelderMeadSTController``: classical derivative-free Nelder-Mead simplex
   (Rudnaya et al., Ultramicroscopy 2011; upstream ``baselines/methods.py``) on
   structure-tensor sharpness with return-to-best reserve.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_V2_DIR = _SPIKE_DIR / "larmor_hysteresis_v2"
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_RLP_DIR = _SPIKE_DIR / "fairness_rl_polish"
for _p in (str(_V2_DIR), str(_PCP_DIR), str(_RLP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import larmor_controllers as lc  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]


class BALarmorV22Controller(lc.BALarmorMUHCController):
    """BA-Larmor-MU-HC v2.2 with fixed _fit_memo keying and configurable post-Stage-1 dwell."""

    name = "ba_larmor_v22"

    def __init__(
        self,
        *,
        rho_thresh: float = lc.DEFAULT_RHO_THRESH,
        drop_min: float = lc.DEFAULT_DROP_MIN,
        trust_tau: float = lc.DEFAULT_TRUST_TAU,
        dwell_mode: str = "gated",
        probe_stride: int = 2,
        fix_phi: bool = False,
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
        fit_memo: dict | None = None,
    ) -> None:
        if dwell_mode not in ("off", "gated", "always"):
            raise ValueError(f"Unsupported dwell_mode {dwell_mode!r}")
        super().__init__(
            rho_thresh=rho_thresh,
            drop_min=drop_min,
            trust_tau=trust_tau,
            probe_stride=probe_stride,
            fix_phi=fix_phi,
            describe_fn=describe_fn,
            metrics_fn=metrics_fn,
            fit_memo=fit_memo,
        )
        self.dwell_mode = dwell_mode

    def run(self, sim: Any) -> dict[str, Any]:
        """Run Stage 1 (zero-reversal Larmor-phi jump) -> gated dwell -> Stage 2 polish."""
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
        stage1_jump_l1 = 0
        stage1_jump_delta_score = 0.0

        if sim.steps_remaining >= 6:
            stair_moves = ((s, 0, 0), (0, s, 0), (0, 0, s))
            ok_stair = True
            for ax_i, du in enumerate(stair_moves):
                img, done, _ = sim.step(du[0], du[1], du[2])
                last_dir[ax_i] = 1
                if done:
                    ok_stair = False
                    break
                pi: Pos = tuple(int(v) for v in sim.rel_pos)
                fi, mi = self._perceive(pi, img)
                fi.idx = len(frames)
                frames.append(fi)
                pmetrics.append(mi)
                prev_m = pmetrics[-2]
                prev_f = frames[-2]
                if abs(mi.score - prev_m.score) <= 0.014:
                    m_ax, nc_ax, _ = pair_fn(fi, prev_f)
                    if nc_ax >= self.pcp_p["n_min"] and abs(float(m_ax[0])) <= 0.08 and float(np.hypot(m_ax[1], m_ax[2])) <= 0.08:
                        ok_stair = False
                        last_dir[ax_i] = 0
                        break

            if ok_stair and not sim.done and len(frames) == 4 and sim.steps_remaining >= 2:
                # Fix Claude F2: content-addressed _fit_memo key (never id(f.s))!
                memo_key = None
                if self._fit_memo is not None and not hasattr(sim.image, "pol_rel_seed"):
                    h = hashlib.blake2b(digest_size=16)
                    for f in frames:
                        h.update(f.s.tobytes())
                    memo_key = (h.digest(), self.fix_phi)
                    got = self._fit_memo.get(memo_key)
                else:
                    got = None
                if got is None:
                    got = lc.estimate_larmor_phi_and_jump(frames, pair_fn, self.pcp_p, fix_phi=self.fix_phi)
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
                stage1_jump_l1 = abs(du_j[0]) + abs(du_j[1]) + abs(du_j[2])
                if du_j != (0, 0, 0) and sim.steps_remaining >= 2:
                    pre_j_score = pmetrics[-1].score
                    img, done, _ = sim.step(du_j[0], du_j[1], du_j[2])
                    for a in range(3):
                        if du_j[a] > 0:
                            last_dir[a] = 1
                        elif du_j[a] < 0:
                            last_dir[a] = 0
                    if not done:
                        pj1: Pos = tuple(int(v) for v in sim.rel_pos)
                        fj1, cur_m = self._perceive(pj1, img)
                        fj1.idx = len(frames)
                        frames.append(fj1)
                        pmetrics.append(cur_m)
                        stage1_done = True
                        stage1_jump_delta_score = abs(cur_m.score - pre_j_score)
                        jump1_moved = stage1_jump_delta_score > 0.02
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
                            x2, pos_se2, phi2, phi_se2 = lc.estimate_larmor_phi_and_jump(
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
            init_eddy = [False, False, False]
            do_post_s1_dwell = False
            if self.dwell_mode == "always":
                do_post_s1_dwell = stage1_done and sim.steps_remaining >= 22
            elif self.dwell_mode == "gated":
                # Only dwell after a large jump that produced a suspiciously small/sluggish sharpness change
                do_post_s1_dwell = (
                    stage1_done
                    and sim.steps_remaining >= 22
                    and stage1_jump_l1 >= 4
                    and stage1_jump_delta_score <= 0.15
                )
            if do_post_s1_dwell:
                img_h, done_h, _ = sim.step(0, 0, 0)
                if not done_h:
                    mh = self._metrics(img_h)
                    if abs(mh.score - cur_m.score) > 0.065:
                        init_eddy = [True, True, True]
                    cur_m = mh
            if not sim.done:
                polisher = lc._MonotonicBacklashPolisher(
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


class VendorOneWaySweepController:
    """Standard FE-SEM vendor lens-normalization + strictly unidirectional +1 coordinate sweep.

    Physics:
    On each coordinate pass (Z -> X -> Y):
    1. Safely back off in ``-1`` steps (up to ``sweep_half`` steps, stopping early if
       sharpness drops sharply below the start score to avoid open-world OOB near
       negative lattice edges), then clear backlash by resetting ``preload_clear``
       extra steps in ``-1`` if needed.
    2. Sweep strictly monotonically in ``+1`` steps (0 reversals inside climb) until
       sharpness peaks and clearly declines (or reaches ``2 * sweep_half + 1`` steps),
       tracking ``best_cmd`` and ``steps_past_peak``.
    3. Return to ``best_cmd`` via a 2-move lens-normalization reset-and-approach:
       jump ``-(steps_past_peak + 1 + preload_clear)`` then ``+(1 + preload_clear)``.
       This lands on the exact physical optimum ``act_peak`` for ANY static backlash
       width ``0 <= w <= preload_clear`` and BOTH polarities ``sigma in {-1, +1}``
       without estimating ``w`` online.
    """

    name = "vendor_oneway_sweep"

    def __init__(
        self,
        *,
        sweep_half: int = 3,
        preload_clear: int = 1,
        n_passes: int = 2,
        drop_stop: float = 0.025,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self.sweep_half = int(sweep_half)
        self.preload_clear = int(preload_clear)
        self.n_passes = int(n_passes)
        self.drop_stop = float(drop_stop)
        self._metrics = metrics_fn or ctl.compute_physics_metrics

    def _step_axis(self, sim: Any, axis: int, delta: int) -> float | None:
        if sim.done or sim.steps_remaining <= 0 or delta == 0:
            return None
        d = [0, 0, 0]
        d[axis] = int(delta)
        img, done, _ = sim.step(d[0], d[1], d[2])
        if done:
            return None
        return float(self._metrics(img).score)

    def _oneway_sweep_axis(self, sim: Any, axis: int, cur_score: float, pass_idx: int) -> tuple[float, bool]:
        """Run one lens-normalization reset + unidirectional +1 sweep along ``axis``."""
        if sim.done or sim.steps_remaining < 4:
            return cur_score, False

        # On pass >= 1, we are already near the optimum, so shrink backoff radius to save steps/avoid OOB
        back_limit = self.sweep_half if pass_idx == 0 else min(2, self.sweep_half)
        p_clear = self.preload_clear

        # Phase 1: Safe negative backoff (step -1 while checking we don't march deep downhill into OOB)
        s_now = cur_score
        s_best_back = cur_score
        back_steps = 0
        for _ in range(back_limit):
            if sim.done or sim.steps_remaining < 5:
                break
            sn = self._step_axis(sim, axis, -1)
            if sn is None:
                return s_now, False
            back_steps += 1
            s_now = sn
            if sn > s_best_back + 0.005:
                s_best_back = sn
            # If sharpness has clearly dropped below the start/peak on the - side, we are safely below the peak!
            if sn < s_best_back - 0.15 and back_steps >= 1:
                break

        # Extra reset clearance below search floor so +1 sweep starts with deadband cleared
        # Only take extra clearance if we still have budget and haven't already dropped catastrophically
        if not sim.done and sim.steps_remaining >= 5 and p_clear > 0 and s_now >= s_best_back - 0.80:
            # Take p_clear reset step(s) as 1 move to engage negative side cleanly
            sn = self._step_axis(sim, axis, -p_clear)
            if sn is None:
                return s_now, False
            s_now = sn
            back_steps += p_clear

        # Phase 2: Strictly unidirectional +1 sweep (0 reversals inside sweep!)
        # Track the sharpest point reached AFTER the coil begins moving forward in +1.
        s_peak = s_now
        steps_past_peak = 0
        fwd_steps = 0
        max_fwd = back_steps + self.sweep_half + p_clear + 2
        ever_rose = False
        # Reserve 2 steps for the 2-move unidirectional reset-and-approach return
        while fwd_steps < max_fwd and not sim.done and sim.steps_remaining > 2:
            sn = self._step_axis(sim, axis, 1)
            if sn is None:
                return s_now, False
            fwd_steps += 1
            s_now = sn
            if sn > s_peak + 0.004:
                s_peak = sn
                steps_past_peak = 0
                ever_rose = True
            else:
                steps_past_peak += 1
                # Stop sweeping once we clearly passed the peak (after climbing or clearing entry deadband)
                if ever_rose and (s_peak - sn) >= self.drop_stop:
                    break
                # If we swept past our starting point + 1 step without ever improving and clearly dropped
                if (not ever_rose) and fwd_steps >= back_steps + p_clear + 1 and (s_peak - sn) >= self.drop_stop:
                    break
                # Stop after 2 consecutive drops past peak even if small
                if ever_rose and steps_past_peak >= 2 and sn < s_peak - 0.005:
                    break

        if sim.done:
            return s_now, False

        # Phase 3: Exact unidirectional lens-normalization return to peak!
        # Jump -(steps_past_peak + 1 + p_clear) then +(1 + p_clear) so final arrival is strictly +1.
        if steps_past_peak > 0 and sim.steps_remaining >= 2:
            reset_dist = steps_past_peak + 1 + p_clear
            approach_dist = 1 + p_clear
            sn_r = self._step_axis(sim, axis, -reset_dist)
            if sn_r is None:
                return s_now, False
            sn_a = self._step_axis(sim, axis, approach_dist)
            if sn_a is None:
                return sn_r, False
            s_now = sn_a

        moved_peak = (fwd_steps - steps_past_peak) != back_steps
        return s_now, moved_peak

    def run(self, sim: Any) -> dict[str, Any]:
        cur_score = float(self._metrics(sim.image).score)
        for p_idx in range(self.n_passes):
            if sim.done or sim.steps_remaining < 4:
                break
            moved_any = False
            for axis in (0, 1, 2):
                if sim.done or sim.steps_remaining < 4:
                    break
                cur_score, moved = self._oneway_sweep_axis(sim, axis, cur_score, p_idx)
                if moved:
                    moved_any = True
            if not moved_any and p_idx >= 1:
                break
        if not sim.done:
            sim.stop()
        return {"steps": int(sim.steps)}


class NelderMeadSTController:
    """Classical derivative-free Nelder-Mead simplex (Rudnaya 2011) on structure-tensor sharpness."""

    name = "nelder_mead_st"

    def __init__(
        self,
        *,
        init_step: int = 2,
        xatol: float = 0.5,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self.init_step = int(init_step)
        self.xatol = float(xatol)
        self._metrics = metrics_fn or ctl.compute_physics_metrics

    def run(self, sim: Any) -> dict[str, Any]:
        best_pos: Pos = tuple(int(v) for v in sim.rel_pos)
        best_score = float(self._metrics(sim.image).score)
        seen: dict[Pos, float] = {best_pos: best_score}

        class _BudgetStop(Exception):
            pass

        def _eval(x: np.ndarray) -> float:
            nonlocal best_pos, best_score
            pos = (int(round(float(x[0]))), int(round(float(x[1]))), int(round(float(x[2]))))
            if pos in seen:
                return -seen[pos]
            if sim.done or sim.steps_remaining <= 1:
                raise _BudgetStop()
            img, done, _ = sim.move_to(pos[0], pos[1], pos[2])
            if done:
                raise _BudgetStop()
            sc = float(self._metrics(img).score)
            seen[pos] = sc
            if sc > best_score:
                best_score = sc
                best_pos = pos
            return -sc

        x0 = np.asarray(best_pos, dtype=np.float64)
        simplex = np.vstack([x0, x0 + np.eye(3, dtype=np.float64) * float(self.init_step)])
        try:
            minimize(
                _eval,
                x0,
                method="Nelder-Mead",
                options={
                    "initial_simplex": simplex,
                    "xatol": self.xatol,
                    "fatol": 1e-4,
                    "maxfev": max(1, int(sim.max_steps) - 2),
                },
            )
        except _BudgetStop:
            pass

        if not sim.done:
            cur = tuple(int(v) for v in sim.rel_pos)
            if cur != best_pos and sim.steps_remaining >= 1:
                sim.move_to(best_pos[0], best_pos[1], best_pos[2])
            if not sim.done:
                sim.stop()
        return {"steps": int(sim.steps)}
