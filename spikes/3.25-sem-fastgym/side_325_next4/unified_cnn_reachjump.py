"""Unified 3-regime controller with CNN-pm2 Reach-Clipped Warm-Start (side-325-next4).

Reuses the frozen 7-fold LOSO ``cnn_pm2`` model already loaded inside ``UnifiedThreeRegimeController``
to warm-start the ``< 38``-frame ``PCP-C3 -> PhysicsAFAS`` branch:
  - Opening queue acquires the symmetric ``(-2, 0, +2)`` z-bracket ``[(0,0,0), (-2,0,0), (+2,0,0)]``.
  - ``PCP-C3`` runs its exact ``_evidence()`` on the 3-frame z-bracket to certify ``_reach(a)``.
  - ``cnn_predict_fn([img(-2,0,0), img(0,0,0), img(+2,0,0)], sim)`` predicts a 3D offset, which is
    rounded and clipped strictly inside ``PCP-C3``'s certified ``_reach(a)`` (``[-2, +2]`` on
    uncertified axes) and appended to ``self.queue`` if unvisited.
  - All 4 acquired frames remain in ``PCP-C3``'s blur-matrix model ``_fit()`` and ``PhysicsAFAS``'s
    shared ``prior`` cache (``FROZEN_POLISH_CONFIG``).
  - Cap 50 (``total_budget >= 38``) runs unchanged ``System-1`` (``b2a1ae4``).

Zero retraining, zero new weights, zero new hyperparameters, zero privileged inputs.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_U3_DIR = _SPIKE_DIR / "unified_3regime"
for _p in (str(_THIS_DIR), str(_U3_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import controllers as pfc  # noqa: E402
import controllers_u3 as u3  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]
UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET = u3.UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET


class PixelCodeSEMCNNReachJump(pcp.PixelCodeSEMController):
    """Frozen PCP-C3 warm-started with a (-2, 0, +2) z-bracket and reach-clipped CNN-pm2 jump."""

    def __init__(
        self,
        *,
        cnn_predict_fn: Callable[[list[Any], Any], Any],
        sim_ref: Any,
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(params=params)
        self._cnn_predict_fn = cnn_predict_fn
        self._sim_ref = sim_ref
        self._bracket_imgs: dict[Pos, Any] = {}
        self._cnn_dispatched = False

    def _reset_memory(self) -> None:
        super()._reset_memory()
        self._bracket_imgs = {}
        self._cnn_dispatched = False

    def _design(self, f0: pcp.Frame) -> list[Pos]:
        z, x, y = f0.pos
        if (z, x, y) != (0, 0, 0):
            raise ValueError(f"Expected fresh episode start at relative (0, 0, 0), got {f0.pos}")
        return [(z - 2, x, y), (z + 2, x, y)]

    def _add(self, f: pcp.Frame, prev: pcp.Frame | None) -> None:
        super()._add(f, prev)
        if not self._cnn_dispatched and f.pos in ((0, 0, 0), (-2, 0, 0), (2, 0, 0)):
            self._bracket_imgs[f.pos] = self._sim_ref.image
            if len(self._bracket_imgs) == 3:
                self._cnn_dispatched = True
                frames = [
                    self._bracket_imgs[(-2, 0, 0)],
                    self._bracket_imgs[(0, 0, 0)],
                    self._bracket_imgs[(2, 0, 0)],
                ]
                pred = self._cnn_predict_fn(frames, self._sim_ref)
                if len(pred) != 3:
                    raise ValueError(f"cnn_predict_fn must return 3 values, got len={len(pred)}")
                vals = [float(v) for v in pred]
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError(f"cnn_predict_fn returned non-finite prediction: {vals}")
                jmp_coords: list[int] = []
                for a in range(3):
                    lo, hi = self._reach(a)
                    raw_i = int(round(vals[a]))
                    jmp_coords.append(max(lo, min(hi, raw_i)))
                jmp = (jmp_coords[0], jmp_coords[1], jmp_coords[2])
                if jmp not in self.by_pos:
                    self.queue.append(jmp)


class PCPPolishCNNReachJumpController:
    """CNN-pm2 reach-clipped warm-start -> frozen PCP-C3 -> frozen PhysicsAFAS polish."""

    name = "pcp_c3_cnn_reachjump_physics_polish"

    def __init__(
        self,
        *,
        cnn_predict_fn: Callable[[list[Any], Any], Any],
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        cfg = pfc.FROZEN_POLISH_CONFIG
        self.mode = str(cfg["mode"])
        self.max_pcp_steps = int(cfg["max_pcp_steps"])
        self.min_polish_rem = int(cfg["min_polish_rem"])
        self.phys_max_excursion = int(cfg["phys_max_excursion"])
        self.cnn_predict_fn = cnn_predict_fn
        self.describe_fn = describe_fn
        self.metrics_fn = metrics_fn or ctl.compute_physics_metrics
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        t0 = time.process_time()
        pcp_ctl = PixelCodeSEMCNNReachJump(cnn_predict_fn=self.cnn_predict_fn, sim_ref=sim)
        henv = pfc._HandoffPCPEnv(
            sim,
            pcp_ctl,
            mode=self.mode,
            max_pcp_steps=self.max_pcp_steps,
            min_polish_rem=self.min_polish_rem,
            describe_fn=self.describe_fn,
            metrics_fn=self.metrics_fn,
        )
        pcp_ctl.run_env(henv)
        pcp_steps_used = int(sim.steps)
        prior = henv.prior
        proxy = u3._HoldStopSim(sim, prior, self.metrics_fn)

        if not sim.done:
            ctl.PhysicsAFASController(max_excursion=self.phys_max_excursion)(proxy, prior=prior)
        if not sim.done:
            sim.stop()

        self.last_stats = {
            "pcp_steps": pcp_steps_used,
            "total_steps": int(sim.steps),
            "handoff_reason": henv.handoff_reason,
            "policy_cpu_s": time.process_time() - t0,
        }
        return self.last_stats


class UnifiedCNNReachJumpController:
    """Budget-aware Unified 3-regime controller with CNN-pm2 reach-clipped warm-start on < 38 frames."""

    name = "unified_3regime_cnn_reachjump"

    def __init__(
        self,
        *,
        jev_head: Any,
        cnn_predict_fn: Callable,
        encode_fn: Callable,
        pair_head: Any,
        pair_eval_fn: Callable,
        pair_shift_fn: Callable,
        describe_fn: Callable | None = None,
        metrics_fn: Callable | None = None,
        compute_stop_heads: bool = False,
    ) -> None:
        self.polish = PCPPolishCNNReachJumpController(
            cnn_predict_fn=cnn_predict_fn,
            describe_fn=describe_fn,
            metrics_fn=metrics_fn,
        )
        self.system1 = pfc.RegimeFusionController(
            jev_head=jev_head,
            cnn_predict_fn=cnn_predict_fn,
            encode_fn=encode_fn,
            pair_head=pair_head,
            pair_eval_fn=pair_eval_fn,
            pair_shift_fn=pair_shift_fn,
            threshold=0,
            describe_fn=describe_fn,
            compute_stop_heads=compute_stop_heads,
        )
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        steps0 = int(sim.steps)
        rem0 = int(sim.steps_remaining)
        if steps0 != 1:
            raise ValueError(f"Expected fresh reset episode (steps==1), got {steps0}")
        total_budget = steps0 + rem0
        if total_budget >= UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET:
            st = self.system1.run(sim)
            self.last_stats = {
                "branch": "system1_b2a1ae4",
                "sub_route": st["sub_route"],
                "harness_stop": st["harness_stop"],
            }
        else:
            st = self.polish.run(sim)
            self.last_stats = {
                "branch": "pcp_cnn_reachjump_phys_polish",
                "sub_route": st["handoff_reason"],
                "harness_stop": 0,
            }
        return self.last_stats
