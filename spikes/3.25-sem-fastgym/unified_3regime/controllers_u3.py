"""Unified 3-regime budget controller and a zero-weight local-trap escape probe.

All new code for the ``feat-325-unified-3regime`` track lives in this directory.
It imports, without modifying, ``../pcp_fusion/controllers.py`` (PCP-C3 -> PhysicsAFAS
polish, RegimeFusion), ``../controller.py`` (PhysicsAFAS) and ``../jev_system1.py``
(System-1 head, commit b2a1ae4).

1. ``UnifiedThreeRegimeController``: one controller that reads only
   ``sim.steps + sim.steps_remaining`` before its first move.
   - total budget < 38 (caps 15 and 25): frozen PCP-C3 -> PhysicsAFAS polish
     (0 neural weights, handoff config ``full_then_polish_r1_me6``).
   - total budget >= 38 (cap 50): System-1 (b2a1ae4) with its cap-50 bucket.
   Which arm serves each cap was selected on Train-26 only
   (``select_switch_train26.py``). The cut value 38 is NOT data-selected: Train-26
   only has caps 25 and 50, so every cut in 26..50 fits equally; 38 is System-1's own
   existing cap-bucket boundary (``total_budget >= 38``), reused unchanged.

2. ``PCPPolishEscapeController``: the frozen polish plus at most one budget-aware
   restart. When PhysicsAFAS has converged (it would call ``sim.stop()``) and at least
   ``min_rem`` steps remain, it probes up to six axis points at radius ``r`` around the
   sharpest frame, clipped to the box spanned by frames already acquired in this
   episode (every such point lies inside the open area, so the probe cannot leave
   it). It then reruns PhysicsAFAS with every acquired frame as prior; the episode
   stops on the sharpest frame seen. Inputs: images, episode-relative positions and
   the step counter only (no volume id, grid size, start offset or optimum).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import controllers as pfc  # noqa: E402  (../pcp_fusion/controllers.py)
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]

# Cap-50 vs cap-15/25 cut on the total budget (steps + steps_remaining at reset).
# Reused from System-1 (b2a1ae4) ``total_budget >= 38`` bucket rule; not tuned.
UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET = 38

# Escape-probe trigger: "polish stopped with >= 15 steps remaining" (task definition).
ESCAPE_MIN_REM = 15


class _HoldStopSim:
    """Sim proxy: forwards moves, records metrics of every acquired frame, holds stop().

    PhysicsAFAS keeps its frame cache private and calls ``sim.stop()`` itself; this
    proxy lets the escape step see those frames and decide whether to stop.
    """

    def __init__(self, sim: Any, prior: dict[Pos, ctl.PhysicsMetrics], metrics_fn: Callable) -> None:
        self._sim = sim
        self.prior = prior
        self._metrics = metrics_fn
        self.stop_requests = 0

    @property
    def image(self) -> Any:
        return self._sim.image

    @property
    def rel_pos(self) -> Pos:
        return tuple(int(v) for v in self._sim.rel_pos)

    @property
    def steps(self) -> int:
        return int(self._sim.steps)

    @property
    def steps_remaining(self) -> int:
        return int(self._sim.steps_remaining)

    @property
    def done(self) -> bool:
        return bool(self._sim.done)

    def move_to(self, rz: int, rx: int, ry: int):
        img, done, info = self._sim.move_to(int(rz), int(rx), int(ry))
        if not done:
            p = self.rel_pos
            if p not in self.prior:
                self.prior[p] = self._metrics(img)
        return img, done, info

    def stop(self) -> None:
        self.stop_requests += 1
        return None


def escape_candidates(best: Pos, visited: list[Pos], radius: int, axes: tuple[int, ...]) -> list[Pos]:
    """Axis points at ``radius`` around ``best``, clipped to the visited bounding box."""
    lo = [min(p[a] for p in visited) for a in range(3)]
    hi = [max(p[a] for p in visited) for a in range(3)]
    out: list[Pos] = []
    for a in axes:
        for sgn in (1, -1):
            q = list(best)
            q[a] = min(max(q[a] + sgn * radius, lo[a]), hi[a])
            t = (q[0], q[1], q[2])
            if t != best and t not in out:
                out.append(t)
    return out


class PCPPolishEscapeController:
    """Frozen PCP-C3 -> PhysicsAFAS polish with an optional single restart (0 neural weights)."""

    name = "pcp_c3_physics_polish_escape"

    def __init__(
        self,
        *,
        escape: dict[str, Any] | None,
        describe_fn: Callable | None = None,
        metrics_fn: Callable | None = None,
    ) -> None:
        cfg = pfc.FROZEN_POLISH_CONFIG
        self.mode = cfg["mode"]
        self.max_pcp_steps = int(cfg["max_pcp_steps"])
        self.min_polish_rem = int(cfg["min_polish_rem"])
        self.phys_max_excursion = int(cfg["phys_max_excursion"])
        self.escape = dict(escape) if escape else None
        self.describe_fn = describe_fn
        self.metrics_fn = metrics_fn or ctl.compute_physics_metrics
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        t0 = time.process_time()
        pcp_ctl = pcp.PixelCodeSEMController()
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
        proxy = _HoldStopSim(sim, prior, self.metrics_fn)

        fired = 0
        rem_at_converge = -1
        n_probes = 0
        improved = 0
        if not sim.done:
            ctl.PhysicsAFASController(max_excursion=self.phys_max_excursion)(proxy, prior=prior)
            rem_at_converge = int(sim.steps_remaining) if not sim.done else -1
            esc = self.escape
            if esc and not sim.done and rem_at_converge >= int(esc["min_rem"]):
                fired = 1
                best_pos = max(prior, key=lambda p: prior[p].score)
                best_score = prior[best_pos].score
                cands = escape_candidates(best_pos, list(prior), int(esc["radius"]), tuple(esc["axes"]))
                for c in cands:
                    if c in prior:
                        continue
                    if sim.done or sim.steps_remaining <= 2:
                        break
                    _img, done, _ = proxy.move_to(*c)
                    if done:
                        break
                    n_probes += 1
                    if prior[c].score > best_score:
                        improved = 1
                        if esc["early_exit"]:
                            break
                if not sim.done:
                    ctl.PhysicsAFASController(max_excursion=self.phys_max_excursion)(proxy, prior=prior)
        if not sim.done:
            sim.stop()

        self.last_stats = {
            "pcp_steps": pcp_steps_used,
            "total_steps": int(sim.steps),
            "handoff_reason": henv.handoff_reason,
            "rem_at_converge": rem_at_converge,
            "escape_fired": fired,
            "escape_probes": n_probes,
            "escape_improved": improved,
            "policy_cpu_s": time.process_time() - t0,
        }
        return self.last_stats


class UnifiedThreeRegimeController:
    """One budget-aware controller: polish for total budget < 38, System-1 for >= 38."""

    name = "unified_3regime"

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
        escape: dict[str, Any] | None = None,
        compute_stop_heads: bool = False,
    ) -> None:
        self.polish = PCPPolishEscapeController(escape=escape, describe_fn=describe_fn, metrics_fn=metrics_fn)
        # RegimeFusion with threshold 0 always takes its System-1 branch, and picks the
        # System-1 cap bucket from total_budget (>= 38 -> cap-50 bucket).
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
        assert steps0 == 1, f"Expected fresh reset episode (steps==1), got {steps0}"
        total_budget = steps0 + rem0
        if total_budget >= UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET:
            st = self.system1.run(sim)
            self.last_stats = {"branch": "system1_b2a1ae4", "sub_route": st["sub_route"],
                               "harness_stop": st["harness_stop"], "escape_fired": 0}
        else:
            st = self.polish.run(sim)
            self.last_stats = {"branch": "pcp_phys_polish", "sub_route": st["handoff_reason"],
                               "harness_stop": 0, "escape_fired": st["escape_fired"]}
        return self.last_stats
