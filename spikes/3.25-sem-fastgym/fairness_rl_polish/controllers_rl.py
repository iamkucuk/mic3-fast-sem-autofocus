"""RL coarse stage + the same PhysicsAFAS polish as PCP-C3 -> PhysicsAFAS Polish (fairness control).

Pre-registered in ``PREREG.md``. Two controllers, both reading only ``sim.image``,
``sim.rel_pos``, ``sim.steps_remaining`` and ``sim.done``:

- ``RLPhysicsPolishController``: Stage 1 is the upstream RL policy's action loop (as in
  ``../experiments.py::rl_rtb`` / ``rl_raw``); it hands off when ``steps_remaining <= 1`` or when
  the policy chooses STOP, never calling ``sim.stop()``. Stage 2 is
  ``PhysicsAFASController(max_excursion=6)(sim, prior=prior)`` exactly as in
  ``../pcp_fusion/controllers.py::PCPPhysicsPolishController.run`` (config
  ``full_then_polish_r1_me6``).
- ``rl_rtb_lminms``: ``../experiments.py::rl_rtb`` with "best" scored by the PhysicsAFAS
  ``lmin_ms`` score (``compute_physics_metrics(img).score``) instead of the policy feature.

``compute_physics_metrics`` is always called through the ``controller`` module attribute so the
table-driven simulator's feature patch applies; on raw images the real function runs.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

import controller as ctl  # noqa: E402

Pos = tuple[int, int, int]
AXIS_MAP = {"Z": 0, "X": 1, "Y": 2}

# Same Stage-2 settings as ../pcp_fusion/controllers.py FROZEN_POLISH_CONFIG (full_then_polish_r1_me6).
MIN_POLISH_REM = 1
PHYS_MAX_EXCURSION = 6


def _move(pol: Any, act: int) -> list[int]:
    ax, delta = pol.moves[act]
    d = [0, 0, 0]
    d[AXIS_MAP[ax]] = delta
    return d


class RLPhysicsPolishController:
    """Upstream RL coarse stage -> PhysicsAFAS polish (same hand-off and reserve as the PCP track)."""

    name = "rl_phys_polish"

    def __init__(self, policy: Any, builder_cls: Any) -> None:
        self.policy = policy
        self.builder_cls = builder_cls
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        pol = self.policy
        builder = self.builder_cls(pol.meta)
        last = None
        img = sim.image
        prior: dict[Pos, ctl.PhysicsMetrics] = {tuple(int(v) for v in sim.rel_pos): ctl.compute_physics_metrics(img)}
        feats = pol.features(img)
        reason = "sim_done_in_rl"

        # Stage 1: RL action loop; hand off instead of stopping.
        while not sim.done:
            if sim.steps_remaining <= MIN_POLISH_REM:
                reason = "budget_reserve"
                break
            obs = builder.build(feats, last_action=last)
            act = pol.act(obs)
            if act == pol.stop_action:
                reason = "rl_stop"
                break
            img, done, _ = sim.step(*_move(pol, act))
            last = act
            if done:
                break
            pos = tuple(int(v) for v in sim.rel_pos)
            if pos not in prior:
                prior[pos] = ctl.compute_physics_metrics(img)
            feats = pol.features(img)
        s1_steps = int(sim.steps)

        # Stage 2: PhysicsAFAS polish seeded with every Stage-1 frame (as PCPPhysicsPolishController.run).
        if not sim.done:
            phys_ctl = ctl.PhysicsAFASController(max_excursion=PHYS_MAX_EXCURSION)
            phys_ctl(sim, prior=prior)
        if not sim.done:
            sim.stop()

        self.last_stats = {"s1_steps": s1_steps, "handoff_reason": reason, "prior_frames": len(prior)}
        return self.last_stats


def rl_rtb_lminms(sim: Any, policy: Any, builder_cls: Any) -> dict[str, Any]:
    """``experiments.rl_rtb`` with best = highest ``lmin_ms`` score (strict >, 1-step reserve)."""
    pol = policy
    builder = builder_cls(pol.meta)
    last = None
    img = sim.image
    feats = pol.features(img)
    best_pos, best_val = sim.rel_pos, float(ctl.compute_physics_metrics(img).score)
    s1_steps = None
    while not sim.done:
        if sim.steps_remaining <= 1:
            s1_steps = int(sim.steps)
            if sim.rel_pos != best_pos and sim.steps_remaining >= 1:
                sim.move_to(*best_pos)
            if not sim.done:
                sim.stop()
            return {"s1_steps": s1_steps, "handoff_reason": "budget_reserve"}
        obs = builder.build(feats, last_action=last)
        act = pol.act(obs)
        if act == pol.stop_action:
            sim.stop()
            return {"s1_steps": int(sim.steps), "handoff_reason": "rl_stop"}
        img, done, _ = sim.step(*_move(pol, act))
        last = act
        if done:
            return {"s1_steps": int(sim.steps), "handoff_reason": "sim_done_in_rl"}
        feats = pol.features(img)
        sc = float(ctl.compute_physics_metrics(img).score)
        if sc > best_val:
            best_pos, best_val = sim.rel_pos, sc
    return {"s1_steps": int(sim.steps), "handoff_reason": "sim_done_in_rl"}
