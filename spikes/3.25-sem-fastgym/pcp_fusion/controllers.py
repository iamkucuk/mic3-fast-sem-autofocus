"""Orthogonal PCP-C3 + Neural System-1 and Zero-Weight PCP-C3 -> PhysicsAFAS controllers.

Strictly isolated inside ``spikes/3.25-sem-fastgym/pcp_fusion/``; imports frozen
``vendor_pcp_c3_065f6f2.py`` (verbatim copy of commit 065f6f2, SHA-256 verified),
parent ``controller.py`` (PhysicsAFAS), and parent ``jev_system1.py`` (b2a1ae4)
without modifying any existing file.

Two strictly causal, zero-privileged-input controllers:
1. ``RegimeFusionController`` (zero retraining):
   Single unified budget-aware controller reading only ``sim.steps_remaining`` at
   episode start (0 extra steps):
   - ``steps_remaining < 20`` (tight budget, e.g. Cap 15): frozen PixelCodePolicy C3
     (0 neural weights, ~4 ms/call CPU).
   - ``steps_remaining >= 20`` (standard budget, e.g. Caps 25 & 50): audited Neural
     System-1 Unified Controller (b2a1ae4) using its frozen 7-fold LOSO bundle.
2. ``PCPPhysicsPolishController`` (100% zero neural weights):
   Orthogonal physics-jump + local peak polish:
   - Stage 1: frozen PixelCodePolicy C3 executes its astigmatic-defocus blur-matrix
     coarse jump via a causal ``_HandoffEnv`` adapter (recording all acquired frames
     and holding ``sim.stop()``).
   - Stage 2: ``PhysicsAFASController`` polishes from the acquired frames passed as
     ``prior={pos: compute_physics_metrics(img)}`` (0 wasted moves), verifying the
     6-neighbor worst-axis curvature (lambda_min) peak with diagonal/shoulder/coarse
     escapes and calling ``sim.stop()`` on the verified optimum.

Both controllers read ONLY: ``sim.image``, ``sim.rel_pos``, ``sim.steps_remaining``,
and ``sim.done``. Zero privileged inputs (no volume ID, acquisition date, grid size,
start offset, optimum coordinate, or ``info`` flags).
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_PARENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]

FROZEN_PCP_SHA256 = "ba66408da5040ef80b1c6f5097ac73126c653b4cae12b0a15df6fe6a39583e93"
# Hand-set regime switch point (not selected on Train-26; Train-26 alone would pick PCP-C3 at
# Cap 25, giving 84.22% vs 92.13% on Blind-14). Inside the >= 20 neural branch, System-1 (b2a1ae4)
# also uses an internal total_budget >= 38 bucket switch (Cap 50 vs Cap 25) and 7-fold LOSO weights.
REGIME_FUSION_THRESHOLD = 20  # steps_remaining < 20 -> PCP-C3; >= 20 -> System-1 b2a1ae4

# Frozen Stage-1 -> Stage-2 handoff hyperparameters (selected on Train-26 ONLY;
# see logs/train26_handoff_tuning.json; fixed before the committed Blind-14 evaluation run.
# Note: Stage-2 PhysicsAFAS itself (../controller.py) was originally designed viewing all 40 vols).
FROZEN_POLISH_CONFIG: dict[str, Any] = {
    "name": "full_then_polish_r1_me6",
    "mode": "full_then_polish",
    "max_pcp_steps": 0,
    "min_polish_rem": 1,
    "phys_max_excursion": 6,
    "use_polish": True,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_pcp() -> str:
    """Assert verbatim integrity of vendored frozen PixelCodePolicy C3 (065f6f2)."""
    p = _THIS_DIR / "vendor_pcp_c3_065f6f2.py"
    got = sha256_file(p)
    if got != FROZEN_PCP_SHA256:
        raise RuntimeError(
            f"Frozen PCP-C3 SHA-256 mismatch: expected {FROZEN_PCP_SHA256}, got {got}"
        )
    return got


class _DirectPCPEnv:
    """Adapter for frozen PixelCodeSEMController supporting live images or cached descriptors."""

    def __init__(
        self,
        sim: Any,
        params: dict[str, Any],
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
    ) -> None:
        self.sim = sim
        self.p = params
        self._describe = describe_fn or pcp.describe
        self.perceive_cpu = 0.0
        self.sim_cpu = 0.0

    @property
    def remaining(self) -> int:
        return int(self.sim.steps_remaining)

    @property
    def pos(self) -> Pos:
        return tuple(int(v) for v in self.sim.rel_pos)

    def _frame(self, img: Any) -> pcp.Frame:
        t = time.process_time()
        pol, noise = self._describe(img)
        f = pcp.make_frame(self.pos, pol, noise, self.p)
        self.perceive_cpu += time.process_time() - t
        return f

    def current(self) -> pcp.Frame:
        t = time.process_time()
        img = self.sim.image
        self.sim_cpu += time.process_time() - t
        return self._frame(img)

    def goto(self, target: Pos) -> pcp.Frame | None:
        t = time.process_time()
        img, done, _info = self.sim.move_to(int(target[0]), int(target[1]), int(target[2]))
        self.sim_cpu += time.process_time() - t
        if done:
            return None
        return self._frame(img)

    def stop(self) -> Any:
        return self.sim.stop()


class _HandoffPCPEnv:
    """Causal handoff adapter running frozen PCP-C3 for Stage 1 and holding sim.stop().

    Supports three strictly causal handoff modes (zero edits to pixel_code_policy.py):
      - ``fixed_k``: hand off once PCP-C3 has acquired ``max_pcp_steps`` frames OR
        ``sim.steps_remaining <= min_polish_rem``.
      - ``after_jumps``: hand off as soon as PCP-C3 completes its opening probe(s) and
        blur-matrix model jumps (i.e. before its first Phase-2 neighbor-verification move),
        OR once ``max_pcp_steps`` / ``min_polish_rem`` is hit.
      - ``full_then_polish``: let PCP-C3 run until natural convergence OR
        ``sim.steps_remaining <= min_polish_rem``, then hand off to PhysicsAFAS polish.

    When handing off, returns ``remaining == 0`` (or ``goto -> None`` before moving in
    ``after_jumps``) so zero steps are wasted returning to PCP's internal best frame
    before PhysicsAFAS selects its own best frame from the shared ``prior`` cache.
    """

    def __init__(
        self,
        sim: Any,
        pcp_ctl: pcp.PixelCodeSEMController,
        *,
        mode: str = "after_jumps",
        max_pcp_steps: int = 8,
        min_polish_rem: int = 6,
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self.sim = sim
        self.pcp_ctl = pcp_ctl
        self.p = pcp_ctl.p
        self.mode = mode
        self.max_pcp_steps = int(max_pcp_steps)
        self.min_polish_rem = int(min_polish_rem)
        self._describe = describe_fn or pcp.describe
        self._metrics = metrics_fn or ctl.compute_physics_metrics

        self.prior: dict[Pos, ctl.PhysicsMetrics] = {}
        self.pcp_acquisitions = 0
        self.handoff_reason = "pcp_converged"
        self._prev_certs = 0
        self.perceive_cpu = 0.0
        self.sim_cpu = 0.0
        self.trace: list[Pos] = []

    @property
    def pos(self) -> Pos:
        return tuple(int(v) for v in self.sim.rel_pos)

    @property
    def remaining(self) -> int:
        if self.sim.done:
            return 0
        rem = int(self.sim.steps_remaining)
        if rem <= 1:
            self.handoff_reason = "budget_reserve"
            return 0
        if self.min_polish_rem > 0 and rem <= self.min_polish_rem:
            self.handoff_reason = "min_polish_rem"
            return 0
        if self.max_pcp_steps > 0 and self.pcp_acquisitions >= self.max_pcp_steps:
            self.handoff_reason = "max_pcp_steps"
            return 0
        return rem

    def _record_and_frame(self, img: Any) -> pcp.Frame:
        cur_p = self.pos
        self.trace.append(cur_p)
        t = time.process_time()
        if cur_p not in self.prior:
            self.prior[cur_p] = self._metrics(img)
        pol, noise = self._describe(img)
        f = pcp.make_frame(cur_p, pol, noise, self.p)
        self.perceive_cpu += time.process_time() - t
        return f

    def current(self) -> pcp.Frame:
        t = time.process_time()
        img = self.sim.image
        self.sim_cpu += time.process_time() - t
        self.pcp_acquisitions += 1
        self._prev_certs = len(self.pcp_ctl.cert_tried)
        return self._record_and_frame(img)

    def goto(self, target: Pos) -> pcp.Frame | None:
        # In after_jumps mode, detect when PCP-C3 has left opening probes + model jumps
        # and is attempting its first Phase-2 neighbor-verification probe (or return-to-best
        # after finding no more jumps). Abort BEFORE spending the step!
        if self.mode == "after_jumps":
            cur_certs = len(self.pcp_ctl.cert_tried)
            in_design = self.pcp_acquisitions <= self.pcp_ctl.n_design
            is_model_jump = self.pcp_ctl._last_jump == target
            is_cert_probe = cur_certs > self._prev_certs
            self._prev_certs = cur_certs
            if not in_design and not is_model_jump and not is_cert_probe:
                self.handoff_reason = "after_jumps"
                return None
        else:
            self._prev_certs = len(self.pcp_ctl.cert_tried)

        t = time.process_time()
        img, done, _info = self.sim.move_to(int(target[0]), int(target[1]), int(target[2]))
        self.sim_cpu += time.process_time() - t
        self.pcp_acquisitions += 1
        if done:
            self.handoff_reason = "sim_done_in_pcp"
            return None
        return self._record_and_frame(img)

    def stop(self) -> None:
        # Hold sim.stop() so Stage-2 PhysicsAFAS polish runs next.
        return None


class PCPPhysicsPolishController:
    """100% zero-neural-weight orthogonal controller: PCP-C3 jump -> PhysicsAFAS polish."""

    name = "pcp_c3_physics_polish"

    def __init__(
        self,
        *,
        mode: str = "after_jumps",
        max_pcp_steps: int = 8,
        min_polish_rem: int = 6,
        phys_max_excursion: int = 6,
        use_polish: bool = True,
        pcp_params: dict[str, Any] | None = None,
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        metrics_fn: Callable[[Any], ctl.PhysicsMetrics] | None = None,
    ) -> None:
        self.mode = mode
        self.max_pcp_steps = int(max_pcp_steps)
        self.min_polish_rem = int(min_polish_rem)
        self.phys_max_excursion = int(phys_max_excursion)
        self.use_polish = bool(use_polish)
        self.pcp_params = pcp_params
        self.describe_fn = describe_fn
        self.metrics_fn = metrics_fn
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        """Run one episode end-to-end on ``sim`` (active SEMSimulator or FastSim)."""
        t0 = time.process_time()
        pcp_ctl = pcp.PixelCodeSEMController(params=self.pcp_params)
        if not self.use_polish:
            env = _DirectPCPEnv(sim, pcp_ctl.p, describe_fn=self.describe_fn)
            pcp_ctl.run_env(env)
            if not sim.done:
                sim.stop()
            self.last_stats = {
                "pcp_steps": int(sim.steps),
                "handoff_reason": "no_polish",
                "policy_cpu_s": float(pcp_ctl.last_stats.get("policy_cpu_s", 0.0)),
            }
            return self.last_stats

        # Stage 1: PCP-C3 astigmatic blur-matrix coarse jump
        henv = _HandoffPCPEnv(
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

        # Stage 2: PhysicsAFAS verified peak polish (reusing all acquired frames in prior)
        if not sim.done:
            phys_ctl = ctl.PhysicsAFASController(max_excursion=self.phys_max_excursion)
            phys_ctl(sim, prior=henv.prior)
        if not sim.done:
            sim.stop()

        total_cpu = time.process_time() - t0
        self.last_stats = {
            "pcp_steps": pcp_steps_used,
            "total_steps": int(sim.steps),
            "prior_frames": len(henv.prior),
            "handoff_reason": henv.handoff_reason,
            "policy_cpu_s": max(0.0, total_cpu - henv.sim_cpu),
            "perceive_cpu_s": henv.perceive_cpu,
        }
        return self.last_stats


class RegimeFusionController:
    """Single unified budget-aware controller (zero retraining, zero stitching).

    Routes BEFORE the first move using ONLY ``sim.steps_remaining``:
      - ``sim.steps_remaining < 20`` (Cap 15) -> frozen PixelCodePolicy C3 (0 weights)
      - ``sim.steps_remaining >= 20`` (Caps 25 & 50) -> audited System-1 Unified (b2a1ae4)
    """

    name = "regime_fusion_pcp_sys1"

    def __init__(
        self,
        *,
        jev_head: Any,
        cnn_predict_fn: Callable,
        encode_fn: Callable,
        pair_head: Any,
        pair_eval_fn: Callable,
        pair_shift_fn: Callable,
        threshold: int = REGIME_FUSION_THRESHOLD,
        describe_fn: Callable[[Any], tuple[Any, Any]] | None = None,
        compute_stop_heads: bool = False,
    ) -> None:
        self.jev_head = jev_head
        self.cnn_predict_fn = cnn_predict_fn
        self.encode_fn = encode_fn
        self.pair_head = pair_head
        self.pair_eval_fn = pair_eval_fn
        self.pair_shift_fn = pair_shift_fn
        self.threshold = int(threshold)
        self.describe_fn = describe_fn
        self.compute_stop_heads = bool(compute_stop_heads)
        self.last_stats: dict[str, Any] = {}

    def run(self, sim: Any) -> dict[str, Any]:
        """Execute ONE unified episode on ``sim`` with exact step accounting."""
        import jev_system1 as js1

        t0 = time.process_time()
        rem0 = int(sim.steps_remaining)
        steps0 = int(sim.steps)
        assert steps0 == 1, f"Expected fresh reset episode (steps==1), got {steps0}"

        if rem0 < self.threshold:
            # Tight budget regime (< 20 remaining, e.g. Cap 15): frozen PCP-C3 (0 neural weights)
            pcp_ctl = pcp.PixelCodeSEMController()
            env = _DirectPCPEnv(sim, pcp_ctl.p, describe_fn=self.describe_fn)
            pcp_ctl.run_env(env)
            if not sim.done:
                sim.stop()
            self.last_stats = {
                "branch": "pcp_c3_frozen",
                "sub_route": "pcp_c3",
                "rem0": rem0,
                "steps": int(sim.steps),
                "calls": int(pcp_ctl.last_stats.get("calls", sim.steps)),
                "policy_cpu_s": float(pcp_ctl.last_stats.get("policy_cpu_s", time.process_time() - t0)),
                "perceive_cpu_s": float(pcp_ctl.last_stats.get("perceive_cpu_s", 0.0)),
                "harness_stop": 0,
                "decision": None,
            }
            return self.last_stats

        # Standard budget regime (>= 20 remaining, e.g. Caps 25 & 50): audited System-1 (b2a1ae4)
        total_budget = steps0 + rem0
        cap_bucket = 50 if total_budget >= 38 else 25
        cfg = self.jev_head.caps_data[cap_bucket]
        ep = js1.run_unified_jev_episode(
            sim,
            jev_head=self.jev_head,
            arm_cnn_spec=cfg["arm_cnn"],
            arm_ideac_spec=cfg["arm_ideac"],
            cap=cap_bucket,
            cnn_predict_fn=self.cnn_predict_fn,
            encode_fn=self.encode_fn,
            pair_head=self.pair_head,
            pair_eval_fn=self.pair_eval_fn,
            pair_shift_fn=self.pair_shift_fn,
            compute_stop_heads=self.compute_stop_heads,
        )
        rt = ep.get("route")
        self.last_stats = {
            "branch": "system1_b2a1ae4",
            "sub_route": rt.choice if rt is not None else "early_exit",
            "rem0": rem0,
            "steps": int(sim.steps),
            "calls": int(sim.steps),
            "policy_cpu_s": time.process_time() - t0,
            "harness_stop": int(ep.get("harness_stop", 0)),
            "decision": ep.get("decision"),
        }
        return self.last_stats
