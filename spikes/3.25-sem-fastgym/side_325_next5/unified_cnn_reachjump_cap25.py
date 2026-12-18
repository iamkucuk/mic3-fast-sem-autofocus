"""Frozen 3-regime Unified controller with Cap-25-only CNN-pm2 Reach-Clipped Warm-Start (side-325-next5).

Strictly causal budget switch reading ONLY ``total_budget = sim.steps + sim.steps_remaining``
at episode start (zero privileged inputs, zero edits to frozen components):
  - ``total_budget >= 38`` (Cap 50): unchanged ``System-1`` (``b2a1ae4``).
  - ``20 <= total_budget < 38`` (Cap 25): verbatim frozen ``PCPPolishCNNReachJumpController``
    imported from ``side_325_next4/unified_cnn_reachjump.py`` (SHA-256 verified at eval time).
  - ``total_budget < 20`` (Cap 15): unchanged ``PCPPolishEscapeController(escape=None)``
    (frozen ``PCP-C3 -> PhysicsAFAS``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_U3_DIR = _SPIKE_DIR / "unified_3regime"
_NEXT4_DIR = _SPIKE_DIR / "side_325_next4"
for _p in (str(_THIS_DIR), str(_NEXT4_DIR), str(_U3_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controllers as pfc  # noqa: E402
import controllers_u3 as u3  # noqa: E402
import unified_cnn_reachjump as ucr  # noqa: E402

UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET = u3.UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET  # 38
UNIFIED_CNN_WARMSTART_MIN_TOTAL_BUDGET = pfc.REGIME_FUSION_THRESHOLD    # 20


class UnifiedCNNReachJumpCap25Controller:
    """3-regime Unified controller: Cap 50 System-1, Cap 25 CNN-ReachJump+PCP+Polish, Cap 15 PCP+Polish."""

    name = "unified_3regime_cnn_reachjump_cap25"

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
        self.polish_cap15 = u3.PCPPolishEscapeController(
            escape=None,
            describe_fn=describe_fn,
            metrics_fn=metrics_fn,
        )
        self.polish_cap25_cnn = ucr.PCPPolishCNNReachJumpController(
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
        elif total_budget >= UNIFIED_CNN_WARMSTART_MIN_TOTAL_BUDGET:
            st = self.polish_cap25_cnn.run(sim)
            self.last_stats = {
                "branch": "pcp_cnn_reachjump_phys_polish",
                "sub_route": st["handoff_reason"],
                "harness_stop": 0,
            }
        else:
            st = self.polish_cap15.run(sim)
            self.last_stats = {
                "branch": "pcp_phys_polish",
                "sub_route": st["handoff_reason"],
                "harness_stop": 0,
            }
        return self.last_stats
