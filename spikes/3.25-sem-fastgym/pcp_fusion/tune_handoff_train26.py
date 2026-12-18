#!/usr/bin/env python3
"""Strictly Train-26-ONLY handoff tuning for PCP-C3 -> PhysicsAFAS Polish (0 neural weights).

NEVER loads or touches any Blind-14 volume (vol_18..vol_31). Selects and freezes
a single unified zero-neural-weight handoff configuration across Caps 50, 25, 15
strictly on Train-26 (vol_01..17, vol_32..40; 15,140 starts) before blind evaluation.

CPU-only (forces single-threaded BLAS/OpenMP per worker; zero GPU touch).
"""

from __future__ import annotations

import os

for _v in (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "" if _v == "CUDA_VISIBLE_DEVICES" else "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_PARENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BLIND14_SET = frozenset(f"vol_{i:02d}" for i in range(18, 32))
TRAIN26_VOLS = tuple(f"vol_{i:02d}" for i in range(1, 41) if f"vol_{i:02d}" not in BLIND14_SET)
CAPS = (50, 25, 15)

assert len(TRAIN26_VOLS) == 26
assert all(v not in BLIND14_SET for v in TRAIN26_VOLS)

CANDIDATES: list[dict[str, Any]] = [
    # Baseline: standalone PCP-C3 (no PhysicsAFAS polish)
    {"name": "pcp_c3_standalone", "mode": "none", "max_pcp_steps": 0, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": False},
    # Family A: Fixed PCP-C3 coarse jump budget K steps, then PhysicsAFAS polish
    {"name": "fixed_k4_me6", "mode": "fixed_k", "max_pcp_steps": 4, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "fixed_k5_me6", "mode": "fixed_k", "max_pcp_steps": 5, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "fixed_k6_me6", "mode": "fixed_k", "max_pcp_steps": 6, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "fixed_k7_me6", "mode": "fixed_k", "max_pcp_steps": 7, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "fixed_k8_me6", "mode": "fixed_k", "max_pcp_steps": 8, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "fixed_k10_me6", "mode": "fixed_k", "max_pcp_steps": 10, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "fixed_k6_me3", "mode": "fixed_k", "max_pcp_steps": 6, "min_polish_rem": 0, "phys_max_excursion": 3, "use_polish": True},
    {"name": "fixed_k8_me3", "mode": "fixed_k", "max_pcp_steps": 8, "min_polish_rem": 0, "phys_max_excursion": 3, "use_polish": True},
    # Family B: Phase-triggered after blur-matrix jumps complete (+ step/reserve guards)
    {"name": "after_jumps_k6_r6_me6", "mode": "after_jumps", "max_pcp_steps": 6, "min_polish_rem": 6, "phys_max_excursion": 6, "use_polish": True},
    {"name": "after_jumps_k8_r6_me6", "mode": "after_jumps", "max_pcp_steps": 8, "min_polish_rem": 6, "phys_max_excursion": 6, "use_polish": True},
    {"name": "after_jumps_k8_r0_me6", "mode": "after_jumps", "max_pcp_steps": 8, "min_polish_rem": 0, "phys_max_excursion": 6, "use_polish": True},
    {"name": "after_jumps_k10_r4_me6", "mode": "after_jumps", "max_pcp_steps": 10, "min_polish_rem": 4, "phys_max_excursion": 6, "use_polish": True},
    {"name": "after_jumps_k8_r6_me3", "mode": "after_jumps", "max_pcp_steps": 8, "min_polish_rem": 6, "phys_max_excursion": 3, "use_polish": True},
    {"name": "after_jumps_k8_r0_me3", "mode": "after_jumps", "max_pcp_steps": 8, "min_polish_rem": 0, "phys_max_excursion": 3, "use_polish": True},
    # Family C: Full PCP-C3 until natural convergence OR rem <= R, then PhysicsAFAS polish
    {"name": "full_then_polish_r1_me6", "mode": "full_then_polish", "max_pcp_steps": 0, "min_polish_rem": 1, "phys_max_excursion": 6, "use_polish": True},
    {"name": "full_then_polish_r4_me6", "mode": "full_then_polish", "max_pcp_steps": 0, "min_polish_rem": 4, "phys_max_excursion": 6, "use_polish": True},
    {"name": "full_then_polish_r6_me6", "mode": "full_then_polish", "max_pcp_steps": 0, "min_polish_rem": 6, "phys_max_excursion": 6, "use_polish": True},
    {"name": "full_then_polish_r8_me6", "mode": "full_then_polish", "max_pcp_steps": 0, "min_polish_rem": 8, "phys_max_excursion": 6, "use_polish": True},
    {"name": "full_then_polish_r4_me3", "mode": "full_then_polish", "max_pcp_steps": 0, "min_polish_rem": 4, "phys_max_excursion": 3, "use_polish": True},
    {"name": "full_then_polish_r6_me3", "mode": "full_then_polish", "max_pcp_steps": 0, "min_polish_rem": 6, "phys_max_excursion": 3, "use_polish": True},
]


class CachedPCPPhysSim:
    """Bit-identical open-world SEMSimulator twin backed by precomputed (pol, noise, phys)."""

    def __init__(self, offsets: np.ndarray, half: tuple[int, int, int], max_steps: int, margin: int = 2) -> None:
        self.half = half
        self.margin = margin
        self.max_steps = int(max_steps)
        self.index = {tuple(int(v) for v in o): i for i, o in enumerate(offsets)}
        self._start = (0, 0, 0)
        self._pos = (0, 0, 0)
        self._img_pos = (0, 0, 0)
        self._steps = 1
        self._done = False
        self._outcome: str | None = None
        self.path_l1 = 0

    def reset(self, start: tuple[int, int, int]) -> int:
        self._start = tuple(int(v) for v in start)
        self._pos = self._start
        self._img_pos = self._start
        self._steps = 1
        self._done = False
        self._outcome = None
        self.path_l1 = 0
        return self.image

    @property
    def rel_pos(self) -> tuple[int, int, int]:
        return (self._pos[0] - self._start[0], self._pos[1] - self._start[1], self._pos[2] - self._start[2])

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - self._steps)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def image(self) -> int:
        return self.index[self._img_pos]

    def _inside_open(self, o: tuple[int, int, int]) -> bool:
        return all(abs(o[a]) <= self.half[a] + self.margin for a in range(3))

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._done:
            raise RuntimeError("episode already done")
        if self._steps >= self.max_steps:
            self._done, self._outcome = True, "truncated"
            return self.image, True, {}
        tgt = (self._pos[0] + int(dz), self._pos[1] + int(dx), self._pos[2] + int(dy))
        self.path_l1 += abs(int(dz)) + abs(int(dx)) + abs(int(dy))
        self._steps += 1
        if not self._inside_open(tgt):
            self._pos = tgt
            self._done, self._outcome = True, "left_area"
            return self.image, True, {}
        self._pos = tgt
        self._img_pos = tgt
        return self.image, False, {}

    def move_to(self, rz: int, rx: int, ry: int):
        cur = self.rel_pos
        return self.step(int(rz) - cur[0], int(rx) - cur[1], int(ry) - cur[2])

    def stop(self) -> str | None:
        if not self._done:
            self._done = True
            self._outcome = "success" if self._pos == (0, 0, 0) else "wrong_stop"
        return self._outcome


def _eval_volume_train26(task: tuple[str, str]) -> dict[str, Any]:
    vid, cache_dir_s = task
    if vid in BLIND14_SET:
        raise RuntimeError(f"STRICT BLIND VIOLATION: {vid} must never enter Train-26 tuning!")

    for _p in (str(_THIS_DIR), str(_PARENT_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import controller as ctl
    import controllers as pfc
    import vendor_pcp_c3_065f6f2 as pcp

    d = np.load(Path(cache_dir_s) / f"{vid}.npz")
    offsets = d["offsets"]
    half = tuple(int(v) for v in d["half"])
    pols = d["pol"]
    noises = d["noise"]
    phys_arr = d["phys"]

    metrics_list = [
        ctl.PhysicsMetrics(
            score=float(r[0]), coarse_score=float(r[1]), lmax_score=float(r[2]),
            ellipticity=float(r[3]), major_angle_rad=float(r[4]),
            scale_scores=(float(r[5]), float(r[6]), float(r[7])),
        )
        for r in phys_arr
    ]
    starts = sorted(
        tuple(int(v) for v in o)
        for o in offsets
        if all(abs(int(o[a])) <= half[a] for a in range(3))
    )

    # Bit-identical per-volume memoization for PCP make_frame / pair_blur / fit_blur_model
    orig_make = pcp.make_frame
    orig_pair = pcp.pair_blur
    orig_fit = pcp.fit_blur_model
    orig_phys = ctl.compute_physics_metrics

    parts_memo: dict[int, tuple] = {}
    pair_memo: dict[tuple[int, int], Any] = {}
    fit_memo: dict[tuple, Any] = {}

    def _describe_tok(tok: int):
        return (tok, noises[tok])

    def _make_memo(pos, pol_tok, noise, p):
        idx = int(pol_tok)
        t = parts_memo.get(idx)
        if t is None:
            f = orig_make(pos, pols[idx], float(noises[idx]), p)
            t = parts_memo[idx] = (f.s, f.var, f.K, f.lnn, f.band, f.ext)
        return pcp.Frame(tuple(int(v) for v in pos), *t)

    def _pair_memo(fa, fb, p):
        key = (id(fa.s), id(fb.s))
        r = pair_memo.get(key)
        if r is None:
            r = pair_memo[key] = orig_pair(fa, fb, p)
        return r

    def _fit_memo(pos, meas, ref, sT, sD, p, inits):
        key = (
            pos.tobytes(), meas.tobytes(), ref, sT.tobytes(), sD.tobytes(),
            tuple(np.asarray(i).tobytes() for i in inits),
        )
        r = fit_memo.get(key)
        if r is None:
            r = fit_memo[key] = orig_fit(pos, meas, ref, sT, sD, p, inits)
        return (None if r[0] is None else r[0].copy()), r[1]

    def _phys_tok(tok: Any, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
        if isinstance(tok, (int, np.integer)):
            return metrics_list[int(tok)]
        return orig_phys(tok, scales=scales, coarse_scales=coarse_scales)

    pcp.make_frame = _make_memo
    pcp.pair_blur = _pair_memo
    pcp.fit_blur_model = _fit_memo
    ctl.compute_physics_metrics = _phys_tok

    out: dict[str, dict[int, dict[str, int]]] = {}
    t0 = time.time()
    try:
        for cand in CANDIDATES:
            cname = cand["name"]
            out[cname] = {}
            ctrl = pfc.PCPPhysicsPolishController(
                mode=cand["mode"],
                max_pcp_steps=cand["max_pcp_steps"],
                min_polish_rem=cand["min_polish_rem"],
                phys_max_excursion=cand["phys_max_excursion"],
                use_polish=cand["use_polish"],
                describe_fn=_describe_tok,
                metrics_fn=_phys_tok,
            )
            for cap in CAPS:
                sim = CachedPCPPhysSim(offsets, half, max_steps=cap, margin=2)
                n = len(starts)
                succ = ws = tr = oob = w1 = s_steps = s_pcp = 0
                for st in starts:
                    sim.reset(st)
                    info = ctrl.run(sim)
                    oc = sim.outcome
                    if oc == "success":
                        succ += 1
                    elif oc == "wrong_stop":
                        ws += 1
                    elif oc == "truncated":
                        tr += 1
                    elif oc == "left_area":
                        oob += 1
                    fl1 = abs(sim._pos[0]) + abs(sim._pos[1]) + abs(sim._pos[2])
                    if fl1 <= 1:
                        w1 += 1
                    s_steps += int(sim.steps)
                    s_pcp += int(info.get("pcp_steps", 0))
                out[cname][cap] = {
                    "n": n, "success": succ, "wrong_stop": ws, "truncated": tr,
                    "left_area": oob, "within1": w1, "sum_steps": s_steps, "sum_pcp_steps": s_pcp,
                }
    finally:
        pcp.make_frame = orig_make
        pcp.pair_blur = orig_pair
        pcp.fit_blur_model = orig_fit
        ctl.compute_physics_metrics = orig_phys

    return {"volume": vid, "wall_s": round(time.time() - t0, 2), "results": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", type=Path, default=_THIS_DIR / "logs" / "train26_handoff_tuning.json")
    args = ap.parse_args()

    t0 = time.time()
    vids = sorted(TRAIN26_VOLS, key=lambda v: -(v in ("vol_14", "vol_15")))
    tasks = [(v, str(args.cache_dir)) for v in vids]

    vol_res: dict[str, dict[str, dict[int, dict[str, int]]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_eval_volume_train26, tasks):
            vol_res[r["volume"]] = r["results"]
            print(f"[{time.time()-t0:5.1f}s] {r['volume']} done ({r['wall_s']}s)", flush=True)

    summary = []
    for cand in CANDIDATES:
        cname = cand["name"]
        row: dict[str, Any] = {"config": cand, "caps": {}}
        exacts = []
        max_oob = 0.0
        for cap in CAPS:
            tot = {k: sum(vol_res[v][cname][cap][k] for v in TRAIN26_VOLS) for k in ("n", "success", "wrong_stop", "truncated", "left_area", "within1", "sum_steps", "sum_pcp_steps")}
            ex = tot["success"] / tot["n"]
            oob = tot["left_area"] / tot["n"]
            exacts.append(ex)
            max_oob = max(max_oob, oob)
            row["caps"][str(cap)] = {
                **tot,
                "exact": round(ex, 4),
                "oob_rate": round(oob, 4),
                "within1_rate": round(tot["within1"] / tot["n"], 4),
                "mean_steps": round(tot["sum_steps"] / tot["n"], 2),
                "mean_pcp_steps": round(tot["sum_pcp_steps"] / tot["n"], 2),
            }
        # Diagnostic Train-26 per-vol slice (vol_39, vol_12, vol_14, vol_16)
        row["diag_train26_vols_c50"] = {
            v: round(vol_res[v][cname][50]["success"] / vol_res[v][cname][50]["n"], 4)
            for v in ("vol_12", "vol_14", "vol_16", "vol_39")
        }
        row["mean_3cap_exact"] = round(sum(exacts) / 3.0, 4)
        row["max_oob_rate"] = round(max_oob, 4)
        summary.append(row)

    # Selection criterion fixed before the committed Blind-14 evaluation run:
    # best mean_3cap_exact among use_polish=True with max_oob_rate <= 0.025
    polish_cands = [r for r in summary if r["config"]["use_polish"] and r["max_oob_rate"] <= 0.025]
    best = max(polish_cands, key=lambda r: (r["mean_3cap_exact"], r["caps"]["50"]["exact"] + r["caps"]["25"]["exact"]))

    print("\n=== STRICT TRAIN-26 ONLY HANDOFF TUNING (15,140 starts; 0 Blind-14 volumes touched) ===")
    print(f"{'Candidate':26s} | {'Cap50':7s} {'OOB50':6s} | {'Cap25':7s} {'OOB25':6s} | {'Cap15':7s} {'OOB15':6s} | {'3CapAvg':7s} | {'v39':5s} {'v12':5s} {'v14':5s} {'v16':5s}")
    print("-" * 116)
    for r in summary:
        c50, c25, c15 = r["caps"]["50"], r["caps"]["25"], r["caps"]["15"]
        dv = r["diag_train26_vols_c50"]
        mark = " *" if r["config"]["name"] == best["config"]["name"] else ""
        print(
            f"{r['config']['name']:26s} | {c50['exact']:.4f}  {c50['oob_rate']:.4f} | "
            f"{c25['exact']:.4f}  {c25['oob_rate']:.4f} | {c15['exact']:.4f}  {c15['oob_rate']:.4f} | "
            f"{r['mean_3cap_exact']:.4f}  | {dv['vol_39']:.3f} {dv['vol_12']:.3f} {dv['vol_14']:.3f} {dv['vol_16']:.3f}{mark}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "split": "train26_only",
        "volumes": list(TRAIN26_VOLS),
        "blind14_touched": False,
        "selection_criterion": "max mean_3cap_exact among use_polish=True with max_oob_rate <= 0.025",
        "selected": best["config"],
        "candidates": summary,
        "wall_s": round(time.time() - t0, 2),
    }
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nSelected (Train-26 ONLY): {best['config']} -> wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
