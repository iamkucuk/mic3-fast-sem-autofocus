#!/usr/bin/env python3
"""Train-26-only tuning of the zero-weight local-trap escape probe (see escape_prereg.json).

Never loads a Blind-14 volume file (vol_18..vol_31). Runs every pre-registered candidate
on every Train-26 start at caps 15, 25 and 50 on the bit-identical cached simulator
(``CachedPCPPhysSim``), checks that the escape-off candidate reproduces the committed
polish episodes exactly, applies the pre-registered gate and selection rule, and writes
``logs/train26_escape_tuning.json``.

CPU only: sets CUDA_VISIBLE_DEVICES="" and single-threaded BLAS in every worker.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BLIND14 = frozenset(f"vol_{i:02d}" for i in range(18, 32))
TRAIN26 = tuple(f"vol_{i:02d}" for i in range(1, 41) if f"vol_{i:02d}" not in BLIND14)
CAPS = (50, 25, 15)
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
PREREG = json.loads((_THIS_DIR / "escape_prereg.json").read_text())
CANDS = PREREG["candidates"]


def install_pcp_cache(pcp, ctl, d) -> tuple[list, Any]:
    """Bit-identical memoization used by ../pcp_fusion/tune_handoff_train26.py. Returns (metrics, restore)."""
    pols, noises, phys_arr = d["pol"], d["noise"], d["phys"]
    metrics_list = [
        ctl.PhysicsMetrics(
            score=float(r[0]), coarse_score=float(r[1]), lmax_score=float(r[2]),
            ellipticity=float(r[3]), major_angle_rad=float(r[4]),
            scale_scores=(float(r[5]), float(r[6]), float(r[7])),
        )
        for r in phys_arr
    ]
    orig = (pcp.make_frame, pcp.pair_blur, pcp.fit_blur_model, ctl.compute_physics_metrics)
    parts_memo: dict = {}
    pair_memo: dict = {}
    fit_memo: dict = {}

    def _make_memo(pos, pol_tok, noise, p):
        idx = int(pol_tok)
        t = parts_memo.get(idx)
        if t is None:
            f = orig[0](pos, pols[idx], float(noises[idx]), p)
            t = parts_memo[idx] = (f.s, f.var, f.K, f.lnn, f.band, f.ext)
        return pcp.Frame(tuple(int(v) for v in pos), *t)

    def _pair_memo(fa, fb, p):
        key = (id(fa.s), id(fb.s))
        r = pair_memo.get(key)
        if r is None:
            r = pair_memo[key] = orig[1](fa, fb, p)
        return r

    def _fit_memo(pos, meas, ref, sT, sD, p, inits):
        key = (pos.tobytes(), meas.tobytes(), ref, sT.tobytes(), sD.tobytes(),
               tuple(np.asarray(i).tobytes() for i in inits))
        r = fit_memo.get(key)
        if r is None:
            r = fit_memo[key] = orig[2](pos, meas, ref, sT, sD, p, inits)
        return (None if r[0] is None else r[0].copy()), r[1]

    def _phys_tok(tok, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
        if isinstance(tok, (int, np.integer)):
            return metrics_list[int(tok)]
        return orig[3](tok, scales=scales, coarse_scales=coarse_scales)

    pcp.make_frame, pcp.pair_blur, pcp.fit_blur_model = _make_memo, _pair_memo, _fit_memo
    ctl.compute_physics_metrics = _phys_tok

    def restore():
        pcp.make_frame, pcp.pair_blur, pcp.fit_blur_model, ctl.compute_physics_metrics = orig

    return metrics_list, restore


def _worker(task: tuple[str, str]) -> dict[str, Any]:
    vid, cache_dir = task
    if vid in BLIND14:
        raise RuntimeError(f"Blind-14 volume {vid} must not enter escape tuning")
    import controller as ctl
    import controllers_u3 as u3
    import vendor_pcp_c3_065f6f2 as pcp
    from tune_handoff_train26 import CachedPCPPhysSim

    t0 = time.time()
    d = np.load(Path(cache_dir) / f"{vid}.npz")
    offsets = d["offsets"]
    half = tuple(int(v) for v in d["half"])
    starts = sorted(tuple(int(v) for v in o) for o in offsets if all(abs(int(o[a])) <= half[a] for a in range(3)))
    metrics_list, restore = install_pcp_cache(pcp, ctl, d)
    noises = d["noise"]
    rows: dict[str, list] = {}
    try:
        for cand in CANDS:
            c = u3.PCPPolishEscapeController(
                escape=cand["escape"],
                describe_fn=lambda tok: (tok, noises[tok]),
                metrics_fn=ctl.compute_physics_metrics,
            )
            out = []
            for cap in CAPS:
                sim = CachedPCPPhysSim(offsets, half, max_steps=cap, margin=2)
                for st in starts:
                    sim.reset(st)
                    info = c.run(sim)
                    assert sim.done and 1 <= sim.steps <= cap
                    out.append((cap, st, OUT_MAP[sim.outcome], int(sim.steps), tuple(sim._pos),
                                info["escape_fired"], info["escape_improved"], info["escape_probes"]))
            rows[cand["name"]] = out
    finally:
        restore()
    return {"volume": vid, "rows": rows, "wall_s": round(time.time() - t0, 1)}


def load_committed_polish_train26() -> dict[tuple, tuple]:
    p = _PCP_DIR / "logs" / "pcp_polish_episodes.csv.gz"
    out = {}
    with gzip.open(p, "rt", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            vol = int(r[1])
            if f"vol_{vol:02d}" in BLIND14:
                continue
            out[(int(r[0]), vol, int(r[2]), int(r[3]), int(r[4]))] = (int(r[5]), int(r[6]), (int(r[10]), int(r[11]), int(r[12])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pcp-cache", type=Path, required=True, help="directory of per-volume PCP/physics npz caches")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=_THIS_DIR / "logs" / "train26_escape_tuning.json")
    ap.add_argument("--raw-pickle", type=Path, default=None, help="optional scratch dump of per-episode results")
    args = ap.parse_args()
    if args.workers > 16:
        raise SystemExit("at most 16 CPU workers")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = list(ex.map(_worker, [(v, str(args.pcp_cache)) for v in TRAIN26]))
    assert [r["volume"] for r in res] == list(TRAIN26)
    if args.raw_pickle:
        import pickle
        args.raw_pickle.parent.mkdir(parents=True, exist_ok=True)
        args.raw_pickle.write_bytes(pickle.dumps(res))

    # 1) Reproduction check of escape-off against the committed polish log.
    committed = load_committed_polish_train26()
    n_cmp = n_diff = 0
    for r in res:
        vol = int(r["volume"].split("_")[1])
        for cap, st, oc, steps, fin, *_ in r["rows"]["E0_off"]:
            n_cmp += 1
            if committed[(cap, vol, *st)] != (oc, steps, fin):
                n_diff += 1
    if n_cmp != len(committed) or n_diff:
        raise SystemExit(f"E0_off reproduction failed: {n_diff} diffs over {n_cmp} rows (committed {len(committed)})")

    # 2) Per-candidate counts and flips versus E0_off.
    ref = {}
    for r in res:
        for cap, st, oc, steps, fin, *_ in r["rows"]["E0_off"]:
            ref[(r["volume"], cap, st)] = (oc, steps, fin)
    summary: dict[str, Any] = {}
    for cand in CANDS:
        name = cand["name"]
        agg = {cap: Counter() for cap in CAPS}
        per_vol_gain = {cap: Counter() for cap in CAPS}
        for r in res:
            for cap, st, oc, steps, fin, fired, improved, probes in r["rows"][name]:
                a = agg[cap]
                ro = ref[(r["volume"], cap, st)]
                a["n"] += 1
                a["success"] += oc == 0
                a["left_area"] += oc == 3
                a["sum_steps"] += steps
                a["fired"] += fired
                a["improved"] += improved
                a["probes"] += probes
                a["changed"] += (oc, steps, fin) != ro
                if ro[0] == 0 and oc != 0:
                    a["hit_to_miss"] += 1
                    per_vol_gain[cap][r["volume"]] -= 1
                if ro[0] != 0 and oc == 0:
                    a["miss_to_hit"] += 1
                    per_vol_gain[cap][r["volume"]] += 1
        summary[name] = {
            "escape": cand["escape"],
            "caps": {str(cap): dict(agg[cap]) for cap in CAPS},
            "per_volume_net_gain": {str(cap): {k: v for k, v in sorted(per_vol_gain[cap].items()) if v} for cap in CAPS},
        }

    # 3) Gate and selection, exactly as pre-registered.
    base = summary["E0_off"]["caps"]

    def gate(name: str) -> tuple[bool, dict[str, bool]]:
        s = summary[name]["caps"]
        c50, c25, c15, b50 = s["50"], s["25"], s["15"], base["50"]
        checks = {
            "cap15_identical": c15.get("changed", 0) == 0,
            "cap25_zero_hit_to_miss": c25.get("hit_to_miss", 0) == 0,
            "cap50_left_area_not_up": c50.get("left_area", 0) <= b50.get("left_area", 0),
            "cap50_net_gain_ge_15": c50["success"] - b50["success"] >= 15,
            "cap50_regress_le_10pct": c50.get("hit_to_miss", 0) <= 0.10 * c50.get("miss_to_hit", 0),
        }
        return all(checks.values()), checks

    gates = {c["name"]: gate(c["name"]) for c in CANDS if c["escape"]}
    passing = [n for n, (ok, _) in gates.items() if ok]

    def rank_key(n: str):
        c50 = summary[n]["caps"]["50"]
        return (-c50["success"], c50["sum_steps"], summary[n]["escape"]["radius"])

    escape_names = [c["name"] for c in CANDS if c["escape"]]
    best_any = sorted(escape_names, key=rank_key)[0]
    selected = sorted(passing, key=rank_key)[0] if passing else None

    # 4) Stability: does the Train-26-best candidate stay best when one volume is left out?
    lovo_best = {}
    for drop in TRAIN26:
        def key_wo(n: str):
            g = summary[n]["per_volume_net_gain"]["50"]
            return (-(sum(g.values()) - g.get(drop, 0)), summary[n]["caps"]["50"]["sum_steps"], summary[n]["escape"]["radius"])
        b = sorted(escape_names, key=key_wo)[0]
        if b != best_any:
            lovo_best[drop] = b

    out = {
        "split": "train26_only",
        "blind14_touched": False,
        "volumes": list(TRAIN26),
        "prereg_file": "escape_prereg.json",
        "reproduction_check": {"rows_compared": n_cmp, "diffs": n_diff},
        "candidates": summary,
        "gates": {n: {"pass": ok, "checks": ch} for n, (ok, ch) in gates.items()},
        "train26_best_escape_candidate": best_any,
        "selected_and_adopted": selected,
        "lovo_best_changes": lovo_best,
        "wall_s": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for n in summary:
        c = summary[n]["caps"]
        print(f"{n:18s} " + " ".join(
            f"c{cap}:{c[str(cap)]['success']}/{c[str(cap)]['n']} h2m={c[str(cap)].get('hit_to_miss', 0)} "
            f"m2h={c[str(cap)].get('miss_to_hit', 0)} fired={c[str(cap)].get('fired', 0)}" for cap in CAPS))
    print("gates:", json.dumps({n: ok for n, (ok, _) in gates.items()}))
    print("train26-best:", best_any, "adopted:", selected, "LOVO changes:", lovo_best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
