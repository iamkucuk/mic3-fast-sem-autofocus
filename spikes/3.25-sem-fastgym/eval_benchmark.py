"""Reproducible 5-fold open-world benchmark runner for Challenge 3.25 (SEM-FASTGym).

Evaluates official baselines (classical search + bundled pretrained ONNX RL agent)
and our physics controller (no training; thresholds designed on all 40 volumes) (``controller.PhysicsAFASController``)
under the identical ``sem_fastgym.evaluate_controller`` / ``SEMSimulator`` protocol
(raw 388x388 uint8 micrographs, ``open_world_margin=2``, strict step accounting).

Usage::

    python spikes/3.25-sem-fastgym/eval_benchmark.py \
        --repo-root /tmp/mic3-spike-325 \
        --dataset-root /tmp/mic3-spike-325/data/sem_fastgym_v1 \
        --max-starts 64 --workers 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np


# Ensure local controller.py is importable in worker processes
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from controller import physics_afas_controller  # noqa: E402


# --------------------------------------------------------------------------- #
# Local re-implementations of upstream baselines on SEMSimulator (exact open-world steps)
# --------------------------------------------------------------------------- #

def _normvar(img: np.ndarray) -> float:
    f = img.astype(np.float64)
    mean = float(f.mean())
    return float(f.var()) / (max(mean, 1e-9) ** 2)


def _var_med3(img: np.ndarray) -> float:
    med = cv2.medianBlur(img, 3).astype(np.float64)
    return float(med.var())


def _polar_total_fn(img: np.ndarray) -> float:
    from sem_fastgym.features import PolarConfig, fft_polar_features

    cfg = PolarConfig(
        band_edges=(6, 13, 29, 63),
        n_slices=4,
        use_power=False,
        window=True,
        share_normalize=False,
        include_total=True,
        median_ksize=7,
        log_polar=False,
        total_only=True,
        lmin_first=False,
    )
    return float(fft_polar_features(img, polar=cfg)[0])


def _stop_at_start(sim: Any) -> None:
    sim.stop()


def _make_hill_climb(score_fn):
    """6-neighbour steepest-ascent hill climbing (step=1, budget-safe); local re-implementation of an upstream baseline."""

    def _run(sim: Any) -> None:
        cache: dict[tuple[int, int, int], float] = {}
        pos = tuple(int(v) for v in sim.rel_pos)
        cur = score_fn(sim.image)
        cache[pos] = cur
        best_pos, best_val = pos, cur

        while not sim.done and sim.steps_remaining > 1:
            nb_best, nb_val = pos, cur
            for axis in (0, 1, 2):
                for sgn in (-1, 1):
                    cand = list(pos)
                    cand[axis] += sgn
                    nb = (cand[0], cand[1], cand[2])
                    if nb in cache:
                        val = cache[nb]
                    else:
                        if sim.steps_remaining <= 1:
                            break
                        img, done, _ = sim.move_to(nb[0], nb[1], nb[2])
                        if done:
                            return
                        val = score_fn(img)
                        cache[nb] = val
                        if val > best_val:
                            best_val, best_pos = val, nb
                    if val > nb_val:
                        nb_val, nb_best = val, nb
                if sim.steps_remaining <= 1:
                    break
            if nb_best == pos:
                break
            pos, cur = nb_best, nb_val

        if not sim.done:
            if tuple(int(v) for v in sim.rel_pos) != best_pos and sim.steps_remaining >= 1:
                sim.move_to(best_pos[0], best_pos[1], best_pos[2])
            if not sim.done:
                sim.stop()

    return _run


def _coordinate_sweep_med3(sim: Any) -> None:
    """Fixed-step coordinate sweep (w=2, passes=1, med3 variance); local re-implementation, cited reference not verified."""
    cache: dict[tuple[int, int, int], float] = {}
    pos = list(int(v) for v in sim.rel_pos)
    v0 = _var_med3(sim.image)
    cache[tuple(pos)] = v0
    best_pos, best_val = tuple(pos), v0

    for axis in (0, 1, 2):
        here = pos[axis]
        best_x, best_xv = here, cache[tuple(pos)]
        for x in range(here - 2, here + 3):
            cand = list(pos)
            cand[axis] = x
            t = (cand[0], cand[1], cand[2])
            if t in cache:
                val = cache[t]
            else:
                if sim.steps_remaining <= 1:
                    break
                img, done, _ = sim.move_to(t[0], t[1], t[2])
                if done:
                    return
                val = _var_med3(img)
                cache[t] = val
                if val > best_val:
                    best_val, best_pos = val, t
            if val > best_xv:
                best_xv, best_x = val, x
        pos[axis] = best_x
        if sim.steps_remaining <= 1:
            break

    if not sim.done:
        if tuple(int(v) for v in sim.rel_pos) != best_pos and sim.steps_remaining >= 1:
            sim.move_to(best_pos[0], best_pos[1], best_pos[2])
        if not sim.done:
            sim.stop()


def _quadratic_line_search_polar(sim: Any) -> None:
    """Per-axis quadratic line search (offsets=(-2, 2), polar_total); local re-implementation of an upstream baseline."""
    cache: dict[tuple[int, int, int], float] = {}
    pos = list(int(v) for v in sim.rel_pos)
    v0 = _polar_total_fn(sim.image)
    cache[tuple(pos)] = v0
    best_pos, best_val = tuple(pos), v0
    visited = {tuple(pos)}

    for _ in range(12):
        moved = False
        for axis in (0, 1, 2):
            here = pos[axis]
            xs = [here, here - 2, here + 2]
            ys = []
            aborted = False
            for x in xs:
                cand = list(pos)
                cand[axis] = x
                t = (cand[0], cand[1], cand[2])
                if t in cache:
                    ys.append(cache[t])
                else:
                    if sim.steps_remaining <= 1:
                        aborted = True
                        break
                    img, done, _ = sim.move_to(t[0], t[1], t[2])
                    if done:
                        return
                    val = _polar_total_fn(img)
                    cache[t] = val
                    if val > best_val:
                        best_val, best_pos = val, t
                    ys.append(val)
            if aborted:
                break
            a, b, _ = np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 2)
            if a < -1e-12:
                target = -b / (2.0 * a)
                if not (min(xs) <= target <= max(xs)):
                    target = xs[int(np.argmax(ys))]
            else:
                target = xs[int(np.argmax(ys))]
            nxt = int(round(target))
            if nxt != here:
                pos[axis] = nxt
                moved = True
                t = tuple(pos)
                if t not in cache and sim.steps_remaining > 1:
                    img, done, _ = sim.move_to(t[0], t[1], t[2])
                    if done:
                        return
                    val = _polar_total_fn(img)
                    cache[t] = val
                    if val > best_val:
                        best_val, best_pos = val, t
        if not moved or tuple(pos) in visited or sim.steps_remaining <= 1:
            break
        visited.add(tuple(pos))

    if not sim.done:
        if tuple(int(v) for v in sim.rel_pos) != best_pos and sim.steps_remaining >= 1:
            sim.move_to(best_pos[0], best_pos[1], best_pos[2])
        if not sim.done:
            sim.stop()


_ONNX_POLICY = None
_AXIS_MAP = {"Z": 0, "X": 1, "Y": 2}


def _make_onnx_rl(bundle_dir: str):
    def _run(sim: Any) -> None:
        global _ONNX_POLICY
        if _ONNX_POLICY is None:
            from afas_rl_v2 import RLPolicy

            _ONNX_POLICY = RLPolicy(bundle_dir)
        from afas_rl_v2 import ObservationBuilder

        builder = ObservationBuilder(_ONNX_POLICY.meta)
        last_action = None
        while not sim.done:
            feats = _ONNX_POLICY.features(sim.image)
            obs = builder.build(feats, last_action=last_action)
            act = _ONNX_POLICY.act(obs)
            if act == _ONNX_POLICY.stop_action:
                sim.stop()
                return
            axis_name, delta = _ONNX_POLICY.moves[act]
            d = [0, 0, 0]
            d[_AXIS_MAP[axis_name]] = delta
            _, done, _ = sim.step(d[0], d[1], d[2])
            last_action = act
            if done:
                return

    return _run


def _eval_worker(task: tuple[str, str, str, str, int, int | None, int]) -> tuple[str, list[dict]]:
    method_key, vid, repo_root, dataset_root, cap, max_starts, seed = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    scripts_dir = str(Path(repo_root) / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))

    from sem_fastgym import evaluate_controller

    if method_key == "stop_at_start":
        fn = _stop_at_start
    elif method_key == "coordinate_sweep_med3":
        fn = _coordinate_sweep_med3
    elif method_key == "hill_climb_normvar":
        fn = _make_hill_climb(_normvar)
    elif method_key == "hill_climb_polar":
        fn = _make_hill_climb(_polar_total_fn)
    elif method_key == "quadratic_line_search_polar":
        fn = _quadratic_line_search_polar
    elif method_key == "pretrained_rl_onnx_all40":
        bundle = str(Path(repo_root) / "pretrained" / "plain47_64_64_32")
        fn = _make_onnx_rl(bundle)
    elif method_key == "ours_physics_afas":
        fn = physics_afas_controller
    else:
        raise ValueError(f"Unknown method: {method_key}")

    res = evaluate_controller(
        fn,
        dataset_root,
        volumes=[vid],
        max_steps=cap,
        open_world_margin=2,
        max_starts_per_volume=max_starts,
        seed=seed,
    )
    return vid, res["episodes"]


def _summarize(per_vol: dict[str, list[dict]]) -> dict[str, float]:
    all_eps = [e for eps in per_vol.values() for e in eps]
    n = len(all_eps)
    exact = sum(e["success"] for e in all_eps) / n
    macro = float(
        np.mean([sum(e["success"] for e in eps) / len(eps) for eps in per_vol.values()])
    )
    within_1 = sum(e["final_distance"] <= 1 for e in all_eps) / n
    mean_l1 = float(np.mean([e["final_distance"] for e in all_eps]))
    fails = [e["final_distance"] for e in all_eps if not e["success"]]
    fail_l1 = float(np.mean(fails)) if fails else 0.0
    mean_steps = float(np.mean([e["steps"] for e in all_eps]))
    wrong_stop = sum(e["outcome"] == "wrong_stop" for e in all_eps) / n
    truncated = sum(e["outcome"] == "truncated" for e in all_eps) / n
    left_area = sum(e["outcome"] == "left_area" for e in all_eps) / n
    return {
        "n_episodes": n,
        "n_volumes": len(per_vol),
        "exact_success": exact,
        "macro_success": macro,
        "within_1": within_1,
        "mean_l1": mean_l1,
        "fail_l1": fail_l1,
        "mean_steps": mean_steps,
        "wrong_stop": wrong_stop,
        "truncated": truncated,
        "left_area": left_area,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo-root", type=Path, default=Path("/tmp/mic3-spike-325"))
    p.add_argument("--dataset-root", type=Path, default=Path("/tmp/mic3-spike-325/data/sem_fastgym_v1"))
    p.add_argument("--max-starts", type=int, default=64, help="Starts per volume (0 = exhaustive)")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--caps", type=int, nargs="+", default=[50, 25, 15])
    p.add_argument(
        "--methods",
        nargs="+",
        default=[
            "stop_at_start",
            "coordinate_sweep_med3",
            "hill_climb_normvar",
            "hill_climb_polar",
            "quadratic_line_search_polar",
            "pretrained_rl_onnx_all40",
            "ours_physics_afas",
        ],
    )
    p.add_argument("--save-json", type=Path, default=None)
    args = p.parse_args(argv)

    max_starts = None if args.max_starts <= 0 else args.max_starts
    folds_data = json.loads((args.repo_root / "configs" / "folds_cv5.json").read_text(encoding="utf-8"))
    folds = folds_data["folds"]
    all_vols = [f"vol_{i:02d}" for i in range(1, 41)]

    # Load volumes.csv for session / grid-size breakdown
    manifest: dict[str, dict[str, str]] = {}
    with (args.dataset_root / "volumes.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            manifest[row["volume_id"]] = row

    labels = {
        "stop_at_start": "Baseline: Stop at start (floor)",
        "coordinate_sweep_med3": "Baseline: Coord sweep med3",
        "hill_climb_normvar": "Baseline: Hill climb (normvar)",
        "hill_climb_polar": "Baseline: Hill climb (polar_total)",
        "quadratic_line_search_polar": "Baseline: Quad line search (polar_total)",
        "pretrained_rl_onnx_all40": "Ref: Pretrained RL ONNX (trained all 40!)",
        "ours_physics_afas": "Ours: PhysicsAFAS (no training; tuned on all 40)",
    }

    print("=" * 116, flush=True)
    print(
        f"SEM-FASTGym V1.0 Open-World Benchmark (40 volumes, grouped by upstream 5 folds, open_world_margin=2, "
        f"max_starts={max_starts or 'ALL'}, seed={args.seed}, workers={args.workers})",
        flush=True,
    )
    print("=" * 116, flush=True)

    full_report: dict[str, Any] = {
        "protocol": {
            "open_world_margin": 2,
            "max_starts_per_volume": max_starts,
            "seed": args.seed,
            "n_volumes": len(all_vols),
        },
        "caps": {},
    }

    for cap in args.caps:
        # At cap=15, run all requested methods or fast subset
        print(f"\n--- Step Budget: max_steps = {cap} ---", flush=True)
        print(
            f"{'Method':44s} | {'Exact':>6s} | {'Macro':>6s} | {'<=1':>6s} | "
            f"{'Steps':>5s} | {'MeanL1':>6s} | {'FailL1':>6s} | {'Wrong':>5s} | "
            f"{'Trunc':>5s} | {'OOB':>5s} | {'Time':>6s}",
            flush=True,
        )
        print("-" * 116, flush=True)
        cap_results: dict[str, Any] = {}

        for mkey in args.methods:
            # Skip slow non-headline classical baselines at cap=15 to keep runtime lean if desired
            if cap == 15 and mkey not in (
                "hill_climb_polar",
                "quadratic_line_search_polar",
                "pretrained_rl_onnx_all40",
                "ours_physics_afas",
            ):
                continue
            t0 = time.time()
            tasks = [
                (mkey, vid, str(args.repo_root), str(args.dataset_root), cap, max_starts, args.seed)
                for vid in all_vols
            ]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                out = list(pool.map(_eval_worker, tasks))
            dt = time.time() - t0
            per_vol = dict(out)
            agg = _summarize(per_vol)
            agg["wall_sec"] = round(dt, 2)

            # Per-fold breakdown
            per_fold = {}
            for f in folds:
                fid = int(f["fold"])
                f_vols = {v: per_vol[v] for v in f["val"]}
                per_fold[fid] = _summarize(f_vols)
            agg["per_fold"] = per_fold

            # Per-volume summary
            per_vol_summary = {
                v: {
                    "exact": round(sum(e["success"] for e in eps) / len(eps), 4),
                    "within_1": round(sum(e["final_distance"] <= 1 for e in eps) / len(eps), 4),
                    "mean_l1": round(float(np.mean([e["final_distance"] for e in eps])), 3),
                    "steps": round(float(np.mean([e["steps"] for e in eps])), 2),
                    "oob": round(sum(e["outcome"] == "left_area" for e in eps) / len(eps), 4),
                    "grid_size": int(manifest[v]["grid_size"]),
                    "acquired_date": manifest[v]["acquired_date"],
                    "mag": manifest[v]["magnification_x"],
                }
                for v, eps in per_vol.items()
            }
            agg["per_volume"] = per_vol_summary
            cap_results[mkey] = agg

            print(
                f"{labels.get(mkey, mkey):44s} | {agg['exact_success']:6.4f} | "
                f"{agg['macro_success']:6.4f} | {agg['within_1']:6.4f} | "
                f"{agg['mean_steps']:5.2f} | {agg['mean_l1']:6.3f} | {agg['fail_l1']:6.2f} | "
                f"{agg['wrong_stop']:5.3f} | {agg['truncated']:5.3f} | "
                f"{agg['left_area']:5.3f} | {dt:5.1f}s",
                flush=True,
            )

        # Print per-fold comparison for Ours vs Pretrained RL vs best classical at cap 50 & 25
        if cap in (50, 25) and "ours_physics_afas" in cap_results:
            print(f"\n  Per-fold Exact Success (max_steps={cap}):", flush=True)
            print(
                f"  {'Fold':6s} | {'Ours (zero-train)':>18s} | {'RL ONNX (all40)':>16s} | "
                f"{'HillClimb (polar)':>18s} | {'QuadLS (polar)':>15s}",
                flush=True,
            )
            for fid in range(5):
                o_s = cap_results["ours_physics_afas"]["per_fold"][fid]["exact_success"]
                r_s = cap_results.get("pretrained_rl_onnx_all40", {}).get("per_fold", {}).get(fid, {}).get("exact_success", float("nan"))
                h_s = cap_results.get("hill_climb_polar", {}).get("per_fold", {}).get(fid, {}).get("exact_success", float("nan"))
                q_s = cap_results.get("quadratic_line_search_polar", {}).get("per_fold", {}).get(fid, {}).get("exact_success", float("nan"))
                print(
                    f"  Fold {fid} | {o_s:18.4f} | {r_s:16.4f} | {h_s:18.4f} | {q_s:15.4f}",
                    flush=True,
                )

            # Acquisition-date / specimen-session generalization breakdown for Ours
            if cap == 50:
                print("\n  Ours (PhysicsAFAS, cap=50) by Acquisition Date / Session Cohort (grouping only; thresholds were set on all 40):", flush=True)
                by_date: dict[str, list[str]] = {}
                for v in all_vols:
                    by_date.setdefault(manifest[v]["acquired_date"], []).append(v)
                for date, vs in sorted(by_date.items()):
                    ex = float(np.mean([cap_results["ours_physics_afas"]["per_volume"][v]["exact"] for v in vs]))
                    st = float(np.mean([cap_results["ours_physics_afas"]["per_volume"][v]["steps"] for v in vs]))
                    oo = float(np.mean([cap_results["ours_physics_afas"]["per_volume"][v]["oob"] for v in vs]))
                    print(f"    {date} ({len(vs):2d} vols): macro_exact={ex:.4f}  mean_steps={st:5.2f}  oob={oo:.4f}", flush=True)

                print("\n  Ours (PhysicsAFAS, cap=50) by Grid Size:", flush=True)
                for gs in (7, 9, 11):
                    vs = [v for v in all_vols if int(manifest[v]["grid_size"]) == gs]
                    ex = float(np.mean([cap_results["ours_physics_afas"]["per_volume"][v]["exact"] for v in vs]))
                    st = float(np.mean([cap_results["ours_physics_afas"]["per_volume"][v]["steps"] for v in vs]))
                    oo = float(np.mean([cap_results["ours_physics_afas"]["per_volume"][v]["oob"] for v in vs]))
                    print(f"    {gs:2d}x{gs:<2d}x{gs:<2d} ({len(vs):2d} vols): macro_exact={ex:.4f}  mean_steps={st:5.2f}  oob={oo:.4f}", flush=True)

                worst = sorted(
                    cap_results["ours_physics_afas"]["per_volume"].items(),
                    key=lambda kv: kv[1]["exact"],
                )[:8]
                print("\n  Ours (PhysicsAFAS, cap=50) 8 Hardest Volumes (honest failure-mode audit):", flush=True)
                for v, d in worst:
                    print(
                        f"    {v} (grid={d['grid_size']}, date={d['acquired_date']}, mag={d['mag'] or 'NA'}): "
                        f"exact={d['exact']:.4f}  <=1={d['within_1']:.4f}  meanL1={d['mean_l1']:.3f}  "
                        f"steps={d['steps']:5.2f}  oob={d['oob']:.4f}",
                        flush=True,
                    )

        full_report["caps"][str(cap)] = cap_results

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report -> {args.save_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
