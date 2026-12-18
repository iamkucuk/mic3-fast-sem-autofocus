#!/usr/bin/env python3
"""Evaluate out-of-sample organizer RL + PhysicsAFAS polish on Train-26 (5-day LODO) or Test-14 (Train-26 bundle).

Supports two splits via ``--split`` (controller code in ``controllers_rl.py`` is unchanged):
- ``train26`` (default): 5-day LODO OOS RL bundles (``models/lodo_<day>``) strictly on Train-26
  design volumes (vol_01..vol_17, vol_32..vol_40; 26 volumes, 15,140 starts, 0 Test-14 volumes).
- ``test14``: Train-26 OOS RL bundle (``models/train26``) on Test-14 (vol_18..vol_31; 14 volumes,
  10,206 starts; pre-registered in ``PREREG_RLPOLISH_T14.md``, evidence level ``development``),
  scoring ``rl_rtb_oos``, ``rl_oos_phys_polish``, and ``rl_oos_rtb_lminms`` at caps 50, 25, 15,
  with a mandatory validity anchor check against ``larmor_hysteresis_v2/logs/per_volume_eval.csv.gz``.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_LARMOR_DIR = _SPIKE_DIR / "larmor_hysteresis_v2"
for _p in (str(_THIS_DIR), str(_LARMOR_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lens_metrics_v2 as lm2  # noqa: E402

TEST14 = tuple(f"vol_{i:02d}" for i in range(18, 32))
TEST14_SET = frozenset(TEST14)
TRAIN26 = tuple(f"vol_{i:02d}" for i in range(1, 41) if f"vol_{i:02d}" not in TEST14_SET)
CAPS = (50, 25, 15)
ARMS = ("rl_rtb_oos", "rl_oos_phys_polish", "rl_oos_rtb_lminms")
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}

PV_HDR = ["arm", "cap", "vol", "day", "n", "exact", "ws", "trunc", "la", "sum_steps", "sum_s1_steps"]
EP_HDR = ["arm", "cap", "vol", "sz", "sx", "sy", "oc", "steps", "s1_steps", "path_l1", "final_l1"]


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def _worker(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    vid, cfg = task
    split = str(cfg["split"])
    if split == "train26" and vid in TEST14_SET:
        raise RuntimeError(f"FORBIDDEN: Test-14 volume {vid} must NEVER be scored in train26 mode!")
    if split == "test14" and vid not in TEST14_SET:
        raise RuntimeError(f"FORBIDDEN: Non-Test-14 volume {vid} passed in test14 mode!")

    semfg_root = cfg["semfg_root"]
    for p in (semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import afas_rl_v2
    import controllers_rl as crl
    import eval_larmor_v2 as ev2
    import fastsim as fs

    t0 = time.time()
    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]

    fs.install_patches()
    man = fs.load_manifest(Path(cfg["data_root"]))
    tab = fs.VolumeTable(vid, Path(cfg["frames_v1"]), man[vid])

    if split == "train26":
        rl_bundle = Path(cfg["rl_models_dir"]) / f"lodo_{day}"
    elif split == "test14":
        rl_bundle = Path(cfg["rl_models_dir"]) / "train26"
    else:
        raise ValueError(f"Unsupported split: {split}")

    if not (rl_bundle / "policy.onnx").is_file():
        raise FileNotFoundError(f"Missing OOS RL bundle: {rl_bundle}")
    pol = afas_rl_v2.RLPolicy(str(rl_bundle))
    meta_id = str(pol.meta.get("model_id", ""))
    if "all40" in meta_id.lower():
        raise RuntimeError(f"Forbidden all40 RL model detected: {meta_id}")
    if pol.meta.get("blind14_excluded") is not True:
        raise RuntimeError(f"Bundle {rl_bundle} missing blind14_excluded=True")
    train_vols = pol.meta.get("train_volumes")
    if not isinstance(train_vols, list) or len(train_vols) < 17:
        raise RuntimeError(f"Bundle {rl_bundle} missing valid train_volumes list")
    if vid in train_vols:
        raise RuntimeError(f"Leakage: {vid} listed in {rl_bundle} train_volumes!")

    polish = crl.RLPhysicsPolishController(pol, afas_rl_v2.ObservationBuilder)
    starts = tab.lattice_starts()
    pv_rows: list[list] = []
    ep_rows: list[list] = []
    record_episodes = bool(cfg.get("record_episodes", False))

    for cap in CAPS:
        for arm in ARMS:
            oc_cnt = [0, 0, 0, 0]
            sum_steps = 0
            sum_s1 = 0
            for st in starts:
                sim = fs.FastSim(tab, cap)
                sim.reset(st)
                if arm == "rl_rtb_oos":
                    ev2._rl_rtb_run(sim, pol, afas_rl_v2.ObservationBuilder)
                    s1_st = int(sim.steps)
                elif arm == "rl_oos_phys_polish":
                    st_info = polish.run(sim)
                    s1_st = int(st_info["s1_steps"])
                elif arm == "rl_oos_rtb_lminms":
                    st_info = crl.rl_rtb_lminms(sim, pol, afas_rl_v2.ObservationBuilder)
                    s1_st = int(st_info["s1_steps"])
                else:
                    raise KeyError(arm)
                if not sim.done:
                    sim.stop()
                r = sim.result_row()
                oc = OUT_MAP[r["outcome"]]
                steps = int(r["steps"])
                if not (1 <= steps <= cap):
                    raise AssertionError(f"Bad steps {steps} on {vid} {arm} c{cap} {st}")
                oc_cnt[oc] += 1
                sum_steps += steps
                sum_s1 += s1_st
                if record_episodes:
                    ep_rows.append([
                        arm, cap, vi, int(st[0]), int(st[1]), int(st[2]),
                        oc, steps, s1_st, int(r["path_l1"]), int(r["final_l1"]),
                    ])
            pv_rows.append([
                arm, cap, vi, day, len(starts),
                oc_cnt[0], oc_cnt[1], oc_cnt[2], oc_cnt[3], sum_steps, sum_s1,
            ])

    return {
        "vid": vid,
        "n_starts": len(starts),
        "wall_s": round(time.time() - t0, 2),
        "pv_rows": pv_rows,
        "ep_rows": ep_rows,
    }


def _verify_anchor(pv_rows: list[list], anchor_path: Path, split_vols: tuple[str, ...]) -> dict[str, int]:
    """Verify rl_rtb_oos at caps 50 and 25 reproduces per_volume_eval.csv.gz with 0 diffs."""
    if not anchor_path.is_file():
        raise FileNotFoundError(f"Missing anchor log: {anchor_path}")
    want_vols = {int(v[4:]) for v in split_vols}
    ref: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {}
    with gzip.open(anchor_path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["regime"] == "H0" and r["ctrl"] == "rl_rtb_oos" and int(r["cap"]) in (50, 25):
                vi = int(r["vol"])
                if vi in want_vols:
                    ref[(int(r["cap"]), vi)] = (
                        int(r["n"]), int(r["exact"]), int(r["ws"]),
                        int(r["trunc"]), int(r["la"]), int(r["sum_steps"]),
                    )
    expected_cells = 2 * len(want_vols)
    if len(ref) != expected_cells:
        raise RuntimeError(f"Anchor log had {len(ref)} H0 rl_rtb_oos cells, expected {expected_cells}")

    got: dict[tuple[int, int], tuple[int, int, int, int, int, int]] = {}
    for row in pv_rows:
        arm, cap, vi, _day, n, ex, ws, tr, la, st, _s1 = row
        if arm == "rl_rtb_oos" and int(cap) in (50, 25):
            got[(int(cap), int(vi))] = (int(n), int(ex), int(ws), int(tr), int(la), int(st))

    if set(got.keys()) != set(ref.keys()):
        raise RuntimeError("Anchor key mismatch between new run and per_volume_eval.csv.gz")

    diff_cells = 0
    diff_episodes = 0
    total_episodes = 0
    for key in sorted(ref):
        total_episodes += ref[key][0]
        if got[key] != ref[key]:
            diff_cells += 1
            # Count outcome-count L1 discrepancies + step mismatches
            oc_l1 = sum(abs(got[key][i] - ref[key][i]) for i in (1, 2, 3, 4))
            diff_episodes += max(1, oc_l1 // 2)
    if diff_cells != 0 or diff_episodes != 0:
        raise RuntimeError(
            f"ANCHOR FAIL: {diff_cells} differing (cap, vol) cells, {diff_episodes} differing episodes"
        )
    return {
        "checked_cells": expected_cells,
        "checked_episodes": total_episodes,
        "diff_cells": diff_cells,
        "diff_episodes": diff_episodes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OOS RL + PhysicsAFAS polish parity check (Train-26 or Test-14)")
    ap.add_argument("--split", choices=("train26", "test14"), default="train26")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--frames-v1", required=True)
    ap.add_argument("--semfg-root", required=True)
    ap.add_argument("--rl-models-dir", default=str(_LARMOR_DIR / "models"))
    ap.add_argument("--anchor-pv", default=str(_LARMOR_DIR / "logs" / "per_volume_eval.csv.gz"))
    ap.add_argument("--out-dir", default=str(_THIS_DIR / "logs"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    if args.workers < 1 or args.workers > 8:
        raise ValueError(f"Workers must be in [1, 8], got {args.workers}")

    split = args.split
    volumes = TRAIN26 if split == "train26" else TEST14
    record_episodes = split == "test14"

    cfg = {
        "split": split,
        "record_episodes": record_episodes,
        "data_root": str(Path(args.data_root).resolve()),
        "frames_v1": str(Path(args.frames_v1).resolve()),
        "semfg_root": str(Path(args.semfg_root).resolve()),
        "rl_models_dir": str(Path(args.rl_models_dir).resolve()),
    }

    t0 = time.time()
    all_rows: list[list] = []
    all_ep_rows: list[list] = []
    per_vol_wall: dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_worker, [(v, cfg) for v in volumes]):
            all_rows.extend(res["pv_rows"])
            if record_episodes:
                all_ep_rows.extend(res["ep_rows"])
            per_vol_wall[res["vid"]] = res["wall_s"]
            print(f"[done] {res['vid']} ({res['n_starts']} starts) in {res['wall_s']}s", flush=True)

    all_rows.sort(key=lambda r: (r[0], -int(r[1]), int(r[2])))
    anchor_info = _verify_anchor(all_rows, Path(args.anchor_pv), volumes)
    print(
        f"[anchor] rl_rtb_oos caps 50 & 25 vs per_volume_eval.csv.gz: "
        f"{anchor_info['checked_cells']} (cap, vol) cells ({anchor_info['checked_episodes']} episodes), "
        f"{anchor_info['diff_cells']} differing cells, {anchor_info['diff_episodes']} differing episodes",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"rl_oos_polish_{split}_per_volume.csv.gz"
    _write_gz_csv(out_csv, PV_HDR, all_rows)

    ep_count = 0
    if record_episodes:
        all_ep_rows.sort(key=lambda r: (r[0], -int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5])))
        out_ep = out_dir / f"rl_oos_polish_{split}_episodes.csv.gz"
        _write_gz_csv(out_ep, EP_HDR, all_ep_rows)
        ep_count = len(all_ep_rows)
        print(f"Wrote {out_ep.name} ({ep_count} rows)", flush=True)

    # Print exact summary table to stdout
    print(f"=== {split.upper()} SUMMARY (development) ===", flush=True)
    for cap in CAPS:
        for arm in ARMS:
            sel = [r for r in all_rows if r[0] == arm and int(r[1]) == cap]
            n = sum(int(r[4]) for r in sel)
            ex = sum(int(r[5]) for r in sel)
            la = sum(int(r[8]) for r in sel)
            st = sum(int(r[9]) for r in sel)
            print(
                f"  cap {cap:2d} | {arm:20s} | exact={ex:5d}/{n} ({100.0 * ex / n:6.2f}%) | "
                f"la={la:4d} ({100.0 * la / n:5.2f}%) | mean_steps={st / n:5.2f}",
                flush=True,
            )

    if split == "train26":
        split_desc = "Train-26 design volumes only (5-day LODO OOS RL bundles; 0 Test-14 volumes)"
        rl_bundle_desc = "larmor_hysteresis_v2/models/lodo_<day>"
    else:
        split_desc = "Test-14 (vol_18..vol_31; Train-26 OOS RL bundle; development, pre-registered in PREREG_RLPOLISH_T14.md)"
        rl_bundle_desc = "larmor_hysteresis_v2/models/train26"

    meta = {
        "split": split_desc,
        "split_key": split,
        "evidence_level": "development",
        "rl_bundle": rl_bundle_desc,
        "n_volumes": len(volumes),
        "volumes": list(volumes),
        "test14_scored": split == "test14",
        "arms": list(ARMS),
        "caps": list(CAPS),
        "polish_config": {"min_polish_rem": 1, "phys_max_excursion": 6, "same_as": "pcp_fusion/FROZEN_POLISH_CONFIG"},
        "anchor_vs_per_volume_eval": anchor_info,
        "workers": args.workers,
        "total_pv_rows": len(all_rows),
        "total_ep_rows": ep_count,
        "wall_s": round(time.time() - t0, 2),
        "per_vol_wall_s": per_vol_wall,
    }
    (out_dir / f"rl_oos_polish_{split}_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_csv.name} ({len(all_rows)} rows) in {meta['wall_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
