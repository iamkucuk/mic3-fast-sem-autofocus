#!/usr/bin/env python3
"""Paired Full-40 (Test-14 + Train-26) evaluation + live un-memoized SEMSimulator ONNX parity
for side-325-next5: frozen Cap-25-only CNN-pm2 Reach-Clipped Warm-Start inside Unified."""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_U3_DIR = _SPIKE_DIR / "unified_3regime"
_NEXT4_DIR = _SPIKE_DIR / "side_325_next4"
for _p in (str(_THIS_DIR), str(_NEXT4_DIR), str(_U3_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CAPS = (50, 25, 15)
ALL40_VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41))
TEST14_SET = frozenset(f"vol_{i:02d}" for i in range(18, 32))
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}

EXPECTED_JEV_BUNDLE_SHA256 = "bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b"
EXPECTED_VENDOR_PCP_SHA256 = "9727b78b92205df25e9c325e4dd2b0f5c64a02d71fc952ce96d5947a73f2e8ac"
EXPECTED_NEXT4_MOD_SHA256 = "d0be5fd2e300dab161db345a57efe521bf5fae95b6f2b217efba47492ddbfafc"
EXPECTED_ANCHOR_LOG_SHA256 = "ade831e272138c16134e942e8c7955ce1fd5ce89ffa14da0c79039508e8e82b0"

UNI_HDR = ["cap", "vol", "sz", "sx", "sy", "branch_polish", "oc", "steps", "path_l1", "final_l1", "fz", "fx", "fy"]


def _paths(semfg_root: str) -> None:
    for p in (str(_THIS_DIR), str(_NEXT4_DIR), str(_U3_DIR), str(_SPIKE_DIR), str(_PCP_DIR), semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_fail_loud_checks() -> dict[str, str]:
    import controller as ctl
    import vendor_pcp_c3_065f6f2 as pcp

    cases = {
        "all_zero": np.zeros((388, 388), dtype=np.uint8),
        "constant_128": np.full((388, 388), 128, dtype=np.uint8),
        "nan_frame": np.full((388, 388), np.nan, dtype=np.float32),
        "undersized": np.arange(8 * 8, dtype=np.uint8).reshape(8, 8),
    }
    results: dict[str, str] = {}
    for label, arr in cases.items():
        for fn_name, fn in (("pcp.describe", pcp.describe), ("compute_physics_metrics", ctl.compute_physics_metrics)):
            try:
                fn(arr)
            except ValueError as exc:
                results[f"{fn_name}:{label}"] = f"ValueError: {exc}"
            else:
                raise RuntimeError(f"FAIL-LOUD VIOLATION: {fn_name} did not raise ValueError on {label}")
    return results


def _table_worker(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    vid, a = task
    _paths(a["semfg_root"])
    import controller as ctl
    import controllers_u3 as u3
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs
    import jev_system1 as js1
    import unified_cnn_reachjump_cap25 as u25
    import vendor_pcp_c3_065f6f2 as pcp
    from tune_escape_train26 import install_pcp_cache

    t0 = time.time()
    man = fs.load_manifest(Path(a["data_root"]))
    sess = man[vid]["acquired_date"]
    vi = int(vid.split("_")[1])

    tab = fs.VolumeTable(vid, Path(a["frames_v1"]), man[vid])
    fs.install_patches()
    emb_d = np.load(Path(a["ideac_dir"]) / "emb_cache" / f"{vid}.npz")
    emb_map = {tuple(int(v) for v in o): i for i, o in enumerate(emb_d["offsets"])}
    perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
    emb_arr = emb_d["emb"][perm].astype(np.float32)
    stat_arr = emb_d["stats"][perm].astype(np.float32)
    head = eg.NumpyPairHead(Path(a["ideac_dir"]) / f"pair_head_{sess}.npz")
    offsets_arr = np.asarray(tab.offsets, dtype=np.float32)
    pair_cache: dict = {}
    if "cnn_pm2" not in ex._PRED_TABLES:
        ex.load_pred_table("cnn_pm2", Path(a["cnn_pred"]))
    cnn_pred_fn = ex.table_predictor("cnn_pm2", (-2, 0, 2))

    def _encode_cached(tok):
        _, idx = fs._resolve(tok)
        return emb_arr[idx], stat_arr[idx]

    def _pair_eval_cached(_pa, ima, _pb, imb):
        _, ia = fs._resolve(ima)
        _, ib = fs._resolve(imb)
        key = (ia, ib) if ia <= ib else (ib, ia)
        got = pair_cache.get(key)
        if got is None:
            dp = (offsets_arr[key[1]] - offsets_arr[key[0]])[None, :]
            mu, var = head.predict_pairs_sym8(
                emb_arr[key[0] : key[0] + 1],
                emb_arr[key[1] : key[1] + 1],
                stat_arr[key[0] : key[0] + 1],
                stat_arr[key[1] : key[1] + 1],
                dp,
            )
            got = pair_cache[key] = (mu[0].astype(np.float64), var[0].astype(np.float64))
        return got

    jev_head = js1.JevSystem1Head.load(Path(a["bundle"]), fold_key=sess)
    pd = np.load(Path(a["pcp_cache"]) / f"{vid}.npz")
    p_index = {tuple(int(v) for v in o): i for i, o in enumerate(pd["offsets"])}
    tab_to_pcp = [p_index[o] for o in tab.offsets]
    p_noises = pd["noise"]

    def _describe_fastsim_tok(tok):
        _, idx = fs._resolve(tok)
        j = tab_to_pcp[idx]
        return (j, p_noises[j])

    starts = tab.lattice_starts()
    _ml, restore = install_pcp_cache(pcp, ctl, pd)
    base_rows: list[list[int]] = []
    cand_rows: list[list[int]] = []
    try:
        uni_base = u3.UnifiedThreeRegimeController(
            jev_head=jev_head, cnn_predict_fn=cnn_pred_fn, encode_fn=_encode_cached, pair_head=head,
            pair_eval_fn=_pair_eval_cached, pair_shift_fn=lambda _a, _b: (0.0, 0.0, False),
            describe_fn=_describe_fastsim_tok, metrics_fn=None, escape=None, compute_stop_heads=False,
        )
        uni_cand = u25.UnifiedCNNReachJumpCap25Controller(
            jev_head=jev_head, cnn_predict_fn=cnn_pred_fn, encode_fn=_encode_cached, pair_head=head,
            pair_eval_fn=_pair_eval_cached, pair_shift_fn=lambda _a, _b: (0.0, 0.0, False),
            describe_fn=_describe_fastsim_tok, metrics_fn=None, compute_stop_heads=False,
        )

        for cap in CAPS:
            sim = fs.FastSim(tab, cap)
            for st in starts:
                sim.reset(st)
                ib = uni_base.run(sim)
                if not (sim.done and 1 <= sim.steps <= cap and ib["harness_stop"] == 0):
                    raise RuntimeError(f"Baseline invariant failed on {(vid, cap, st, ib)}")
                rb = sim.result_row()
                fb = rb["final"]
                base_rows.append(
                    [cap, vi, *st, int(ib["branch"] != "system1_b2a1ae4"), OUT_MAP[rb["outcome"]], int(rb["steps"]), int(rb["path_l1"]), int(rb["final_l1"]), int(fb[0]), int(fb[1]), int(fb[2])]
                )

                sim.reset(st)
                ic = uni_cand.run(sim)
                if not (sim.done and 1 <= sim.steps <= cap and ic["harness_stop"] == 0):
                    raise RuntimeError(f"Candidate invariant failed on {(vid, cap, st, ic)}")
                rc = sim.result_row()
                fc = rc["final"]
                cand_rows.append(
                    [cap, vi, *st, int(ic["branch"] != "system1_b2a1ae4"), OUT_MAP[rc["outcome"]], int(rc["steps"]), int(rc["path_l1"]), int(rc["final_l1"]), int(fc[0]), int(fc[1]), int(fc[2])]
                )
    finally:
        restore()

    return {"volume": vid, "base_rows": base_rows, "cand_rows": cand_rows, "wall_s": round(time.time() - t0, 1)}


def _live_worker(task: tuple) -> dict[str, Any]:
    vid, a, base_exp, cand_exp, starts_std, starts_diff = task
    _paths(a["semfg_root"])
    import cv2

    cv2.setNumThreads(1)
    import onnxruntime as ort

    import cnn_jump as cj
    import controllers_u3 as u3
    import eval_gpu_sota as eg
    import fastsim as fs
    import ideac_stopflag as isf
    import jev_system1 as js1
    import seam_cache as sc
    import sem_fastgym.oob_synth as oob_synth
    import unified_cnn_reachjump_cap25 as u25
    from sem_fastgym import SEMSimulator

    if a.get("oob_cache_strict"):
        oob_synth._BUNDLED_FITS_CACHE = {}

    t0 = time.time()
    man = fs.load_manifest(Path(a["data_root"]))
    sess = man[vid]["acquired_date"]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    cnn_ort = ort.InferenceSession(str(_SPIKE_DIR / "bundle" / f"cnn_pm2_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
    enc_ort = ort.InferenceSession(str(_SPIKE_DIR / "bundle_ideac" / f"idea_c_enc_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
    head_np = eg.NumpyPairHead(Path(a["ideac_dir"]) / f"pair_head_{sess}.npz")
    jev_head = js1.JevSystem1Head.load(Path(a["bundle"]), fold_key=sess)
    top = (388 - 320) // 2

    def _encode_live(img_u8):
        crop = img_u8[top : top + 320, top : top + 320].astype(np.float32)[None, None]
        st = isf._stats(crop)[0]
        mu = crop.mean(axis=(2, 3), keepdims=True)
        sd = crop.std(axis=(2, 3), keepdims=True)
        x0 = ((crop - mu) / (sd + 1.0)).astype(np.float32)
        embs = np.empty((4, 128), dtype=np.float32)
        for k in range(4):
            xk = np.ascontiguousarray(np.rot90(x0, k, axes=(2, 3))) if k else x0
            embs[k] = enc_ort.run(None, {"frame": xk})[0][0]
        return embs, st

    def _cnn_live(frames, _sim):
        return cnn_ort.run(None, {"x": cj.preprocess(frames)[None]})[0][0]

    def _pair_eval_live(pa, ima, pb, imb):
        ea, sa = _encode_live(ima)
        eb, sb = _encode_live(imb)
        dp = np.array([[float(pb[0] - pa[0]), float(pb[1] - pa[1]), float(pb[2] - pa[2])]], dtype=np.float32)
        mu, var = head_np.predict_pairs_sym8(ea[None], eb[None], sa[None], sb[None], dp)
        return mu[0].astype(np.float64), var[0].astype(np.float64)

    def _shift_live(ima, imb):
        sh, rs, _dx, _dy, ok = sc.shift_px(ima, imb)
        return sh, rs, ok

    uni_base = u3.UnifiedThreeRegimeController(
        jev_head=jev_head, cnn_predict_fn=_cnn_live, encode_fn=_encode_live, pair_head=head_np,
        pair_eval_fn=_pair_eval_live, pair_shift_fn=_shift_live, describe_fn=None, metrics_fn=None,
        escape=None, compute_stop_heads=False,
    )
    uni_cand = u25.UnifiedCNNReachJumpCap25Controller(
        jev_head=jev_head, cnn_predict_fn=_cnn_live, encode_fn=_encode_live, pair_head=head_np,
        pair_eval_fn=_pair_eval_live, pair_shift_fn=_shift_live, describe_fn=None, metrics_fn=None,
        compute_stop_heads=False,
    )

    stats = {
        k: {"episodes": 0, "mismatches": 0, "samples": [], "cpu_s": 0.0, "calls": 0}
        for k in ("unified_baseline", "unified_cnn_reachjump_cap25", "unified_cnn_reachjump_cap25_diff")
    }

    def _check(kind: str, ctrl: Any, cap: int, st: tuple, exp: list, sim: Any) -> None:
        sim.reset(volume_id=vid, start=st)
        c0 = time.process_time()
        ctrl.run(sim)
        cpu = time.process_time() - c0
        res = sim.stop()
        got = [OUT_MAP[str(res.outcome)], int(res.steps), [int(v) for v in res.final_offset]]
        s = stats[kind]
        s["episodes"] += 1
        s["cpu_s"] += cpu
        s["calls"] += int(res.steps)
        if got != exp:
            s["mismatches"] += 1
            if len(s["samples"]) < 5:
                s["samples"].append({"vol": vid, "cap": cap, "start": list(st), "got": got, "expected": exp})

    for cap in CAPS:
        sim = SEMSimulator(Path(a["data_root"]), volume_ids=[vid], max_steps=cap, open_world_margin=2, oob_fit_cache=a["oob_cache"])
        for st in starts_std:
            k = f"{cap}:{st[0]},{st[1]},{st[2]}"
            _check("unified_baseline", uni_base, cap, st, base_exp[k], sim)
            _check("unified_cnn_reachjump_cap25", uni_cand, cap, st, cand_exp[k], sim)
        for st in starts_diff.get(str(cap), []):
            k = f"{cap}:{st[0]},{st[1]},{st[2]}"
            _check("unified_cnn_reachjump_cap25_diff", uni_cand, cap, st, cand_exp[k], sim)

    return {"volume": vid, "stats": stats, "wall_s": round(time.time() - t0, 1)}


def _write_gz_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with gzip.GzipFile(filename="", mode="wb", fileobj=path.open("wb"), mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))


def _read_ep_map(path: Path) -> dict[tuple[int, int, int, int, int], tuple[int, int, int, int, int, int, int]]:
    out = {}
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            out[(int(r["cap"]), int(r["vol"]), int(r["sz"]), int(r["sx"]), int(r["sy"]))] = (
                int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"]), int(r["fz"]), int(r["fx"]), int(r["fy"]),
            )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("data-root", "semfg-root", "frames-v1", "ideac-dir", "cnn-pred", "pcp-cache", "oob-cache"):
        ap.add_argument(f"--{k}", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--live-starts-per-vol", type=int, default=4)
    ap.add_argument("--live-diff-per-vol-cap", type=int, default=3)
    ap.add_argument("--oob-cache-strict", action="store_true", default=True)
    args = ap.parse_args()
    if args.workers > 24:
        raise SystemExit("at most 24 CPU workers")
    t0 = time.time()

    bundle = _SPIKE_DIR / "models" / "jev_system1_loso.json.gz"
    vendor_pcp = _PCP_DIR / "vendor_pcp_c3_065f6f2.py"
    next4_mod = _NEXT4_DIR / "unified_cnn_reachjump.py"
    anchor_log = _U3_DIR / "logs" / "unified_3regime_episodes.csv.gz"
    if _sha256(bundle) != EXPECTED_JEV_BUNDLE_SHA256:
        raise SystemExit("System-1 bundle SHA-256 mismatch")
    if _sha256(vendor_pcp) != EXPECTED_VENDOR_PCP_SHA256:
        raise SystemExit("vendor_pcp_c3_065f6f2.py SHA-256 mismatch")
    if _sha256(next4_mod) != EXPECTED_NEXT4_MOD_SHA256:
        raise SystemExit("side_325_next4/unified_cnn_reachjump.py SHA-256 mismatch")
    if _sha256(anchor_log) != EXPECTED_ANCHOR_LOG_SHA256:
        raise SystemExit("unified_3regime_episodes.csv.gz SHA-256 mismatch")

    fail_loud = _run_fail_loud_checks()
    print(f"[{time.time()-t0:6.1f}s] fail-loud checks passed ({len(fail_loud)} cases) full40", flush=True)

    a = {
        k.replace("-", "_"): getattr(args, k.replace("-", "_"))
        for k in ("data-root", "semfg-root", "frames-v1", "ideac-dir", "cnn-pred", "pcp-cache", "oob-cache")
    }
    a["bundle"] = str(bundle)
    a["oob_cache_strict"] = bool(args.oob_cache_strict)

    order = sorted(ALL40_VIDS, key=lambda v: -(v in ("vol_14", "vol_15", "vol_16")))
    by_vol: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_table_worker, [(v, a) for v in order]):
            by_vol[r["volume"]] = r
            print(f"[{time.time()-t0:6.1f}s] table {r['volume']} {r['wall_s']}s", flush=True)

    base_rows = sorted((row for v in ALL40_VIDS for row in by_vol[v]["base_rows"]), key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))
    cand_rows = sorted((row for v in ALL40_VIDS for row in by_vol[v]["cand_rows"]), key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))

    committed_uni = _read_ep_map(anchor_log)
    anchor_diffs = {50: 0, 25: 0, 15: 0}
    cap50_diffs = 0
    cap15_diffs = 0
    for rb, rc in zip(base_rows, cand_rows):
        kb = tuple(rb[:5])
        if kb != tuple(rc[:5]):
            raise RuntimeError(f"Key alignment mismatch: {kb}")
        cap = rb[0]
        if tuple(rb[6:13]) != committed_uni[kb]:
            anchor_diffs[cap] += 1
        if cap == 50 and tuple(rc[6:13]) != tuple(rb[6:13]):
            cap50_diffs += 1
        if cap == 15 and tuple(rc[6:13]) != tuple(rb[6:13]):
            cap15_diffs += 1
    print(f"[{time.time()-t0:6.1f}s] anchor_diffs={anchor_diffs} cap50_diffs={cap50_diffs} cap15_diffs={cap15_diffs}", flush=True)
    if any(anchor_diffs.values()):
        raise RuntimeError(f"Baseline anchor parity failed: {anchor_diffs}")
    if cap50_diffs != 0 or cap15_diffs != 0:
        raise RuntimeError(f"Cap-50/15 parity failed: cap50={cap50_diffs}, cap15={cap15_diffs}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_base = args.out_dir / "unified_baseline_full40_episodes.csv.gz"
    p_cand = args.out_dir / "unified_cnn_reachjump_cap25_full40_episodes.csv.gz"
    _write_gz_csv(p_base, UNI_HDR, base_rows)
    _write_gz_csv(p_cand, UNI_HDR, cand_rows)

    base_lookup = {v: {} for v in ALL40_VIDS}
    cand_lookup = {v: {} for v in ALL40_VIDS}
    diff_by = {v: {str(c): [] for c in CAPS} for v in ALL40_VIDS}
    for rb, rc in zip(base_rows, cand_rows):
        v = f"vol_{rb[1]:02d}"
        k = f"{rb[0]}:{rb[2]},{rb[3]},{rb[4]}"
        eb = [rb[6], rb[7], [rb[10], rb[11], rb[12]]]
        ec = [rc[6], rc[7], [rc[10], rc[11], rc[12]]]
        base_lookup[v][k] = eb
        cand_lookup[v][k] = ec
        if eb != ec:
            diff_by[v][str(rb[0])].append((-int(eb[0] != ec[0]), rb[2], rb[3], rb[4]))

    live_vols = sorted(TEST14_SET) + ["vol_01", "vol_12", "vol_16", "vol_39"]
    _paths(a["semfg_root"])
    import sem_fastgym.oob_synth as oob_synth
    from sem_fastgym import SEMSimulator
    from sem_fastgym.benchmark import _sample_starts

    if a["oob_cache_strict"]:
        oob_synth._BUNDLED_FITS_CACHE = {}

    def sample_live_starts(v: str, n: int) -> list[tuple[int, int, int]]:
        sim0 = SEMSimulator(Path(a["data_root"]), volume_ids=[v], max_steps=50, open_world_margin=2, oob_fit_cache=a["oob_cache"])
        got = _sample_starts(sim0.start_offsets(v), n, np.random.default_rng(13 + int(v.split("_")[1])))
        return [tuple(int(x) for x in s) for s in got]

    tasks = []
    for v in live_vols:
        su = sample_live_starts(v, args.live_starts_per_vol)
        sd = {str(c): [tuple(t[1:]) for t in sorted(diff_by[v][str(c)])[: args.live_diff_per_vol_cap]] for c in CAPS}
        tasks.append((v, a, base_lookup[v], cand_lookup[v], su, sd))

    live = {
        k: {"episodes": 0, "mismatches": 0, "samples": [], "cpu_s": 0.0, "calls": 0}
        for k in ("unified_baseline", "unified_cnn_reachjump_cap25", "unified_cnn_reachjump_cap25_diff")
    }
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for lr in pool.map(_live_worker, tasks):
            for k in live:
                for f in ("episodes", "mismatches", "cpu_s", "calls"):
                    live[k][f] += lr["stats"][k][f]
                live[k]["samples"].extend(lr["stats"][k]["samples"][:3])
            print(f"[{time.time()-t0:6.1f}s] live {lr['volume']} {lr['wall_s']}s", flush=True)

    for k in live:
        live[k]["ms_per_call"] = round(1000.0 * live[k]["cpu_s"] / max(1, live[k]["calls"]), 3)
        live[k]["cpu_s"] = round(live[k]["cpu_s"], 3)
    print(f"[{time.time()-t0:6.1f}s] live summary " + json.dumps({k: (v["mismatches"], v["episodes"], v["ms_per_call"]) for k, v in live.items()}), flush=True)
    if sum(v["mismatches"] for v in live.values()) != 0:
        raise RuntimeError(f"LIVE PARITY FAILED: {live}")

    doc = {
        "split": "full40",
        "volumes_opened": list(ALL40_VIDS),
        "n_volumes_opened": len(ALL40_VIDS),
        "test14_volumes_opened": len(TEST14_SET),
        "anchor_diffs_vs_committed_unified": {str(k): v for k, v in anchor_diffs.items()},
        "cap50_cand_vs_base_diffs": cap50_diffs,
        "cap15_cand_vs_base_diffs": cap15_diffs,
        "fail_loud_checks": fail_loud,
        "frozen_hashes": {
            "jev_bundle": EXPECTED_JEV_BUNDLE_SHA256,
            "vendor_pcp_c3": EXPECTED_VENDOR_PCP_SHA256,
            "next4_unified_cnn_reachjump": EXPECTED_NEXT4_MOD_SHA256,
            "anchor_unified_log": EXPECTED_ANCHOR_LOG_SHA256,
        },
        "output_sha256": {p_base.name: _sha256(p_base), p_cand.name: _sha256(p_cand)},
        "rows": {"unified_baseline": len(base_rows), "unified_cnn_reachjump_cap25": len(cand_rows)},
        "live_unmemoized_verification": {"oob_cache_strict": bool(args.oob_cache_strict), "volumes": live_vols, **live},
        "wall_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "eval_side_325_next5.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"[{time.time()-t0:6.1f}s] done next5 (full40)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
