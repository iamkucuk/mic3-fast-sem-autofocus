#!/usr/bin/env python3
"""Full 40-volume evaluation + live un-memoized SEMSimulator parity for PCP Fusion track.

Evaluates TWO strictly causal, zero-privileged-input unified controllers end-to-end
across ALL 40 volumes (25,346 starts x 3 caps = 76,038 episodes each), reporting
Blind-14 (vol_18..vol_31; 10,206 starts) FIRST and Full-40 / Train-26 / Interior
separately:
  1. ``regime_fusion``: single unified budget-aware controller routing
     ``steps_remaining < 20`` (Cap 15) -> frozen PixelCodePolicy C3 (0 weights),
     ``steps_remaining >= 20`` (Caps 25 & 50) -> audited System-1 Unified (b2a1ae4).
     Executed as ONE unified controller (zero stitching) with exact step accounting.
  2. ``pcp_phys_polish``: 100% zero-neural-weight orthogonal physics-jump + local peak
     polish (frozen PCP-C3 -> PhysicsAFAS polish), using the single handoff config
     selected strictly on Train-26 ONLY and frozen before touching Blind-14.

Then runs >= 160 live un-memoized SEMSimulator episodes (default: 432 episodes =
18 volumes [all 14 Blind-14 + 4 Train-26] x 4 starts x 3 caps x 2 controllers) directly
on raw uint8 micrographs with zero descriptor/physics memoization and live CPU ONNX,
verifying 0 mismatches against the evaluated episode tables.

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
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_PARENT_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_PARENT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controllers as pfc  # noqa: E402
from tune_handoff_train26 import CachedPCPPhysSim  # noqa: E402

CAPS = (50, 25, 15)
VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41))
BLIND14_VOLS = tuple(f"vol_{i:02d}" for i in range(18, 32))
BLIND14_SET = frozenset(BLIND14_VOLS)
TRAIN26_VOLS = tuple(v for v in VIDS if v not in BLIND14_SET)
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
OUT_REV = {v: k for k, v in OUT_MAP.items()}

EXPECTED_JEV_BUNDLE_SHA256 = "bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b"
EXPECTED_PCP_REF_CSV_SHA256 = "d194ab8366e0122c9a4676056ad47b36cad24fb8be36f10418f34240ea5968d2"

COUNT_COLS = [
    "n", "success", "wrong_stop", "truncated", "left_area",
    "sum_steps", "sum_path_l1", "sum_final_l1", "sum_fail_l1", "within1",
]


def _empty_counts() -> dict[str, int]:
    return {k: 0 for k in COUNT_COLS}


def _add_counts(c: dict[str, int], oc_i: int, steps: int, path_l1: int, final_l1: int) -> None:
    c["n"] += 1
    if oc_i == 0:
        c["success"] += 1
    else:
        c["sum_fail_l1"] += final_l1
        if oc_i == 1:
            c["wrong_stop"] += 1
        elif oc_i == 2:
            c["truncated"] += 1
        elif oc_i == 3:
            c["left_area"] += 1
    c["sum_steps"] += steps
    c["sum_path_l1"] += path_l1
    c["sum_final_l1"] += final_l1
    if final_l1 <= 1:
        c["within1"] += 1


def _eval_volume_worker(task: tuple) -> dict[str, Any]:
    (
        vid,
        data_root_s,
        semfg_root_s,
        frames_v1_s,
        ideac_dir_s,
        cnn_pred_s,
        pcp_cache_s,
        bundle_path_s,
        polish_cfg,
    ) = task

    for _p in (str(_THIS_DIR), str(_PARENT_DIR), semfg_root_s, str(Path(semfg_root_s) / "scripts")):
        if _p and _p not in sys.path:
            sys.path.insert(0, _p)

    import controller as ctl
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs
    import jev_system1 as js1
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym.benchmark import _sample_starts

    t0 = time.time()
    data_root = Path(data_root_s)
    man = fs.load_manifest(data_root)
    sess = man[vid]["acquired_date"]
    grid_size = int(man[vid]["grid_size"])
    half_scalar = grid_size // 2

    # --- Load FastSim VolumeTable + b2a1ae4 neural tables ---
    tab = fs.VolumeTable(vid, Path(frames_v1_s), man[vid])
    fs.install_patches()

    emb_d = np.load(Path(ideac_dir_s) / "emb_cache" / f"{vid}.npz")
    emb_offs = [tuple(int(v) for v in o) for o in emb_d["offsets"]]
    emb_map = {o: i for i, o in enumerate(emb_offs)}
    perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
    emb_arr = emb_d["emb"][perm].astype(np.float32)
    stat_arr = emb_d["stats"][perm].astype(np.float32)
    head = eg.NumpyPairHead(Path(ideac_dir_s) / f"pair_head_{sess}.npz")
    offsets_arr = np.asarray(tab.offsets, dtype=np.float32)
    pair_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    if "cnn_pm2" not in ex._PRED_TABLES:
        ex.load_pred_table("cnn_pm2", Path(cnn_pred_s))
    cnn_pred_fn = ex.table_predictor("cnn_pm2", (-2, 0, 2))

    def _encode_cached(tok):
        _, idx = fs._resolve(tok)
        return emb_arr[idx], stat_arr[idx]

    def _pair_eval_cached(_pa, ima, _pb, imb):
        _, ia = fs._resolve(ima)
        _, ib = fs._resolve(imb)
        key = (ia, ib) if ia <= ib else (ib, ia)
        got = pair_cache.get(key)
        if got is not None:
            return got
        dp = (offsets_arr[key[1]] - offsets_arr[key[0]])[None, :]
        mu_m, var_m = head.predict_pairs_sym8(
            emb_arr[key[0] : key[0] + 1],
            emb_arr[key[1] : key[1] + 1],
            stat_arr[key[0] : key[0] + 1],
            stat_arr[key[1] : key[1] + 1],
            dp,
        )
        mv = (mu_m[0].astype(np.float64), var_m[0].astype(np.float64))
        pair_cache[key] = mv
        return mv

    jev_head = js1.JevSystem1Head.load(Path(bundle_path_s), fold_key=sess)

    # --- Load PCP + precomputed PhysicsMetrics cache ---
    pd = np.load(Path(pcp_cache_s) / f"{vid}.npz")
    p_offsets = pd["offsets"]
    p_half = tuple(int(v) for v in pd["half"])
    p_pols = pd["pol"]
    p_noises = pd["noise"]
    p_phys = pd["phys"]
    p_index = {tuple(int(v) for v in o): i for i, o in enumerate(p_offsets)}
    tab_to_pcp = [p_index[o] for o in tab.offsets]

    p_metrics_list = [
        ctl.PhysicsMetrics(
            score=float(r[0]), coarse_score=float(r[1]), lmax_score=float(r[2]),
            ellipticity=float(r[3]), major_angle_rad=float(r[4]),
            scale_scores=(float(r[5]), float(r[6]), float(r[7])),
        )
        for r in p_phys
    ]

    # Bit-identical per-volume memoization for PCP make_frame / pair_blur / fit_blur_model
    orig_make = pcp.make_frame
    orig_pair = pcp.pair_blur
    orig_fit = pcp.fit_blur_model
    parts_memo: dict[int, tuple] = {}
    pair_memo: dict[tuple[int, int], Any] = {}
    fit_memo: dict[tuple, Any] = {}

    def _describe_fastsim_tok(tok):
        _, idx = fs._resolve(tok)
        pidx = tab_to_pcp[idx]
        return (pidx, p_noises[pidx])

    def _describe_pcp_tok(pidx: int):
        return (int(pidx), p_noises[int(pidx)])

    def _make_memo(pos, pol_tok, noise, p):
        idx = int(pol_tok)
        t = parts_memo.get(idx)
        if t is None:
            f = orig_make(pos, p_pols[idx], float(p_noises[idx]), p)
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

    pcp.make_frame = _make_memo
    pcp.pair_blur = _pair_memo
    pcp.fit_blur_model = _fit_memo

    starts = tab.lattice_starts()
    seed0_set = set(_sample_starts(starts, 64, np.random.default_rng(0)))
    vi_num = int(vid.split("_")[1])

    rf_rows: list[list[Any]] = []
    pol_rows: list[list[Any]] = []
    pv_counts: dict[tuple[str, int, str, str], dict[str, int]] = {}
    for mname in ("regime_fusion", "pcp_phys_polish"):
        for cap in CAPS:
            for sub, strat in (("all", "all"), ("all", "interior"), ("seed0", "all"), ("seed0", "interior")):
                pv_counts[(mname, cap, sub, strat)] = _empty_counts()

    try:
        # 1) Controller 1: RegimeFusionController (ONE real unified controller across all 3 caps!)
        rf_ctl = pfc.RegimeFusionController(
            jev_head=jev_head,
            cnn_predict_fn=cnn_pred_fn,
            encode_fn=_encode_cached,
            pair_head=head,
            pair_eval_fn=_pair_eval_cached,
            pair_shift_fn=lambda _a, _b: (0.0, 0.0, False),  # unused before sim.stop() when compute_stop_heads=False
            threshold=pfc.REGIME_FUSION_THRESHOLD,
            describe_fn=_describe_fastsim_tok,
            compute_stop_heads=False,
        )
        for cap in CAPS:
            sim = fs.FastSim(tab, cap)
            for st in starts:
                sim.reset(st)
                info = rf_ctl.run(sim)
                assert sim.done, f"RegimeFusion did not finish cleanly on {vid} cap={cap} st={st}"
                assert 1 <= sim.steps <= cap, f"Step accounting violation: {sim.steps} > {cap}"
                assert info["harness_stop"] == 0, f"Unexpected harness_stop on {vid} cap={cap} st={st}"
                expected_branch = "pcp_c3_frozen" if (cap - 1) < pfc.REGIME_FUSION_THRESHOLD else "system1_b2a1ae4"
                assert info["branch"] == expected_branch, f"Branch mismatch: {info['branch']} != {expected_branch}"

                r = sim.result_row()
                oc_i = OUT_MAP[r["outcome"]]
                steps = int(r["steps"])
                path_l1 = int(r["path_l1"])
                final_l1 = int(r["final_l1"])
                fz, fx, fy = int(r["final"][0]), int(r["final"][1]), int(r["final"][2])
                rf_rows.append([
                    cap, vi_num, int(st[0]), int(st[1]), int(st[2]),
                    1 if info["branch"] == "pcp_c3_frozen" else 0,
                    info["sub_route"], oc_i, steps, path_l1, final_l1, fz, fx, fy,
                ])

                is_int = abs(st[0]) <= half_scalar - 2
                is_s0 = st in seed0_set
                _add_counts(pv_counts[("regime_fusion", cap, "all", "all")], oc_i, steps, path_l1, final_l1)
                if is_int:
                    _add_counts(pv_counts[("regime_fusion", cap, "all", "interior")], oc_i, steps, path_l1, final_l1)
                if is_s0:
                    _add_counts(pv_counts[("regime_fusion", cap, "seed0", "all")], oc_i, steps, path_l1, final_l1)
                    if is_int:
                        _add_counts(pv_counts[("regime_fusion", cap, "seed0", "interior")], oc_i, steps, path_l1, final_l1)

        # 2) Controller 2: PCPPhysicsPolishController (100% zero neural weights!)
        orig_phys_fn = ctl.compute_physics_metrics

        def _phys_pcp_tok(tok, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
            if isinstance(tok, (int, np.integer)):
                return p_metrics_list[int(tok)]
            return orig_phys_fn(tok, scales=scales, coarse_scales=coarse_scales)

        ctl.compute_physics_metrics = _phys_pcp_tok
        try:
            pol_ctl = pfc.PCPPhysicsPolishController(
                mode=polish_cfg["mode"],
                max_pcp_steps=polish_cfg["max_pcp_steps"],
                min_polish_rem=polish_cfg["min_polish_rem"],
                phys_max_excursion=polish_cfg["phys_max_excursion"],
                use_polish=True,
                describe_fn=_describe_pcp_tok,
                metrics_fn=_phys_pcp_tok,
            )
            for cap in CAPS:
                sim_p = CachedPCPPhysSim(p_offsets, p_half, max_steps=cap, margin=2)
                for st in starts:
                    sim_p.reset(st)
                    info = pol_ctl.run(sim_p)
                    assert sim_p.done, f"PCPPolish did not finish cleanly on {vid} cap={cap} st={st}"
                    assert 1 <= sim_p.steps <= cap, f"Step accounting violation: {sim_p.steps} > {cap}"
                    oc_i = OUT_MAP[sim_p.outcome]
                    steps = int(sim_p.steps)
                    pcp_steps = int(info["pcp_steps"])
                    path_l1 = int(sim_p.path_l1)
                    fz, fx, fy = int(sim_p._pos[0]), int(sim_p._pos[1]), int(sim_p._pos[2])
                    final_l1 = abs(fz) + abs(fx) + abs(fy)
                    pol_rows.append([
                        cap, vi_num, int(st[0]), int(st[1]), int(st[2]),
                        oc_i, steps, pcp_steps, path_l1, final_l1, fz, fx, fy, info["handoff_reason"],
                    ])

                    is_int = abs(st[0]) <= half_scalar - 2
                    is_s0 = st in seed0_set
                    _add_counts(pv_counts[("pcp_phys_polish", cap, "all", "all")], oc_i, steps, path_l1, final_l1)
                    if is_int:
                        _add_counts(pv_counts[("pcp_phys_polish", cap, "all", "interior")], oc_i, steps, path_l1, final_l1)
                    if is_s0:
                        _add_counts(pv_counts[("pcp_phys_polish", cap, "seed0", "all")], oc_i, steps, path_l1, final_l1)
                        if is_int:
                            _add_counts(pv_counts[("pcp_phys_polish", cap, "seed0", "interior")], oc_i, steps, path_l1, final_l1)
        finally:
            ctl.compute_physics_metrics = orig_phys_fn
    finally:
        pcp.make_frame = orig_make
        pcp.pair_blur = orig_pair
        pcp.fit_blur_model = orig_fit

    return {
        "volume": vid,
        "session": sess,
        "split": "blind14" if vid in BLIND14_SET else "train26",
        "wall_s": round(time.time() - t0, 2),
        "rf_rows": rf_rows,
        "pol_rows": pol_rows,
        "pv_counts": {f"{m}:{c}:{s}:{st}": v for (m, c, s, st), v in pv_counts.items()},
    }


def _live_verify_worker(task: tuple) -> dict[str, Any]:
    """Fresh UN-MEMOIZED live SEMSimulator verification on raw uint8 micrographs."""
    (
        vid,
        data_root_s,
        semfg_root_s,
        oob_cache_s,
        ideac_dir_s,
        bundle_path_s,
        polish_cfg,
        rf_expected,
        pol_expected,
        n_starts,
    ) = task

    import cv2
    cv2.setNumThreads(1)
    import onnxruntime as ort

    for _p in (str(_THIS_DIR), str(_PARENT_DIR), semfg_root_s, str(Path(semfg_root_s) / "scripts")):
        if _p and _p not in sys.path:
            sys.path.insert(0, _p)

    import cnn_jump as cj
    import eval_gpu_sota as eg
    import fastsim as fs
    import ideac_stopflag as isf
    import jev_system1 as js1
    import seam_cache as sc
    from sem_fastgym import SEMSimulator
    from sem_fastgym.benchmark import _sample_starts

    t0 = time.time()
    data_root = Path(data_root_s)
    man = fs.load_manifest(data_root)
    sess = man[vid]["acquired_date"]
    vi_num = int(vid.split("_")[1])

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    cnn_ort = ort.InferenceSession(str(_PARENT_DIR / "bundle" / f"cnn_pm2_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
    enc_ort = ort.InferenceSession(str(_PARENT_DIR / "bundle_ideac" / f"idea_c_enc_{sess}.fp16.onnx"), so, providers=["CPUExecutionProvider"])
    head_np = eg.NumpyPairHead(Path(ideac_dir_s) / f"pair_head_{sess}.npz")
    jev_head = js1.JevSystem1Head.load(Path(bundle_path_s), fold_key=sess)
    top = (388 - 320) // 2

    def _encode_live(img_u8: np.ndarray):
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
        x_cnn = cj.preprocess(frames)[None]
        return cnn_ort.run(None, {"x": x_cnn})[0][0]

    def _pair_eval_live(pa, ima, pb, imb):
        ea, sa = _encode_live(ima)
        eb, sb = _encode_live(imb)
        dp = np.array([[float(pb[0] - pa[0]), float(pb[1] - pa[1]), float(pb[2] - pa[2])]], dtype=np.float32)
        mu_m, var_m = head_np.predict_pairs_sym8(ea[None], eb[None], sa[None], sb[None], dp)
        return mu_m[0].astype(np.float64), var_m[0].astype(np.float64)

    def _shift_live(ima, imb):
        sh, rs, _dx, _dy, ok = sc.shift_px(ima, imb)
        return sh, rs, ok

    # Sample deterministic starts from this volume's real start offsets
    sim0 = SEMSimulator(data_root, volume_ids=[vid], max_steps=50, open_world_margin=2, oob_fit_cache=oob_cache_s)
    chosen = _sample_starts(sim0.start_offsets(vid), n_starts, np.random.default_rng(13 + vi_num))

    rf_ctl = pfc.RegimeFusionController(
        jev_head=jev_head,
        cnn_predict_fn=_cnn_live,
        encode_fn=_encode_live,
        pair_head=head_np,
        pair_eval_fn=_pair_eval_live,
        pair_shift_fn=_shift_live,
        threshold=pfc.REGIME_FUSION_THRESHOLD,
        describe_fn=None,  # LIVE un-memoized FFT!
        compute_stop_heads=False,
    )
    pol_ctl = pfc.PCPPhysicsPolishController(
        mode=polish_cfg["mode"],
        max_pcp_steps=polish_cfg["max_pcp_steps"],
        min_polish_rem=polish_cfg["min_polish_rem"],
        phys_max_excursion=polish_cfg["phys_max_excursion"],
        use_polish=True,
        describe_fn=None,  # LIVE un-memoized FFT!
        metrics_fn=None,   # LIVE un-memoized OpenCV Sobel/GaussianBlur!
    )

    stats: dict[str, dict[str, Any]] = {
        "regime_fusion": {"episodes": 0, "mismatches": 0, "mismatch_samples": [], "cpu_s": 0.0, "calls": 0, "cap15_cpu_s": 0.0, "cap15_calls": 0},
        "pcp_phys_polish": {"episodes": 0, "mismatches": 0, "mismatch_samples": [], "cpu_s": 0.0, "calls": 0},
    }

    for cap in CAPS:
        sim = SEMSimulator(data_root, volume_ids=[vid], max_steps=cap, open_world_margin=2, oob_fit_cache=oob_cache_s)
        for st in chosen:
            key = f"{cap}:{st[0]},{st[1]},{st[2]}"

            # Live RegimeFusion
            sim.reset(volume_id=vid, start=st)
            info_rf = rf_ctl.run(sim)
            res_rf = sim.stop()
            got_rf = {
                "branch": 1 if info_rf["branch"] == "pcp_c3_frozen" else 0,
                "oc": OUT_MAP[str(res_rf.outcome)],
                "steps": int(res_rf.steps),
                "final": [int(v) for v in res_rf.final_offset],
            }
            exp_rf = rf_expected[key]
            st_rf = stats["regime_fusion"]
            st_rf["episodes"] += 1
            st_rf["cpu_s"] += float(info_rf["policy_cpu_s"])
            st_rf["calls"] += int(info_rf["calls"])
            if cap == 15:
                st_rf["cap15_cpu_s"] += float(info_rf["policy_cpu_s"])
                st_rf["cap15_calls"] += int(info_rf["calls"])
            if got_rf != exp_rf:
                st_rf["mismatches"] += 1
                if len(st_rf["mismatch_samples"]) < 5:
                    st_rf["mismatch_samples"].append({"vol": vid, "key": key, "got": got_rf, "expected": exp_rf})

            # Live PCPPhysicsPolish
            sim.reset(volume_id=vid, start=st)
            info_pol = pol_ctl.run(sim)
            res_pol = sim.stop()
            got_pol = {
                "oc": OUT_MAP[str(res_pol.outcome)],
                "steps": int(res_pol.steps),
                "final": [int(v) for v in res_pol.final_offset],
            }
            exp_pol = pol_expected[key]
            st_pol = stats["pcp_phys_polish"]
            st_pol["episodes"] += 1
            st_pol["cpu_s"] += float(info_pol["policy_cpu_s"])
            st_pol["calls"] += int(res_pol.steps)
            if got_pol != exp_pol:
                st_pol["mismatches"] += 1
                if len(st_pol["mismatch_samples"]) < 5:
                    st_pol["mismatch_samples"].append({"vol": vid, "key": key, "got": got_pol, "expected": exp_pol})

    return {"volume": vid, "wall_s": round(time.time() - t0, 2), "stats": stats}


def _write_gz_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf.getvalue())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--semfg-root", type=Path, required=True)
    ap.add_argument("--frames-v1", type=Path, required=True)
    ap.add_argument("--ideac-dir", type=Path, required=True)
    ap.add_argument("--cnn-pred", type=Path, required=True)
    ap.add_argument("--pcp-cache", type=Path, required=True)
    ap.add_argument("--oob-cache", type=Path, required=True)
    ap.add_argument("--tuning-json", type=Path, default=_THIS_DIR / "logs" / "train26_handoff_tuning.json")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--live-starts-per-vol", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    # 1. Verify frozen policy & bundle SHA-256 digests before running
    pcp_sha = pfc.verify_frozen_pcp()
    bundle_path = _PARENT_DIR / "models" / "jev_system1_loso.json.gz"
    bundle_sha = pfc.sha256_file(bundle_path)
    if bundle_sha != EXPECTED_JEV_BUNDLE_SHA256:
        raise SystemExit(f"System-1 bundle SHA-256 mismatch: got {bundle_sha}")
    pcp_ref_path = _THIS_DIR / "logs" / "pervolume_pcp_c3_065f6f2_ref.csv.gz"
    pcp_ref_sha = pfc.sha256_file(pcp_ref_path)
    if pcp_ref_sha != EXPECTED_PCP_REF_CSV_SHA256:
        raise SystemExit(f"PCP-C3 reference CSV SHA-256 mismatch: got {pcp_ref_sha}")

    # Load frozen Train-26-selected polish config
    tuning_doc = json.loads(args.tuning_json.read_text(encoding="utf-8"))
    assert tuning_doc["blind14_touched"] is False, "Tuning doc must not have touched Blind-14!"
    polish_cfg = dict(tuning_doc["selected"])
    print(f"[0.0s] Verified SHA-256s. Frozen Train-26 polish config: {polish_cfg}", flush=True)

    # 2. Full 40-volume end-to-end execution of BOTH unified controllers
    vids_ordered = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
    tasks = [
        (
            v,
            str(args.data_root),
            str(args.semfg_root),
            str(args.frames_v1),
            str(args.ideac_dir),
            str(args.cnn_pred),
            str(args.pcp_cache),
            str(bundle_path),
            polish_cfg,
        )
        for v in vids_ordered
    ]

    by_vol: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_eval_volume_worker, tasks):
            by_vol[r["volume"]] = r
            print(f"[{time.time()-t0:5.1f}s] Evaluated {r['volume']} ({r['split']}, {r['wall_s']}s)", flush=True)

    # Assemble sorted episode rows & per-volume CSV rows
    rf_all_rows: list[list[Any]] = []
    pol_all_rows: list[list[Any]] = []
    pv_rows: list[list[Any]] = []

    rf_lookup: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    pol_lookup: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    for v in VIDS:
        vr = by_vol[v]
        rf_all_rows.extend(vr["rf_rows"])
        pol_all_rows.extend(vr["pol_rows"])
        for row in vr["rf_rows"]:
            cap, _, sz, sx, sy, br, _, oc_i, steps, _, _, fz, fx, fy = row
            rf_lookup[v][f"{cap}:{sz},{sx},{sy}"] = {"branch": br, "oc": oc_i, "steps": steps, "final": [fz, fx, fy]}
        for row in vr["pol_rows"]:
            cap, _, sz, sx, sy, oc_i, steps, _, _, _, fz, fx, fy, _ = row
            pol_lookup[v][f"{cap}:{sz},{sx},{sy}"] = {"oc": oc_i, "steps": steps, "final": [fz, fx, fy]}
        for mname in ("regime_fusion", "pcp_phys_polish"):
            for cap in CAPS:
                for sub, strat in (("all", "all"), ("all", "interior"), ("seed0", "all"), ("seed0", "interior")):
                    c = vr["pv_counts"][f"{mname}:{cap}:{sub}:{strat}"]
                    pv_rows.append([mname, cap, v, vr["split"], vr["session"], sub, strat] + [c[k] for k in COUNT_COLS])

    # Sort episode rows canonically by (cap desc, vol, sz, sx, sy)
    rf_all_rows.sort(key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))
    pol_all_rows.sort(key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))

    # 3. Exact parity assertions against b2a1ae4 (Caps 50/25) and frozen PCP-C3 (Cap 15)
    jev_ep_ref: dict[tuple[int, int, int, int, int], tuple[int, int, int, int]] = {}
    with gzip.open(_PARENT_DIR / "logs" / "jev_episodes.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cap = int(r["cap"])
            if cap in (50, 25):
                jev_ep_ref[(cap, int(r["vol"]), int(r["sz"]), int(r["sx"]), int(r["sy"]))] = (
                    int(r["oc"]), int(r["steps"]), int(r["path_l1"]), int(r["final_l1"])
                )
    rf_vs_b2_diffs = 0
    rf_vs_b2_checked = 0
    for row in rf_all_rows:
        cap, vi, sz, sx, sy, br, _, oc_i, steps, pl1, fl1, _, _, _ = row
        if cap in (50, 25):
            rf_vs_b2_checked += 1
            assert br == 0
            if (oc_i, steps, pl1, fl1) != jev_ep_ref[(cap, vi, sz, sx, sy)]:
                rf_vs_b2_diffs += 1
        else:
            assert br == 1
    assert rf_vs_b2_checked == 50692 and rf_vs_b2_diffs == 0, f"b2a1ae4 parity failed: {rf_vs_b2_diffs}/{rf_vs_b2_checked}"

    pcp_ref_c15: dict[str, dict[str, int]] = {}
    with gzip.open(pcp_ref_path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "pcp_c3_frozen" and int(r["cap"]) == 15 and r["subset"] == "all" and r["stratum"] == "all":
                pcp_ref_c15[r["volume"]] = {k: int(r[k]) for k in COUNT_COLS}
    rf_vs_pcp15_diffs = 0
    for v in VIDS:
        got = by_vol[v]["pv_counts"]["regime_fusion:15:all:all"]
        exp = pcp_ref_c15[v]
        if any(got[k] != exp[k] for k in ("n", "success", "wrong_stop", "truncated", "left_area", "sum_steps", "within1")):
            rf_vs_pcp15_diffs += 1
    assert rf_vs_pcp15_diffs == 0, f"PCP-C3 Cap-15 parity failed on {rf_vs_pcp15_diffs} volumes!"
    print(f"[{time.time()-t0:5.1f}s] Exact execution parity PASS: 0/{rf_vs_b2_checked} diffs vs b2a1ae4 (Caps 50/25), 0/40 vol diffs vs PCP-C3 (Cap 15)", flush=True)

    # 4. Live UN-MEMOIZED SEMSimulator verification (>= 160 episodes: all 14 Blind-14 + 4 Train-26 = 18 vols x 4 starts x 3 caps x 2 controllers = 432 episodes!)
    live_vols = list(BLIND14_VOLS) + ["vol_01", "vol_12", "vol_16", "vol_39"]
    live_tasks = [
        (
            v,
            str(args.data_root),
            str(args.semfg_root),
            str(args.oob_cache),
            str(args.ideac_dir),
            str(bundle_path),
            polish_cfg,
            rf_lookup[v],
            pol_lookup[v],
            args.live_starts_per_vol,
        )
        for v in live_vols
    ]
    print(f"[{time.time()-t0:5.1f}s] Running live UN-MEMOIZED SEMSimulator check across {len(live_vols)} vols ({len(live_vols)*args.live_starts_per_vol*3*2} episodes)...", flush=True)
    live_agg = {
        "regime_fusion": {"episodes": 0, "mismatches": 0, "mismatch_samples": [], "cpu_s": 0.0, "calls": 0, "cap15_cpu_s": 0.0, "cap15_calls": 0},
        "pcp_phys_polish": {"episodes": 0, "mismatches": 0, "mismatch_samples": [], "cpu_s": 0.0, "calls": 0},
    }
    with ProcessPoolExecutor(max_workers=min(args.workers, len(live_vols))) as pool:
        for lr in pool.map(_live_verify_worker, live_tasks):
            for k in ("regime_fusion", "pcp_phys_polish"):
                live_agg[k]["episodes"] += lr["stats"][k]["episodes"]
                live_agg[k]["mismatches"] += lr["stats"][k]["mismatches"]
                live_agg[k]["cpu_s"] += lr["stats"][k]["cpu_s"]
                live_agg[k]["calls"] += lr["stats"][k]["calls"]
                if k == "regime_fusion":
                    live_agg[k]["cap15_cpu_s"] += lr["stats"][k]["cap15_cpu_s"]
                    live_agg[k]["cap15_calls"] += lr["stats"][k]["cap15_calls"]
                live_agg[k]["mismatch_samples"].extend(lr["stats"][k]["mismatch_samples"][:3])
    total_live_eps = live_agg["regime_fusion"]["episodes"] + live_agg["pcp_phys_polish"]["episodes"]
    total_live_mm = live_agg["regime_fusion"]["mismatches"] + live_agg["pcp_phys_polish"]["mismatches"]
    print(
        f"[{time.time()-t0:5.1f}s] Live un-memoized SEMSimulator check DONE: "
        f"regime_fusion {live_agg['regime_fusion']['mismatches']}/{live_agg['regime_fusion']['episodes']} mismatches, "
        f"pcp_phys_polish {live_agg['pcp_phys_polish']['mismatches']}/{live_agg['pcp_phys_polish']['episodes']} mismatches "
        f"(total {total_live_mm}/{total_live_eps})",
        flush=True,
    )

    # 5. Blind-14 failure forensics (especially vol_25, vol_21, vol_22, vol_24)
    forensics: dict[str, Any] = {}
    for mkey, rows in (("regime_fusion", rf_all_rows), ("pcp_phys_polish", pol_all_rows)):
        by_cap: dict[str, Any] = {}
        for cap in CAPS:
            per_vol_hits = defaultdict(lambda: [0, 0])  # [succ, n]
            wrong_coords = Counter()
            for r in rows:
                if r[0] != cap:
                    continue
                v = f"vol_{r[1]:02d}"
                if v not in BLIND14_SET:
                    continue
                oc_i = r[7] if mkey == "regime_fusion" else r[5]
                fz, fx, fy = (r[11], r[12], r[13]) if mkey == "regime_fusion" else (r[10], r[11], r[12])
                per_vol_hits[v][1] += 1
                if oc_i == 0:
                    per_vol_hits[v][0] += 1
                elif oc_i == 1:
                    wrong_coords[(v, fz, fx, fy)] += 1
            by_cap[str(cap)] = {
                "key_vols": {
                    v: {"success": per_vol_hits[v][0], "n": per_vol_hits[v][1], "exact": round(per_vol_hits[v][0] / per_vol_hits[v][1], 4)}
                    for v in ("vol_21", "vol_22", "vol_24", "vol_25")
                },
                "top_wrong_stops": [
                    {"volume": v, "coord": [fz, fx, fy], "count": cnt}
                    for (v, fz, fx, fy), cnt in wrong_coords.most_common(8)
                ],
            }
        forensics[mkey] = by_cap

    # 6. Write compact gzip CSV logs + JSON summary with SHA-256 digests
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rf_ep_path = args.out_dir / "regime_fusion_episodes.csv.gz"
    pol_ep_path = args.out_dir / "pcp_polish_episodes.csv.gz"
    pv_path = args.out_dir / "pervolume_pcp_fusion.csv.gz"

    _write_gz_csv(
        rf_ep_path,
        ["cap", "vol", "sz", "sx", "sy", "branch", "sub_route", "oc", "steps", "path_l1", "final_l1", "fz", "fx", "fy"],
        rf_all_rows,
    )
    _write_gz_csv(
        pol_ep_path,
        ["cap", "vol", "sz", "sx", "sy", "oc", "steps", "pcp_steps", "path_l1", "final_l1", "fz", "fx", "fy", "reason"],
        pol_all_rows,
    )
    _write_gz_csv(
        pv_path,
        ["method", "cap", "volume", "split", "session", "subset", "stratum"] + COUNT_COLS,
        pv_rows,
    )

    def _agg_split(mname: str, vids: tuple[str, ...], cap: int, sub: str = "all", strat: str = "all") -> dict[str, Any]:
        tot = {k: sum(by_vol[v]["pv_counts"][f"{mname}:{cap}:{sub}:{strat}"][k] for v in vids) for k in COUNT_COLS}
        n = tot["n"]
        return {
            **tot,
            "exact": round(tot["success"] / n, 4),
            "within1_rate": round(tot["within1"] / n, 4),
            "oob_rate": round(tot["left_area"] / n, 4),
            "wrong_rate": round(tot["wrong_stop"] / n, 4),
            "trunc_rate": round(tot["truncated"] / n, 4),
            "mean_steps": round(tot["sum_steps"] / n, 2),
        }

    summary_splits: dict[str, Any] = {}
    for sname, vtuple in (("blind14", BLIND14_VOLS), ("train26", TRAIN26_VOLS), ("full40", VIDS)):
        summary_splits[sname] = {}
        for mname in ("regime_fusion", "pcp_phys_polish"):
            summary_splits[sname][mname] = {}
            for cap in CAPS:
                for sub, strat in (("all", "all"), ("all", "interior"), ("seed0", "all"), ("seed0", "interior")):
                    summary_splits[sname][mname][f"{cap}:{sub}:{strat}"] = _agg_split(mname, vtuple, cap, sub, strat)

    checksums = {
        "vendor_pcp_c3_065f6f2.py": pcp_sha,
        "../models/jev_system1_loso.json.gz": bundle_sha,
        "logs/pervolume_pcp_c3_065f6f2_ref.csv.gz": pcp_ref_sha,
        "logs/train26_handoff_tuning.json": pfc.sha256_file(args.tuning_json),
        "logs/regime_fusion_episodes.csv.gz": pfc.sha256_file(rf_ep_path),
        "logs/pcp_polish_episodes.csv.gz": pfc.sha256_file(pol_ep_path),
        "logs/pervolume_pcp_fusion.csv.gz": pfc.sha256_file(pv_path),
    }

    results_doc = {
        "meta": {
            "track": "feat-325-pcp-neural-fusion",
            "base_commit": "b2a1ae4",
            "frozen_pcp_commit": "065f6f2",
            "zero_privileged_inputs": True,
            "strict_step_accounting": True,
            "zero_stitching": True,
            "blind14_volumes": list(BLIND14_VOLS),
            "train26_volumes": list(TRAIN26_VOLS),
        },
        "configs": {
            "regime_fusion": {
                "steps_remaining_threshold": pfc.REGIME_FUSION_THRESHOLD,
                "tight_branch": "vendor_pcp_c3_065f6f2 (0 neural weights)",
                "standard_branch": "jev_system1 unified controller (b2a1ae4, zero retraining)",
            },
            "pcp_phys_polish": {
                "zero_neural_weights": True,
                "tuned_strictly_on": "train26_only",
                "frozen_config": polish_cfg,
            },
        },
        "sha256": checksums,
        "execution_parity": {
            "regime_fusion_caps50_25_vs_b2a1ae4": {"checked": rf_vs_b2_checked, "diffs": rf_vs_b2_diffs},
            "regime_fusion_cap15_vs_pcp_c3_ref": {"volumes_checked": 40, "volume_diffs": rf_vs_pcp15_diffs},
        },
        "live_unmemoized_verification": {
            "volumes": live_vols,
            "starts_per_volume": args.live_starts_per_vol,
            "caps": list(CAPS),
            "total_episodes": total_live_eps,
            "total_mismatches": total_live_mm,
            "regime_fusion": {
                "episodes": live_agg["regime_fusion"]["episodes"],
                "mismatches": live_agg["regime_fusion"]["mismatches"],
                "mismatch_samples": live_agg["regime_fusion"]["mismatch_samples"],
                "cap15_pcp_ms_per_call": round(1e3 * live_agg["regime_fusion"]["cap15_cpu_s"] / max(live_agg["regime_fusion"]["cap15_calls"], 1), 3),
            },
            "pcp_phys_polish": {
                "episodes": live_agg["pcp_phys_polish"]["episodes"],
                "mismatches": live_agg["pcp_phys_polish"]["mismatches"],
                "mismatch_samples": live_agg["pcp_phys_polish"]["mismatch_samples"],
                "ms_per_call": round(1e3 * live_agg["pcp_phys_polish"]["cpu_s"] / max(live_agg["pcp_phys_polish"]["calls"], 1), 3),
            },
        },
        "summary": summary_splits,
        "blind14_forensics": forensics,
        "wall_s": round(time.time() - t0, 2),
    }

    res_path = args.out_dir / "pcp_fusion_results.json"
    res_path.write_text(json.dumps(results_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Print headline table (Blind-14 FIRST!)
    print("\n=== PRIMARY: BLIND-14 (vol_18..vol_31, 10,206 starts) ===")
    for mname in ("regime_fusion", "pcp_phys_polish"):
        s50 = summary_splits["blind14"][mname]["50:all:all"]
        s25 = summary_splits["blind14"][mname]["25:all:all"]
        s15 = summary_splits["blind14"][mname]["15:all:all"]
        print(
            f"  {mname:18s} | Cap50={s50['exact']:.4f} ({s50['success']}/{s50['n']}, oob={s50['oob_rate']:.4f}) | "
            f"Cap25={s25['exact']:.4f} ({s25['success']}/{s25['n']}, oob={s25['oob_rate']:.4f}) | "
            f"Cap15={s15['exact']:.4f} ({s15['success']}/{s15['n']}, oob={s15['oob_rate']:.4f})"
        )
    print("\n=== SECONDARY: FULL-40 (25,346 starts) ===")
    for mname in ("regime_fusion", "pcp_phys_polish"):
        s50 = summary_splits["full40"][mname]["50:all:all"]
        s25 = summary_splits["full40"][mname]["25:all:all"]
        s15 = summary_splits["full40"][mname]["15:all:all"]
        print(
            f"  {mname:18s} | Cap50={s50['exact']:.4f} ({s50['success']}/{s50['n']}) | "
            f"Cap25={s25['exact']:.4f} ({s25['success']}/{s25['n']}) | "
            f"Cap15={s15['exact']:.4f} ({s15['success']}/{s15['n']})"
        )
    print(f"\nWrote {res_path} and gzipped episode/pervolume logs in {results_doc['wall_s']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
