#!/usr/bin/env python3
"""Full 40-volume run of the unified 3-regime controller and the escape probe, plus live checks.

1. ``UnifiedThreeRegimeController`` (escape off) runs end to end as ONE controller on
   every start of all 40 volumes at caps 50 / 25 / 15 (25,346 starts x 3 = 76,038
   episodes) on the cached table simulator ``FastSim``. Its rows are compared with the
   two parent episode logs: cap 50 with System-1 (``../logs/jev_episodes.csv.gz``) and
   caps 25 / 15 with the polish arm (``../pcp_fusion/logs/pcp_polish_episodes.csv.gz``).
2. ``PCPPolishEscapeController`` with the Train-26-best escape candidate (named on the
   command line, read from ``logs/train26_escape_tuning.json``) runs on every start of
   all 40 volumes at the three caps on the cached PCP/physics simulator used for tuning.
3. Live, un-memoized ``SEMSimulator`` episodes on raw uint8 micrographs (live FFT,
   OpenCV and CPU ONNX) for both controllers on all 14 Blind-14 volumes and 4 Train-26
   volumes, plus starts where the escape fired in step 2. Each live episode must match
   its table row (outcome, steps, final offset).

CPU only: CUDA_VISIBLE_DEVICES="" and single-threaded BLAS / OpenMP / ONNX in every worker.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CAPS = (50, 25, 15)
VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41))
BLIND14 = frozenset(f"vol_{i:02d}" for i in range(18, 32))
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
EXPECTED_JEV_BUNDLE_SHA256 = "bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b"
UNI_HDR = ["cap", "vol", "sz", "sx", "sy", "branch_polish", "oc", "steps", "path_l1", "final_l1", "fz", "fx", "fy"]
ESC_HDR = ["cap", "vol", "sz", "sx", "sy", "oc", "steps", "path_l1", "final_l1", "fz", "fx", "fy",
           "rem_at_converge", "fired", "improved", "probes"]


def _paths(semfg_root: str) -> None:
    for p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR), semfg_root, str(Path(semfg_root) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _table_worker(task: tuple) -> dict[str, Any]:
    vid, a, escape_cfg = task
    _paths(a["semfg_root"])
    import controller as ctl
    import controllers_u3 as u3
    import eval_gpu_sota as eg
    import experiments as ex
    import fastsim as fs
    import jev_system1 as js1
    import vendor_pcp_c3_065f6f2 as pcp
    from tune_escape_train26 import install_pcp_cache
    from tune_handoff_train26 import CachedPCPPhysSim

    t0 = time.time()
    man = fs.load_manifest(Path(a["data_root"]))
    sess = man[vid]["acquired_date"]
    vi = int(vid.split("_")[1])

    # ---- 1) Unified controller on FastSim (same setup as ../pcp_fusion/eval_pcp_fusion.py) ----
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
            mu, var = head.predict_pairs_sym8(emb_arr[key[0]:key[0] + 1], emb_arr[key[1]:key[1] + 1],
                                              stat_arr[key[0]:key[0] + 1], stat_arr[key[1]:key[1] + 1], dp)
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

    # PCP memoization keyed on PCP cache index (bit-identical; see tune_escape_train26.install_pcp_cache).
    # install_pcp_cache also routes integer tokens of compute_physics_metrics to the PCP physics cache;
    # FastSim's ndarray tokens still go to the frames_v1 cache installed by fs.install_patches().
    _ml, restore = install_pcp_cache(pcp, ctl, pd)
    uni_rows: list[list[int]] = []
    try:
        uni = u3.UnifiedThreeRegimeController(
            jev_head=jev_head, cnn_predict_fn=cnn_pred_fn, encode_fn=_encode_cached, pair_head=head,
            pair_eval_fn=_pair_eval_cached, pair_shift_fn=lambda _a, _b: (0.0, 0.0, False),
            describe_fn=_describe_fastsim_tok, metrics_fn=None, escape=None, compute_stop_heads=False,
        )
        starts = tab.lattice_starts()
        for cap in CAPS:
            sim = fs.FastSim(tab, cap)
            for st in starts:
                sim.reset(st)
                info = uni.run(sim)
                assert sim.done and 1 <= sim.steps <= cap and info["harness_stop"] == 0
                exp_branch = "system1_b2a1ae4" if cap >= u3.UNIFIED_SYSTEM1_MIN_TOTAL_BUDGET else "pcp_phys_polish"
                assert info["branch"] == exp_branch, (vid, cap, st, info)
                r = sim.result_row()
                f = r["final"]
                uni_rows.append([cap, vi, *st, int(info["branch"] == "pcp_phys_polish"), OUT_MAP[r["outcome"]],
                                 int(r["steps"]), int(r["path_l1"]), int(r["final_l1"]), int(f[0]), int(f[1]), int(f[2])])
    finally:
        restore()

    # ---- 2) Escape candidate on the cached PCP/physics simulator (as in tuning) ----
    esc_rows: list[list[int]] = []
    if escape_cfg is not None:
        offsets = pd["offsets"]
        half = tuple(int(v) for v in pd["half"])
        st_p = sorted(tuple(int(v) for v in o) for o in offsets if all(abs(int(o[k])) <= half[k] for k in range(3)))
        _ml, restore = install_pcp_cache(pcp, ctl, pd)
        try:
            c = u3.PCPPolishEscapeController(escape=escape_cfg, describe_fn=lambda tok: (tok, p_noises[tok]),
                                             metrics_fn=ctl.compute_physics_metrics)
            for cap in CAPS:
                sim = CachedPCPPhysSim(offsets, half, max_steps=cap, margin=2)
                for st in st_p:
                    sim.reset(st)
                    info = c.run(sim)
                    assert sim.done and 1 <= sim.steps <= cap
                    fz, fx, fy = (int(v) for v in sim._pos)
                    esc_rows.append([cap, vi, *st, OUT_MAP[sim.outcome], int(sim.steps), int(sim.path_l1),
                                     abs(fz) + abs(fx) + abs(fy), fz, fx, fy, info["rem_at_converge"],
                                     info["escape_fired"], info["escape_improved"], info["escape_probes"]])
        finally:
            restore()
    return {"volume": vid, "uni_rows": uni_rows, "esc_rows": esc_rows, "wall_s": round(time.time() - t0, 1)}


def _live_worker(task: tuple) -> dict[str, Any]:
    vid, a, escape_cfg, uni_exp, esc_exp, starts_uni, starts_esc = task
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
    from sem_fastgym import SEMSimulator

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
        crop = img_u8[top:top + 320, top:top + 320].astype(np.float32)[None, None]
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

    uni = u3.UnifiedThreeRegimeController(
        jev_head=jev_head, cnn_predict_fn=_cnn_live, encode_fn=_encode_live, pair_head=head_np,
        pair_eval_fn=_pair_eval_live, pair_shift_fn=_shift_live, describe_fn=None, metrics_fn=None,
        escape=None, compute_stop_heads=False,
    )
    esc = u3.PCPPolishEscapeController(escape=escape_cfg, describe_fn=None, metrics_fn=None) if escape_cfg else None
    stats = {k: {"episodes": 0, "mismatches": 0, "samples": [], "fired": 0, "cpu_s": 0.0, "calls": 0}
             for k in ("unified", "escape")}

    def _check(kind: str, ctrl: Any, cap: int, st: tuple, exp: dict, sim: Any) -> None:
        sim.reset(volume_id=vid, start=st)
        c0 = time.process_time()
        info = ctrl.run(sim)
        cpu = time.process_time() - c0
        res = sim.stop()
        got = [OUT_MAP[str(res.outcome)], int(res.steps), [int(v) for v in res.final_offset]]
        s = stats[kind]
        s["episodes"] += 1
        s["cpu_s"] += cpu
        s["calls"] += int(res.steps)
        s["fired"] += int(info.get("escape_fired", 0))
        if got != exp:
            s["mismatches"] += 1
            if len(s["samples"]) < 5:
                s["samples"].append({"vol": vid, "cap": cap, "start": list(st), "got": got, "expected": exp})

    for cap in CAPS:
        sim = SEMSimulator(Path(a["data_root"]), volume_ids=[vid], max_steps=cap, open_world_margin=2,
                           oob_fit_cache=a["oob_cache"])
        for st in starts_uni:
            _check("unified", uni, cap, st, uni_exp[f"{cap}:{st[0]},{st[1]},{st[2]}"], sim)
        if esc is not None:
            for st in starts_esc.get(str(cap), []):
                _check("escape", esc, cap, st, esc_exp[f"{cap}:{st[0]},{st[1]},{st[2]}"], sim)
    return {"volume": vid, "stats": stats, "wall_s": round(time.time() - t0, 1)}


def _write_gz_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with gzip.GzipFile(filename="", mode="wb", fileobj=path.open("wb"), mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))


def _read_parent(path: Path, cols: list[str]) -> dict[tuple, tuple]:
    out = {}
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            out[(int(r["cap"]), int(r["vol"]), int(r["sz"]), int(r["sx"]), int(r["sy"]))] = tuple(int(r[c]) for c in cols)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("data-root", "semfg-root", "frames-v1", "ideac-dir", "cnn-pred", "pcp-cache", "oob-cache"):
        ap.add_argument(f"--{k}", type=str, required=True)
    ap.add_argument("--escape-tuning", type=Path, default=_THIS_DIR / "logs" / "train26_escape_tuning.json")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--live-starts-per-vol", type=int, default=4)
    ap.add_argument("--live-escape-fired-per-vol-cap", type=int, default=3)
    args = ap.parse_args()
    if args.workers > 16:
        raise SystemExit("at most 16 CPU workers")
    t0 = time.time()

    import controllers as pfc  # ../pcp_fusion/controllers.py

    pfc.verify_frozen_pcp()
    bundle = _SPIKE_DIR / "models" / "jev_system1_loso.json.gz"
    if pfc.sha256_file(bundle) != EXPECTED_JEV_BUNDLE_SHA256:
        raise SystemExit("System-1 bundle SHA-256 mismatch")
    tun = json.loads(args.escape_tuning.read_text())
    assert tun["blind14_touched"] is False
    esc_name = tun["train26_best_escape_candidate"]
    escape_cfg = tun["candidates"][esc_name]["escape"]
    a = {k.replace("-", "_"): getattr(args, k.replace("-", "_")) for k in
         ("data-root", "semfg-root", "frames-v1", "ideac-dir", "cnn-pred", "pcp-cache", "oob-cache")}
    a["bundle"] = str(bundle)
    print(f"[{time.time()-t0:6.1f}s] escape candidate {esc_name} {escape_cfg} (adopted: {tun['selected_and_adopted']})", flush=True)

    order = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15", "vol_16")))
    by_vol = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_table_worker, [(v, a, escape_cfg) for v in order]):
            by_vol[r["volume"]] = r
            print(f"[{time.time()-t0:6.1f}s] table {r['volume']} {r['wall_s']}s", flush=True)
    uni_rows = sorted((row for v in VIDS for row in by_vol[v]["uni_rows"]), key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))
    esc_rows = sorted((row for v in VIDS for row in by_vol[v]["esc_rows"]), key=lambda r: (-r[0], r[1], r[2], r[3], r[4]))

    # Parity with the parent arm logs.
    jev = _read_parent(_SPIKE_DIR / "logs" / "jev_episodes.csv.gz", ["oc", "steps", "path_l1", "final_l1"])
    pol = _read_parent(_PCP_DIR / "logs" / "pcp_polish_episodes.csv.gz", ["oc", "steps", "path_l1", "final_l1", "fz", "fx", "fy"])
    parity = {"cap50_vs_system1": [0, 0], "cap25_vs_polish": [0, 0], "cap15_vs_polish": [0, 0], "samples": []}
    for r in uni_rows:
        cap, key = r[0], tuple(r[:5])
        if cap == 50:
            k, exp, got = "cap50_vs_system1", jev[key], (r[6], r[7], r[8], r[9])
        else:
            k, exp, got = f"cap{cap}_vs_polish", pol[key], (r[6], r[7], r[8], r[9], r[10], r[11], r[12])
        parity[k][0] += 1
        if got != exp:
            parity[k][1] += 1
            if len(parity["samples"]) < 20:
                parity["samples"].append({"key": list(key), "got": list(got), "expected": list(exp)})
    esc_nonfired_diff = sum(1 for r in esc_rows if r[13] == 0 and pol[tuple(r[:5])] != tuple(r[5:12]))
    print(f"[{time.time()-t0:6.1f}s] parity {json.dumps({k: v for k, v in parity.items() if k != 'samples'})}; "
          f"escape non-fired rows differing from polish: {esc_nonfired_diff}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_gz_csv(args.out_dir / "unified_3regime_episodes.csv.gz", UNI_HDR, uni_rows)
    _write_gz_csv(args.out_dir / f"escape_{esc_name}_episodes.csv.gz", ESC_HDR, esc_rows)

    # Live un-memoized checks.
    uni_lookup = {v: {} for v in VIDS}
    for r in uni_rows:
        uni_lookup[f"vol_{r[1]:02d}"][f"{r[0]}:{r[2]},{r[3]},{r[4]}"] = [r[6], r[7], [r[10], r[11], r[12]]]
    esc_lookup = {v: {} for v in VIDS}
    fired_by = {v: {str(c): [] for c in CAPS} for v in VIDS}
    for r in esc_rows:
        v = f"vol_{r[1]:02d}"
        esc_lookup[v][f"{r[0]}:{r[2]},{r[3]},{r[4]}"] = [r[5], r[6], [r[9], r[10], r[11]]]
        if r[13]:
            fired_by[v][str(r[0])].append((r[2], r[3], r[4], r[14]))
    live_vols = sorted(BLIND14) + ["vol_01", "vol_12", "vol_16", "vol_39"]
    _paths(a["semfg_root"])
    from sem_fastgym import SEMSimulator
    from sem_fastgym.benchmark import _sample_starts

    def sample_live_starts(v: str, n: int) -> list[tuple[int, int, int]]:
        """Same deterministic sampler as ../pcp_fusion/eval_pcp_fusion.py (seed 13 + volume number)."""
        sim0 = SEMSimulator(Path(a["data_root"]), volume_ids=[v], max_steps=50, open_world_margin=2,
                            oob_fit_cache=a["oob_cache"])
        got = _sample_starts(sim0.start_offsets(v), n, np.random.default_rng(13 + int(v.split("_")[1])))
        return [tuple(int(x) for x in s) for s in got]

    tasks = []
    for v in live_vols:
        su = sample_live_starts(v, args.live_starts_per_vol)
        se = {}
        for c in CAPS:
            # Prefer fired starts where the escape found a sharper frame; deterministic order.
            fl = sorted(fired_by[v][str(c)], key=lambda t: (-t[3], t[0], t[1], t[2]))
            se[str(c)] = [tuple(t[:3]) for t in fl[: args.live_escape_fired_per_vol_cap]] + su
        tasks.append((v, a, escape_cfg, uni_lookup[v], esc_lookup[v], su, se))
    live = {k: {"episodes": 0, "mismatches": 0, "fired": 0, "samples": [], "cpu_s": 0.0, "calls": 0} for k in ("unified", "escape")}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for lr in pool.map(_live_worker, tasks):
            for k in live:
                for f in ("episodes", "mismatches", "fired", "cpu_s", "calls"):
                    live[k][f] += lr["stats"][k][f]
                live[k]["samples"].extend(lr["stats"][k]["samples"][:3])
            print(f"[{time.time()-t0:6.1f}s] live {lr['volume']} {lr['wall_s']}s", flush=True)
    for k in live:
        live[k]["ms_per_call"] = round(1000.0 * live[k]["cpu_s"] / max(1, live[k]["calls"]), 3)
    print(f"[{time.time()-t0:6.1f}s] live {json.dumps({k: (v['mismatches'], v['episodes'], v['fired']) for k, v in live.items()})}", flush=True)

    doc = {
        "escape_candidate": esc_name,
        "escape_cfg": escape_cfg,
        "escape_adopted_on_train26": tun["selected_and_adopted"],
        "parity_vs_parent_logs": parity,
        "escape_nonfired_rows_differing_from_polish": esc_nonfired_diff,
        "live_unmemoized_verification": {"volumes": live_vols, **live},
        "rows": {"unified": len(uni_rows), "escape": len(esc_rows)},
        "wall_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "eval_unified_3regime.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"[{time.time()-t0:6.1f}s] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
