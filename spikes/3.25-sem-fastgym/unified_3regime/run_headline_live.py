#!/usr/bin/env python3
"""Run the Track 3.25 headline arm (Unified 3-regime / System-1) live via unmodified sem_fastgym.

Requires ONLY committed model weights in this repository plus the external SEM-FASTGym V1.0
dataset and upstream ``sem_fastgym`` package (NO precomputed embedding, PCP, or FastSim caches):
  - ``bundle/cnn_pm2_<session>.fp16.onnx``
  - ``bundle_ideac/idea_c_enc_<session>.fp16.onnx``
  - ``bundle_ideac/pair_head_<session>.npz`` (also regenerable via ``build_headline_caches.py --only-pair-heads``)
  - ``models/jev_system1_loso.json.gz``

Usage:
  # Self-test that all 7 folds' committed weights load and execute cleanly (no dataset needed):
  python3 spikes/3.25-sem-fastgym/unified_3regime/run_headline_live.py --self-test

  # Run the submitted Unified controller (UnifiedCNNReachJumpCap25Controller) live through unmodified sem_fastgym.evaluate_controller:
  python3 spikes/3.25-sem-fastgym/unified_3regime/run_headline_live.py \\
      --data-root /path/to/sem_fastgym_v1 --semfg-root /path/to/SEM-FASTGym \\
      --volumes vol_01 --caps 50 25 15 --compare-log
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
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SESSIONS = (
    "2026-03-29",
    "2026-04-03",
    "2026-08-24",
    "2026-08-27",
    "2026-10-08",
    "2026-10-29",
    "2026-10-31",
)
OUT_MAP = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}
EXPECTED_JEV_BUNDLE_SHA256 = "bbd285c5eece0863ecc61e14ef1004abb765542e2c056853a40a2d23f203e83b"
EXPECTED_PCP_SHA256 = "9727b78b92205df25e9c325e4dd2b0f5c64a02d71fc952ce96d5947a73f2e8ac"
EXPECTED_NEXT4_CNN_REACHJUMP_SHA256 = "d0be5fd2e300dab161db345a57efe521bf5fae95b6f2b217efba47492ddbfafc"


def build_live_unified_controller(sess: str, pair_head_dir: Path | None = None):
    """Construct a live, un-memoized submitted Unified controller (Cap-25 warm-start splice) for one session fold."""
    import cv2

    cv2.setNumThreads(1)
    import onnxruntime as ort

    import cnn_jump as cj
    import controllers as pfc
    import controllers_u3 as u3
    import eval_gpu_sota as eg
    import ideac_stopflag as isf
    import jev_system1 as js1
    import seam_cache as sc

    sys.path.insert(0, str(_SPIKE_DIR / "side_325_next5"))
    import unified_cnn_reachjump_cap25 as ucr25

    pcp_path = _PCP_DIR / "vendor_pcp_c3_065f6f2.py"
    if pfc.sha256_file(pcp_path) != EXPECTED_PCP_SHA256:
        raise RuntimeError(f"PCP-C3 SHA-256 mismatch: {pcp_path}")
    bundle_path = _SPIKE_DIR / "models" / "jev_system1_loso.json.gz"
    if pfc.sha256_file(bundle_path) != EXPECTED_JEV_BUNDLE_SHA256:
        raise RuntimeError(f"System-1 bundle SHA-256 mismatch: {bundle_path}")
    next4_path = _SPIKE_DIR / "side_325_next4" / "unified_cnn_reachjump.py"
    if pfc.sha256_file(next4_path) != EXPECTED_NEXT4_CNN_REACHJUMP_SHA256:
        raise RuntimeError(f"CNN reach-jump SHA-256 mismatch: {next4_path}")

    cnn_path = _SPIKE_DIR / "bundle" / f"cnn_pm2_{sess}.fp16.onnx"
    enc_path = _SPIKE_DIR / "bundle_ideac" / f"idea_c_enc_{sess}.fp16.onnx"
    head_dir = pair_head_dir if pair_head_dir is not None else (_SPIKE_DIR / "bundle_ideac")
    head_path = head_dir / f"pair_head_{sess}.npz"
    for p in (cnn_path, enc_path, head_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing committed model artifact: {p}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    cnn_ort = ort.InferenceSession(str(cnn_path), so, providers=["CPUExecutionProvider"])
    enc_ort = ort.InferenceSession(str(enc_path), so, providers=["CPUExecutionProvider"])
    head_np = eg.NumpyPairHead(head_path)
    jev_head = js1.JevSystem1Head.load(bundle_path, fold_key=sess)
    top = (388 - 320) // 2

    def _encode_live(img_u8: np.ndarray):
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

    return ucr25.UnifiedCNNReachJumpCap25Controller(
        jev_head=jev_head,
        cnn_predict_fn=_cnn_live,
        encode_fn=_encode_live,
        pair_head=head_np,
        pair_eval_fn=_pair_eval_live,
        pair_shift_fn=_shift_live,
        describe_fn=None,
        metrics_fn=None,
        compute_stop_heads=False,
    )


def run_self_test() -> int:
    """Verify all 7 fold bundles load and run live inference on synthetic textured frames (no dataset needed)."""
    t0 = time.time()
    rng = np.random.default_rng(0)
    f0 = rng.integers(30, 220, size=(388, 388), dtype=np.uint8)
    f1 = rng.integers(30, 220, size=(388, 388), dtype=np.uint8)
    f2 = rng.integers(30, 220, size=(388, 388), dtype=np.uint8)
    for sess in SESSIONS:
        ctrl = build_live_unified_controller(sess)
        p_cnn = ctrl.system1.cnn_predict_fn([f0, f1, f2], None)
        mu, var = ctrl.system1.pair_eval_fn((0, 0, 0), f0, (2, 0, 0), f2)
        if not (np.all(np.isfinite(p_cnn)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(var))):
            raise RuntimeError(f"non-finite output on fold {sess}")
    print(f"[ok] self-test: all {len(SESSIONS)}/7 fold live UnifiedCNNReachJumpCap25Controller bundles loaded and executed in {time.time() - t0:.2f}s")
    print("HEADLINE LIVE SELF-TEST OK")
    return 0


def _load_committed_log(vols: set[int], caps: set[int]) -> dict[tuple[int, int, int, int, int], tuple[int, int, tuple[int, int, int]]]:
    log_path = _SPIKE_DIR / "side_325_next5" / "logs" / "unified_cnn_reachjump_cap25_full40_episodes.csv.gz"
    out: dict[tuple[int, int, int, int, int], tuple[int, int, tuple[int, int, int]]] = {}
    with gzip.open(log_path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            c, v = int(r["cap"]), int(r["vol"])
            if c in caps and v in vols:
                k = (c, v, int(r["sz"]), int(r["sx"]), int(r["sy"]))
                out[k] = (int(r["oc"]), int(r["steps"]), (int(r["fz"]), int(r["fx"]), int(r["fy"])))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="Verify all 7 fold bundles load and run inference (no dataset needed)")
    ap.add_argument("--data-root", type=Path, help="Path to SEM-FASTGym V1.0 dataset directory")
    ap.add_argument("--semfg-root", type=Path, help="Path to upstream SEM-FASTGym checkout")
    ap.add_argument("--pair-head-dir", type=Path, default=None, help="Directory holding pair_head_<sess>.npz (default: bundle_ideac)")
    ap.add_argument("--oob-cache", type=str, default=None, help="Optional upstream OOB synthesis cache directory")
    ap.add_argument("--volumes", nargs="+", default=["vol_01"], help="Volume IDs to run (default: vol_01)")
    ap.add_argument("--caps", nargs="+", type=int, default=[50, 25, 15], help="Step caps (default: 50 25 15)")
    ap.add_argument("--max-starts", type=int, default=None, help="Max starts per volume (None = all recorded lattice starts)")
    ap.add_argument("--seed", type=int, default=0, help="Start sampling seed passed to evaluate_controller")
    ap.add_argument("--compare-log", action="store_true", help="Verify per-episode parity against the committed submitted-controller episode log (side_325_next5)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.data_root or not args.semfg_root:
        raise SystemExit("--data-root and --semfg-root are required unless --self-test is set")

    for p in (str(args.semfg_root.resolve()), str((args.semfg_root / "scripts").resolve())):
        if p not in sys.path:
            sys.path.insert(0, p)

    import fastsim as fs
    from sem_fastgym import evaluate_controller

    t0 = time.time()
    data_root = args.data_root.resolve()
    man = fs.load_manifest(data_root)
    committed = None
    if args.compare_log:
        committed = _load_committed_log({int(v.split("_")[1]) for v in args.volumes}, set(args.caps))

    summary: dict[str, Any] = {"volumes": args.volumes, "caps": args.caps, "results": []}
    total_ep = 0
    total_mism = 0

    for vid in args.volumes:
        if vid not in man:
            raise KeyError(f"unknown volume {vid!r}")
        sess = man[vid]["acquired_date"]
        vi = int(vid.split("_")[1])
        ctrl = build_live_unified_controller(sess, pair_head_dir=args.pair_head_dir)

        for cap in args.caps:
            tc = time.time()
            ep_records: list[tuple[tuple[int, int, int], int, int, tuple[int, int, int]]] = []

            def _run_and_record(sim, _ctrl=ctrl, _rec=ep_records):
                st = tuple(int(x) for x in sim._start_offset) if hasattr(sim, "_start_offset") else None
                _ctrl.run(sim)
                res = sim.stop() if not sim.done else sim.result
                if st is not None:
                    _rec.append((st, OUT_MAP[str(res.outcome)], int(res.steps), tuple(int(v) for v in res.final_offset)))

            eval_kw: dict[str, Any] = dict(
                volumes=[vid],
                max_steps=cap,
                open_world_margin=2,
                max_starts_per_volume=args.max_starts,
                seed=args.seed,
            )
            if args.oob_cache:
                eval_kw["oob_fit_cache"] = args.oob_cache
            ev = evaluate_controller(_run_and_record, str(data_root), **eval_kw)
            pv = ev["per_volume"][vid]
            n_ep = int(pv["n_episodes"])
            exact_rate = float(pv["exact_success"])
            exact_count = int(round(exact_rate * n_ep))
            mism = 0
            checked = 0
            mism_samples: list[dict[str, Any]] = []
            if committed is not None:
                if len(ep_records) != n_ep:
                    raise RuntimeError(f"recorded {len(ep_records)} episodes != {n_ep} from evaluate_controller")
                for st, oc, steps, fin in ep_records:
                    exp = committed[(cap, vi, st[0], st[1], st[2])]
                    got = (oc, steps, fin)
                    checked += 1
                    if got != exp:
                        mism += 1
                        if len(mism_samples) < 5:
                            mism_samples.append({"start": list(st), "got": list(got), "expected": list(exp)})
                rec_exact = sum(1 for _, oc, _, _ in ep_records if oc == 0)
                if rec_exact != exact_count:
                    raise RuntimeError(f"exact count mismatch: recorded {rec_exact} vs evaluate_controller {exact_count}")
            total_ep += n_ep
            total_mism += mism
            row = {
                "volume": vid,
                "session": sess,
                "cap": cap,
                "n_episodes": n_ep,
                "exact_success": exact_count,
                "exact_pct": round(100.0 * exact_rate, 2),
                "mean_steps": round(float(pv["mean_steps"]), 2),
                "parity_checked": checked,
                "parity_mismatches": mism,
                "mismatch_samples": mism_samples,
                "wall_s": round(time.time() - tc, 2),
            }
            summary["results"].append(row)
            print(
                f"[ok] {vid} ({sess}) cap={cap:2d}: {row['exact_success']}/{row['n_episodes']} "
                f"({row['exact_pct']:.2f}%) mean_steps={row['mean_steps']:.2f} "
                f"parity_mism={mism}/{checked} wall={row['wall_s']}s",
                flush=True,
            )

    summary["total_episodes"] = total_ep
    summary["total_mismatches"] = total_mism
    summary["total_wall_s"] = round(time.time() - t0, 2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.compare_log and total_mism > 0:
        raise SystemExit(f"PARITY FAILED: {total_mism}/{total_ep} mismatches vs committed log")
    print(f"HEADLINE LIVE RUN OK ({total_ep} episodes, {total_mism} mismatches, {summary['total_wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
