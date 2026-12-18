#!/usr/bin/env python3
"""Regenerate every cache required by ``eval_unified_3regime.py`` from a fresh clone + Zenodo dataset.

Generates (into ``--out-dir``):
  1. ``ideac/pair_head_<session>.npz`` (7 folds): extracted bit-exact from committed
     ``bundle_ideac/idea_c_head_<session>.fp16.onnx`` (pure Python protobuf decoder; no ``onnx`` pkg needed).
     Copies are also committed under ``spikes/3.25-sem-fastgym/bundle_ideac/pair_head_<session>.npz`` (~2.6 MB total).
  2. ``frames_v1/<vol>.npz``: FastSim feature cache (calls ``fastsim._build_volume``).
  3. ``pcp_phys_cache/<vol>.npz``: polar spectrum + noise + PhysicsMetrics cache for PCP-C3 / escape.
  4. ``ideac/emb_cache/<vol>.npz``: 4-rotation Idea-C encoder embeddings + C4 stats via committed
     ``bundle_ideac/idea_c_enc_<session>.fp16.onnx`` (CPU ONNX Runtime).
  5. ``pred_cnn_pm2.csv``: 3-frame coarse-jump CNN predictions via committed
     ``bundle/cnn_pm2_<session>.fp16.onnx`` (CPU ONNX Runtime).

Usage:
  # Extract only pair_head_<session>.npz from committed ONNX heads (no dataset needed, <1 s):
  python3 spikes/3.25-sem-fastgym/unified_3regime/build_headline_caches.py --only-pair-heads --out-dir ...

  # Regenerate all derived caches for one or more volumes (requires Zenodo SEM-FASTGym V1.0 + upstream sem_fastgym):
  python3 spikes/3.25-sem-fastgym/unified_3regime/build_headline_caches.py \\
      --data-root /path/to/sem_fastgym_v1 --semfg-root /path/to/SEM-FASTGym \\
      --out-dir /path/to/cache_root --volumes vol_01 --workers 4
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
_BUNDLE_CNN = _SPIKE_DIR / "bundle"
_BUNDLE_IDEAC = _SPIKE_DIR / "bundle_ideac"

SESSIONS = (
    "2026-03-29",
    "2026-04-03",
    "2026-08-24",
    "2026-08-27",
    "2026-10-08",
    "2026-10-29",
    "2026-10-31",
)
EXPECTED_PAIR_HEAD_KEYS = (
    "fc1.weight", "fc1.bias",
    "ln1.weight", "ln1.bias",
    "fc2.weight", "fc2.bias",
    "ln2.weight", "ln2.bias",
    "fc3.weight", "fc3.bias",
)
ALL_VOLS = tuple(f"vol_{i:02d}" for i in range(1, 41))
MARGIN = 2
CROP = 320


# --------------------------------------------------------------------------- #
# Minimal fail-loud ONNX TensorProto initializer extractor (no onnx pkg needed)
# --------------------------------------------------------------------------- #

def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 64:
            raise ValueError("malformed protobuf varint")


def _iter_fields(buf: memoryview):
    pos, n = 0, len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_no, wire = tag >> 3, tag & 7
        if wire == 0:
            v, pos = _read_varint(buf, pos)
            yield field_no, wire, v
        elif wire == 1:
            yield field_no, wire, buf[pos:pos + 8]
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            yield field_no, wire, buf[pos:pos + ln]
            pos += ln
        elif wire == 5:
            yield field_no, wire, buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def _parse_tensor_proto(buf: memoryview) -> tuple[str, np.ndarray]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data: bytes | None = None
    float_data: list[float] = []
    int32_data: list[int] = []
    for fno, wire, val in _iter_fields(buf):
        if fno == 1:  # dims (repeated int64, packed or unpacked)
            if wire == 0:
                dims.append(int(val))
            elif wire == 2:
                p = 0
                while p < len(val):
                    d, p = _read_varint(val, p)
                    dims.append(int(d))
        elif fno == 2 and wire == 0:  # data_type
            data_type = int(val)
        elif fno == 4:  # float_data
            if wire == 5:
                float_data.append(struct.unpack("<f", val)[0])
            elif wire == 2:
                float_data.extend(np.frombuffer(val, dtype="<f4").tolist())
        elif fno == 5:  # int32_data (used for fp16 if not raw_data)
            if wire == 0:
                int32_data.append(int(val))
            elif wire == 2:
                p = 0
                while p < len(val):
                    v, p = _read_varint(val, p)
                    int32_data.append(int(v))
        elif fno == 8 and wire == 2:  # name
            name = bytes(val).decode("utf-8")
        elif fno == 9 and wire == 2:  # raw_data
            raw_data = bytes(val)

    # ONNX TensorProto.DataType: FLOAT=1, FLOAT16=10
    if data_type == 1:
        if raw_data is not None:
            arr = np.frombuffer(raw_data, dtype="<f4").copy()
        elif float_data:
            arr = np.asarray(float_data, dtype=np.float32)
        else:
            raise ValueError(f"empty FLOAT tensor {name!r}")
    elif data_type == 10:
        if raw_data is not None:
            arr = np.frombuffer(raw_data, dtype="<f2").astype(np.float32)
        elif int32_data:
            arr = np.asarray(int32_data, dtype=np.uint16).view(np.float16).astype(np.float32)
        else:
            raise ValueError(f"empty FLOAT16 tensor {name!r}")
    else:
        raise ValueError(f"unsupported ONNX TensorProto data_type={data_type} for {name!r}")

    return name, arr.reshape(dims) if dims else arr


def extract_pair_head_from_onnx(onnx_path: Path) -> dict[str, np.ndarray]:
    """Extract all 10 float32 MLP weights from ``idea_c_head_<session>.fp16.onnx``."""
    data = memoryview(onnx_path.read_bytes())
    graph_buf: memoryview | None = None
    for fno, wire, val in _iter_fields(data):
        if fno == 7 and wire == 2:  # ModelProto.graph
            graph_buf = val
            break
    if graph_buf is None:
        raise ValueError(f"no GraphProto found in {onnx_path}")

    weights: dict[str, np.ndarray] = {}
    for fno, wire, val in _iter_fields(graph_buf):
        if fno == 5 and wire == 2:  # GraphProto.initializer
            tname, arr = _parse_tensor_proto(val)
            clean = tname[:-6] if tname.endswith("__fp16") else tname
            if clean in EXPECTED_PAIR_HEAD_KEYS:
                weights[clean] = arr.astype(np.float32)

    missing = [k for k in EXPECTED_PAIR_HEAD_KEYS if k not in weights]
    if missing:
        raise ValueError(f"{onnx_path} missing expected pair-head tensors: {missing}")
    return weights


def build_pair_heads(out_ideac_dir: Path, sessions: tuple[str, ...] = SESSIONS) -> list[Path]:
    """Extract all 7 ``pair_head_<session>.npz`` files from committed ONNX heads."""
    out_ideac_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sess in sessions:
        src = _BUNDLE_IDEAC / f"idea_c_head_{sess}.fp16.onnx"
        if not src.is_file():
            raise FileNotFoundError(f"missing committed ONNX pair head: {src}")
        weights = extract_pair_head_from_onnx(src)
        dst = out_ideac_dir / f"pair_head_{sess}.npz"
        np.savez_compressed(dst, **weights)
        written.append(dst)
    return written


# --------------------------------------------------------------------------- #
# Per-volume derived cache worker (frames_v1, pcp_phys_cache, emb_cache, cnn_pm2)
# --------------------------------------------------------------------------- #

def _build_volume_caches(task: tuple[str, str, str, str, str | None]) -> dict[str, Any]:
    vid, data_root_s, semfg_root_s, out_root_s, oob_cache_s = task
    for p in (str(_THIS_DIR), str(_SPIKE_DIR), str(_PCP_DIR), semfg_root_s, str(Path(semfg_root_s) / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import cv2

    cv2.setNumThreads(1)
    import onnxruntime as ort

    import cnn_jump as cj
    import controller as ctl
    import fastsim as fs
    import ideac_stopflag as isf
    import vendor_pcp_c3_065f6f2 as pcp
    from sem_fastgym import SEMSimulator

    t0 = time.time()
    data_root = Path(data_root_s)
    semfg_root = Path(semfg_root_s)
    out_root = Path(out_root_s)
    man = fs.load_manifest(data_root)
    if vid not in man:
        raise KeyError(f"volume {vid!r} not in manifest at {data_root}")
    sess = man[vid]["acquired_date"]

    # 1. FastSim frames_v1 cache (reuses fastsim._build_volume unchanged)
    frames_dir = out_root / "frames_v1"
    frames_dir.mkdir(parents=True, exist_ok=True)
    fs._build_volume((vid, str(semfg_root), str(data_root), str(frames_dir)))
    t_frames = time.time() - t0

    # Render all open-world frames once for PCP, Idea-C embeddings, and CNN pm2 predictions
    t1 = time.time()
    sim = SEMSimulator(data_root, volume_ids=[vid], max_steps=50, open_world_margin=MARGIN, oob_fit_cache=oob_cache_s)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    half = tuple(int(v) for v in sim._grid_images.half)  # noqa: SLF001
    if len(set(half)) != 1:
        raise ValueError(f"expected cubic lattice half-extent for {vid}, got {half}")
    h = half[0]
    offs = [
        (z, x, y)
        for z in range(-h - MARGIN, h + MARGIN + 1)
        for x in range(-h - MARGIN, h + MARGIN + 1)
        for y in range(-h - MARGIN, h + MARGIN + 1)
    ]
    idx_map = {o: i for i, o in enumerate(offs)}
    frames = [sim._render_at(o) for o in offs]  # noqa: SLF001

    # 2. PCP + physics cache
    pcp_dir = out_root / "pcp_phys_cache"
    pcp_dir.mkdir(parents=True, exist_ok=True)
    pcp_out = pcp_dir / f"{vid}.npz"
    if not pcp_out.is_file():
        pols = []
        noises = []
        phys = []
        for img in frames:
            pol, noise = pcp.describe(img)
            m = ctl.compute_physics_metrics(img)
            pols.append(pol)
            noises.append(float(noise))
            phys.append([
                m.score, m.coarse_score, m.lmax_score, m.ellipticity,
                m.major_angle_rad, *m.scale_scores,
            ])
        np.savez_compressed(
            pcp_out,
            offsets=np.asarray(offs, dtype=np.int8),
            half=np.asarray(half, dtype=np.int8),
            pol=np.asarray(pols, dtype=np.float32),
            noise=np.asarray(noises, dtype=np.float32),
            phys=np.asarray(phys, dtype=np.float64),
        )
    t_pcp = time.time() - t1

    # 3. Idea-C 4-rotation embedding cache (using committed idea_c_enc_<sess>.fp16.onnx)
    t2 = time.time()
    emb_dir = out_root / "ideac" / "emb_cache"
    emb_dir.mkdir(parents=True, exist_ok=True)
    emb_out = emb_dir / f"{vid}.npz"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    if not emb_out.is_file():
        enc_path = _BUNDLE_IDEAC / f"idea_c_enc_{sess}.fp16.onnx"
        if not enc_path.is_file():
            raise FileNotFoundError(f"missing committed ONNX encoder: {enc_path}")
        enc_ort = ort.InferenceSession(str(enc_path), so, providers=["CPUExecutionProvider"])
        top = (388 - CROP) // 2
        n_pts = len(offs)
        embs_all = np.empty((n_pts, 4, 128), dtype=np.float16)
        stats_all = np.empty((n_pts, 4), dtype=np.float32)
        bs = 64
        for b0 in range(0, n_pts, bs):
            batch_imgs = frames[b0:b0 + bs]
            crops = np.stack([im[top:top + CROP, top:top + CROP] for im in batch_imgs], axis=0).astype(np.float32)[:, None, :, :]
            stats_all[b0:b0 + len(batch_imgs)] = isf._stats(crops)
            mu = crops.mean(axis=(2, 3), keepdims=True)
            sd = crops.std(axis=(2, 3), keepdims=True)
            x0 = ((crops - mu) / (sd + 1.0)).astype(np.float32)
            for k in range(4):
                xk = np.ascontiguousarray(np.rot90(x0, k, axes=(2, 3))) if k else x0
                embs_all[b0:b0 + len(batch_imgs), k, :] = enc_ort.run(None, {"frame": xk})[0].astype(np.float16)
        np.savez_compressed(
            emb_out,
            offsets=np.asarray(offs, dtype=np.int8),
            half=np.int8(h),
            emb=embs_all,
            stats=stats_all,
        )
    t_emb = time.time() - t2

    # 4. CNN pm2 predictions for every point where (z-2, z, z+2) exist in the open-world grid
    t3 = time.time()
    cnn_path = _BUNDLE_CNN / f"cnn_pm2_{sess}.fp16.onnx"
    if not cnn_path.is_file():
        raise FileNotFoundError(f"missing committed CNN ONNX model: {cnn_path}")
    cnn_ort = ort.InferenceSession(str(cnn_path), so, providers=["CPUExecutionProvider"])
    cnn_rows: list[list[Any]] = []
    valid_pts = []
    for o in offs:
        pm, pp = (o[0] - 2, o[1], o[2]), (o[0] + 2, o[1], o[2])
        if pm in idx_map and pp in idx_map:
            valid_pts.append((o, idx_map[pm], idx_map[o], idx_map[pp]))
        else:
            cnn_rows.append([vid, o[0], o[1], o[2], "", "", ""])
    bs = 64
    for b0 in range(0, len(valid_pts), bs):
        chunk = valid_pts[b0:b0 + bs]
        xs = np.stack([cj.preprocess([frames[im], frames[i0], frames[ip]]) for _, im, i0, ip in chunk], axis=0)
        preds = cnn_ort.run(None, {"x": xs})[0]
        for (o, _, _, _), pr in zip(chunk, preds):
            cnn_rows.append([vid, o[0], o[1], o[2], f"{float(pr[0]):.6f}", f"{float(pr[1]):.6f}", f"{float(pr[2]):.6f}"])
    cnn_rows.sort(key=lambda r: (r[1], r[2], r[3]))
    t_cnn = time.time() - t3

    return {
        "volume": vid,
        "n_open_points": len(offs),
        "cnn_rows": cnn_rows,
        "t_frames_s": round(t_frames, 2),
        "t_pcp_s": round(t_pcp, 2),
        "t_emb_s": round(t_emb, 2),
        "t_cnn_s": round(t_cnn, 2),
        "wall_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True, help="Output root directory for regenerated caches")
    ap.add_argument("--only-pair-heads", action="store_true", help="Extract only the 7 pair_head_<session>.npz files (no dataset required)")
    ap.add_argument("--data-root", type=Path, help="Path to SEM-FASTGym V1.0 dataset directory")
    ap.add_argument("--semfg-root", type=Path, help="Path to upstream SEM-FASTGym checkout")
    ap.add_argument("--oob-cache", type=str, default=None, help="Optional upstream OOB synthesis cache directory")
    ap.add_argument("--volumes", nargs="+", default=list(ALL_VOLS), help="Volume IDs to build (default: all 40)")
    ap.add_argument("--workers", type=int, default=4, help="CPU worker processes (max 8)")
    args = ap.parse_args(argv)

    if args.workers < 1 or args.workers > 8:
        raise SystemExit("--workers must be in 1..8")

    t0 = time.time()
    out_ideac = args.out_dir if args.only_pair_heads else (args.out_dir / "ideac")
    written_heads = build_pair_heads(out_ideac)
    total_head_bytes = sum(p.stat().st_size for p in written_heads)
    print(f"[ok] extracted {len(written_heads)} pair_head_<session>.npz files ({total_head_bytes:,} bytes) into {out_ideac} in {time.time() - t0:.2f}s", flush=True)

    if args.only_pair_heads:
        return 0

    if not args.data_root or not args.semfg_root:
        raise SystemExit("--data-root and --semfg-root are required unless --only-pair-heads is set")

    vols = tuple(args.volumes)
    tasks = [(v, str(args.data_root.resolve()), str(args.semfg_root.resolve()), str(args.out_dir.resolve()), args.oob_cache) for v in vols]
    all_cnn_rows: list[list[Any]] = []
    if args.workers == 1 or len(tasks) == 1:
        results = [_build_volume_caches(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            results = list(pool.map(_build_volume_caches, tasks))

    for r in sorted(results, key=lambda d: d["volume"]):
        all_cnn_rows.extend(r["cnn_rows"])
        print(
            f"[ok] {r['volume']} ({r['n_open_points']} pts): frames={r['t_frames_s']}s "
            f"pcp={r['t_pcp_s']}s emb={r['t_emb_s']}s cnn={r['t_cnn_s']}s total={r['wall_s']}s",
            flush=True,
        )

    cnn_csv = args.out_dir / "pred_cnn_pm2.csv"
    with cnn_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
        w.writerows(all_cnn_rows)
    print(f"[ok] wrote {cnn_csv} ({len(all_cnn_rows)} rows, {cnn_csv.stat().st_size:,} bytes); total wall {time.time() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
