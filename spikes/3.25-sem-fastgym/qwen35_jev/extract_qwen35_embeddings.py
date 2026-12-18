"""Extract and cache frozen Qwen/Qwen3.5-0.8B last-layer visual embeddings for SEM-FASTGym.

Strict zero-privileged-input contract:
- Input to frozen Qwen/Qwen3.5-0.8B (Qwen3_5ForConditionalGeneration, hidden_size=1024, bf16):
  ONLY the actual observed SEM micrograph (388x388 uint8 resized cleanly to 256x256 RGB) plus
  the short observable prompt "SEM autofocus step, budget=cap".
- Zero fine-tuning, zero backprop, zero downloads (``local_files_only=True``).
- Each unique (volume_id, z, x, y) micrograph is encoded ONLY ONCE and cached per volume in
  ``/tmp/mic3-qwen35-325-cache/``.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arm_runner as ar  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MODEL_WEIGHTS_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
PROMPT_TEXT = "SEM autofocus step, budget=cap"
IMG_SIZE = 256
DEFAULT_CACHE_DIR = Path("/tmp/mic3-qwen35-325-cache")


def collect_seed0_arm_records_and_frames(
    repo: Path,
    out_records_path: Path,
) -> tuple[dict[str, list[tuple[int, int, int]]], dict]:
    """Run both arms (standalone + shared-prefix) on all 2,560 seed-0 starts x caps 50/25/15,
    verify exact parity, persist arm records, and return unique (z,x,y) frames per volume."""
    env = ar.FastArmEnvironment(repo)
    picks = ar.get_loso_arm_picks()

    import csv
    import gzip

    committed_v35: dict[tuple[str, int, str], int] = {}
    with gzip.open(_SPIKE_DIR / "logs" / "pervolume_strata.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["subset"] == "seed0" and r["stratum"] == "all":
                committed_v35[(r["method"], int(r["cap"]), r["volume"])] = int(r["success"])

    committed_ideac: dict[tuple[str, int, str], int] = {}
    with gzip.open(_SPIKE_DIR / "logs" / "pervolume_ideac_strata.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["subset"] == "seed0" and r["stratum"] == "all":
                committed_ideac[(r["method"], int(r["cap"]), r["volume"])] = int(r["success"])

    frames_by_vol: dict[str, set[tuple[int, int, int]]] = {v: {(0, 0, 0)} for v in ar.VIDS}
    for vid in ar.VIDS:
        for st in env.seed0_starts[vid]:
            for d in (-2, 0, 2):
                frames_by_vol[vid].add((st[0] + d, st[1], st[2]))

    records: list[dict] = []
    parity_summary: dict = {"caps": {}}

    for cap in ar.CAPS:
        c_v35_diff = 0
        i_log_diff = 0
        c_pref_diff = 0
        i_pref_diff = 0
        c_succ = 0
        i_succ = 0
        c_pref_succ = 0
        i_pref_succ = 0
        u_succ = 0
        for vid in ar.VIDS:
            sess = env.sessions[vid]
            c_spec = picks["bounded_cnn_jump"][cap][sess]
            i_spec = picks["idea_c_pair"][cap][sess]
            u_spec = picks["unified_ee85bc8"][cap][sess]
            pref = ar.shared_prefix_for_arms(c_spec, i_spec)

            vc = 0
            vi = 0
            for st in env.seed0_starts[vid]:
                rc = env.run_episode(vid, st, cap, c_spec, prefix_dzs=())
                ri = env.run_episode(vid, st, cap, i_spec, prefix_dzs=())
                rc_p = env.run_episode(vid, st, cap, c_spec, prefix_dzs=pref)
                ri_p = env.run_episode(vid, st, cap, i_spec, prefix_dzs=pref)
                ru = rc if u_spec == c_spec else ri

                vc += rc["success"]
                vi += ri["success"]
                c_succ += rc["success"]
                i_succ += ri["success"]
                c_pref_succ += rc_p["success"]
                i_pref_succ += ri_p["success"]
                u_succ += ru["success"]

                if (rc["outcome"], rc["steps"], rc["final_pos"]) != (rc_p["outcome"], rc_p["steps"], rc_p["final_pos"]):
                    c_pref_diff += 1
                if (ri["outcome"], ri["steps"], ri["final_pos"]) != (ri_p["outcome"], ri_p["steps"], ri_p["final_pos"]):
                    i_pref_diff += 1

                for res in (rc, ri, rc_p, ri_p):
                    p = res["stop_img_pos"]
                    frames_by_vol[vid].add((p[0], p[1], p[2]))

                is_interior = int(abs(st[0]) <= env.tables[vid].half[0] - 2)
                records.append({
                    "volume": vid,
                    "session": sess,
                    "cap": cap,
                    "start": list(st),
                    "is_interior": is_interior,
                    "prefix_dzs": list(pref),
                    "cnn_spec": c_spec,
                    "ideac_spec": i_spec,
                    "unified_spec": u_spec,
                    "cnn_standalone": rc,
                    "ideac_standalone": ri,
                    "cnn_prefixed": rc_p,
                    "ideac_prefixed": ri_p,
                    "unified_standalone": ru,
                })

            c_v35_diff += abs(vc - committed_v35[(c_spec, cap, vid)])
            i_log_diff += abs(vi - committed_ideac[(i_spec, cap, vid)])

        assert c_v35_diff == 0, f"Cap {cap}: bounded_cnn_jump disagreed with committed v35 log by {c_v35_diff}"
        parity_summary["caps"][str(cap)] = {
            "cnn_standalone_succ": c_succ,
            "cnn_prefixed_succ": c_pref_succ,
            "cnn_v35_log_abs_diff": c_v35_diff,
            "cnn_prefix_diffs": c_pref_diff,
            "ideac_standalone_succ": i_succ,
            "ideac_prefixed_succ": i_pref_succ,
            "ideac_fp16_vs_028c3f8_abs_diff": i_log_diff,
            "ideac_prefix_diffs": i_pref_diff,
            "unified_standalone_succ": u_succ,
        }
        print(f"  cap {cap}: {json.dumps(parity_summary['caps'][str(cap)])}", flush=True)

    out_records_path.parent.mkdir(parents=True, exist_ok=True)
    with out_records_path.open("w", encoding="utf-8") as fh:
        json.dump({"parity": parity_summary, "records": records}, fh)

    sorted_frames = {v: sorted(frames_by_vol[v]) for v in ar.VIDS}
    return sorted_frames, parity_summary


def extract_embeddings(
    repo: Path,
    cache_dir: Path,
    batch_size: int = 64,
    device: str = "mps",
    volumes: list[str] | None = None,
) -> dict:
    """Extract and cache frozen Qwen/Qwen3.5-0.8B 1024-d pooled embeddings per unique frame."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    records_path = cache_dir / "seed0_arm_records.json"
    frames_path = cache_dir / "seed0_unique_frames.json"

    if records_path.is_file() and frames_path.is_file():
        frames_by_vol = {k: [tuple(x) for x in v] for k, v in json.loads(frames_path.read_text()).items()}
        parity_summary = json.loads(records_path.read_text())["parity"]
        print(f"Loaded cached seed-0 arm records & frame list from {cache_dir}", flush=True)
    else:
        t_arm = time.time()
        print("Simulating seed-0 arms & verifying exact parity...", flush=True)
        frames_by_vol, parity_summary = collect_seed0_arm_records_and_frames(repo, records_path)
        frames_path.write_text(json.dumps({k: [list(x) for x in v] for k, v in frames_by_vol.items()}))
        print(f"Arm parity verified in {time.time() - t_arm:.1f}s: {json.dumps(parity_summary)}", flush=True)

    target_vols = volumes if volumes is not None else ar.VIDS
    total_frames = sum(len(frames_by_vol[v]) for v in target_vols)
    todo_vols = [v for v in target_vols if not (cache_dir / f"{v}.npz").is_file()]
    print(f"Total unique frames across {len(target_vols)} vols: {total_frames} (todo vols: {len(todo_vols)})", flush=True)

    if todo_vols:
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from sem_fastgym import SEMSimulator
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        t_load = time.time()
        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
        dtype = torch.bfloat16 if device == "mps" else torch.float32
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, dtype=dtype, local_files_only=True
        ).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        img_tok_id = int(model.config.image_token_id)

        dummy = Image.fromarray(np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": dummy}, {"type": "text", "text": PROMPT_TEXT}]}]
        prompt_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        print(f"Loaded frozen {MODEL_ID} on {device} ({dtype}) in {time.time() - t_load:.1f}s", flush=True)

        data_dir = repo / "data" / "sem_fastgym_v1"
        t_all = time.time()
        done_frames = 0
        peak_mps_gb = 0.0

        for idx_v, vid in enumerate(todo_vols, 1):
            t_v = time.time()
            offs = frames_by_vol[vid]
            sim = SEMSimulator(data_dir, volume_ids=[vid], max_steps=50, open_world_margin=2)
            sim.reset(volume_id=vid, start=(0, 0, 0))

            n = len(offs)
            emb_img = np.empty((n, 1024), dtype=np.float16)
            emb_all = np.empty((n, 1024), dtype=np.float16)

            with torch.no_grad():
                for b0 in range(0, n, batch_size):
                    chunk = offs[b0:b0 + batch_size]
                    pil_batch = [
                        Image.fromarray(sim._render_at(o)).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC).convert("RGB")
                        for o in chunk
                    ]
                    inp = processor(text=[prompt_str] * len(pil_batch), images=pil_batch, return_tensors="pt", padding=True).to(device)
                    hs = model.model(**inp, use_cache=False).last_hidden_state  # (B, S, 1024)
                    mask_img = (inp["input_ids"] == img_tok_id).unsqueeze(-1)
                    e_img = (hs.float() * mask_img).sum(dim=1) / mask_img.sum(dim=1).clamp(min=1)
                    e_all = hs.float().mean(dim=1)
                    emb_img[b0:b0 + len(chunk)] = e_img.cpu().numpy().astype(np.float16)
                    emb_all[b0:b0 + len(chunk)] = e_all.cpu().numpy().astype(np.float16)
                    if device == "mps":
                        peak_mps_gb = max(peak_mps_gb, torch.mps.current_allocated_memory() / 1e9)
            if device == "mps":
                torch.mps.synchronize()

            assert np.isfinite(emb_img).all() and np.isfinite(emb_all).all(), f"Non-finite embedding in {vid}"
            np.savez_compressed(
                cache_dir / f"{vid}.npz",
                offsets=np.asarray(offs, dtype=np.int8),
                emb_img=emb_img,
                emb_all=emb_all,
            )
            dt_v = time.time() - t_v
            done_frames += n
            el = time.time() - t_all
            rate = done_frames / max(el, 1e-6)
            rem = sum(len(frames_by_vol[v]) for v in todo_vols[idx_v:])
            eta = rem / max(rate, 1e-6)
            print(
                f"[{idx_v:2d}/{len(todo_vols)}] {vid}: {n:4d} frames in {dt_v:5.1f}s "
                f"({dt_v / n * 1000:5.1f} ms/img) | cum={done_frames}/{total_frames} | "
                f"ETA={eta / 60:.1f} min | peak_mps={peak_mps_gb:.2f} GB",
                flush=True,
            )

        del model
        if device == "mps":
            torch.mps.empty_cache()

    # Build summary metadata
    vol_hashes = {}
    for vid in target_vols:
        p = cache_dir / f"{vid}.npz"
        vol_hashes[vid] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    meta = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_weights_sha256": MODEL_WEIGHTS_SHA256,
        "prompt": PROMPT_TEXT,
        "img_size": IMG_SIZE,
        "hidden_size": 1024,
        "pooling_primary": "mean_img (mean over 64 visual tokens in last_hidden_state)",
        "pooling_secondary": "mean_all (mean over all tokens in last_hidden_state)",
        "n_volumes": len(target_vols),
        "n_unique_frames": total_frames,
        "parity": parity_summary,
        "vol_cache_sha256_prefix": vol_hashes,
    }
    (cache_dir / "extraction_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Extraction complete: {total_frames} unique frames cached in {cache_dir}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract frozen Qwen/Qwen3.5-0.8B embeddings for SEM-FASTGym seed-0")
    ap.add_argument("--repo", type=Path, default=ar.DEFAULT_REPO)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", type=str, default="mps")
    ap.add_argument("--volumes", type=str, default=None, help="Optional comma-separated volume IDs")
    args = ap.parse_args()
    vols = [v.strip() for v in args.volumes.split(",")] if args.volumes else None
    extract_embeddings(args.repo, args.cache_dir, batch_size=args.batch_size, device=args.device, volumes=vols)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
