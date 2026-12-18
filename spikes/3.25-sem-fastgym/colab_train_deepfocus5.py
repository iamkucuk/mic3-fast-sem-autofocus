"""Leave-one-session-out training of the purpose-trained 5-crop DeepFocus baseline.

Faithfully follows upstream ``baselines/deepfocus_style.py`` (Schubert, Saxena & Kornfeld,
Nat. Commun. 15:948, 2024):
- Exact ``StackedConv2D(n_z=2)`` architecture (7 Conv3d-(1,k,k)+BN+ReLU+MaxPool(1,2,2)+Dropout3d(0.1)
  blocks + 2 Conv1d head -> 3-D lattice offset ``(dZ, dX, dY)``).
- Exact symmetric focus-pair input ``((z - 1, x, y), (z + 1, x, y))``, 384 px crop,
  ``(x - 128) / 128`` normalization, Gaussian noise + gamma + brightness/contrast augmentation,
  and L1 loss.
- Strict 7-fold leave-one-session-out split (``acquired_date``): each fold trains from scratch
  on the 6 training sessions only (fixed schedule, zero early stopping / model selection on held-out).
- Exact 5-crop consensus inference (``N_CONSENSUS = 5``, deterministic RNG seeds 0..4) over
  every open-world point (recorded lattice + 2-step margin) of the held-out session's volumes.

Outputs in ``--out``:
- ``pred_deepfocus5_open.csv``: held-out 5-crop consensus predictions for every open-world point
  (lattice + margin) across all 40 volumes.
- ``deepfocus5_<session>.onnx``: exported FP32 ONNX model per fold (for live parity checks).
- ``train_log_deepfocus5.json``: GPU info, training curves, and held-out lattice MAE / jump L1.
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

import numpy as np
import torch
from torch import nn

CROP = 384
N_CONSENSUS = 5
MARGIN = 2


def build_model(n_z: int = 2) -> nn.Module:
    def conv3d_layer(cin: int, cout: int, k: tuple[int, int, int]) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv3d(cin, cout, k),
            nn.BatchNorm3d(cout),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Dropout3d(0.1),
        )

    class StackedConv2D(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seq = nn.Sequential(
                conv3d_layer(1, 20, (1, 5, 5)),
                conv3d_layer(20, 30, (1, 5, 5)),
                conv3d_layer(30, 40, (1, 4, 4)),
                conv3d_layer(40, 50, (1, 4, 4)),
                conv3d_layer(50, 60, (1, 3, 3)),
                conv3d_layer(60, 70, (1, 3, 3)),
                conv3d_layer(70, 70, (1, 1, 1)),
            )
            self.conv_final = nn.Sequential(
                nn.Conv1d(70 * n_z, 25, kernel_size=(1,)),
                nn.ReLU(),
                nn.Conv1d(25, 3, kernel_size=(1,)),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.seq(x)
            x = x.view(x.size(0), -1, 1)
            return self.conv_final(x).squeeze(-1)

    return StackedConv2D()


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Upstream DeepFocus batched additive Gaussian noise, random gamma, brightness/contrast."""
    n, dev = x.shape[0], x.device
    shape = (n,) + (1,) * (x.dim() - 1)
    u = lambda: torch.rand(shape, generator=gen, device=dev)  # noqa: E731
    on = u() <= 0.75
    x = x + on * 0.2 * torch.randn(x.shape, generator=gen, device=dev)
    on = u() <= 0.75
    gamma = 1.0 + 0.25 * torch.randn(shape, generator=gen, device=dev)
    while bool((gamma < 0.25).any()):
        gamma = torch.where(
            gamma < 0.25, 1.0 + 0.25 * torch.randn(shape, generator=gen, device=dev), gamma
        )
    lo = x.amin(dim=tuple(range(1, x.dim())), keepdim=True)
    hi = x.amax(dim=tuple(range(1, x.dim())), keepdim=True)
    span = (hi - lo).clamp_min(1e-12)
    x = torch.where(on, ((x - lo) / span).clamp(0, 1) ** gamma * span + lo, x)
    on = u() <= 0.75
    a = 1.0 + 0.25 * torch.randn(shape, generator=gen, device=dev)
    b = 0.25 * torch.randn(shape, generator=gen, device=dev)
    m = x.mean(dim=tuple(range(1, x.dim())), keepdim=True)
    return torch.where(on, a * (x - m) + m + b, x)


def _render_open_volume_worker(task: tuple[str, str, str, str | None]) -> tuple[str, str, int]:
    """Render [-h-2, h+2]^3 open-world volume into a cached .npy file (parallelizable)."""
    vid, repo_s, data_s, cache_dir_s = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    import cv2

    cv2.setNumThreads(1)
    sys.path.insert(0, repo_s)
    from sem_fastgym import SEMSimulator

    cache_path = Path(cache_dir_s) / f"{vid}.npy" if cache_dir_s else None
    meta_path = Path(cache_dir_s) / f"{vid}.half" if cache_dir_s else None
    if cache_path is not None and cache_path.is_file() and meta_path is not None and meta_path.is_file():
        return vid, str(cache_path), int(meta_path.read_text().strip())

    sim = SEMSimulator(Path(data_s), volume_ids=[vid], max_steps=50, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    h = int(sim._grid_images.half[0])
    ext = h + MARGIN
    side = 2 * ext + 1
    arr = np.empty((side, side, side, 388, 388), dtype=np.uint8)
    for iz, z in enumerate(range(-ext, ext + 1)):
        for ix, x in enumerate(range(-ext, ext + 1)):
            for iy, y in enumerate(range(-ext, ext + 1)):
                arr[iz, ix, iy] = sim._render_at((z, x, y))
    assert cache_path is not None and meta_path is not None
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    meta_path.write_text(str(h), encoding="utf-8")
    return vid, str(cache_path), h


def load_all_open_volumes(
    repo: Path, data: Path, vids: list[str], dev: torch.device, frames_cache: Path, workers: int
) -> tuple[list[torch.Tensor], list[int]]:
    frames_cache.mkdir(parents=True, exist_ok=True)
    tasks = [(v, str(repo), str(data), str(frames_cache)) for v in vids]
    t0 = time.time()
    paths_by_vid: dict[str, tuple[str, int]] = {}
    if workers > 1 and len(vids) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(vids))) as pool:
            for vid, p, h in pool.map(_render_open_volume_worker, tasks):
                paths_by_vid[vid] = (p, h)
                print(f"[{time.time() - t0:6.1f}s] cached {vid} half={h}", flush=True)
    else:
        for t in tasks:
            vid, p, h = _render_open_volume_worker(t)
            paths_by_vid[vid] = (p, h)
            print(f"[{time.time() - t0:6.1f}s] cached {vid} half={h}", flush=True)
    frames_dev: list[torch.Tensor] = []
    halfs: list[int] = []
    for v in vids:
        p, h = paths_by_vid[v]
        arr = np.load(p)
        frames_dev.append(torch.from_numpy(arr).to(dev))
        halfs.append(h)
    return frames_dev, halfs


def valid_pair_points(h: int) -> list[tuple[int, int, int]]:
    """All open-world points (z, x, y) in [-h-2, h+2]^3 whose (z-1, z+1) lie in [-h-2, h+2]."""
    ext = h + MARGIN
    return [
        (z, x, y)
        for z in range(-ext + 1, ext)
        for x in range(-ext, ext + 1)
        for y in range(-ext, ext + 1)
    ]


def gather_pair_batch(
    frames_dev: list[torch.Tensor],
    halfs: list[int],
    items: list[tuple[int, int, int, int]],
    top: int,
    left: int,
) -> torch.Tensor:
    """Gather pair ((z-1,x,y), (z+1,x,y)) -> float32 (B, 1, 2, CROP, CROP) in [-1, 1]."""
    xs = []
    for vi, z, x, y in items:
        ext = halfs[vi] + MARGIN
        f = frames_dev[vi]
        p_lo = f[z - 1 + ext, x + ext, y + ext, top:top + CROP, left:left + CROP]
        p_hi = f[z + 1 + ext, x + ext, y + ext, top:top + CROP, left:left + CROP]
        xs.append(torch.stack((p_lo, p_hi), dim=0))
    xb = torch.stack(xs, dim=0).unsqueeze(1).float()  # (B, 1, 2, CROP, CROP)
    return (xb - 128.0) / 128.0


def eval_mae(
    model: nn.Module,
    frames_dev: list[torch.Tensor],
    halfs: list[int],
    items: list[tuple[int, int, int, int]],
    dev: torch.device,
    batch_size: int = 128,
) -> float:
    top = left = (388 - CROP) // 2
    model.eval()
    err, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            xb = gather_pair_batch(frames_dev, halfs, chunk, top, left)
            yb = np.array([[-z, -x, -y] for _, z, x, y in chunk], dtype=np.float32)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pr = model(xb).float().cpu().numpy()
            err += float(np.abs(pr - yb).mean(axis=1).sum())
            n += len(chunk)
    model.train()
    return err / max(n, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="7-fold LOSO 5-crop DeepFocus baseline training")
    ap.add_argument("--repo", type=Path, required=True, help="Upstream SEM-FASTGym repo path")
    ap.add_argument("--data", type=Path, required=True, help="sem_fastgym_v1 dataset root")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--steps", type=int, default=25_000, help="Optimizer steps per fold (batch=128 -> 3.2M samples)")
    ap.add_argument("--batch", type=int, default=128, help="Mini-batch size")
    ap.add_argument("--lr", type=float, default=2e-3, help="Initial AdamW learning rate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-cache", type=Path, default=Path("/content/frames_open_cache"))
    ap.add_argument("--load-workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="2 volumes, 4 steps, 1 fold pipeline check")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(a.repo))
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    with (a.data / "volumes.csv").open(encoding="utf-8") as fh:
        man = {r["volume_id"]: r for r in csv.DictReader(fh)}
    vids = sorted(man)
    if a.smoke:
        vids = ["vol_01", "vol_08"]
    sessions = sorted({man[v]["acquired_date"] for v in vids})

    t0 = time.time()
    frames_dev, halfs = load_all_open_volumes(a.repo, a.data, vids, dev, a.frames_cache, a.load_workers)
    t_load = time.time() - t0

    # Exact upstream 5-crop consensus positions (deepfocus_style.py:253-256)
    crops = [
        tuple(int(v) for v in np.random.default_rng(i).integers(0, 388 - CROP + 1, size=2))
        for i in range(N_CONSENSUS)
    ]

    log = {
        "method": "deepfocus_5crop_loso",
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "load_sec": round(t_load, 1),
        "steps_per_fold": 20 if a.smoke else a.steps,
        "batch": a.batch,
        "lr": a.lr,
        "crop": CROP,
        "n_consensus": N_CONSENSUS,
        "crops": crops,
        "folds": [],
    }

    pred_rows: list[list] = []
    steps_per_fold = 4 if a.smoke else a.steps
    curve_every = 2 if a.smoke else max(1, steps_per_fold // 5)

    for held in (sessions[:1] if a.smoke else sessions):
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        gen = torch.Generator(device=dev).manual_seed(a.seed)

        tr = [
            (vi, z, x, y)
            for vi, v in enumerate(vids)
            if man[v]["acquired_date"] != held
            for (z, x, y) in valid_pair_points(halfs[vi])
        ]
        te_open = [
            (vi, z, x, y)
            for vi, v in enumerate(vids)
            if man[v]["acquired_date"] == held
            for (z, x, y) in valid_pair_points(halfs[vi])
        ]
        te_lattice = [
            it for it in te_open
            if all(abs(it[k]) <= halfs[it[0]] for k in (1, 2, 3))
        ]
        if a.smoke:
            te_lattice = te_lattice[:16]
            te_open = te_lattice
        some_tr = [tr[int(i)] for i in rng.choice(len(tr), size=min(16 if a.smoke else 4000, len(tr)), replace=False)]

        model = build_model(2).to(dev)
        n_par = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.5e-4)
        # Match upstream StepLR decay rate per sample (upstream: 0.99 every 2000 * 8 = 16000 samples)
        decay_every = max(1, round(16_000 / a.batch))
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=decay_every, gamma=0.99)
        loss_fn = nn.L1Loss()

        tf = time.time()
        curve = []
        run_loss = 0.0
        model.train()
        for step in range(steps_per_fold):
            idx = rng.integers(len(tr), size=a.batch)
            smp = [tr[int(i)] for i in idx]
            top = int(rng.integers(0, 388 - CROP + 1))
            left = int(rng.integers(0, 388 - CROP + 1))
            xb = gather_pair_batch(frames_dev, halfs, smp, top, left)
            xb = augment(xb, gen)
            yb = torch.tensor([[-z, -x, -y] for _, z, x, y in smp], dtype=torch.float32, device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(xb)
            loss = loss_fn(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += float(loss.detach())
            if (step + 1) % curve_every == 0:
                pt = {
                    "step": step + 1,
                    "lr": round(sched.get_last_lr()[0], 6),
                    "train_l1_avg": round(run_loss / curve_every, 4),
                    "train_mae": round(eval_mae(model, frames_dev, halfs, some_tr, dev), 4),
                    "held_out_mae": round(eval_mae(model, frames_dev, halfs, te_lattice, dev), 4),
                    "elapsed_sec": round(time.time() - tf, 1),
                }
                curve.append(pt)
                run_loss = 0.0
                print(f"  deepfocus5 held={held} {json.dumps(pt)}", flush=True)

        # 5-crop consensus inference over ALL open-world points of the held-out session
        model.eval()
        preds_open = []
        with torch.no_grad():
            for i in range(0, len(te_open), 128):
                chunk = te_open[i:i + 128]
                acc = np.zeros((len(chunk), 3), dtype=np.float64)
                for top, left in crops:
                    xb = gather_pair_batch(frames_dev, halfs, chunk, top, left)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        acc += model(xb).float().cpu().numpy()
                preds_open.append((acc / len(crops)).astype(np.float32))
        preds_open = np.concatenate(preds_open, axis=0)

        lat_err = []
        for (vi, z, x, y), pr in zip(te_open, preds_open):
            pred_rows.append([vids[vi], z, x, y, *(round(float(v), 4) for v in pr)])
            h = halfs[vi]
            if abs(z) <= h and abs(x) <= h and abs(y) <= h:
                lat_err.append(abs(round(float(pr[0])) + z) + abs(round(float(pr[1])) + x) + abs(round(float(pr[2])) + y))
        lat_err_arr = np.asarray(lat_err, dtype=np.float64)

        # Export ONNX (CPU FP32, tiny ~0.58 MB)
        m_cpu = build_model(2)
        m_cpu.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
        m_cpu.eval()
        dummy = torch.zeros(1, 1, 2, CROP, CROP)
        torch.onnx.export(
            m_cpu,
            dummy,
            str(a.out / f"deepfocus5_{held}.onnx"),
            input_names=["x"],
            output_names=["jump"],
            dynamic_axes={"x": {0: "b"}, "jump": {0: "b"}},
            opset_version=17,
            dynamo=False,
        )

        fold_info = {
            "held_out_session": held,
            "n_train_open": len(tr),
            "n_test_open": len(te_open),
            "n_test_lattice": len(lat_err_arr),
            "params": n_par,
            "train_sec": round(time.time() - tf, 1),
            "curve": curve,
            "test_lattice_jump_l1_mean": round(float(lat_err_arr.mean()), 3),
            "test_lattice_miss_gt2": round(float((lat_err_arr > 2).mean()), 4),
            "test_lattice_exact": round(float((lat_err_arr == 0).mean()), 4),
        }
        log["folds"].append(fold_info)
        print(f"FOLD_DONE {json.dumps(fold_info)}", flush=True)

    with (a.out / "pred_deepfocus5_open.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
        w.writerows(pred_rows)

    log["total_sec"] = round(time.time() - t0, 1)
    (a.out / "train_log_deepfocus5.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"DONE_DEEPFOCUS5 total_sec={log['total_sec']} rows={len(pred_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
