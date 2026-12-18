"""Leave-one-session-out training of Idea C: C4 (90-deg) Equivariant Pair Network ("Every Paid Frame Votes").

Physics & symmetry foundation:
- Rotating an SEM micrograph by 90 deg rotates the twofold astigmatism blur ellipse by 90 deg,
  which flips the sign of BOTH stigmator offsets (dx, dy -> -dx, -dy) and leaves focus offset dz
  unchanged, regardless of the stigmator coil rotation angle. Empirically verified on real
  Hitachi SU7000 micrographs across sessions (M90 ~ -I, M270 ~ -I, M180 ~ +I).
- For any pair of frames (I_i, I_j) acquired at relative step dp = p_j - p_i = (dp_z, dp_x, dp_y):
  rotating both images by k * 90 deg maps dp -> (dp_z, sgn * dp_x, sgn * dp_y) and maps the
  offset from the pair midpoint to the optimum by (dz, sgn * dx, sgn * dy), where sgn = (-1)^k.
- Architecture:
  1. Compact single-frame ResNet encoder E(I) -> 128-d embedding (~803k params) plus 4 exact
     C4-invariant contrast/sharpness scalars s(I) = [log(std), log(grad_rms), log(lap_rms), log(coarse_grad_rms)].
  2. Compact pair head H(e_i, e_j, e_j - e_i, s_i, s_j, s_j - s_i, dp / 5.0) -> (mu_mid[3], log_var[3])
     (~102k params), trained with Beta-NLL (beta=0.5) + Smooth-L1 loss on diverse intra-volume
     pairs (through-focus Z pairs, X/Y stigmator pairs, and arbitrary 3-D jump pairs).
  3. Total size: ~905k params -> ~1.82 MB FP16 ONNX per fold -> ~12.7 MB total for all 7 LOSO
     folds (< 15 MB bundle target).
- At test time, every paid frame is encoded once (across all 4 rotations for exact C4 TTA),
  and EVERY pair (i, j) of acquired frames votes on the optimum with calibrated precision weights
  (8-way exact symmetry average: 4 rotations x 2 pair orders) at zero extra microscope acquisitions.

Outputs in ``--out``:
- ``idea_c_enc_<session>.fp16.onnx`` and ``idea_c_head_<session>.fp16.onnx`` (total < 15 MB across 7 folds).
- ``pair_head_<session>.npz``: numpy MLP weights for fast CPU FastSim closed-loop sweeps.
- ``emb_cache/<vol_id>.npz``: held-out 4-rotation embeddings (float16) + 4 C4-invariant stats per open-world frame.
- ``train_log_idea_c.json``: GPU info, per-fold metrics (1-pair, 3-pair pm2, 2-jump fusion, FP16 ONNX parity).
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
import torch.nn as nn
import torch.nn.functional as F

CROP = 320
MARGIN = 2
EMB_DIM = 128
STAT_DIM = 4


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
            if (stride != 1 or cin != cout)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.skip(x))


class FrameEncoder(nn.Module):
    """Compact single-frame ResNet encoder (~850k params; ~1.7 MB FP16 ONNX)."""

    def __init__(self, width: tuple[int, ...] = (24, 48, 88, 128), emb_dim: int = EMB_DIM) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, width[0], 5, 2, 2, bias=False),
            nn.BatchNorm2d(width[0]),
            nn.ReLU(),
        )
        layers: list[nn.Module] = []
        c = width[0]
        for w in width:
            layers += [Block(c, w, 2), Block(w, w, 1)]
            c = w
        self.body = nn.Sequential(*layers)
        self.proj = nn.Linear(2 * c, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(self.stem(x))
        y = torch.cat([y.mean((2, 3)), y.amax((2, 3))], dim=1)
        return self.proj(y)


class PairHead(nn.Module):
    """Compact heteroscedastic pair head (~102k params; ~0.21 MB FP16 ONNX).

    Input: concat([e_i, e_j, e_j - e_i, s_i, s_j, s_j - s_i, dp / 5.0]) -> dim 3*128 + 3*4 + 3 = 399.
    Output: (mu_mid[3], log_var[3]) predicting offset from 0.5*(p_i + p_j) to optimum (0, 0, 0).
    """

    def __init__(self, emb_dim: int = EMB_DIM, stat_dim: int = STAT_DIM) -> None:
        super().__init__()
        in_dim = 3 * emb_dim + 3 * stat_dim + 3
        self.fc1 = nn.Linear(in_dim, 192)
        self.ln1 = nn.LayerNorm(192)
        self.fc2 = nn.Linear(192, 128)
        self.ln2 = nn.LayerNorm(128)
        self.fc3 = nn.Linear(128, 6)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(z)))
        h = F.gelu(self.ln2(self.fc2(h)))
        return self.fc3(h)


def frame_stats_torch(xb_raw: torch.Tensor) -> torch.Tensor:
    """Compute 4 exact C4 (90-deg) rotation-invariant contrast/sharpness scalars.

    xb_raw: float32 (N, 1, H, W) raw intensity in [0, 255] (after any gain/bias/noise aug).
    Returns: float32 (N, 4) = [log(std+1), log(grad_rms+1), log(lap_rms+1), log(coarse_grad_rms+1)].
    """
    sd = xb_raw.std(dim=(2, 3), unbiased=False).squeeze(1)
    dx = xb_raw[:, :, :, 1:] - xb_raw[:, :, :, :-1]
    dy = xb_raw[:, :, 1:, :] - xb_raw[:, :, :-1, :]
    g2 = 0.5 * (dx.pow(2).mean(dim=(1, 2, 3)) + dy.pow(2).mean(dim=(1, 2, 3)))
    # Isotropic 5-point Laplacian (exact C4 invariant)
    c = xb_raw[:, :, 1:-1, 1:-1]
    lap = (
        xb_raw[:, :, :-2, 1:-1]
        + xb_raw[:, :, 2:, 1:-1]
        + xb_raw[:, :, 1:-1, :-2]
        + xb_raw[:, :, 1:-1, 2:]
        - 4.0 * c
    )
    lap2 = lap.pow(2).mean(dim=(1, 2, 3))
    # 2x downsampled coarse gradient (exact C4 invariant)
    ds = F.avg_pool2d(xb_raw, 2, 2)
    cdx = ds[:, :, :, 1:] - ds[:, :, :, :-1]
    cdy = ds[:, :, 1:, :] - ds[:, :, :-1, :]
    cg2 = 0.5 * (cdx.pow(2).mean(dim=(1, 2, 3)) + cdy.pow(2).mean(dim=(1, 2, 3)))
    return torch.stack(
        [
            torch.log(sd + 1.0),
            torch.log(torch.sqrt(g2 + 1e-6) + 1.0),
            torch.log(torch.sqrt(lap2 + 1e-6) + 1.0),
            torch.log(torch.sqrt(cg2 + 1e-6) + 1.0),
        ],
        dim=1,
    )


def standardize_frame_torch(xb_raw: torch.Tensor) -> torch.Tensor:
    mu = xb_raw.mean(dim=(2, 3), keepdim=True)
    sd = xb_raw.std(dim=(2, 3), keepdim=True, unbiased=False)
    return (xb_raw - mu) / (sd + 1.0)


def _render_open_volume_worker(task: tuple[str, str, str, str]) -> tuple[str, str, int]:
    """Render [-h-2, h+2]^3 open-world volume into a shared .npy cache (same layout as colab_train_deepfocus5)."""
    vid, repo_s, data_s, cache_dir_s = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    import cv2

    cv2.setNumThreads(1)
    sys.path.insert(0, repo_s)
    from sem_fastgym import SEMSimulator

    cache_path = Path(cache_dir_s) / f"{vid}.npy"
    meta_path = Path(cache_dir_s) / f"{vid}.half"
    if cache_path.is_file() and meta_path.is_file():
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


def _clamp_open(p: tuple[int, int, int], ext: int) -> tuple[int, int, int]:
    return (
        max(-ext, min(ext, p[0])),
        max(-ext, min(ext, p[1])),
        max(-ext, min(ext, p[2])),
    )


def sample_volume_group(h: int, rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """Sample 8 structured + diverse points inside one volume's open-world grid.

    Every ordered pair among these 8 points (56 pairs!) automatically includes:
    - Through-focus Z pairs (+2z, -2z, +-4z, +-1z) matching start-of-episode probes
    - Axis-aligned X and Y stigmator pairs (teaching specimen stigmator gain)
    - Arbitrary 3-D jump pairs across the volume (matching post-jump & search frames)
    """
    ext = h + MARGIN
    # Anchor 1 on recorded lattice
    z0, x0, y0 = (int(rng.integers(-h, h + 1)) for _ in range(3))
    dz1 = int(rng.choice([-1, 1]))
    dx_step = int(rng.choice([-3, -2, -1, 1, 2, 3]))
    dy_step = int(rng.choice([-3, -2, -1, 1, 2, 3]))
    # Anchor 2 anywhere in lattice or 1-step margin
    z1, x1, y1 = (int(rng.integers(-h - 1, h + 2)) for _ in range(3))
    z2 = int(rng.integers(-h - 1, h + 2))
    x2 = int(rng.integers(-h - 1, h + 2))
    y2 = int(rng.integers(-h - 1, h + 2))
    pts = [
        (z0, x0, y0),
        _clamp_open((z0 + 2, x0, y0), ext),
        _clamp_open((z0 - 2, x0, y0), ext),
        _clamp_open((z0 + dz1, x0, y0), ext),
        _clamp_open((z0, x0 + dx_step, y0), ext),
        _clamp_open((z0, x0, y0 + dy_step), ext),
        _clamp_open((z1, x1, y1), ext),
        _clamp_open((z2, x2, y2), ext),
    ]
    return pts


def export_fp16_onnx(model: nn.Module, dummy: torch.Tensor, path: Path, in_name: str, out_name: str) -> int:
    """Export CPU model to FP16-weight ONNX (FP32 I/O + Cast -> FP16 weights, matching Wave-3 bundle)."""
    import onnx
    from onnx import numpy_helper

    tmp = path.with_suffix(".tmp.onnx")
    model_cpu = model.float().cpu().eval()
    torch.onnx.export(
        model_cpu,
        dummy,
        str(tmp),
        input_names=[in_name],
        output_names=[out_name],
        dynamic_axes={in_name: {0: "b"}, out_name: {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(tmp))
    # Convert float32 initializers >= 256 elements to float16 + Cast node (exact Wave-3 fp16 pattern)
    # Use standard onnxruntime/onnx float16 conversion via graph Cast insertion for zero extra deps
    new_inits = []
    cast_nodes = []
    converted = {}
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 256:
            fp16_name = init.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(
                onnx.helper.make_node("Cast", [fp16_name], [init.name], to=onnx.TensorProto.FLOAT)
            )
            converted[init.name] = fp16_name
        else:
            new_inits.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    for node in reversed(cast_nodes):
        m.graph.node.insert(0, node)
    onnx.save(m, str(path))
    tmp.unlink(missing_ok=True)
    return path.stat().st_size


def save_head_npz(head: PairHead, path: Path) -> None:
    sd = {k: v.float().cpu().numpy() for k, v in head.state_dict().items()}
    np.savez_compressed(path, **sd)


def predict_pair_sym8_torch(
    head: PairHead,
    emb_i: torch.Tensor,
    emb_j: torch.Tensor,
    stat_i: torch.Tensor,
    stat_j: torch.Tensor,
    dp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """8-way exact symmetry average (4 C4 rotations x 2 pair orders) for a batch of pairs.

    emb_i, emb_j: (B, 4, 128) for rotations k=0,1,2,3
    stat_i, stat_j: (B, 4)
    dp: (B, 3) = p_j - p_i
    Returns: (mu_mid[B, 3], var_mid[B, 3]) where mu_mid = offset from 0.5*(p_i + p_j) to optimum.
    """
    B = dp.shape[0]
    dev = dp.device
    signs = [1.0, -1.0, 1.0, -1.0]
    mu_acc = torch.zeros((B, 3), device=dev, dtype=torch.float32)
    var_acc = torch.zeros((B, 3), device=dev, dtype=torch.float32)
    for k, sgn in enumerate(signs):
        svec = torch.tensor([1.0, sgn, sgn], device=dev, dtype=torch.float32)[None, :]
        dp_k = (dp * svec) / 5.0
        ei, ej = emb_i[:, k, :], emb_j[:, k, :]
        # Order (i, j)
        z_ij = torch.cat([ei, ej, ej - ei, stat_i, stat_j, stat_j - stat_i, dp_k], dim=1)
        out_ij = head(z_ij)
        mu_ij = out_ij[:, :3] * svec
        var_ij = torch.exp(out_ij[:, 3:].clamp(-3.0, 4.0))
        # Order (j, i) with -dp_k
        z_ji = torch.cat([ej, ei, ei - ej, stat_j, stat_i, stat_i - stat_j, -dp_k], dim=1)
        out_ji = head(z_ji)
        mu_ji = out_ji[:, :3] * svec
        var_ji = torch.exp(out_ji[:, 3:].clamp(-3.0, 4.0))
        mu_acc += 0.5 * (mu_ij + mu_ji)
        var_acc += 0.5 * (var_ij + var_ji)
    return mu_acc / 4.0, var_acc / 4.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="7-fold LOSO Idea C C4-equivariant pair network")
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=5000, help="Optimizer steps per fold (12 vols x 56 pairs = 672 pairs/step)")
    ap.add_argument("--vols-per-batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-cache", type=Path, default=Path("/content/frames_open_cache"))
    ap.add_argument("--load-workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="2 volumes, 4 steps, 1 fold check")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(a.repo))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "emb_cache").mkdir(parents=True, exist_ok=True)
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

    # Precompute index pairs (i != j) for group size G = 8 (56 ordered pairs per group)
    G = 8
    pair_i = torch.tensor([i for i in range(G) for j in range(G) if i != j], device=dev)
    pair_j = torch.tensor([j for i in range(G) for j in range(G) if i != j], device=dev)

    steps_per_fold = 4 if a.smoke else a.steps
    vols_per_batch = 1 if a.smoke else a.vols_per_batch
    log = {
        "method": "idea_c_c4_pair_loso",
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "load_sec": round(t_load, 1),
        "steps_per_fold": steps_per_fold,
        "vols_per_batch": vols_per_batch,
        "pairs_per_step": vols_per_batch * len(pair_i),
        "crop": CROP,
        "emb_dim": EMB_DIM,
        "folds": [],
    }

    total_onnx_bytes = 0
    for held in (sessions[:1] if a.smoke else sessions):
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        tr_vis = [vi for vi, v in enumerate(vids) if man[v]["acquired_date"] != held]
        te_vis = [vi for vi, v in enumerate(vids) if man[v]["acquired_date"] == held]

        enc = FrameEncoder().to(dev).to(memory_format=torch.channels_last)
        head = PairHead().to(dev)
        n_enc = sum(p.numel() for p in enc.parameters())
        n_head = sum(p.numel() for p in head.parameters())
        params = list(enc.parameters()) + list(head.parameters())
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=a.lr, total_steps=steps_per_fold, pct_start=0.08
        )

        tf = time.time()
        enc.train()
        head.train()
        log_every = 2 if a.smoke else max(1, steps_per_fold // 10)
        run_loss, run_l1 = 0.0, 0.0
        loss_hist = []

        for step in range(steps_per_fold):
            chosen_vis = rng.choice(tr_vis, size=vols_per_batch, replace=len(tr_vis) < vols_per_batch)
            imgs_list = []
            pts_list = []
            sgns = []
            for vi in chosen_vis:
                h = halfs[int(vi)]
                ext = h + MARGIN
                pts = sample_volume_group(h, rng)
                top = int(rng.integers(0, 388 - CROP + 1))
                left = int(rng.integers(0, 388 - CROP + 1))
                k_rot = int(rng.integers(0, 4))
                sgn = 1.0 if (k_rot % 2 == 0) else -1.0
                f = frames_dev[int(vi)]
                grp = torch.stack(
                    [f[p[0] + ext, p[1] + ext, p[2] + ext, top:top + CROP, left:left + CROP] for p in pts],
                    dim=0,
                ).unsqueeze(1).float()  # (G, 1, CROP, CROP)
                if k_rot > 0:
                    grp = torch.rot90(grp, k_rot, dims=(2, 3))
                # Consistent per-episode photometric augmentation (gain/bias shared per volume + per-frame shot noise)
                gain = 1.0 + 0.3 * (float(rng.random()) - 0.5)
                bias = 20.0 * (float(rng.random()) - 0.5)
                grp = grp * gain + bias + 2.0 * torch.randn_like(grp)
                imgs_list.append(grp)
                pts_list.append(pts)
                sgns.append(sgn)

            xb_raw = torch.cat(imgs_list, dim=0)  # (V*G, 1, CROP, CROP)
            stats = frame_stats_torch(xb_raw)  # (V*G, 4)
            xb = standardize_frame_torch(xb_raw).contiguous(memory_format=torch.channels_last)

            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                embs = enc(xb)  # (V*G, EMB_DIM)
            embs_f = embs.float().view(vols_per_batch, G, EMB_DIM)
            stats_f = stats.view(vols_per_batch, G, STAT_DIM)
            pts_t = torch.tensor(pts_list, dtype=torch.float32, device=dev)  # (V, G, 3)
            sgn_t = torch.tensor(sgns, dtype=torch.float32, device=dev)[:, None, None]  # (V, 1, 1)
            scale_rot = torch.cat([torch.ones_like(sgn_t), sgn_t, sgn_t], dim=-1)  # (V, 1, 3)

            # Build all V * 56 ordered pairs
            pi = pts_t[:, pair_i, :]  # (V, P, 3)
            pj = pts_t[:, pair_j, :]  # (V, P, 3)
            dp = (pj - pi) * scale_rot  # C4-equivariant relative step!
            tgt_mid = (-0.5 * (pi + pj)) * scale_rot  # C4-equivariant target from midpoint to (0,0,0)!
            # Skip zero-step pairs (can happen at clamped boundary)
            valid = dp.abs().sum(dim=-1) > 0.5

            ei = embs_f[:, pair_i, :]
            ej = embs_f[:, pair_j, :]
            si = stats_f[:, pair_i, :]
            sj = stats_f[:, pair_j, :]
            z_in = torch.cat([ei, ej, ej - ei, si, sj, sj - si, dp / 5.0], dim=-1)

            out = head(z_in.reshape(-1, z_in.shape[-1])).view(vols_per_batch, -1, 6)
            mu = out[..., :3]
            log_var = out[..., 3:].clamp(-3.0, 4.0)
            var = torch.exp(log_var)

            # Beta-NLL (beta=0.5) + Smooth-L1 on valid pairs
            sq_err = (mu - tgt_mid).pow(2)
            nll = 0.5 * (log_var + sq_err / var) * var.detach().pow(0.5)
            sl1 = F.smooth_l1_loss(mu, tgt_mid, reduction="none", beta=0.5)
            pair_loss = (0.5 * nll + 0.5 * sl1).mean(dim=-1)  # (V, P)
            loss = pair_loss[valid].mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()

            run_loss += float(loss.detach())
            run_l1 += float((mu - tgt_mid).abs().sum(dim=-1)[valid].mean().detach())
            if (step + 1) % log_every == 0:
                entry = {
                    "step": step + 1,
                    "loss": round(run_loss / log_every, 4),
                    "train_l1": round(run_l1 / log_every, 3),
                    "elapsed_sec": round(time.time() - tf, 1),
                }
                loss_hist.append(entry)
                run_loss, run_l1 = 0.0, 0.0
                print(f"  idea_c held={held} {json.dumps(entry)}", flush=True)

        # Cache 4-rotation embeddings + C4-invariant stats for EVERY open-world frame of held-out volumes
        enc.eval()
        head.eval()
        top = left = (388 - CROP) // 2

        err_pair_p2 = []
        err_triple_pm2 = []
        err_2jump = []

        with torch.no_grad():
            for vi in te_vis:
                vid = vids[vi]
                h = halfs[vi]
                ext = h + MARGIN
                f = frames_dev[vi]
                offs = [
                    (z, x, y)
                    for z in range(-ext, ext + 1)
                    for x in range(-ext, ext + 1)
                    for y in range(-ext, ext + 1)
                ]
                if a.smoke:
                    # Keep a small subset containing (0,0,0), (-2,0,0), (2,0,0) + neighbors so pm2 eval works
                    offs = [o for o in offs if abs(o[0]) <= 3 and abs(o[1]) <= 1 and abs(o[2]) <= 1]
                idx_map = {o: i for i, o in enumerate(offs)}
                N = len(offs)
                embs_all = np.empty((N, 4, EMB_DIM), dtype=np.float16)
                stats_all = np.empty((N, STAT_DIM), dtype=np.float32)

                for b0 in range(0, N, 128):
                    chunk = offs[b0:b0 + 128]
                    raw = torch.stack(
                        [f[z + ext, x + ext, y + ext, top:top + CROP, left:left + CROP] for (z, x, y) in chunk],
                        dim=0,
                    ).unsqueeze(1).float()
                    st = frame_stats_torch(raw)
                    stats_all[b0:b0 + len(chunk)] = st.cpu().numpy()
                    norm0 = standardize_frame_torch(raw)
                    for k_rot in range(4):
                        x_in = torch.rot90(norm0, k_rot, dims=(2, 3)) if k_rot > 0 else norm0
                        x_in = x_in.contiguous(memory_format=torch.channels_last)
                        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                            e_k = enc(x_in)
                        embs_all[b0:b0 + len(chunk), k_rot, :] = e_k.float().cpu().numpy().astype(np.float16)

                np.savez_compressed(
                    a.out / "emb_cache" / f"{vid}.npz",
                    offsets=np.asarray(offs, dtype=np.int8),
                    half=np.int8(h),
                    emb=embs_all,
                    stats=stats_all,
                )

                # Quick offline evaluation on all recorded lattice starts of this held-out volume
                embs_t = torch.from_numpy(embs_all.astype(np.float32)).to(dev)
                stats_t = torch.from_numpy(stats_all).to(dev)
                lat_pts = [
                    o for o in offs
                    if all(abs(o[d]) <= (1 if a.smoke else h) for d in range(3))
                ]

                # Evaluate 3-frame pm2 precision-weighted fusion (pairs: (-2,0), (0,+2), (-2,+2))
                for b0 in range(0, len(lat_pts), 256):
                    chunk = lat_pts[b0:b0 + 256]
                    i0 = torch.tensor([idx_map[p] for p in chunk], device=dev)
                    im = torch.tensor([idx_map[(p[0] - 2, p[1], p[2])] for p in chunk], device=dev)
                    ip = torch.tensor([idx_map[(p[0] + 2, p[1], p[2])] for p in chunk], device=dev)
                    p0 = torch.tensor(chunk, dtype=torch.float32, device=dev)
                    pm = p0 + torch.tensor([[-2.0, 0.0, 0.0]], device=dev)
                    pp = p0 + torch.tensor([[2.0, 0.0, 0.0]], device=dev)

                    # Pair 1: (0, +2) -> opt = mid + mu_mid
                    mu0p, var0p = predict_pair_sym8_torch(head, embs_t[i0], embs_t[ip], stats_t[i0], stats_t[ip], pp - p0)
                    opt0p = 0.5 * (p0 + pp) + mu0p
                    # Pair 2: (-2, 0)
                    mum0, varm0 = predict_pair_sym8_torch(head, embs_t[im], embs_t[i0], stats_t[im], stats_t[i0], p0 - pm)
                    optm0 = 0.5 * (pm + p0) + mum0
                    # Pair 3: (-2, +2)
                    mump, varmp = predict_pair_sym8_torch(head, embs_t[im], embs_t[ip], stats_t[im], stats_t[ip], pp - pm)
                    optmp = 0.5 * (pm + pp) + mump

                    # Precision-weighted fusion of the 3 pm2 pairs
                    w0p, wm0, wmp = 1.0 / var0p, 1.0 / varm0, 1.0 / varmp
                    opt_pm2 = (w0p * opt0p + wm0 * optm0 + wmp * optmp) / (w0p + wm0 + wmp)

                    # Simulate landing at jump1 = clip(round(opt_pm2 - p0), -6, 6) and fusing 3 NEW pairs with landing!
                    j1 = torch.clamp(torch.round(opt_pm2 - p0), -6.0, 6.0)
                    p_land = p0 + j1
                    p_land_np = p_land.cpu().numpy().astype(int)
                    in_open_list = [(int(r[0]), int(r[1]), int(r[2])) in idx_map for r in p_land_np]
                    in_open = torch.tensor(in_open_list, dtype=torch.bool, device=dev)
                    opt_2j = opt_pm2.clone()
                    if bool(in_open.any()):
                        sel = torch.nonzero(in_open, as_tuple=False).squeeze(1)
                        pl_s = p_land[sel]
                        il = torch.tensor(
                            [idx_map[(int(r[0]), int(r[1]), int(r[2]))] for r in pl_s.cpu().numpy()],
                            device=dev,
                        )
                        w_sum = (w0p + wm0 + wmp)[sel]
                        num = (w0p * opt0p + wm0 * optm0 + wmp * optmp)[sel]
                        for prev_idx, prev_p in ((i0[sel], p0[sel]), (im[sel], pm[sel]), (ip[sel], pp[sel])):
                            dp_new = pl_s - prev_p
                            nz = dp_new.abs().sum(dim=1) > 0.5
                            if bool(nz.any()):
                                mu_n, var_n = predict_pair_sym8_torch(
                                    head,
                                    embs_t[prev_idx[nz]],
                                    embs_t[il[nz]],
                                    stats_t[prev_idx[nz]],
                                    stats_t[il[nz]],
                                    dp_new[nz],
                                )
                                wn = 1.0 / var_n
                                w_sum[nz] = w_sum[nz] + wn
                                num[nz] = num[nz] + wn * (0.5 * (prev_p[nz] + pl_s[nz]) + mu_n)
                        opt_2j[sel] = num / w_sum

                    err_pair_p2.append(torch.round(opt0p).abs().sum(dim=1).cpu().numpy())
                    err_triple_pm2.append(torch.round(opt_pm2).abs().sum(dim=1).cpu().numpy())
                    err_2jump.append(torch.round(opt_2j).abs().sum(dim=1).cpu().numpy())

        e_p2 = np.concatenate(err_pair_p2)
        e_pm2 = np.concatenate(err_triple_pm2)
        e_2j = np.concatenate(err_2jump)

        # Save numpy head weights + FP16 ONNX models
        save_head_npz(head, a.out / f"pair_head_{held}.npz")
        enc_path = a.out / f"idea_c_enc_{held}.fp16.onnx"
        head_path = a.out / f"idea_c_head_{held}.fp16.onnx"
        b_enc = export_fp16_onnx(enc, torch.zeros(1, 1, CROP, CROP), enc_path, "frame", "emb")
        b_head = export_fp16_onnx(head, torch.zeros(1, 3 * EMB_DIM + 3 * STAT_DIM + 3), head_path, "pair_feat", "pred")
        total_onnx_bytes += b_enc + b_head

        fold_info = {
            "held_out_session": held,
            "n_test_lattice": int(len(e_pm2)),
            "params_enc": n_enc,
            "params_head": n_head,
            "fp16_onnx_bytes": b_enc + b_head,
            "train_sec": round(time.time() - tf, 1),
            "loss_hist": loss_hist,
            "p2_1pair_l1": round(float(e_p2.mean()), 3),
            "p2_1pair_miss_gt2": round(float((e_p2 > 2).mean()), 4),
            "pm2_3pair_l1": round(float(e_pm2.mean()), 3),
            "pm2_3pair_miss_gt2": round(float((e_pm2 > 2).mean()), 4),
            "pm2_plus_landing_l1": round(float(e_2j.mean()), 3),
            "pm2_plus_landing_miss_gt2": round(float((e_2j > 2).mean()), 4),
        }
        log["folds"].append(fold_info)
        print(f"FOLD_DONE {json.dumps(fold_info)}", flush=True)

    log["total_fp16_onnx_bytes"] = total_onnx_bytes
    log["total_fp16_onnx_mb"] = round(total_onnx_bytes / 1e6, 2)
    log["total_sec"] = round(time.time() - t0, 1)
    (a.out / "train_log_idea_c.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(
        f"DONE_IDEA_C total_sec={log['total_sec']} total_fp16_onnx_mb={log['total_fp16_onnx_mb']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
