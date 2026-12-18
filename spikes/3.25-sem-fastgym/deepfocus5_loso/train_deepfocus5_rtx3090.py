"""High-throughput 7-fold LOSO training of the 5-crop DeepFocus baseline on RTX 3090.

Faithfully implements upstream ``baselines/deepfocus_style.py`` (Schubert, Saxena & Kornfeld,
Nat. Commun. 15:948, 2024):
- Exact ``StackedConv2D(n_z=2)`` architecture (7 Conv3d-(1,k,k)+BN3d+ReLU+MaxPool3d(1,2,2)+Dropout3d(0.1)
  blocks + 2 Conv1d head -> 3-D lattice offset ``(dZ, dX, dY)``, 141,023 parameters).
- Trained using a mathematically isomorphic ``Conv2d(k,k)+BN2d+ReLU+MaxPool2d(2)+Dropout3dIso4D(0.1)``
  formulation in ``channels_last`` (NHWC) FP16 AMP + ``torch.compile`` (verified max eval diff
  ``~2.5e-6`` in FP32 vs verbatim ``Conv3d``), then transferred directly into the verbatim upstream
  ``Conv3d`` ``StackedConv2D(n_z=2)`` module for FP16 ONNX export and CPU ``onnxruntime`` parity check.
- Exact symmetric focus-pair input ``((z - 1, x, y), (z + 1, x, y))``, 384 px crop,
  ``(x - 128) / 128`` normalization, zero-sync GPU Gaussian noise + gamma + brightness/contrast
  augmentation, and L1 loss under AdamW (weight_decay=0.5e-4) + StepLR (0.99 every 16,000 samples).
- Strict 7-fold leave-one-session-out split (``acquired_date``): each fold trains from scratch
  on the 6 training sessions only (fixed step budget, zero early stopping / model selection on held-out).
- Exact 5-crop consensus inference (``N_CONSENSUS = 5``, deterministic RNG seeds 0..4) over
  every open-world point (recorded lattice + 2-step margin) of the held-out session's volumes.
- Immediate per-fold persistence: FP16 ONNX (with live CPU onnxruntime parity check and SHA-256),
  per-fold predictions CSV, and per-fold + aggregate train_log JSON.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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
FRAME_SIDE = 388
N_CONSENSUS = 5
MARGIN = 2


# --------------------------------------------------------------------------- #
# Exact upstream Conv3d model (for ONNX export & equivalence verification)
# --------------------------------------------------------------------------- #

def build_model_3d(n_z: int = 2) -> nn.Module:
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
            x = x.contiguous().view(x.size(0), -1, 1)
            return self.conv_final(x).squeeze(-1)

    return StackedConv2D()


# --------------------------------------------------------------------------- #
# Mathematically identical Conv2d-isomorphic NHWC model for 2x faster training
# --------------------------------------------------------------------------- #

class Dropout3dIso4D(nn.Module):
    """Exact channel-shared Dropout3d(p) over (B*2, C, H, W) staying in 4D NHWC."""

    def __init__(self, p: float = 0.1) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        b2, c = x.shape[0], x.shape[1]
        b = b2 // 2
        keep = 1.0 - self.p
        m = (torch.rand((b, 1, c, 1, 1), device=x.device, dtype=torch.float32) < keep).to(x.dtype) / keep
        return x * m.expand(b, 2, c, 1, 1).reshape(b2, c, 1, 1)


def build_model_2d_iso(n_z: int = 2) -> nn.Module:
    def conv2d_layer(cin: int, cout: int, k: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, k),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            Dropout3dIso4D(0.1),
        )

    class StackedConv2DIso(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seq = nn.Sequential(
                conv2d_layer(1, 20, 5),
                conv2d_layer(20, 30, 5),
                conv2d_layer(30, 40, 4),
                conv2d_layer(40, 50, 4),
                conv2d_layer(50, 60, 3),
                conv2d_layer(60, 70, 3),
                conv2d_layer(70, 70, 1),
            )
            self.conv_final = nn.Sequential(
                nn.Conv1d(70 * n_z, 25, kernel_size=(1,)),
                nn.ReLU(inplace=True),
                nn.Conv1d(25, 3, kernel_size=(1,)),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B*2, 1, 384, 384) -> (B, 2, 70) -> transpose(1,2) -> (B, 70, 2) -> (B, 140, 1)
            b = x.size(0) // n_z
            h = self.seq(x)
            h = h.contiguous().view(b, n_z, 70).transpose(1, 2).contiguous().view(b, 70 * n_z, 1)
            return self.conv_final(h).squeeze(-1)

    return StackedConv2DIso()


def iso2d_to_verbatim_3d(m_2d: nn.Module) -> nn.Module:
    """Copy weights/BN buffers from Conv2d-isomorphic model into exact upstream Conv3d StackedConv2D."""
    m_3d = build_model_3d(2)
    sd_2d = {k.removeprefix("_orig_mod."): v.float().cpu() for k, v in m_2d.state_dict().items()}
    sd_3d = {}
    for k, v in sd_2d.items():
        if k.startswith("seq.") and k.endswith(".0.weight"):
            sd_3d[k] = v.unsqueeze(2)  # (Cout, Cin, kH, kW) -> (Cout, Cin, 1, kH, kW)
        else:
            sd_3d[k] = v
    m_3d.load_state_dict(sd_3d)
    m_3d.eval()
    return m_3d


# --------------------------------------------------------------------------- #
# Zero-sync GPU augmentation (exact upstream distributions & probabilities)
# --------------------------------------------------------------------------- #

def augment_and_prep_fp16(raw_u8: torch.Tensor) -> torch.Tensor:
    """Normalize uint8 (B, 2, 384, 384) -> [-1, 1], apply exact FP32 upstream noise/gamma/BC aug, return FP16 NHWC."""
    x = (raw_u8.to(torch.float32) - 128.0) * (1.0 / 128.0)
    b = x.shape[0]
    shape = (b, 1, 1, 1)
    dev = x.device

    on = torch.rand(shape, device=dev) <= 0.75
    x = x + (on.to(torch.float32) * 0.2) * torch.randn(x.shape, device=dev, dtype=torch.float32)

    on = torch.rand(shape, device=dev) <= 0.75
    gamma = 1.0 + 0.25 * torch.randn(shape, device=dev)
    for _ in range(4):
        gamma = torch.where(gamma < 0.25, 1.0 + 0.25 * torch.randn(shape, device=dev), gamma)
    gamma = gamma.clamp_min(0.25)
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    hi = x.amax(dim=(1, 2, 3), keepdim=True)
    span = (hi - lo).clamp_min(1e-12)
    x = torch.where(on, ((x - lo) / span).clamp(0.0, 1.0).pow(gamma) * span + lo, x)

    on = torch.rand(shape, device=dev) <= 0.75
    a = 1.0 + 0.25 * torch.randn(shape, device=dev)
    bc = 0.25 * torch.randn(shape, device=dev)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = torch.where(on, a * (x - m) + m + bc, x)
    return x.to(torch.float16).reshape(b * 2, 1, CROP, CROP).to(memory_format=torch.channels_last)


# --------------------------------------------------------------------------- #
# Open-world volume rendering & flat GPU frame bank
# --------------------------------------------------------------------------- #

def _render_open_volume_worker(task: tuple[str, str, str, str]) -> tuple[str, str, int]:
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
        return vid, str(cache_path), int(meta_path.read_text(encoding="utf-8").strip())

    sim = SEMSimulator(Path(data_s), volume_ids=[vid], max_steps=50, open_world_margin=MARGIN)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    h = int(sim._grid_images.half[0])
    ext = h + MARGIN
    side = 2 * ext + 1
    arr = np.empty((side, side, side, FRAME_SIDE, FRAME_SIDE), dtype=np.uint8)
    for iz, z in enumerate(range(-ext, ext + 1)):
        for ix, x in enumerate(range(-ext, ext + 1)):
            for iy, y in enumerate(range(-ext, ext + 1)):
                arr[iz, ix, iy] = sim._render_at((z, x, y))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".partial.npy")
    np.save(tmp_path, arr)
    os.replace(tmp_path, cache_path)
    meta_path.write_text(str(h), encoding="utf-8")
    return vid, str(cache_path), h


def ensure_open_cache(
    repo: Path, data: Path, vids: list[str], frames_cache: Path, workers: int
) -> tuple[dict[str, str], dict[str, int]]:
    frames_cache.mkdir(parents=True, exist_ok=True)
    tasks = [(v, str(repo), str(data), str(frames_cache)) for v in vids]
    t0 = time.time()
    paths_by_vid: dict[str, str] = {}
    halfs_by_vid: dict[str, int] = {}
    missing = [t for t in tasks if not (frames_cache / f"{t[0]}.npy").is_file()]
    if missing and workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for vid, p, h in pool.map(_render_open_volume_worker, tasks):
                paths_by_vid[vid] = p
                halfs_by_vid[vid] = h
                print(f"[{time.time() - t0:6.1f}s] cached {vid} half={h}", flush=True)
    else:
        for t in tasks:
            vid, p, h = _render_open_volume_worker(t)
            paths_by_vid[vid] = p
            halfs_by_vid[vid] = h
    print(f"[cache] ready {len(vids)} volumes in {time.time() - t0:.1f}s", flush=True)
    return paths_by_vid, halfs_by_vid


class FlatGPUFrameBank:
    """Contiguous GPU uint8 frame bank (78,978 frames = 11.07 GiB) for zero-PCIe gather."""

    def __init__(
        self,
        vids: list[str],
        paths_by_vid: dict[str, str],
        halfs_by_vid: dict[str, int],
        dev: torch.device,
    ) -> None:
        self.dev = dev
        self.halfs = dict(halfs_by_vid)
        self.vol_offset: dict[str, int] = {}
        self.vol_side: dict[str, int] = {}

        total = 0
        for v in vids:
            side = 2 * (halfs_by_vid[v] + MARGIN) + 1
            self.vol_offset[v] = total
            self.vol_side[v] = side
            total += side * side * side

        t0 = time.time()
        buf = torch.empty((total, FRAME_SIDE, FRAME_SIDE), dtype=torch.uint8)
        for v in vids:
            arr = np.load(paths_by_vid[v]).reshape(-1, FRAME_SIDE, FRAME_SIDE)
            off = self.vol_offset[v]
            buf[off:off + arr.shape[0]].copy_(torch.from_numpy(arr))
        self.frames = buf.to(dev)
        del buf
        print(
            f"[bank] loaded {total} frames ({self.frames.numel() / 1024**3:.2f} GiB) to {dev} in {time.time() - t0:.1f}s",
            flush=True,
        )

    def flat_index(self, vid: str, z: int, x: int, y: int) -> int:
        ext = self.halfs[vid] + MARGIN
        side = self.vol_side[vid]
        return self.vol_offset[vid] + ((z + ext) * side + (x + ext)) * side + (y + ext)

    def build_pair_table(
        self, target_vids: list[str], lattice_only: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[str, int, int, int]]]:
        lo_list, hi_list, y_list, meta = [], [], [], []
        for v in target_vids:
            h = self.halfs[v]
            ext = h + MARGIN
            z_range = range(-h, h + 1) if lattice_only else range(-ext + 1, ext)
            xy_range = range(-h, h + 1) if lattice_only else range(-ext, ext + 1)
            for z in z_range:
                for x in xy_range:
                    for y in xy_range:
                        lo_list.append(self.flat_index(v, z - 1, x, y))
                        hi_list.append(self.flat_index(v, z + 1, x, y))
                        y_list.append((-z, -x, -y))
                        meta.append((v, z, x, y))
        pairs = torch.tensor(np.stack([lo_list, hi_list], axis=1), dtype=torch.long, device=self.dev)
        ys = torch.tensor(np.asarray(y_list, dtype=np.float32), dtype=torch.float32, device=self.dev)
        return pairs, ys, meta


def eval_mae_eager(
    model_eager: nn.Module,
    bank: FlatGPUFrameBank,
    pairs: torch.Tensor,
    ys: torch.Tensor,
    batch_size: int = 128,
) -> float:
    top = left = (FRAME_SIDE - CROP) // 2
    model_eager.eval()
    err_sum = 0.0
    n = pairs.shape[0]
    with torch.no_grad():
        for i in range(0, n, batch_size):
            raw = bank.frames[pairs[i:i + batch_size], top:top + CROP, left:left + CROP]
            b = raw.shape[0]
            x = ((raw.to(torch.float32) - 128.0) * (1.0 / 128.0)).to(torch.float16)
            x = x.reshape(b * 2, 1, CROP, CROP).to(memory_format=torch.channels_last)
            with torch.autocast(device_type=bank.dev.type, dtype=torch.float16, enabled=bank.dev.type == "cuda"):
                pr = model_eager(x).float()
            err_sum += float((pr - ys[i:i + batch_size]).abs().mean(dim=1).sum().item())
    model_eager.train()
    return err_sum / max(n, 1)


def export_fp16_onnx(m_3d_cpu: nn.Module, path: Path) -> tuple[int, str]:
    """Export verbatim Conv3d StackedConv2D to FP16-weight ONNX (FP32 I/O + Cast -> FP16 weights)."""
    import onnx
    from onnx import numpy_helper

    tmp = path.with_suffix(".tmp.onnx")
    dummy = torch.zeros(1, 1, 2, CROP, CROP, dtype=torch.float32)
    torch.onnx.export(
        m_3d_cpu,
        dummy,
        str(tmp),
        input_names=["x"],
        output_names=["jump"],
        dynamic_axes={"x": {0: "b"}, "jump": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(tmp))
    new_inits = []
    cast_nodes = []
    for init in m.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 256:
            fp16_name = init.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(
                onnx.helper.make_node("Cast", [fp16_name], [init.name], to=onnx.TensorProto.FLOAT)
            )
        else:
            new_inits.append(init)
    del m.graph.initializer[:]
    m.graph.initializer.extend(new_inits)
    for node in reversed(cast_nodes):
        m.graph.node.insert(0, node)
    onnx.save(m, str(path))
    tmp.unlink(missing_ok=True)
    data = path.read_bytes()
    return len(data), hashlib.sha256(data).hexdigest()


def verify_onnx_and_3d_parity(
    m_2d_gpu: nn.Module, m_3d_cpu: nn.Module, onnx_path: Path, sample_x_3d: np.ndarray
) -> dict:
    """Verify (1) Conv2d-iso vs verbatim Conv3d equivalence and (2) FP16 ONNX CPU onnxruntime parity."""
    import onnxruntime as ort

    with torch.no_grad():
        ref_3d = m_3d_cpu(torch.from_numpy(sample_x_3d)).numpy()

        # Check Conv2d-iso GPU FP32 parity against verbatim Conv3d CPU
        m_2d_cpu = build_model_2d_iso(2)
        clean_sd = {k.removeprefix("_orig_mod."): v.float().cpu() for k, v in m_2d_gpu.state_dict().items()}
        m_2d_cpu.load_state_dict(clean_sd)
        m_2d_cpu.eval()
        b = sample_x_3d.shape[0]
        x_2d = torch.from_numpy(sample_x_3d[:, 0].reshape(b * 2, 1, CROP, CROP))
        ref_2d = m_2d_cpu(x_2d).numpy()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    t0 = time.time()
    got_ort = sess.run(None, {"x": sample_x_3d})[0]
    dt_ms = (time.time() - t0) * 1000.0 / max(len(sample_x_3d), 1)
    diff_ort = np.abs(ref_3d - got_ort)
    diff_iso = np.abs(ref_3d - ref_2d)
    return {
        "n_samples": int(len(sample_x_3d)),
        "iso2d_vs_conv3d_max_diff": round(float(diff_iso.max()), 7),
        "fp16_onnx_vs_fp32_max_diff": round(float(diff_ort.max()), 6),
        "fp16_onnx_vs_fp32_mean_diff": round(float(diff_ort.mean()), 6),
        "cpu_1t_ms_per_pair": round(dt_ms, 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="High-throughput 7-fold LOSO 5-crop DeepFocus training on one RTX 3090")
    ap.add_argument("--repo", type=Path, required=True, help="Upstream SEM-FASTGym repo path")
    ap.add_argument("--data", type=Path, required=True, help="sem_fastgym_v1 dataset root")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--frames-cache", type=Path, required=True, help="Open-world .npy frame cache dir")
    ap.add_argument("--steps", type=int, default=100_000, help="Optimizer steps per fold (B=32 -> 3.2M samples)")
    ap.add_argument("--batch", type=int, default=32, help="Mini-batch size")
    ap.add_argument("--lr", type=float, default=1e-3, help="Initial AdamW learning rate (upstream 1e-3)")
    ap.add_argument("--warmup-steps", type=int, default=500, help="Linear LR warmup steps (0.2*lr -> lr)")
    ap.add_argument("--eval-every", type=int, default=2_500, help="Log train/held-out MAE every N steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load-workers", type=int, default=20)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--folds", nargs="*", default=None, help="Optional subset of session dates")
    ap.add_argument("--resume", action="store_true", help="Skip folds that already have completed outputs")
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
    sessions = sorted({man[v]["acquired_date"] for v in vids})

    t0 = time.time()
    paths_by_vid, halfs_by_vid = ensure_open_cache(a.repo, a.data, vids, a.frames_cache, a.load_workers)
    bank = FlatGPUFrameBank(vids, paths_by_vid, halfs_by_vid, dev)
    t_load = time.time() - t0

    # Exact upstream 5-crop consensus positions (deepfocus_style.py:253-256)
    crops = [
        tuple(int(v) for v in np.random.default_rng(i).integers(0, FRAME_SIDE - CROP + 1, size=2))
        for i in range(N_CONSENSUS)
    ]

    aug_fn = augment_and_prep_fp16 if a.no_compile else torch.compile(augment_and_prep_fp16)
    target_sessions = sessions if a.folds is None else [s for s in sessions if s in set(a.folds)]
    decay_every = max(1, round(16_000 / a.batch))

    log_meta = {
        "method": "deepfocus_5crop_loso",
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "torch_version": torch.__version__,
        "precision": "fp16_amp_nhwc_conv2d_isomorphic",
        "compiled": not a.no_compile,
        "load_sec": round(t_load, 1),
        "steps_per_fold": a.steps,
        "batch": a.batch,
        "samples_per_fold": a.steps * a.batch,
        "upstream_samples_fraction": round((a.steps * a.batch) / 8_000_000.0, 4),
        "lr": a.lr,
        "warmup_steps": a.warmup_steps,
        "weight_decay": 0.5e-4,
        "step_lr_decay_every": decay_every,
        "step_lr_gamma": 0.99,
        "eval_every": a.eval_every,
        "seed": a.seed,
        "crop": CROP,
        "n_consensus": N_CONSENSUS,
        "crops": crops,
    }

    fold_logs: dict[str, dict] = {}
    for held in target_sessions:
        fold_json_path = a.out / f"train_log_{held}.json"
        fold_pred_path = a.out / f"pred_deepfocus5_{held}.csv"
        fold_onnx_path = a.out / f"deepfocus5_{held}.fp16.onnx"
        if a.resume and fold_json_path.is_file() and fold_pred_path.is_file() and fold_onnx_path.is_file():
            fold_logs[held] = json.loads(fold_json_path.read_text(encoding="utf-8"))
            print(f"SKIP_RESUME held={held} already complete", flush=True)
            continue

        torch.manual_seed(a.seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(a.seed)
        rng = np.random.default_rng(a.seed)

        tr_vids = [v for v in vids if man[v]["acquired_date"] != held]
        te_vids = [v for v in vids if man[v]["acquired_date"] == held]

        tr_pairs, tr_y, _ = bank.build_pair_table(tr_vids, lattice_only=False)
        te_pairs, te_y, te_meta = bank.build_pair_table(te_vids, lattice_only=False)
        tel_pairs, tel_y, _ = bank.build_pair_table(te_vids, lattice_only=True)

        n_tr = tr_pairs.shape[0]
        sub_idx = torch.tensor(rng.choice(n_tr, size=min(2000, n_tr), replace=False), dtype=torch.long, device=dev)
        some_tr_pairs = tr_pairs[sub_idx]
        some_tr_y = tr_y[sub_idx]

        zero_mae = {
            "train_open": round(float(tr_y.abs().mean().item()), 4),
            "held_out_lattice": round(float(tel_y.abs().mean().item()), 4),
        }

        model_eager = build_model_2d_iso(2).to(dev).to(memory_format=torch.channels_last)
        n_par = sum(p.numel() for p in model_eager.parameters())
        model_train = model_eager if a.no_compile else torch.compile(model_eager)

        opt = torch.optim.AdamW(
            model_eager.parameters(), lr=a.lr, weight_decay=0.5e-4, fused=(dev.type == "cuda")
        )
        # Linear warmup (0.2*lr -> lr over warmup_steps) then exact upstream StepLR (0.99 every 16,000 samples)
        def lr_lambda(st: int) -> float:
            if a.warmup_steps > 0 and st < a.warmup_steps:
                return 0.2 + 0.8 * (st / a.warmup_steps)
            return 0.99 ** (max(0, st - a.warmup_steps) // decay_every)

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
        loss_fn = nn.L1Loss()

        tf = time.time()
        curve = []
        run_loss = torch.zeros((), device=dev)
        steps_since_log = 0
        model_eager.train()

        print(
            f"START_FOLD held={held} n_train_open={n_tr} n_test_open={te_pairs.shape[0]} "
            f"n_test_lattice={tel_pairs.shape[0]} zero_mae={zero_mae}",
            flush=True,
        )

        for step in range(a.steps):
            idx = torch.randint(0, n_tr, (a.batch,), device=dev)
            top = int(rng.integers(0, FRAME_SIDE - CROP + 1))
            left = int(rng.integers(0, FRAME_SIDE - CROP + 1))
            raw = bank.frames[tr_pairs[idx], top:top + CROP, left:left + CROP]
            x_in = aug_fn(raw)
            yb = tr_y[idx]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model_train(x_in)
                loss = loss_fn(out.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            run_loss = run_loss + loss.detach()
            steps_since_log += 1

            if (step + 1) % a.eval_every == 0 or (step + 1) == a.steps:
                tr_l1_avg = float(run_loss.item()) / max(steps_since_log, 1)
                tr_mae = eval_mae_eager(model_eager, bank, some_tr_pairs, some_tr_y)
                ho_mae = eval_mae_eager(model_eager, bank, tel_pairs, tel_y)
                elapsed = time.time() - tf
                pt = {
                    "step": step + 1,
                    "samples_seen": (step + 1) * a.batch,
                    "lr": round(sched.get_last_lr()[0], 6),
                    "train_l1_avg": round(tr_l1_avg, 4),
                    "train_mae": round(tr_mae, 4),
                    "held_out_mae": round(ho_mae, 4),
                    "grad_scale": float(scaler.get_scale()),
                    "elapsed_sec": round(elapsed, 1),
                    "samples_per_sec": round(((step + 1) * a.batch) / max(elapsed, 1e-6), 1),
                }
                curve.append(pt)
                run_loss.zero_()
                steps_since_log = 0
                print(f"  deepfocus5 held={held} {json.dumps(pt)}", flush=True)

        # Exact 5-crop consensus inference over ALL open-world points of the held-out session
        # Evaluated in FP32 (no autocast) on eager model for clean precision matching CPU FP32/FP16 ONNX
        model_eager.eval()
        preds_open = []
        with torch.no_grad():
            for i in range(0, te_pairs.shape[0], 128):
                p_chunk = te_pairs[i:i + 128]
                b = p_chunk.shape[0]
                acc = np.zeros((b, 3), dtype=np.float64)
                for top, left in crops:
                    raw = bank.frames[p_chunk, top:top + CROP, left:left + CROP]
                    x = ((raw.to(torch.float32) - 128.0) * (1.0 / 128.0)).reshape(b * 2, 1, CROP, CROP)
                    x = x.to(memory_format=torch.channels_last)
                    acc += model_eager(x).cpu().numpy()
                preds_open.append((acc / len(crops)).astype(np.float32))
        preds_open_arr = np.concatenate(preds_open, axis=0)

        fold_rows = []
        lat_err = []
        lat_mae_list = []
        for (vid, z, x, y), pr in zip(te_meta, preds_open_arr):
            fold_rows.append([vid, z, x, y, *(round(float(v), 4) for v in pr)])
            h = halfs_by_vid[vid]
            if abs(z) <= h and abs(x) <= h and abs(y) <= h:
                lat_err.append(
                    abs(round(float(pr[0])) + z)
                    + abs(round(float(pr[1])) + x)
                    + abs(round(float(pr[2])) + y)
                )
                lat_mae_list.append(
                    (abs(float(pr[0]) + z) + abs(float(pr[1]) + x) + abs(float(pr[2]) + y)) / 3.0
                )
        lat_err_arr = np.asarray(lat_err, dtype=np.float64)

        with fold_pred_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
            w.writerows(fold_rows)

        # Transfer to verbatim Conv3d StackedConv2D -> FP16 ONNX + CPU onnxruntime parity
        m_3d_cpu = iso2d_to_verbatim_3d(model_eager)
        onnx_bytes, onnx_sha = export_fp16_onnx(m_3d_cpu, fold_onnx_path)
        top_c = left_c = (FRAME_SIDE - CROP) // 2
        sample_raw = bank.frames[tel_pairs[:16], top_c:top_c + CROP, left_c:left_c + CROP].cpu().numpy()
        sample_x_3d = ((sample_raw.astype(np.float32) - 128.0) / 128.0)[:, None, :, :, :]
        parity = verify_onnx_and_3d_parity(model_eager, m_3d_cpu, fold_onnx_path, sample_x_3d)

        fold_info = {
            "held_out_session": held,
            "held_out_volumes": te_vids,
            "n_train_open": n_tr,
            "n_test_open": int(te_pairs.shape[0]),
            "n_test_lattice": len(lat_err_arr),
            "params": n_par,
            "predict_zero_mae": zero_mae,
            "train_sec": round(time.time() - tf, 1),
            "curve": curve,
            "test_lattice_5crop_mae": round(float(np.mean(lat_mae_list)), 4),
            "test_lattice_jump_l1_mean": round(float(lat_err_arr.mean()), 3),
            "test_lattice_miss_gt2": round(float((lat_err_arr > 2).mean()), 4),
            "test_lattice_exact": round(float((lat_err_arr == 0).mean()), 4),
            "onnx_file": fold_onnx_path.name,
            "onnx_bytes": onnx_bytes,
            "onnx_sha256": onnx_sha,
            "onnx_cpu_parity": parity,
        }
        fold_json_path.write_text(json.dumps(fold_info, indent=1) + "\n", encoding="utf-8")
        fold_logs[held] = fold_info
        print(f"FOLD_DONE {json.dumps({k: v for k, v in fold_info.items() if k != 'curve'})}", flush=True)

        # Rebuild aggregate log immediately after each fold
        agg_log = dict(log_meta)
        agg_log["folds"] = [fold_logs[s] for s in sessions if s in fold_logs]
        agg_log["total_sec"] = round(time.time() - t0, 1)
        (a.out / "train_log_deepfocus5.json").write_text(
            json.dumps(agg_log, indent=1) + "\n", encoding="utf-8"
        )

        del model_train, model_eager, m_3d_cpu, opt, sched, scaler, tr_pairs, tr_y, te_pairs, te_y, tel_pairs, tel_y
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Combine all per-fold prediction CSVs in deterministic session/volume order
    all_rows = []
    for s in sessions:
        p = a.out / f"pred_deepfocus5_{s}.csv"
        if p.is_file():
            with p.open(encoding="utf-8") as fh:
                r = csv.reader(fh)
                next(r)
                all_rows.extend(r)
    if all_rows:
        comb = a.out / "pred_deepfocus5_open.csv"
        with comb.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
            w.writerows(all_rows)
        print(f"DONE_DEEPFOCUS5 total_sec={time.time() - t0:.1f} rows={len(all_rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
