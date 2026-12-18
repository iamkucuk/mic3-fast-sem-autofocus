"""Leave-one-session-out training of the coarse-jump CNN (run on a Colab GPU VM).

Strict split: the 40 volumes come from 7 acquisition sessions (``acquired_date``).
For each session S, a model is trained on the other 6 sessions only and then
predicts the jump for every lattice start of S's volumes. Fixed schedule (no early
stopping, no model selection, no use of S during training).

Inputs: the upstream repo at the pinned commit (``--repo``) and the Zenodo dataset
(``--data``). Frames outside the recorded lattice (z +- 2 at the faces) are
rendered with the upstream open-world synthesiser, exactly as the benchmark does.

Outputs in ``--out``: ``pred_<variant>.csv`` (held-out predictions for all 25,346
starts), ``cnn_<variant>_<session>.onnx`` (one per held-out session), ``train_log.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cnn_jump import CROP, VARIANTS, preprocess  # noqa: E402


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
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

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.skip(x))


class JumpNet(nn.Module):
    """Compact ResNet (1,990,627 parameters for 3 input frames; 7.96 MB as fp32 ONNX)."""

    def __init__(self, cin: int, width=(32, 64, 128, 192)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, width[0], 5, 2, 2, bias=False), nn.BatchNorm2d(width[0]), nn.ReLU())
        layers, c = [], width[0]
        for w in width:
            layers += [Block(c, w, 2), Block(w, w, 1)]
            c = w
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * c, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        y = self.body(self.stem(x))
        y = torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1)
        return self.head(y)


def load_frames(repo: Path, data: Path, vid: str):
    """Return (frames[z+h+2, x+h, y+h] uint8 array, half) covering z in [-h-2, h+2]."""
    from sem_fastgym import SEMSimulator

    sim = SEMSimulator(data, volume_ids=[vid], max_steps=50, open_world_margin=2)
    sim.reset(volume_id=vid, start=(0, 0, 0))
    h = sim._grid_images.half[0]
    n = 2 * h + 1
    arr = np.zeros((n + 4, n, n, 388, 388), dtype=np.uint8)
    for iz, z in enumerate(range(-h - 2, h + 3)):
        for ix, x in enumerate(range(-h, h + 1)):
            for iy, y in enumerate(range(-h, h + 1)):
                arr[iz, ix, iy] = sim._render_at((z, x, y))
    return arr, h


def batch_tensor(frames_gpu, halfs, samples, dzs, crop, train: bool, gen):
    """Gather + crop + jointly standardise a batch on GPU (mirrors cnn_jump.preprocess)."""
    xs = []
    for vi, z, x, y in samples:
        h = halfs[vi]
        idx = [z + d + h + 2 for d in dzs]
        xs.append(frames_gpu[vi][idx, x + h, y + h])
    xb = torch.stack(xs).float()  # B, C, 388, 388
    H = xb.shape[-1]
    if train:
        top = int(torch.randint(0, H - crop + 1, (1,), generator=gen))
        left = int(torch.randint(0, H - crop + 1, (1,), generator=gen))
    else:
        top = left = (H - crop) // 2
    xb = xb[:, :, top:top + crop, left:left + crop]
    if train:
        # 180-degree rotation leaves an elliptical Gaussian probe unchanged, so the label is unchanged.
        rot = torch.rand(xb.shape[0], device=xb.device, generator=None) < 0.5
        xb = torch.where(rot[:, None, None, None], xb.flip(-1).flip(-2), xb)
        gain = 1.0 + 0.3 * (torch.rand(xb.shape[0], 1, 1, 1, device=xb.device) - 0.5)
        bias = 20.0 * (torch.rand(xb.shape[0], 1, 1, 1, device=xb.device) - 0.5)
        xb = xb * gain + bias
        xb = xb + 2.0 * torch.randn_like(xb)
    mu = xb.mean((1, 2, 3), keepdim=True)
    sd = xb.std((1, 2, 3), keepdim=True, unbiased=False)
    return (xb - mu) / (sd + 1.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=24)  # the logged run used --epochs 24
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--smoke", action="store_true", help="2 volumes, 1 epoch, 1 fold (pipeline check)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.repo))
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    with (a.data / "volumes.csv").open() as fh:
        man = {r["volume_id"]: r for r in csv.DictReader(fh)}
    vids = sorted(man)
    if a.smoke:
        vids = ["vol_01", "vol_08"]
    sessions = sorted({man[v]["acquired_date"] for v in vids})

    t0 = time.time()
    frames_gpu, halfs = [], []
    for v in vids:
        arr, h = load_frames(a.repo, a.data, v)
        frames_gpu.append(torch.from_numpy(arr).to(dev))
        halfs.append(h)
        print(f"[{time.time() - t0:6.1f}s] loaded {v} {arr.shape}", flush=True)
    t_load = time.time() - t0

    log = {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
           "load_sec": round(t_load, 1), "epochs": a.epochs, "batch": a.batch, "crop": CROP, "folds": []}
    gen = torch.Generator().manual_seed(0)
    for variant in a.variants:
        dzs = VARIANTS[variant]
        pred_rows = []
        for held in (sessions[:1] if a.smoke else sessions):
            torch.manual_seed(0)
            tr = [(vi, z, x, y) for vi, v in enumerate(vids) if man[v]["acquired_date"] != held
                  for z in range(-halfs[vi], halfs[vi] + 1) for x in range(-halfs[vi], halfs[vi] + 1)
                  for y in range(-halfs[vi], halfs[vi] + 1)]
            te = [(vi, z, x, y) for vi, v in enumerate(vids) if man[v]["acquired_date"] == held
                  for z in range(-halfs[vi], halfs[vi] + 1) for x in range(-halfs[vi], halfs[vi] + 1)
                  for y in range(-halfs[vi], halfs[vi] + 1)]
            model = JumpNet(len(dzs)).to(dev).to(memory_format=torch.channels_last)
            n_par = sum(p.numel() for p in model.parameters())
            steps_per_epoch = math.ceil(len(tr) / a.batch)
            epochs = 1 if a.smoke else a.epochs
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per_epoch, pct_start=0.1)
            tf = time.time()
            ep_loss = []
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(len(tr), generator=gen).tolist()
                tot, cnt = 0.0, 0
                for b in range(steps_per_epoch):
                    smp = [tr[i] for i in perm[b * a.batch:(b + 1) * a.batch]]
                    xb = batch_tensor(frames_gpu, halfs, smp, dzs, CROP, True, gen).contiguous(memory_format=torch.channels_last)
                    yb = torch.tensor([[-z, -x, -y] for _, z, x, y in smp], dtype=torch.float32, device=dev)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        out = model(xb)
                    loss = F.smooth_l1_loss(out.float(), yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                    tot += float(loss) * len(smp)
                    cnt += len(smp)
                ep_loss.append(round(tot / cnt, 4))
                print(f"  {variant} held={held} ep{ep:02d} train_loss={ep_loss[-1]:.4f} [{time.time() - tf:5.1f}s]", flush=True)
            model.eval()
            preds = []
            with torch.no_grad():
                for b in range(0, len(te), 256):
                    smp = te[b:b + 256]
                    xb = batch_tensor(frames_gpu, halfs, smp, dzs, CROP, False, gen).contiguous(memory_format=torch.channels_last)
                    preds.append(model(xb).float().cpu().numpy())
            preds = np.concatenate(preds)
            err = []
            for (vi, z, x, y), pr in zip(te, preds):
                pred_rows.append([vids[vi], z, x, y, *[round(float(v), 4) for v in pr]])
                err.append(abs(round(pr[0]) + z) + abs(round(pr[1]) + x) + abs(round(pr[2]) + y))
            err = np.asarray(err)
            fold = {"variant": variant, "held_out_session": held, "n_train": len(tr), "n_test": len(te),
                    "params": n_par, "train_sec": round(time.time() - tf, 1), "train_loss": ep_loss,
                    "test_jump_l1_mean": round(float(err.mean()), 3),
                    "test_jump_exact": round(float((err == 0).mean()), 4),
                    "test_jump_le2": round(float((err <= 2).mean()), 4)}
            log["folds"].append(fold)
            print(json.dumps(fold), flush=True)
            # Export this fold's model (CPU, fp32) to ONNX.
            m_cpu = JumpNet(len(dzs))
            m_cpu.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
            m_cpu.eval()
            dummy = torch.zeros(1, len(dzs), CROP, CROP)
            torch.onnx.export(m_cpu, dummy, str(a.out / f"cnn_{variant}_{held}.onnx"), input_names=["x"],
                              output_names=["jump"], dynamic_axes={"x": {0: "b"}, "jump": {0: "b"}}, opset_version=17,
                              dynamo=False)
            # Parity sample: preprocess via numpy (the path local inference uses) for 4 test starts.
            if not fold.get("parity"):
                par = []
                for (vi, z, x, y), pr in list(zip(te, preds))[:4]:
                    h = halfs[vi]
                    fr = [frames_gpu[vi][z + d + h + 2, x + h, y + h].cpu().numpy() for d in dzs]
                    xin = torch.from_numpy(preprocess(fr)[None])
                    with torch.no_grad():
                        par.append(abs(float((m_cpu(xin)[0] - torch.from_numpy(pr)).abs().max())))
                fold["numpy_preprocess_parity_maxabs"] = max(par)
        with (a.out / f"pred_{variant}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
            w.writerows(pred_rows)
    log["total_sec"] = round(time.time() - t0, 1)
    (a.out / "train_log.json").write_text(json.dumps(log, indent=1))
    print("DONE", log["total_sec"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
