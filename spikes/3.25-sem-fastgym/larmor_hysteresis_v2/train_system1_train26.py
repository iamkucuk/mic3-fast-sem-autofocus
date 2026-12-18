#!/usr/bin/env python3
"""Train a strictly Train-26-only System-1 Idea-C arm bundle (constant stub router; no trained router or stop head) and evaluate on Blind-14.

Eliminates the 7-fold LOSO split asymmetry on Blind-14 (where 7-fold LOSO trains on
Blind-14 day 2 when testing Blind-14 day 1 and vice versa), putting the Idea-C arm on the
exact same zero-Blind-14 footing as ``rl_rtb_oos`` (Train-26-only).

Note: ``stub_hgb = {"base": 1.0, "trees": []}`` is a constant stub router that always
routes to the Idea-C pm2 arm, and ``compute_stop_heads=False`` disables stop-confidence
heads. Neither a GBDT router nor a stop head is trained here.

Outputs:
- ``--work-dir/cnn_pm2_train26.onnx``, ``--work-dir/pred_pm2_t26.csv``
- ``--work-dir/pair_head_train26.npz``, ``--work-dir/emb_cache/vol_{18..31}.npz``
- ``--out-dir/system1_train26_blind14.csv.gz`` (per-volume Blind-14 eval across H0/lag)
- ``--meta-out`` (``models/system1_t26_meta.json`` certifying 0 Blind-14 training volumes)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_train_cnn as c_cnn  # noqa: E402
import colab_train_idea_c as c_ic  # noqa: E402
import lens_metrics_v2 as lm2  # noqa: E402

BLIND_DAYS = frozenset(("2026-10-08", "2026-10-29"))
BLIND_VIDS = tuple(f"vol_{i:02d}" for i in range(18, 32))
TRAIN_VIDS = tuple(f"vol_{i:02d}" for i in range(1, 41) if not (18 <= i <= 31))


def _write_gz_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
        fh.write(buf.getvalue().encode("utf-8"))


def train_cnn_train26(repo: Path, data: Path, out: Path, dev: torch.device, epochs: int = 18, batch: int = 64) -> dict[str, Any]:
    with (data / "volumes.csv").open(encoding="utf-8") as fh:
        man = {r["volume_id"]: r for r in csv.DictReader(fh)}
    vids = sorted(man)
    frames_gpu, halfs = [], []
    for v in vids:
        arr, h = c_cnn.load_frames(repo, data, v)
        frames_gpu.append(torch.from_numpy(arr).to(dev))
        halfs.append(h)

    dzs = c_cnn.VARIANTS["pm2"]
    tr_vids = [v for v in vids if man[v]["acquired_date"] not in BLIND_DAYS]
    te_vids = [v for v in vids if man[v]["acquired_date"] in BLIND_DAYS]
    assert len(tr_vids) == 26 and len(te_vids) == 14
    assert set(tr_vids).isdisjoint(set(te_vids))

    tr = [
        (vi, z, x, y)
        for vi, v in enumerate(vids)
        if v in tr_vids
        for z in range(-halfs[vi], halfs[vi] + 1)
        for x in range(-halfs[vi], halfs[vi] + 1)
        for y in range(-halfs[vi], halfs[vi] + 1)
    ]
    te = [
        (vi, z, x, y)
        for vi, v in enumerate(vids)
        if v in te_vids
        for z in range(-halfs[vi], halfs[vi] + 1)
        for x in range(-halfs[vi], halfs[vi] + 1)
        for y in range(-halfs[vi], halfs[vi] + 1)
    ]
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = c_cnn.JumpNet(len(dzs)).to(dev).to(memory_format=torch.channels_last)
    steps_per_epoch = math.ceil(len(tr) / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * steps_per_epoch, pct_start=0.1)

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), generator=gen).tolist()
        for b in range(steps_per_epoch):
            smp = [tr[i] for i in perm[b * batch : (b + 1) * batch]]
            xb = c_cnn.batch_tensor(frames_gpu, halfs, smp, dzs, c_cnn.CROP, True, gen).contiguous(memory_format=torch.channels_last)
            yb = torch.tensor([[-z, -x, -y] for _, z, x, y in smp], dtype=torch.float32, device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out_y = model(xb)
            loss = F.smooth_l1_loss(out_y.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) in (1, 6, 12, epochs):
            print(f"  [cnn_t26] ep {ep+1:02d}/{epochs} ({time.time()-t0:.1f}s)", flush=True)

    model.eval()
    preds = []
    with torch.no_grad():
        for b in range(0, len(te), 256):
            smp = te[b : b + 256]
            xb = c_cnn.batch_tensor(frames_gpu, halfs, smp, dzs, c_cnn.CROP, False, gen).contiguous(memory_format=torch.channels_last)
            preds.append(model(xb).float().cpu().numpy())
    preds_arr = np.concatenate(preds)
    pred_rows = []
    errs = []
    for (vi, z, x, y), pr in zip(te, preds_arr):
        pred_rows.append([vids[vi], z, x, y, *[round(float(v), 4) for v in pr]])
        errs.append(abs(round(pr[0]) + z) + abs(round(pr[1]) + x) + abs(round(pr[2]) + y))
    with (out / "pred_pm2_t26.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["volume_id", "z", "x", "y", "pred_dz", "pred_dx", "pred_dy"])
        w.writerows(pred_rows)

    m_cpu = c_cnn.JumpNet(len(dzs))
    m_cpu.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    m_cpu.eval()
    dummy = torch.zeros(1, len(dzs), c_cnn.CROP, c_cnn.CROP)
    onnx_path = out / "cnn_pm2_train26.onnx"
    torch.onnx.export(
        m_cpu, dummy, str(onnx_path),
        input_names=["x"], output_names=["jump"],
        dynamic_axes={"x": {0: "b"}, "jump": {0: "b"}},
        opset_version=17, dynamo=False,
    )
    del frames_gpu
    torch.cuda.empty_cache()
    return {
        "n_train_vols": len(tr_vids),
        "n_test_vols": len(te_vids),
        "n_train_starts": len(tr),
        "n_test_starts": len(te),
        "blind14_jump_l1_mean": round(float(np.mean(errs)), 3),
        "train_sec": round(time.time() - t0, 1),
    }


def train_ideac_train26(repo: Path, data: Path, out: Path, frames_cache: Path, dev: torch.device, steps: int = 5000) -> dict[str, Any]:
    with (data / "volumes.csv").open(encoding="utf-8") as fh:
        man = {r["volume_id"]: r for r in csv.DictReader(fh)}
    vids = sorted(man)
    frames_dev, halfs = c_ic.load_all_open_volumes(repo, data, vids, dev, frames_cache, 8)
    tr_vis = [vi for vi, v in enumerate(vids) if man[v]["acquired_date"] not in BLIND_DAYS]
    te_vis = [vi for vi, v in enumerate(vids) if man[v]["acquired_date"] in BLIND_DAYS]
    assert len(tr_vis) == 26 and len(te_vis) == 14

    G = 8
    pair_i = torch.tensor([i for i in range(G) for j in range(G) if i != j], device=dev)
    pair_j = torch.tensor([j for i in range(G) for j in range(G) if i != j], device=dev)
    vols_per_batch = 12

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    enc = c_ic.FrameEncoder().to(dev).to(memory_format=torch.channels_last)
    head = c_ic.PairHead().to(dev)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.08)

    t0 = time.time()
    enc.train()
    head.train()
    for step in range(steps):
        chosen_vis = rng.choice(tr_vis, size=vols_per_batch, replace=False)
        imgs_list, pts_list, sgns = [], [], []
        for vi in chosen_vis:
            h = halfs[int(vi)]
            ext = h + c_ic.MARGIN
            pts = c_ic.sample_volume_group(h, rng)
            top = int(rng.integers(0, 388 - c_ic.CROP + 1))
            left = int(rng.integers(0, 388 - c_ic.CROP + 1))
            k_rot = int(rng.integers(0, 4))
            sgn = 1.0 if (k_rot % 2 == 0) else -1.0
            f = frames_dev[int(vi)]
            grp = torch.stack(
                [f[p[0] + ext, p[1] + ext, p[2] + ext, top : top + c_ic.CROP, left : left + c_ic.CROP] for p in pts],
                dim=0,
            ).unsqueeze(1).float()
            if k_rot > 0:
                grp = torch.rot90(grp, k_rot, dims=(2, 3))
            gain = 1.0 + 0.3 * (float(rng.random()) - 0.5)
            bias = 20.0 * (float(rng.random()) - 0.5)
            grp = grp * gain + bias + 2.0 * torch.randn_like(grp)
            imgs_list.append(grp)
            pts_list.append(pts)
            sgns.append(sgn)
        xb_raw = torch.cat(imgs_list, dim=0)
        stats = c_ic.frame_stats_torch(xb_raw)
        xb = c_ic.standardize_frame_torch(xb_raw).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            embs = enc(xb)
        embs_f = embs.float().view(vols_per_batch, G, c_ic.EMB_DIM)
        stats_f = stats.view(vols_per_batch, G, c_ic.STAT_DIM)
        pts_t = torch.tensor(pts_list, dtype=torch.float32, device=dev)
        sgn_t = torch.tensor(sgns, dtype=torch.float32, device=dev)[:, None, None]
        scale_rot = torch.cat([torch.ones_like(sgn_t), sgn_t, sgn_t], dim=-1)
        pi = pts_t[:, pair_i, :]
        pj = pts_t[:, pair_j, :]
        dp = (pj - pi) * scale_rot
        tgt_mid = (-0.5 * (pi + pj)) * scale_rot
        valid = dp.abs().sum(dim=-1) > 0.5
        z_in = torch.cat(
            [embs_f[:, pair_i, :], embs_f[:, pair_j, :], embs_f[:, pair_j, :] - embs_f[:, pair_i, :],
             stats_f[:, pair_i, :], stats_f[:, pair_j, :], stats_f[:, pair_j, :] - stats_f[:, pair_i, :],
             dp / 5.0],
            dim=-1,
        )
        out_p = head(z_in.reshape(-1, z_in.shape[-1])).view(vols_per_batch, -1, 6)
        mu = out_p[..., :3]
        log_var = out_p[..., 3:].clamp(-3.0, 4.0)
        var = torch.exp(log_var)
        nll = 0.5 * (log_var + (mu - tgt_mid).pow(2) / var) * var.detach().pow(0.5)
        sl1 = F.smooth_l1_loss(mu, tgt_mid, reduction="none", beta=0.5)
        loss = (0.5 * nll + 0.5 * sl1).mean(dim=-1)[valid].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        if (step + 1) in (1000, 2500, steps):
            print(f"  [ideac_t26] step {step+1}/{steps} ({time.time()-t0:.1f}s)", flush=True)

    # Save numpy pair head weights matching eval_gpu_sota.NumpyPairHead
    (out / "emb_cache").mkdir(parents=True, exist_ok=True)
    c_ic.save_head_npz(head, out / "pair_head_train26.npz")

    enc.eval()
    top = left = (388 - c_ic.CROP) // 2
    with torch.no_grad():
        for vi in te_vis:
            vid = vids[vi]
            h = halfs[vi]
            ext = h + c_ic.MARGIN
            f = frames_dev[vi]
            offs = [(z, x, y) for z in range(-ext, ext + 1) for x in range(-ext, ext + 1) for y in range(-ext, ext + 1)]
            N = len(offs)
            embs_all = np.empty((N, 4, c_ic.EMB_DIM), dtype=np.float16)
            stats_all = np.empty((N, c_ic.STAT_DIM), dtype=np.float32)
            for b0 in range(0, N, 128):
                chunk = offs[b0 : b0 + 128]
                raw = torch.stack(
                    [f[z + ext, x + ext, y + ext, top : top + c_ic.CROP, left : left + c_ic.CROP] for (z, x, y) in chunk],
                    dim=0,
                ).unsqueeze(1).float()
                stats_all[b0 : b0 + len(chunk)] = c_ic.frame_stats_torch(raw).cpu().numpy()
                norm0 = c_ic.standardize_frame_torch(raw)
                for k_rot in range(4):
                    x_in = torch.rot90(norm0, k_rot, dims=(2, 3)) if k_rot > 0 else norm0
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                        e_k = enc(x_in.contiguous(memory_format=torch.channels_last))
                    embs_all[b0 : b0 + len(chunk), k_rot, :] = e_k.float().cpu().numpy().astype(np.float16)
            np.savez_compressed(
                out / "emb_cache" / f"{vid}.npz",
                offsets=np.asarray(offs, dtype=np.int8),
                half=np.int8(h),
                emb=embs_all,
                stats=stats_all,
            )
    del frames_dev
    torch.cuda.empty_cache()
    return {"n_train_vols": len(tr_vis), "n_test_vols": len(te_vis), "steps": steps, "train_sec": round(time.time() - t0, 1)}


def _eval_t26_vol_worker(args: tuple[str, dict[str, Any], dict[str, float]]) -> list[list]:
    vid, cfg, frozen = args
    sys.path.insert(0, str(cfg["semfg_root"]))
    sys.path.insert(0, str(cfg["semfg_root"] / "scripts"))
    for p in (str(_THIS_DIR), str(_SPIKE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import eval_gpu_sota as eg
    import eval_larmor_v2 as ev2
    import experiments as ex
    import fastsim as fs
    import jev_system1 as js1
    import larmor_controllers as lc
    import lens_sim_v2 as ls2

    vi = int(vid[4:])
    day = lm2.VOL_DAY[vi]
    man = fs.load_manifest(cfg["data_root"])
    tab = fs.VolumeTable(vid, cfg["frames_v1"], man[vid])
    ls2.install_v2_patches()

    emb_d = np.load(cfg["work_dir"] / "emb_cache" / f"{vid}.npz")
    emb_map = {tuple(int(v) for v in o): i for i, o in enumerate(emb_d["offsets"])}
    perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
    emb_arr = emb_d["emb"][perm].astype(np.float32)
    stat_arr = emb_d["stats"][perm].astype(np.float32)
    head = eg.NumpyPairHead(cfg["work_dir"] / "pair_head_train26.npz")
    pair_cache: dict = {}

    def _encode(tok):
        _, idx = fs._resolve(ls2.unwrap_base_token(tok))
        return emb_arr[idx], stat_arr[idx]

    def _pair_eval(pa, ima, pb, imb):
        _, ia = fs._resolve(ls2.unwrap_base_token(ima))
        _, ib = fs._resolve(ls2.unwrap_base_token(imb))
        if ia <= ib:
            key = (ia, ib, pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        else:
            key = (ib, ia, pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2])
        got = pair_cache.get(key)
        if got is None:
            dp = np.array([[key[2], key[3], key[4]]], dtype=np.float32)
            mu, var = head.predict_pairs_sym8(
                emb_arr[key[0] : key[0] + 1], emb_arr[key[1] : key[1] + 1],
                stat_arr[key[0] : key[0] + 1], stat_arr[key[1] : key[1] + 1], dp,
            )
            got = pair_cache[key] = (mu[0].astype(np.float64), var[0].astype(np.float64))
        return got

    # Load Train-26-only CNN predictions & ONNX
    ex.load_pred_table("cnn_pm2", cfg["work_dir"] / "pred_pm2_t26.csv")

    class _T26CNN(ev2._LagAwareCNN):
        def _live(self, offs):
            if self._ort is None:
                import cnn_jump as cj
                import onnxruntime as ort
                self._cj = cj
                so = ort.SessionOptions()
                so.intra_op_num_threads = 1
                so.inter_op_num_threads = 1
                self._ort = ort.InferenceSession(
                    str(cfg["work_dir"] / "cnn_pm2_train26.onnx"),
                    so, providers=["CPUExecutionProvider"],
                )
            x = self._cj.preprocess([self._render(o) for o in offs])[None]
            out = self._ort.run(None, {"x": x})[0][0]
            return tuple(float(v) for v in np.asarray(out, dtype=np.float64))

    cnn_no_lag = _T26CNN(ex, fs, tab, "train26", str(cfg["data_root"]), False)
    cnn_lag = _T26CNN(ex, fs, tab, "train26", str(cfg["data_root"]), True)

    jev_head = js1.JevSystem1Head.load(cfg["work_dir"] / "jev_system1_train26.json.gz", fold_key="train26")
    starts = tab.lattice_starts()

    specs = (
        ("H0", "H0", 50),
        ("H0", "H0", 25),
        ("H1z", "H1z", 50),
        ("H_DAC_Z30", "H_DAC_Z30", 50),
        ("H1p", "H1p", 50),
        ("H1m", "H1m", 50),
    )
    rows: list[list] = []
    for reg, cond, cap in specs:
        fc = jev_head.caps_data[cap]
        for cname in ("system1_t26", "ba2_system1_t26"):
            sim = ls2.LensSimV2(tab, cap, cond)
            n_ok = n_ws = n_tr = n_la = 0
            s_st = s_l1 = s_rv = s_rz = s_rx = s_ry = s_par = s_ser = s_ind = s_mod = s_hvy = 0
            for st in starts:
                sim.reset(st)
                target_sim = sim if cname == "system1_t26" else lc.BacklashActuatorV2(sim, rho_thresh=frozen["rho_thresh"], drop_min=frozen["drop_min"])
                js1.run_unified_jev_episode(
                    target_sim, jev_head=jev_head, arm_cnn_spec=fc["arm_cnn"], arm_ideac_spec=fc["arm_ideac"], cap=cap,
                    cnn_predict_fn=cnn_lag if sim.lag_on else cnn_no_lag, encode_fn=_encode, pair_head=head,
                    pair_eval_fn=_pair_eval, pair_shift_fn=lambda _a, _b: (0.0, 0.0, False), compute_stop_heads=False,
                )
                if not sim.done:
                    sim.stop()
                oc = sim.outcome
                n_ok += int(oc == "success")
                n_ws += int(oc == "wrong_stop")
                n_tr += int(oc == "truncated")
                n_la += int(oc == "left_area")
                s_st += int(sim.steps)
                ms = ls2.move_stats(sim.moves)
                rv = sum(ms["rev"])
                oc_i = 0 if oc == "success" else (1 if oc == "wrong_stop" else (2 if oc == "truncated" else 3))
                l1 = sum(ms["l1"])
                s_l1 += l1
                s_rv += rv
                s_rz += ms["rev"][0]
                s_rx += ms["rev"][1]
                s_ry += ms["rev"][2]
                par_ms, ser_ms, ind_ms = lm2.su7000_episode_times_ms(sim.moves, sim.steps, vi)
                s_par += par_ms
                s_ser += ser_ms
                s_ind += ind_ms
                s_mod += int(lm2.linear_hit(oc_i, sim.steps, l1, rv, 0.05, 0.50, 50))
                s_hvy += int(lm2.linear_hit(oc_i, sim.steps, l1, rv, 0.10, 1.00, 50))
            rows.append([
                reg, cond, cname, cap, 0.0, vi, day,
                len(starts), n_ok, n_ws, n_tr, n_la,
                s_st, s_l1, s_rv, s_rz, s_rx, s_ry,
                s_par, s_ser, s_ind, s_mod, s_hvy,
            ])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--frames-v1", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "logs")
    ap.add_argument("--tuning-json", type=Path, default=_THIS_DIR / "logs" / "train26_lodo_tuning.json")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if str(args.semfg_root) not in sys.path:
        sys.path.insert(0, str(args.semfg_root))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training strictly Train-26-only System-1 on {dev}...", flush=True)
    t0 = time.time()

    if (args.work_dir / "cnn_pm2_train26.onnx").is_file() and (args.work_dir / "pred_pm2_t26.csv").is_file():
        cnn_meta = {"reused_from_work_dir": True, "n_train_vols": 26, "n_test_vols": 14}
        print(f"[{time.time()-t0:6.1f}s] Reusing existing Train-26 CNN ONNX + pred_pm2_t26.csv", flush=True)
    else:
        cnn_meta = train_cnn_train26(args.semfg_root, args.data_root, args.work_dir, dev)
        print(f"[{time.time()-t0:6.1f}s] CNN Train-26 done: {cnn_meta}", flush=True)

    if (args.work_dir / "pair_head_train26.npz").is_file() and (args.work_dir / "emb_cache" / "vol_31.npz").is_file():
        ic_meta = {"reused_from_work_dir": True, "n_train_vols": 26, "n_test_vols": 14, "steps": 5000}
        print(f"[{time.time()-t0:6.1f}s] Reusing existing Train-26 Idea-C head + emb_cache", flush=True)
    else:
        ic_meta = train_ideac_train26(args.semfg_root, args.data_root, args.work_dir, args.work_dir / "open_frames", dev)
        print(f"[{time.time()-t0:6.1f}s] Idea-C Train-26 done: {ic_meta}", flush=True)

    tune = json.loads(args.tuning_json.read_text(encoding="utf-8"))
    frozen = tune["selected_params"]

    # Build a strictly Train-26-only bundle (0 Blind-14 volumes in CNN or Idea-C).
    # NOTE: stub_hgb is a constant stub router (no trained GBDT router) that always
    # selects the Train-26-only Idea-C pm2 arm, and compute_stop_heads=False (no stop head).
    stub_hgb = {"base": 1.0, "trees": []}
    bundle_t26 = {
        "meta": {"name": "System1Train26Only", "protocol": "strict_train26_only_zero_blind14"},
        "folds": {
            "train26": {
                "50": {
                    "arm_cnn": "restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
                    "arm_ideac": "ideac:rst2j:pm2:g2:c2:me3",
                    "route": {"regime": "standard_pm2", "hgb": stub_hgb, "temp_a": 1.0},
                },
                "25": {
                    "arm_cnn": "restart:cnn_pm2:pm2:2:sens_max_excursion_m50:clip2",
                    "arm_ideac": "ideac:rst4j:pm2:g2:c2:me3",
                    "route": {"regime": "standard_pm2", "hgb": stub_hgb, "temp_a": 1.0},
                },
            }
        },
    }
    with gzip.open(args.work_dir / "jev_system1_train26.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(bundle_t26, fh)

    cfg = {
        "semfg_root": args.semfg_root,
        "data_root": args.data_root,
        "frames_v1": args.frames_v1,
        "work_dir": args.work_dir,
    }
    print(f"[{time.time()-t0:6.1f}s] Evaluating strictly Train-26-only system1_t26 on Blind-14 (14 vols, 10,206 starts)...", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, 14)) as pool:
        rows = [r for sub in pool.map(_eval_t26_vol_worker, [(v, cfg, frozen) for v in BLIND_VIDS]) for r in sub]

    import eval_larmor_v2 as ev2
    _write_gz_csv(args.out_dir / "system1_train26_blind14.csv.gz", ev2.PV_HDR, rows)

    meta = {
        "protocol": "strict_train26_only_zero_blind14",
        "train_volumes": list(TRAIN_VIDS),
        "test_volumes": list(BLIND_VIDS),
        "blind14_in_training": False,
        "cnn": cnn_meta,
        "ideac": ic_meta,
        "total_sec": round(time.time() - t0, 1),
    }
    meta_path = _THIS_DIR / "models" / "system1_t26_meta.json"
    meta_path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[{time.time()-t0:6.1f}s] Wrote system1_train26_blind14.csv.gz ({len(rows)} rows) and {meta_path.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
