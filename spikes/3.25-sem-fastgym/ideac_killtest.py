"""Idea C zero-training kill-test: L2 error decomposition, 2-reading fusion, and C4 symmetry check.

Follows Scout A Section 3C:
1. Exact orthogonal L2 decomposition of held-out LOSO CNN jump error on all 25,346 lattice starts
   into per-volume offset (bias at optimum), per-volume scale error, and residual scatter.
2. Two-reading fusion test (start + landing point, zero training) comparing single-reading jump,
   50/50 average of start + landing implied optima, and known-move scale calibration.
3. Optional empirical verification of C4 (90-degree) stigmator symmetry on real micrographs using
   the existing LOSO ONNX models (which were never trained with 90-degree rotations).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_all_preds(runs_dir: Path, variant: str):
    lat: dict[tuple[str, tuple[int, int, int]], np.ndarray] = {}
    with (runs_dir / f"pred_cnn_{variant}.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lat[(r["volume_id"], (int(r["z"]), int(r["x"]), int(r["y"])))] = np.array(
                [float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"])], dtype=float
            )
    full = dict(lat)
    margin_dir = runs_dir / "cnn_margin"
    if margin_dir.is_dir():
        for f in sorted(margin_dir.glob("vol_*.csv")):
            with f.open(encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["variant"] == variant:
                        full[(r["volume_id"], (int(r["z"]), int(r["x"]), int(r["y"])))] = np.array(
                            [float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"])], dtype=float
                        )
    return lat, full


def decompose_variant(runs_dir: Path, man: dict[str, dict[str, str]], variant: str) -> dict:
    lat, full = load_all_preds(runs_dir, variant)
    by_vol = defaultdict(list)
    for (vid, p), pr in lat.items():
        by_vol[vid].append((p, pr))

    tot_off = np.zeros(3)
    tot_scl = np.zeros(3)
    tot_sct = np.zeros(3)
    tot_sse = np.zeros(3)
    slopes = defaultdict(list)
    vol_shares = []

    for vid in sorted(by_vol):
        pts = by_vol[vid]
        P = np.array([p for p, _ in pts], dtype=float)
        T = -P
        R = np.array([pr for _, pr in pts], dtype=float)
        err = R - T
        sse = np.sum(err ** 2, axis=0)
        off_e = np.zeros(3)
        scl_e = np.zeros(3)
        sct_e = np.zeros(3)
        for ax in range(3):
            t, r = T[:, ax], R[:, ax]
            a = float(np.mean(r))
            b = float(np.dot(t, r) / np.dot(t, t))
            slopes[ax].append(b)
            resid = r - (a + b * t)
            off_e[ax] = len(t) * (a ** 2)
            scl_e[ax] = ((b - 1.0) ** 2) * float(np.dot(t, t))
            sct_e[ax] = float(np.dot(resid, resid))
        assert np.allclose(off_e + scl_e + sct_e, sse, rtol=1e-6)
        tot_off += off_e
        tot_scl += scl_e
        tot_sct += sct_e
        tot_sse += sse
        vol_shares.append((off_e.sum() / sse.sum(), scl_e.sum() / sse.sum(), sct_e.sum() / sse.sum()))

    axes_rep = {}
    for ax, nm in enumerate(("z", "x", "y")):
        s = float(tot_sse[ax])
        sl = slopes[ax]
        axes_rep[nm] = {
            "rmse": round(float(np.sqrt(s / len(lat))), 4),
            "offset_pct": round(100.0 * float(tot_off[ax]) / s, 2),
            "scale_pct": round(100.0 * float(tot_scl[ax]) / s, 2),
            "scatter_pct": round(100.0 * float(tot_sct[ax]) / s, 2),
            "slope_median": round(float(np.median(sl)), 3),
            "slope_p10": round(float(np.percentile(sl, 10)), 3),
            "slope_p90": round(float(np.percentile(sl, 90)), 3),
        }
    s_all = float(tot_sse.sum())
    decomp = {
        "n_starts": len(lat),
        "rmse_total": round(float(np.sqrt(s_all / (3 * len(lat)))), 4),
        "offset_pct": round(100.0 * float(tot_off.sum()) / s_all, 2),
        "scale_pct": round(100.0 * float(tot_scl.sum()) / s_all, 2),
        "scatter_pct": round(100.0 * float(tot_sct.sum()) / s_all, 2),
        "macro_offset_pct": round(100.0 * float(np.mean([v[0] for v in vol_shares])), 2),
        "macro_scale_pct": round(100.0 * float(np.mean([v[1] for v in vol_shares])), 2),
        "macro_scatter_pct": round(100.0 * float(np.mean([v[2] for v in vol_shares])), 2),
        "axes": axes_rep,
    }

    sessions = sorted({man[v]["acquired_date"] for v in by_vol})
    modes = ("r1_only", "r2_only", "avg_r1_r2", "scale_cal_axis", "scale_cal_iso")
    stats = {m: {s: [] for s in sessions} for m in modes}
    oob_landing = 0

    for (vid, p), r1 in lat.items():
        s = man[vid]["acquired_date"]
        p_arr = np.array(p, dtype=float)
        j1 = np.clip(np.round(r1), -6, 6).astype(int)
        p2 = tuple(int(p[ax] + j1[ax]) for ax in range(3))
        opt1 = p_arr + j1
        r2 = full.get((vid, p2))
        if r2 is None:
            oob_landing += 1
            opt2 = opt_avg = opt_sc = opt_iso = opt1
        else:
            p2_arr = np.array(p2, dtype=float)
            opt1_f = p_arr + r1
            opt2_f = p2_arr + r2
            opt2 = p2_arr + np.clip(np.round(r2), -6, 6)
            opt_avg = np.round(0.5 * (opt1_f + opt2_f))
            opt_sc = np.zeros(3)
            for ax in range(3):
                dp = p2_arr[ax] - p_arr[ax]
                if abs(dp) >= 1.0:
                    sl = (r1[ax] - r2[ax]) / dp
                    if 0.4 <= sl <= 2.5:
                        opt_sc[ax] = np.round(p2_arr[ax] + r2[ax] / sl)
                    else:
                        opt_sc[ax] = np.round(0.5 * (opt1_f[ax] + opt2_f[ax]))
                else:
                    opt_sc[ax] = np.round(0.5 * (opt1_f[ax] + opt2_f[ax]))
            dp_v = p2_arr - p_arr
            dr_v = r1 - r2
            if float(np.dot(dp_v, dp_v)) >= 2.0:
                sl_iso = float(np.dot(dp_v, dr_v) / np.dot(dp_v, dp_v))
                opt_iso = np.round(p2_arr + r2 / sl_iso) if 0.4 <= sl_iso <= 2.5 else opt_avg
            else:
                opt_iso = opt_avg
        for m, opt in (
            ("r1_only", opt1),
            ("r2_only", opt2),
            ("avg_r1_r2", opt_avg),
            ("scale_cal_axis", opt_sc),
            ("scale_cal_iso", opt_iso),
        ):
            stats[m][s].append(int(np.sum(np.abs(opt))))

    two_read = {"oob_landing": oob_landing, "modes": {}}
    for m in modes:
        all_e = np.concatenate([stats[m][s] for s in sessions])
        per_sess = {}
        n_pass = 0
        for s in sessions:
            e = np.asarray(stats[m][s], dtype=float)
            m2 = float((e > 2).mean())
            ml1 = float(e.mean())
            if m2 <= 0.50 and ml1 <= 2.8:
                n_pass += 1
            per_sess[s] = {"miss_gt2": round(m2, 4), "mean_l1": round(ml1, 3)}
        two_read["modes"][m] = {
            "all_miss_gt2": round(float((all_e > 2).mean()), 4),
            "all_mean_l1": round(float(all_e.mean()), 3),
            "sessions_passing_50pct_2p8": n_pass,
            "per_session": per_sess,
        }
    return {"decomposition": decomp, "two_reading": two_read}


def check_c4_symmetry(repo: Path, data: Path, runs: Path, man: dict[str, dict[str, str]]) -> dict:
    import onnxruntime as ort

    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cnn_jump import preprocess
    from sem_fastgym import SEMSimulator

    rng = np.random.default_rng(42)
    out = {}
    for vid in ("vol_01", "vol_08", "vol_16", "vol_25"):
        sess = man[vid]["acquired_date"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        onnx = ort.InferenceSession(str(runs / "cnn" / f"cnn_pm2_{sess}.onnx"), so, providers=["CPUExecutionProvider"])
        sim = SEMSimulator(data, volume_ids=[vid], max_steps=50, open_world_margin=2)
        sim.reset(volume_id=vid, start=(0, 0, 0))
        h = int(sim._grid_images.half[0])
        pts = [(z, x, y) for z in range(-h + 2, h - 1) for x in range(-h, h + 1) for y in range(-h, h + 1) if abs(x) + abs(y) >= 2]
        chosen = [pts[int(i)] for i in rng.choice(len(pts), size=min(25, len(pts)), replace=False)]
        p0, p90, p180, p270, pfh = [], [], [], [], []
        for z, x, y in chosen:
            frs = [sim._render_at((z + d, x, y)) for d in (-2, 0, 2)]
            x0 = preprocess(frs)[None]
            p0.append(onnx.run(None, {"x": x0})[0][0])
            p90.append(onnx.run(None, {"x": np.ascontiguousarray(np.rot90(x0, 1, axes=(2, 3)))})[0][0])
            p180.append(onnx.run(None, {"x": np.ascontiguousarray(np.rot90(x0, 2, axes=(2, 3)))})[0][0])
            p270.append(onnx.run(None, {"x": np.ascontiguousarray(np.rot90(x0, 3, axes=(2, 3)))})[0][0])
            pfh.append(onnx.run(None, {"x": np.ascontiguousarray(x0[:, :, :, ::-1])})[0][0])
        p0, p90, p180, p270, pfh = map(np.array, (p0, p90, p180, p270, pfh))
        M90, *_ = np.linalg.lstsq(p0[:, 1:], p90[:, 1:], rcond=None)
        M180, *_ = np.linalg.lstsq(p0[:, 1:], p180[:, 1:], rcond=None)
        M270, *_ = np.linalg.lstsq(p0[:, 1:], p270[:, 1:], rcond=None)
        Mfh, *_ = np.linalg.lstsq(p0[:, 1:], pfh[:, 1:], rcond=None)
        out[vid] = {
            "session": sess,
            "n_points": len(chosen),
            "corr_z_rot90": round(float(np.corrcoef(p0[:, 0], p90[:, 0])[0, 1]), 3),
            "corr_z_rot180": round(float(np.corrcoef(p0[:, 0], p180[:, 0])[0, 1]), 3),
            "mean_abs_p90_vs_flip": [round(float(v), 3) for v in np.mean(np.abs(p90 - p0 * np.array([1, -1, -1])), axis=0)],
            "mean_abs_p90_vs_same": [round(float(v), 3) for v in np.mean(np.abs(p90 - p0), axis=0)],
            "M90": np.round(M90, 2).tolist(),
            "M180": np.round(M180, 2).tolist(),
            "M270": np.round(M270, 2).tolist(),
            "MflipH": np.round(Mfh, 2).tolist(),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Idea C zero-training kill-test")
    ap.add_argument("--repo", type=Path, default=Path("/tmp/mic3-spike-325"))
    ap.add_argument("--data", type=Path, default=Path("/tmp/mic3-spike-325/data/sem_fastgym_v1"))
    ap.add_argument("--runs", type=Path, default=Path("/tmp/mic3-spike-325/runs"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "logs" / "ideac_killtest.json")
    ap.add_argument("--with-c4-check", action="store_true")
    a = ap.parse_args(argv)
    man = {r["volume_id"]: r for r in csv.DictReader((a.data / "volumes.csv").open(encoding="utf-8"))}
    rep = {v: decompose_variant(a.runs, man, v) for v in ("pm2", "p2")}
    if a.with_c4_check:
        rep["c4_symmetry_empirical"] = check_c4_symmetry(a.repo, a.data, a.runs, man)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
