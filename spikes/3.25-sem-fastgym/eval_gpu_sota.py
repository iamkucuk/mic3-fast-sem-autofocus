"""Head-to-head 7-fold LOSO evaluation & stdlib-only replay for GPU SOTA baselines and Idea C.

Subcommands:
- ``eval-deepfocus5``  Evaluate purpose-trained 5-crop DeepFocus (Schubert et al. 2024) on FastSim
                       across all 25,346 starts x caps 50/25/15 and export per-volume CSVs.
- ``eval-ideac``       Evaluate Idea C ("Every Paid Frame Votes" C4-equivariant pair network) on
                       FastSim across all 25,346 starts x caps 50/25/15 and export per-volume CSVs.
- ``report``           Standard-library-only replay from ``logs/`` producing the verbatim 7-fold LOSO
                       head-to-head table across caps 50/25/15 + paired bootstrap 95% CIs (10,000
                       resamples, seed=0) matching ``replay.py:bootstrap_diff``.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import gzip  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
CAPS = (50, 25, 15)
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]
COUNT_COLS = [
    "n", "success", "wrong_stop", "truncated", "left_area",
    "sum_steps", "sum_path_l1", "sum_final_l1", "sum_fail_l1", "within1", "harness_stops",
]
OUTCODE = {"success": 0, "wrong_stop": 1, "truncated": 2, "left_area": 3}


# --------------------------------------------------------------------------- #
# Part 1: 5-Crop DeepFocus FastSim closed-loop evaluator
# --------------------------------------------------------------------------- #

def _df5_counts(rows):
    import numpy as np

    if len(rows) == 0:
        return [0] * len(COUNT_COLS)
    oc = rows[:, 0]
    fail = oc != 0
    return [
        len(rows),
        int((oc == 0).sum()),
        int((oc == 1).sum()),
        int((oc == 2).sum()),
        int((oc == 3).sum()),
        int(rows[:, 1].sum()),
        int(rows[:, 2].sum()),
        int(rows[:, 3].sum()),
        int(rows[fail, 3].sum()),
        int((rows[:, 3] <= 1).sum()),
        int(rows[:, 4].sum()),
    ]


def _run_df5_volume(task):
    vid, repo_root, data_root, cache_dir, pred_csv = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    import numpy as np

    sys.path.insert(0, str(_THIS_DIR))
    sys.path.insert(0, str(Path(repo_root) / "scripts"))
    sys.path.insert(0, repo_root)
    import controller as ctl
    import fastsim as fs
    import sota_baselines as sb
    from sem_fastgym.benchmark import _sample_starts

    man = fs.load_manifest(Path(data_root))
    tab = fs.VolumeTable(vid, Path(cache_dir), man[vid])
    fs.install_patches()

    # Load open-world 5-crop predictions for this volume
    pred_map: dict[tuple[int, int, int], tuple[float, float, float]] = {}
    with Path(pred_csv).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["volume_id"] == vid:
                pred_map[(int(r["z"]), int(r["x"]), int(r["y"]))] = (
                    float(r["pred_dz"]), float(r["pred_dx"]), float(r["pred_dy"])
                )

    def predictor(frames, sim):
        # frames correspond to (p-1z, p+1z); center p is lo + (1, 0, 0)
        t_lo, i_lo = fs._resolve(frames[0])
        lo = t_lo.offsets[i_lo]
        p = (lo[0] + 1, lo[1], lo[2])
        return pred_map.get(p, (0.0, 0.0, 0.0))

    def score_fn(img):
        return ctl.compute_physics_metrics(img).score

    dzs = (-1, 1)
    # 6 pure DeepFocus variants (matching upstream MAX_ITER=3 and unlimited, plain/rtb, unclipped/clip6)
    # plus 2 hybrid ablations (DeepFocus 5-crop -> PhysicsAFAS)
    specs = [
        ("deepfocus5:3:plain:noclip", sb.make_cnn_iter(dzs, predictor, 3, False, score_fn, clip=99)),
        ("deepfocus5:3:rtb:noclip", sb.make_cnn_iter(dzs, predictor, 3, True, score_fn, clip=99)),
        ("deepfocus5:all:plain:noclip", sb.make_cnn_iter(dzs, predictor, None, False, score_fn, clip=99)),
        ("deepfocus5:all:rtb:noclip", sb.make_cnn_iter(dzs, predictor, None, True, score_fn, clip=99)),
        ("deepfocus5:3:rtb:clip6", sb.make_cnn_iter(dzs, predictor, 3, True, score_fn, clip=6)),
        ("deepfocus5:all:rtb:clip6", sb.make_cnn_iter(dzs, predictor, None, True, score_fn, clip=6)),
    ]

    # Hybrid DeepFocus-5 -> PhysicsAFAS ablation
    def _make_df5_hybrid(phys_kw, clip):
        c = ctl.PhysicsAFASController(**phys_kw)

        def _run(sim):
            p = sim.rel_pos
            prior = {p: ctl.compute_physics_metrics(sim.image)}
            frames = []
            for d in dzs:
                pos = (p[0] + d, p[1], p[2])
                img, done, _ = sim.move_to(*pos)
                if done:
                    return
                frames.append(img)
                prior[pos] = ctl.compute_physics_metrics(img)
            pr = predictor(frames, sim)
            j = [int(np.clip(round(float(v)), -clip, clip)) for v in pr]
            if any(j):
                tgt = (p[0] + j[0], p[1] + j[1], p[2] + j[2])
                if tgt not in prior:
                    img, done, _ = sim.move_to(*tgt)
                    if done:
                        return
                    prior[tgt] = ctl.compute_physics_metrics(img)
            c(sim, prior=prior)

        return _run

    specs.append(("jump:deepfocus5:pm1", _make_df5_hybrid({}, 6)))
    specs.append(("jump:deepfocus5:pm1:me3", _make_df5_hybrid({"max_excursion": 3}, 6)))

    starts = tab.lattice_starts()
    seed0_set = set(_sample_starts(starts, 64, np.random.default_rng(0)))
    is_int = np.array([abs(s[0]) <= tab.half[0] - 2 for s in starts], dtype=bool)
    is_s0 = np.array([s in seed0_set for s in starts], dtype=bool)
    masks = {
        ("all", "interior"): is_int,
        ("seed0", "all"): is_s0,
        ("seed0", "interior"): is_s0 & is_int,
    }

    rows_all = []
    rows_strata = []
    for name, fn in specs:
        for cap in CAPS:
            arr = np.empty((len(starts), 5), dtype=np.int16)
            for k, st in enumerate(starts):
                sim = fs.FastSim(tab, cap)
                sim.reset(st)
                fn(sim)
                hstop = 0
                if not sim.done:
                    sim.stop()
                    hstop = 1
                r = sim.result_row()
                arr[k] = (OUTCODE[r["outcome"]], r["steps"], r["path_l1"], r["final_l1"], hstop)
            rows_all.append([name, cap, vid] + _df5_counts(arr))
            for (sub, strat), m in masks.items():
                rows_strata.append([name, cap, vid, sub, strat] + _df5_counts(arr[m]))
    return vid, rows_all, rows_strata


def eval_deepfocus5(repo: Path, data: Path, cache: Path, pred_csv: Path, out_dir: Path, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(v, str(repo), str(data), str(cache), str(pred_csv)) for v in VIDS]
    t0 = time.time()
    all_rows, strata_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid, ra, rs in pool.map(_run_df5_volume, tasks):
            all_rows.extend(ra)
            strata_rows.extend(rs)
            print(f"[{time.time() - t0:6.1f}s] deepfocus5 done {vid}", flush=True)

    buf_a = io.StringIO()
    wa = csv.writer(buf_a, lineterminator="\n")
    wa.writerow(["method", "cap", "volume"] + COUNT_COLS)
    wa.writerows(all_rows)
    with gzip.open(out_dir / "pervolume_deepfocus5.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf_a.getvalue())

    buf_s = io.StringIO()
    ws = csv.writer(buf_s, lineterminator="\n")
    ws.writerow(["method", "cap", "volume", "subset", "stratum"] + COUNT_COLS)
    ws.writerows(strata_rows)
    with gzip.open(out_dir / "pervolume_deepfocus5_strata.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf_s.getvalue())
    print(f"Exported DeepFocus-5 logs to {out_dir} in {time.time() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- #
# Part 2: Idea C ("Every Paid Frame Votes") FastSim closed-loop evaluator
# --------------------------------------------------------------------------- #

class NumpyPairHead:
    """Fast pure-NumPy mirror of ``colab_train_idea_c.PairHead`` for CPU FastSim sweeps."""

    def __init__(self, npz_path: Path) -> None:
        import numpy as np

        d = np.load(npz_path)
        self.w1 = d["fc1.weight"].T.astype(np.float32)
        self.b1 = d["fc1.bias"].astype(np.float32)
        self.ln1_w = d["ln1.weight"].astype(np.float32)
        self.ln1_b = d["ln1.bias"].astype(np.float32)
        self.w2 = d["fc2.weight"].T.astype(np.float32)
        self.b2 = d["fc2.bias"].astype(np.float32)
        self.ln2_w = d["ln2.weight"].astype(np.float32)
        self.ln2_b = d["ln2.bias"].astype(np.float32)
        self.w3 = d["fc3.weight"].T.astype(np.float32)
        self.b3 = d["fc3.bias"].astype(np.float32)

    @staticmethod
    def _gelu(x):
        import numpy as np

        # Exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        from scipy.special import erf

        return 0.5 * x * (1.0 + erf(x * 0.7071067811865475))

    @staticmethod
    def _layernorm(x, w, b, eps: float = 1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
        return ((x - mu) / ((var + eps) ** 0.5)) * w + b

    def forward(self, z):
        h = self._gelu(self._layernorm(z @ self.w1 + self.b1, self.ln1_w, self.ln1_b))
        h = self._gelu(self._layernorm(h @ self.w2 + self.b2, self.ln2_w, self.ln2_b))
        return h @ self.w3 + self.b3

    def predict_pairs_sym8(self, emb_i, emb_j, stat_i, stat_j, dp):
        """8-way exact symmetry average (4 C4 rotations x 2 pair orders).

        emb_i, emb_j: (B, 4, 128) float32
        stat_i, stat_j: (B, 4) float32
        dp: (B, 3) float32 = p_j - p_i
        Returns: (mu_mid[B, 3], var_mid[B, 3])
        """
        import numpy as np

        B = dp.shape[0]
        # Stack all 8 symmetries into one single batched GEMM (8*B, 399)!
        zs = []
        svecs = []
        for k, sgn in enumerate((1.0, -1.0, 1.0, -1.0)):
            sv = np.array([[1.0, sgn, sgn]], dtype=np.float32)
            dp_k = (dp * sv) / 5.0
            ei = emb_i[:, k, :]
            ej = emb_j[:, k, :]
            zs.append(np.concatenate([ei, ej, ej - ei, stat_i, stat_j, stat_j - stat_i, dp_k], axis=1))
            svecs.append(sv)
            zs.append(np.concatenate([ej, ei, ei - ej, stat_j, stat_i, stat_i - stat_j, -dp_k], axis=1))
            svecs.append(sv)
        Z = np.concatenate(zs, axis=0)  # (8*B, 399)
        out = self.forward(Z).reshape(8, B, 6)
        sv_arr = np.stack([s[0] for s in svecs], axis=0)[:, None, :]  # (8, 1, 3)
        mu = (out[:, :, :3] * sv_arr).mean(axis=0)
        var = np.exp(np.clip(out[:, :, 3:], -3.0, 4.0)).mean(axis=0)
        return mu, var


class IdeaCVoter:
    """Online precision-weighted Bayesian voter: every paid frame pairs with all earlier frames."""

    def __init__(self, head: NumpyPairHead, emb_arr, stat_arr, var_floor: float = 0.05) -> None:
        import numpy as np

        self.head = head
        self.emb_arr = emb_arr
        self.stat_arr = stat_arr
        self.var_floor = var_floor
        self.pos_list: list[tuple[int, int, int]] = []
        self.idx_list: list[int] = []
        self.seen: set[tuple[int, int, int]] = set()
        self.prec = np.zeros(3, dtype=np.float64)
        self.info = np.zeros(3, dtype=np.float64)

    def add_frame(self, rel_pos: tuple[int, int, int], cache_idx: int) -> None:
        import numpy as np

        if rel_pos in self.seen:
            return
        self.seen.add(rel_pos)
        if self.pos_list:
            # Vectorized batch over all previously seen frames i < k
            n_prev = len(self.pos_list)
            prev_idx = np.asarray(self.idx_list, dtype=np.int64)
            cur_idx = np.full(n_prev, cache_idx, dtype=np.int64)
            p_prev = np.asarray(self.pos_list, dtype=np.float32)
            p_cur = np.asarray(rel_pos, dtype=np.float32)[None, :]
            dp = p_cur - p_prev  # (n_prev, 3)
            mu_mid, var_mid = self.head.predict_pairs_sym8(
                self.emb_arr[prev_idx],
                self.emb_arr[cur_idx],
                self.stat_arr[prev_idx],
                self.stat_arr[cur_idx],
                dp,
            )
            opt_est = 0.5 * (p_prev + p_cur) + mu_mid  # (n_prev, 3)
            w = 1.0 / (var_mid.astype(np.float64) + self.var_floor)
            self.prec += w.sum(axis=0)
            self.info += (w * opt_est.astype(np.float64)).sum(axis=0)
        self.pos_list.append(rel_pos)
        self.idx_list.append(cache_idx)

    @property
    def estimate(self):
        if float(self.prec.min()) <= 0.0:
            return None
        return self.info / self.prec


def _run_ideac_volume(task):
    vid, repo_root, data_root, cache_dir, ideac_dir = task
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    import numpy as np

    sys.path.insert(0, str(_THIS_DIR))
    sys.path.insert(0, str(Path(repo_root) / "scripts"))
    sys.path.insert(0, repo_root)
    import controller as ctl
    import fastsim as fs
    from sem_fastgym.benchmark import _sample_starts

    man = fs.load_manifest(Path(data_root))
    sess = man[vid]["acquired_date"]
    tab = fs.VolumeTable(vid, Path(cache_dir), man[vid])
    fs.install_patches()

    # Load held-out embeddings + pair head for this session
    emb_d = np.load(Path(ideac_dir) / "emb_cache" / f"{vid}.npz")
    emb_offs = [tuple(int(v) for v in o) for o in emb_d["offsets"]]
    # Align embedding array to tab.offsets order!
    emb_map = {o: i for i, o in enumerate(emb_offs)}
    perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
    emb_arr = emb_d["emb"][perm].astype(np.float32)  # (N, 4, 128)
    stat_arr = emb_d["stats"][perm].astype(np.float32)  # (N, 4)
    head = NumpyPairHead(Path(ideac_dir) / f"pair_head_{sess}.npz")

    class _HoldStopSim:
        """Exact mirror of experiments.py:_HoldStop (zero extra voting overhead during PhysicsAFAS)."""

        def __init__(self, sim, imgs: dict, reserve: int = 0) -> None:
            self._sim = sim
            self._imgs = imgs
            self._reserve = reserve
            self.stop_requested = False

        def __getattr__(self, k):
            return getattr(self._sim, k)

        @property
        def steps_remaining(self):
            return max(0, self._sim.steps_remaining - self._reserve)

        @property
        def done(self):
            return self._sim.done or self.stop_requested

        def move_to(self, rz, rx, ry):
            if self._reserve and self._sim.steps_remaining <= self._reserve:
                return self._sim.image, True, {}
            out = self._sim.move_to(rz, rx, ry)
            if not out[1]:
                self._imgs[self._sim.rel_pos] = out[0]
            return out

        def stop(self):
            self.stop_requested = True

    def _pm2_local_jump(q: tuple[int, int, int], imgs: dict) -> np.ndarray:
        """Precision-weighted 3-pair C4-equivariant Idea C jump from (q-2z, q, q+2z) relative to q."""
        voter = IdeaCVoter(head, emb_arr, stat_arr)
        for d in (-2, 0, 2):
            pos = (q[0] + d, q[1], q[2])
            _, ci = fs._resolve(imgs[pos])
            voter.add_frame(pos, ci)
        return voter.estimate - np.asarray(q, dtype=np.float64)

    def _make_ideac_hybrid(
        init_dzs: tuple[int, ...],
        n_jumps: int,
        j_gate: int,
        clip1: int,
        clip_later: int,
        phys_kw: dict,
        restart_gate: int | None = None,
        clip_restart: int = 6,
        zero_probe_restart: bool = False,
    ):
        c = ctl.PhysicsAFASController(**phys_kw)

        def _acq(sim, imgs: dict, voter: IdeaCVoter, pos: tuple[int, int, int], vote: bool = True):
            if pos in imgs:
                return imgs[pos], False
            img, done, _ = sim.move_to(*pos)
            if not done:
                imgs[pos] = img
                if vote:
                    _, ci = fs._resolve(img)
                    voter.add_frame(pos, ci)
            return img, done

        def _run(sim):
            voter = IdeaCVoter(head, emb_arr, stat_arr)
            p0 = sim.rel_pos
            imgs: dict = {p0: sim.image}
            _, ci0 = fs._resolve(sim.image)
            voter.add_frame(p0, ci0)

            for d in init_dzs:
                if d == 0:
                    continue
                _, done = _acq(sim, imgs, voter, (p0[0] + d, p0[1], p0[2]), vote=True)
                if done:
                    return

            # Jump 1 (bounded by clip1 relative to p0)
            est = voter.estimate
            cur_ref = p0
            if est is not None and sim.steps_remaining >= 1:
                j1 = [int(np.clip(round(float(est[a] - p0[a])), -clip1, clip1)) for a in range(3)]
                if any(j1):
                    tgt1 = (p0[0] + j1[0], p0[1] + j1[1], p0[2] + j1[2])
                    _, done = _acq(sim, imgs, voter, tgt1, vote=True)
                    if done:
                        return
                    cur_ref = tgt1

            # Optional Jump 2..n_jumps: FREE 0-extra-frame 3D posterior update after each landing!
            for _ in range(max(0, n_jumps - 1)):
                if sim.done or sim.steps_remaining < 2:
                    break
                est_k = voter.estimate
                if est_k is None:
                    break
                tgt_k = tuple(
                    int(p0[a] + np.clip(round(float(est_k[a] - p0[a])), -clip_later, clip_later))
                    for a in range(3)
                )
                if sum(abs(tgt_k[a] - cur_ref[a]) for a in range(3)) < j_gate or tgt_k in imgs:
                    break
                _, done = _acq(sim, imgs, voter, tgt_k, vote=True)
                if done:
                    return
                cur_ref = tgt_k

            prior = {q: ctl.compute_physics_metrics(im) for q, im in imgs.items()}
            if restart_gate is None:
                c(sim, prior=prior)
                return

            # Exact make_jump_restart semantics (experiments.py:403-442):
            # Pass 1 with _HoldStopSim, then stop-confidence check + fresh search + s1 >= s2 safeguard!
            proxy = _HoldStopSim(sim, imgs, reserve=0)
            c(proxy, prior=prior)
            if sim.done:
                return
            q1 = sim.rel_pos
            s1 = ctl.compute_physics_metrics(imgs[q1]).score

            if zero_probe_restart:
                # Zero-extra-frame check: pair q1 with all acquired frames so far (anchored at q1)
                if sim.steps_remaining >= 4:
                    _, ci_q1 = fs._resolve(imgs[q1])
                    other_pos = [q for q in imgs if q != q1]
                    if other_pos:
                        # Compute precision-weighted estimate from pairs (q_other, q1)
                        p_prev = np.asarray(other_pos, dtype=np.float32)
                        p_cur = np.asarray(q1, dtype=np.float32)[None, :]
                        prev_ci = np.array([fs._resolve(imgs[q])[1] for q in other_pos], dtype=np.int64)
                        cur_ci = np.full(len(other_pos), ci_q1, dtype=np.int64)
                        mu_m, var_m = head.predict_pairs_sym8(
                            emb_arr[prev_ci], emb_arr[cur_ci], stat_arr[prev_ci], stat_arr[cur_ci], p_cur - p_prev
                        )
                        opt_e = 0.5 * (p_prev + p_cur) + mu_m
                        w = 1.0 / (var_m.astype(np.float64) + 0.05)
                        est_q1 = (w * opt_e.astype(np.float64)).sum(axis=0) / w.sum(axis=0)
                        j = [int(np.clip(round(float(est_q1[a] - q1[a])), -clip_restart, clip_restart)) for a in range(3)]
                        if sum(abs(v) for v in j) >= restart_gate:
                            tgt = (q1[0] + j[0], q1[1] + j[1], q1[2] + j[2])
                            _, done = _acq(sim, imgs, voter, tgt, vote=False)
                            if done:
                                return
                            proxy2 = _HoldStopSim(sim, imgs, reserve=1)
                            sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                            c(proxy2, prior=sub)
                            if sim.done:
                                return
                            q2 = sim.rel_pos
                            s2 = ctl.compute_physics_metrics(imgs[q2]).score
                            if s1 >= s2 and q2 != q1:
                                sim.move_to(*q1)
            else:
                # Fresh local pm2 3-pair second opinion around q1 (exact mirror of experiments.py:410-440)
                need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in (-2, 0, 2)) + 4
                if sim.steps_remaining >= need:
                    restarted = False
                    for d in (-2, 0, 2):
                        _, done = _acq(sim, imgs, voter, (q1[0] + d, q1[1], q1[2]), vote=False)
                        if done:
                            return
                    pred_q1 = _pm2_local_jump(q1, imgs)
                    j = [int(np.clip(round(float(pred_q1[a])), -clip_restart, clip_restart)) for a in range(3)]
                    if sum(abs(v) for v in j) >= restart_gate:
                        tgt = (q1[0] + j[0], q1[1] + j[1], q1[2] + j[2])
                        _, done = _acq(sim, imgs, voter, tgt, vote=False)
                        if done:
                            return
                        proxy2 = _HoldStopSim(sim, imgs, reserve=1)
                        sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                        c(proxy2, prior=sub)
                        if sim.done:
                            return
                        q2 = sim.rel_pos
                        s2 = ctl.compute_physics_metrics(imgs[q2]).score
                        if s1 >= s2 and q2 != q1:
                            sim.move_to(*q1)
                        restarted = True
                    if not restarted and not sim.done and sim.rel_pos != q1:
                        sim.move_to(*q1)
            if not sim.done:
                sim.stop()

        return _run

    def _make_ideac_pure(rtb: bool, clip: int = 6):
        def _run(sim):
            voter = IdeaCVoter(head, emb_arr, stat_arr)
            p0 = sim.rel_pos
            _, ci0 = fs._resolve(sim.image)
            voter.add_frame(p0, ci0)
            best = [p0, ctl.compute_physics_metrics(sim.image).score]
            seen = {p0}

            def go(pos):
                if pos == sim.rel_pos:
                    return False
                img, done, _ = sim.move_to(*pos)
                if not done:
                    _, ci = fs._resolve(img)
                    voter.add_frame(pos, ci)
                    seen.add(pos)
                    sc = ctl.compute_physics_metrics(img).score
                    if sc > best[1]:
                        best[0], best[1] = pos, sc
                return done

            for d in (-2, 2):
                if sim.steps_remaining <= (1 if rtb else 0):
                    break
                if go((p0[0] + d, p0[1], p0[2])):
                    return
            while sim.steps_remaining > (1 if rtb else 0):
                est = voter.estimate
                if est is None:
                    break
                tgt = tuple(int(p0[a] + np.clip(round(float(est[a] - p0[a])), -clip, clip)) for a in range(3))
                if tgt == sim.rel_pos or tgt in seen:
                    break
                if go(tgt):
                    return
            final = best[0] if rtb else sim.rel_pos
            if not sim.done and sim.rel_pos != final and sim.steps_remaining >= 1:
                sim.move_to(*final)
            if not sim.done:
                sim.stop()

        return _run

    specs = [
        # 1-jump (apples-to-apples with cnn_pm2 / cnn_p2, bounded jumps c2/c3/c4/c6)
        ("ideac:1j:pm2:c3:def", _make_ideac_hybrid((-2, 0, 2), 1, 99, 3, 3, {})),
        ("ideac:1j:pm2:c4:def", _make_ideac_hybrid((-2, 0, 2), 1, 99, 4, 4, {})),
        ("ideac:1j:pm2:c6:def", _make_ideac_hybrid((-2, 0, 2), 1, 99, 6, 6, {})),
        # Multi-jump FREE 3D fusion ("Every Paid Frame Votes", converge-then-PhysicsAFAS!)
        ("ideac:2j:p2:g1:c4:def", _make_ideac_hybrid((0, 2), 2, 1, 4, 6, {})),
        ("ideac:3j:p2:g1:c4:def", _make_ideac_hybrid((0, 2), 3, 1, 4, 6, {})),
        ("ideac:4j:p2:g1:c4:def", _make_ideac_hybrid((0, 2), 4, 1, 4, 6, {})),
        ("ideac:5j:p2:g1:c4:def", _make_ideac_hybrid((0, 2), 5, 1, 4, 6, {})),
        ("ideac:6j:p2:g1:c4:def", _make_ideac_hybrid((0, 2), 6, 1, 4, 6, {})),
        ("ideac:4j:p2:g1:c3:def", _make_ideac_hybrid((0, 2), 4, 1, 3, 6, {})),
        ("ideac:5j:p2:g1:c3:def", _make_ideac_hybrid((0, 2), 5, 1, 3, 6, {})),
        ("ideac:2j:pm2:g1:c3:def", _make_ideac_hybrid((-2, 0, 2), 2, 1, 3, 4, {})),
        ("ideac:3j:pm2:g1:c4:def", _make_ideac_hybrid((-2, 0, 2), 3, 1, 4, 6, {})),
        ("ideac:4j:pm2:g1:c4:def", _make_ideac_hybrid((-2, 0, 2), 4, 1, 4, 6, {})),
        ("ideac:5j:pm2:g1:c4:def", _make_ideac_hybrid((-2, 0, 2), 5, 1, 4, 6, {})),
        # Proper make_jump_restart (fresh search + s1>=s2 safeguard + bounded first jump c2/c3)
        ("ideac:rst1j:pm2:g2:c2:me3", _make_ideac_hybrid((-2, 0, 2), 1, 99, 2, 2, {"max_excursion": 3}, restart_gate=2, clip_restart=6)),
        ("ideac:rst2j:pm2:g2:c2:me3", _make_ideac_hybrid((-2, 0, 2), 2, 1, 2, 4, {"max_excursion": 3}, restart_gate=2, clip_restart=6)),
        ("ideac:rst3j:pm2:g2:c2:me3", _make_ideac_hybrid((-2, 0, 2), 3, 1, 2, 4, {"max_excursion": 3}, restart_gate=2, clip_restart=6)),
        ("ideac:rst4j:pm2:g2:c2:me3", _make_ideac_hybrid((-2, 0, 2), 4, 1, 2, 4, {"max_excursion": 3}, restart_gate=2, clip_restart=6)),
        ("ideac:rst3j:pm2:g2:c3:me3", _make_ideac_hybrid((-2, 0, 2), 3, 1, 3, 4, {"max_excursion": 3}, restart_gate=2, clip_restart=6)),
        ("ideac:rst4j:p2:g2:c3:me3", _make_ideac_hybrid((0, 2), 4, 1, 3, 6, {"max_excursion": 3}, restart_gate=2, clip_restart=6)),
        # Zero-extra-probe q1-anchored all-frames restart
        ("ideac:zprst:pm2:g2:c2:me3", _make_ideac_hybrid((-2, 0, 2), 2, 1, 2, 4, {"max_excursion": 3}, restart_gate=2, clip_restart=6, zero_probe_restart=True)),
        # Pure Idea C ablation (no PhysicsAFAS)
        ("ideac:pure:plain", _make_ideac_pure(False)),
        ("ideac:pure:rtb", _make_ideac_pure(True)),
    ]

    starts = tab.lattice_starts()
    seed0_set = set(_sample_starts(starts, 64, np.random.default_rng(0)))
    is_int = np.array([abs(s[0]) <= tab.half[0] - 2 for s in starts], dtype=bool)
    is_s0 = np.array([s in seed0_set for s in starts], dtype=bool)
    masks = {
        ("all", "interior"): is_int,
        ("seed0", "all"): is_s0,
        ("seed0", "interior"): is_s0 & is_int,
    }

    rows_all = []
    rows_strata = []
    for name, fn in specs:
        for cap in CAPS:
            arr = np.empty((len(starts), 5), dtype=np.int16)
            for k, st in enumerate(starts):
                sim = fs.FastSim(tab, cap)
                sim.reset(st)
                fn(sim)
                hstop = 0
                if not sim.done:
                    sim.stop()
                    hstop = 1
                r = sim.result_row()
                arr[k] = (OUTCODE[r["outcome"]], r["steps"], r["path_l1"], r["final_l1"], hstop)
            rows_all.append([name, cap, vid] + _df5_counts(arr))
            for (sub, strat), m in masks.items():
                rows_strata.append([name, cap, vid, sub, strat] + _df5_counts(arr[m]))
    return vid, rows_all, rows_strata


def eval_ideac(repo: Path, data: Path, cache: Path, ideac_dir: Path, out_dir: Path, workers: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = sorted(VIDS, key=lambda v: -(v in ("vol_14", "vol_15")))
    tasks = [(v, str(repo), str(data), str(cache), str(ideac_dir)) for v in vids]
    t0 = time.time()
    all_rows, strata_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for vid, ra, rs in pool.map(_run_ideac_volume, tasks):
            all_rows.extend(ra)
            strata_rows.extend(rs)
            print(f"[{time.time() - t0:6.1f}s] ideac done {vid}", flush=True)

    buf_a = io.StringIO()
    wa = csv.writer(buf_a, lineterminator="\n")
    wa.writerow(["method", "cap", "volume"] + COUNT_COLS)
    wa.writerows(all_rows)
    with gzip.open(out_dir / "pervolume_ideac.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf_a.getvalue())

    buf_s = io.StringIO()
    ws = csv.writer(buf_s, lineterminator="\n")
    ws.writerow(["method", "cap", "volume", "subset", "stratum"] + COUNT_COLS)
    ws.writerows(strata_rows)
    with gzip.open(out_dir / "pervolume_ideac_strata.csv.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
        fh.write(buf_s.getvalue())
    print(f"Exported Idea C logs to {out_dir} in {time.time() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------------- #
# Part 3: Stdlib-only 7-fold LOSO head-to-head report + paired bootstrap CIs
# --------------------------------------------------------------------------- #

def _read_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _bootstrap_diff(a: dict[str, float], b: dict[str, float], vids: list[str], n_boot: int = 10000, seed: int = 0):
    d = [a[v] - b[v] for v in vids]
    mean = sum(d) / len(d)
    k = len(d)
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def run_report(logs_dir: Path) -> None:
    with (logs_dir / "volumes_meta.csv").open(encoding="utf-8") as fh:
        vols = {r["volume_id"]: r for r in csv.DictReader(fh)}
    vids = sorted(vols)
    session = {v: vols[v]["acquired_date"] for v in vids}
    sessions = sorted(set(session.values()))

    agg: dict[tuple[str, int], dict[str, dict[str, int]]] = defaultdict(dict)
    strata: dict[tuple, dict[str, dict[str, int]]] = defaultdict(dict)

    def load_pair(fn_all: str, fn_st: str) -> bool:
        p1, p2 = logs_dir / fn_all, logs_dir / fn_st
        if not p1.is_file():
            return False
        for r in _read_gz(p1):
            agg[(r["method"], int(r["cap"]))][r["volume"]] = {
                k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume")
            }
        if p2.is_file():
            for r in _read_gz(p2):
                strata[(r["method"], int(r["cap"]), r["subset"], r["stratum"])][r["volume"]] = {
                    k: int(v) for k, v in r.items() if k not in ("method", "cap", "volume", "subset", "stratum")
                }
        return True

    load_pair("pervolume_all_configs.csv.gz", "pervolume_strata.csv.gz")
    has_beacon = load_pair("pervolume_beacon.csv.gz", "pervolume_beacon_strata.csv.gz")
    has_df5 = load_pair("pervolume_deepfocus5.csv.gz", "pervolume_deepfocus5_strata.csv.gz")
    has_ideac = load_pair("pervolume_ideac.csv.gz", "pervolume_ideac_strata.csv.gz")

    all_methods = sorted({m for m, _ in agg})
    phys_c = sorted([m for m in all_methods if m.startswith("phys:")], key=lambda m: (m != "phys:default", m))
    cnniter_c = [f"cnniter:{v}:{i}:{w}" for v in ("pm2", "p2") for i in ("3", "all") for w in ("plain", "rtb")]
    ours_c = [
        "jump:cnn_pm2:pm2",
        "jump:cnn_pm2:pm2:sens_max_excursion_m50",
        *(f"restart:cnn_pm2:pm2:{g}" for g in (2, 3, 4, 6)),
        *(f"restart:cnn_pm2:pm2:{g}:sens_max_excursion_m50" for g in (2, 3, 4, 6)),
    ]

    def mapfost_c(s: str, wrap: str) -> list[str]:
        return [f"mapfost:{s}:{k}:{i}:{m}:{wrap}" for k in (1, 2) for i in (3, 5) for m in ("direct", "visit")]

    rows_def = [
        ("RL ONNX + RTB (`rl_rtb`)", lambda s: ["rl_rtb"]),
        ("MAPFoSt plain (LOSO)", lambda s: mapfost_c(s, "plain")),
        ("MAPFoSt + RTB (LOSO)", lambda s: mapfost_c(s, "rtb")),
    ]
    if has_beacon:
        b_plain = sorted(m for m in all_methods if m.startswith("beacon:") and m.endswith(":plain"))
        b_rtb_nv = sorted(m for m in all_methods if m.startswith("beacon:") and m.endswith(":rtb_nv"))
        b_rtb_lm = sorted(m for m in all_methods if m.startswith("beacon:") and m.endswith(":rtb_lm"))
        rows_def.append(("BEACON GP-BO plain (LOSO)", lambda s, c=b_plain: c))
        rows_def.append(("BEACON GP-BO + RTB normvar (LOSO)", lambda s, c=b_rtb_nv: c))
        rows_def.append(("BEACON GP-BO + RTB lmin_ms (LOSO)", lambda s, c=b_rtb_lm: c))
    if has_df5:
        df5_pure = sorted(m for m in all_methods if m.startswith("deepfocus5:"))
        df5_hyb = sorted(m for m in all_methods if m.startswith("jump:deepfocus5:"))
        rows_def.append(("5-Crop DeepFocus `MAX_ITER=3` plain", lambda s: ["deepfocus5:3:plain:noclip"]))
        rows_def.append(("5-Crop DeepFocus best pure (LOSO)", lambda s, c=df5_pure: c))
        rows_def.append(("5-Crop DeepFocus -> PhysicsAFAS (LOSO)", lambda s, c=df5_hyb: c))
    rows_def.append(("Iterated pure CNN best of 8 (LOSO)", lambda s: cnniter_c))
    rows_def.append(("PhysicsAFAS (LOSO)", lambda s: phys_c))
    rows_def.append(("66c8736 Ours (Wave-3, 10 cands LOSO)", lambda s: ours_c))
    if has_ideac:
        ic_pure = sorted(m for m in all_methods if m.startswith("ideac:pure:"))
        ic_hyb = sorted(m for m in all_methods if m.startswith("ideac:") and not m.startswith("ideac:pure:"))
        rows_def.append(("Idea C pure multi-frame voter (LOSO)", lambda s, c=ic_pure: c))
        rows_def.append(("Idea C C4-pair -> PhysicsAFAS (LOSO)", lambda s, c=ic_hyb: c))
        rows_def.append(("Combined Ours + Idea C (LOSO)", lambda s, c=ours_c + ic_hyb: c))

    def choose(cap: int, fn):
        out = {}
        for s in sessions:
            tr = [v for v in vids if session[v] != s]
            cands = fn(s)
            out[s] = max(cands, key=lambda m: (sum(agg[(m, cap)][v]["success"] for v in tr), -cands.index(m)))
        return out

    def evaluate(cap: int, ch: dict[str, str], view=("all", "all")):
        tot = defaultdict(int)
        ve = {}
        for v in vids:
            m = ch[session[v]]
            c = agg[(m, cap)][v] if view == ("all", "all") else strata[(m, cap, *view)][v]
            for k, x in c.items():
                tot[k] += x
            ve[v] = c["success"] / c["n"] if c["n"] else None
        n = tot["n"]
        fails = n - tot["success"]
        vv = [x for x in ve.values() if x is not None]
        sm = {
            "n": n,
            "exact": tot["success"] / n,
            "macro": sum(vv) / len(vv),
            "within1": tot["within1"] / n,
            "steps": tot["sum_steps"] / n,
            "fail_l1": tot["sum_fail_l1"] / fails if fails else 0.0,
            "trunc": tot["truncated"] / n,
            "oob": tot["left_area"] / n,
        }
        return sm, ve

    choices = {(name, cap): choose(cap, fn) for name, fn in rows_def for cap in CAPS}
    views = [
        ("all", "all", "All 25,346 starts"),
        ("seed0", "all", "Seed-0 (2,560 starts)"),
        ("all", "interior", "Interior real-only (13,730 starts)"),
        ("seed0", "interior", "Seed-0 interior (1,393 starts)"),
    ]
    for sub, strat, label in views:
        print(f"\n### Head-to-Head 7-Fold LOSO — {label}\n")
        print("| Method | Cap 50 exact | Cap 25 exact | Cap 15 exact |")
        print("|---|---:|---:|---:|")
        for name, _ in rows_def:
            vals = [evaluate(cap, choices[(name, cap)], (sub, strat))[0]["exact"] for cap in CAPS]
            print(f"| {name} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} |")

    print("\n### Detailed Metrics — All 25,346 starts\n")
    for cap in CAPS:
        print(f"\n#### Cap {cap}\n")
        print("| Method | Exact | Macro | L1<=1 | Steps | Fail L1 | Trunc | OOB |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, _ in rows_def:
            sm, _ = evaluate(cap, choices[(name, cap)])
            print(
                f"| {name} | {sm['exact']:.4f} | {sm['macro']:.4f} | {sm['within1']:.4f} "
                f"| {sm['steps']:.2f} | {sm['fail_l1']:.2f} | {sm['trunc']:.3f} | {sm['oob']:.3f} |"
            )

    # Paired bootstrap 95% CIs (10,000 resamples, seed=0) vs 66c8736 Ours (and Idea C if present)
    ref_names = ["66c8736 Ours (Wave-3, 10 cands LOSO)"]
    if has_ideac:
        ref_names.append("Idea C C4-pair -> PhysicsAFAS (LOSO)")
    for ref in ref_names:
        print(f"\n### Paired Bootstrap 95% CIs (10,000 resamples over 40 vols, seed=0): {ref} minus baseline\n")
        print("| Starts | Cap | Comparison | Mean diff (macro pts) | 95% CI | Better? |")
        print("|---|---:|---|---:|---|---|")
        for view in (("all", "all"), ("all", "interior")):
            for cap in CAPS:
                _, a = evaluate(cap, choices[(ref, cap)], view)
                for name, _ in rows_def:
                    if name == ref:
                        continue
                    _, b = evaluate(cap, choices[(name, cap)], view)
                    vs = [v for v in vids if a[v] is not None and b[v] is not None]
                    mean, lo, hi = _bootstrap_diff(a, b, vs)
                    verdict = "yes" if lo > 0 else ("no (baseline better)" if hi < 0 else "spans 0")
                    print(
                        f"| {view[1]} | {cap} | {ref[:18]} - {name} | {mean * 100:+.2f} "
                        f"| {lo * 100:+.2f} to {hi * 100:+.2f} | {verdict} |"
                    )

    print("\n### LOSO Chosen Configs per Held-Out Session\n")
    print("| Method | Cap | " + " | ".join(sessions) + " |")
    print("|---|---:|" + "|".join(["---"] * len(sessions)) + "|")
    for name, _ in rows_def:
        if any(tag in name for tag in ("BEACON", "DeepFocus", "Idea C", "Combined")):
            for cap in CAPS:
                ch = choices[(name, cap)]
                print(f"| {name} | {cap} | " + " | ".join(ch[s] for s in sessions) + " |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate GPU SOTA baselines and Idea C")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("eval-deepfocus5")
    p1.add_argument("--repo", type=Path, required=True)
    p1.add_argument("--data", type=Path, required=True)
    p1.add_argument("--cache", type=Path, required=True)
    p1.add_argument("--pred-csv", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True)
    p1.add_argument("--workers", type=int, default=24)

    p2 = sub.add_parser("eval-ideac")
    p2.add_argument("--repo", type=Path, required=True)
    p2.add_argument("--data", type=Path, required=True)
    p2.add_argument("--cache", type=Path, required=True)
    p2.add_argument("--ideac-dir", type=Path, required=True)
    p2.add_argument("--out", type=Path, required=True)
    p2.add_argument("--workers", type=int, default=24)

    p3 = sub.add_parser("report")
    p3.add_argument("--logs", type=Path, default=_THIS_DIR / "logs")

    a = ap.parse_args(argv)
    if a.cmd == "eval-deepfocus5":
        eval_deepfocus5(a.repo, a.data, a.cache, a.pred_csv, a.out, a.workers)
    elif a.cmd == "eval-ideac":
        eval_ideac(a.repo, a.data, a.cache, a.ideac_dir, a.out, a.workers)
    elif a.cmd == "report":
        run_report(a.logs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
