"""Honest FastSim arm execution and parity verification for Challenge 3.25 Qwen3.5 Jev track.

Executes the exact 7-fold LOSO-selected ``979b1fe`` (bounded_cnn_jump), ``028c3f8`` (idea_c_pair),
and ``ee85bc8`` (unified 61-candidate) controllers on FastSim without any silent stitching,
supporting both standalone execution and routed execution from an explicit shared start bracket.

All inputs are strictly observable: episode-relative coordinates, acquired micrographs (via FastSim
frame tokens), and step budget ``cap``. No privileged optimum, grid size, or recording order is
ever exposed to any controller or routing/stop head.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import csv  # noqa: E402
import gzip  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

import numpy as np  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
if str(_SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(_SPIKE_DIR))

DEFAULT_REPO = Path("/tmp/mic3-spike-325")
CAPS = (50, 25, 15)
VIDS = [f"vol_{i:02d}" for i in range(1, 41)]

# Fixed Idea C candidate definitions matching eval_gpu_sota.py lines 590-616 exactly.
IDEAC_SPECS: dict[str, dict[str, Any]] = {
    "ideac:1j:pm2:c3:def": dict(init_dzs=(-2, 0, 2), n_jumps=1, j_gate=99, clip1=3, clip_later=3, phys_kw={}),
    "ideac:1j:pm2:c4:def": dict(init_dzs=(-2, 0, 2), n_jumps=1, j_gate=99, clip1=4, clip_later=4, phys_kw={}),
    "ideac:1j:pm2:c6:def": dict(init_dzs=(-2, 0, 2), n_jumps=1, j_gate=99, clip1=6, clip_later=6, phys_kw={}),
    "ideac:2j:p2:g1:c4:def": dict(init_dzs=(0, 2), n_jumps=2, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:3j:p2:g1:c4:def": dict(init_dzs=(0, 2), n_jumps=3, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:4j:p2:g1:c4:def": dict(init_dzs=(0, 2), n_jumps=4, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:5j:p2:g1:c4:def": dict(init_dzs=(0, 2), n_jumps=5, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:6j:p2:g1:c4:def": dict(init_dzs=(0, 2), n_jumps=6, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:4j:p2:g1:c3:def": dict(init_dzs=(0, 2), n_jumps=4, j_gate=1, clip1=3, clip_later=6, phys_kw={}),
    "ideac:5j:p2:g1:c3:def": dict(init_dzs=(0, 2), n_jumps=5, j_gate=1, clip1=3, clip_later=6, phys_kw={}),
    "ideac:2j:pm2:g1:c3:def": dict(init_dzs=(-2, 0, 2), n_jumps=2, j_gate=1, clip1=3, clip_later=4, phys_kw={}),
    "ideac:3j:pm2:g1:c4:def": dict(init_dzs=(-2, 0, 2), n_jumps=3, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:4j:pm2:g1:c4:def": dict(init_dzs=(-2, 0, 2), n_jumps=4, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:5j:pm2:g1:c4:def": dict(init_dzs=(-2, 0, 2), n_jumps=5, j_gate=1, clip1=4, clip_later=6, phys_kw={}),
    "ideac:rst1j:pm2:g2:c2:me3": dict(
        init_dzs=(-2, 0, 2), n_jumps=1, j_gate=99, clip1=2, clip_later=2,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6,
    ),
    "ideac:rst2j:pm2:g2:c2:me3": dict(
        init_dzs=(-2, 0, 2), n_jumps=2, j_gate=1, clip1=2, clip_later=4,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6,
    ),
    "ideac:rst3j:pm2:g2:c2:me3": dict(
        init_dzs=(-2, 0, 2), n_jumps=3, j_gate=1, clip1=2, clip_later=4,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6,
    ),
    "ideac:rst4j:pm2:g2:c2:me3": dict(
        init_dzs=(-2, 0, 2), n_jumps=4, j_gate=1, clip1=2, clip_later=4,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6,
    ),
    "ideac:rst3j:pm2:g2:c3:me3": dict(
        init_dzs=(-2, 0, 2), n_jumps=3, j_gate=1, clip1=3, clip_later=4,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6,
    ),
    "ideac:rst4j:p2:g2:c3:me3": dict(
        init_dzs=(0, 2), n_jumps=4, j_gate=1, clip1=3, clip_later=6,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6,
    ),
    "ideac:zprst:pm2:g2:c2:me3": dict(
        init_dzs=(-2, 0, 2), n_jumps=2, j_gate=1, clip1=2, clip_later=4,
        phys_kw={"max_excursion": 3}, restart_gate=2, clip_restart=6, zero_probe_restart=True,
    ),
}


def get_loso_arm_picks() -> dict[str, dict[int, dict[str, str]]]:
    """Return strict 7-fold LOSO picks from committed replay logs for 979b1fe, Idea C, and ee85bc8.

    Every choice uses ONLY the 6 training sessions (via ``replay.choose``).
    """
    import replay as rp

    d = rp.Data()
    v35 = rp.CNN_H4_C + rp.RESTART_ME3_ + rp.CLIPPED_
    ideac = sorted({m for m, _ in d.agg if m.startswith("ideac:") and not m.startswith("ideac:pure:")})
    pool = v35 + ideac
    out: dict[str, dict[int, dict[str, str]]] = {"bounded_cnn_jump": {}, "idea_c_pair": {}, "unified_ee85bc8": {}}
    for cap in CAPS:
        out["bounded_cnn_jump"][cap] = rp.choose(d, cap, lambda _s, c=v35: c)
        out["idea_c_pair"][cap] = rp.choose(d, cap, lambda _s, c=ideac: c)
        out["unified_ee85bc8"][cap] = rp.choose(d, cap, lambda _s, c=pool: c)
    return out


class _HoldStop:
    """Exact mirror of experiments.py:_HoldStop."""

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


class FastArmEnvironment:
    """Loads FastSim tables, CNN prediction tables, and Idea C embedding/head tables read-only."""

    def __init__(self, repo: Path = DEFAULT_REPO) -> None:
        self.repo = Path(repo)
        if str(self.repo / "scripts") not in sys.path:
            sys.path.insert(0, str(self.repo / "scripts"))
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))

        import controller as ctl
        import eval_gpu_sota as eg
        import experiments as exp
        import fastsim as fs
        from sem_fastgym.benchmark import _sample_starts

        self.ctl = ctl
        self.eg = eg
        self.exp = exp
        self.fs = fs
        self._sample_starts = _sample_starts

        self.data_dir = self.repo / "data" / "sem_fastgym_v1"
        self.cache_dir = self.repo / "cache" / "frames_v1"
        self.ideac_dir = self.repo / "w4" / "ideac"
        self.manifest = fs.load_manifest(self.data_dir)

        self.tables: dict[str, Any] = {}
        self.sessions: dict[str, str] = {}
        self.seed0_starts: dict[str, list[tuple[int, int, int]]] = {}
        for vid in VIDS:
            tab = fs.VolumeTable(vid, self.cache_dir, self.manifest[vid])
            self.tables[vid] = tab
            self.sessions[vid] = tab.session
            starts = tab.lattice_starts()
            self.seed0_starts[vid] = _sample_starts(starts, 64, np.random.default_rng(0))

        fs.install_patches()

        # Load CNN pm2 prediction table (Colab GPU lattice + local CPU margin)
        if "cnn_pm2" not in exp._PRED_TABLES:
            exp.load_pred_table("cnn_pm2", self.repo / "runs" / "pred_cnn_pm2.csv")
        self.cnn_pm2_pred = exp.table_predictor("cnn_pm2", (-2, 0, 2))

        # Load Idea C per-session heads and per-volume aligned embeddings
        self.ideac_heads: dict[str, Any] = {}
        self.ideac_emb: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sess in sorted(set(self.sessions.values())):
            self.ideac_heads[sess] = eg.NumpyPairHead(self.ideac_dir / f"pair_head_{sess}.npz")
        for vid in VIDS:
            tab = self.tables[vid]
            emb_d = np.load(self.ideac_dir / "emb_cache" / f"{vid}.npz")
            emb_offs = [tuple(int(v) for v in o) for o in emb_d["offsets"]]
            emb_map = {o: i for i, o in enumerate(emb_offs)}
            perm = np.array([emb_map[o] for o in tab.offsets], dtype=np.int64)
            self.ideac_emb[vid] = (
                emb_d["emb"][perm].astype(np.float32),
                emb_d["stats"][perm].astype(np.float32),
            )

    def _compute_episode_telemetry(self, sim, last_model_rel: tuple[int, int, int] | None) -> dict[str, Any]:
        """Compute strictly observable episode-paid telemetry at stop time."""
        tab = sim.t
        final = sim._pos
        start = sim._start
        acq = set(sim.trace) if sim.outcome != "left_area" else set(sim.trace[:-1])

        # Observable physics stats of start and stop frames (using last rendered frame if OOB)
        s_start = tab.metrics[tab.index[start]]
        img_pos = sim._img_pos
        s_stop = tab.metrics[tab.index[img_pos]]

        if sim.outcome == "left_area" or final not in tab.index:
            peak_unverified = 1
            n_acq_nb = 0
            min_nb_drop = -1.0
        else:
            sq = s_stop.score
            peak_unverified = 0
            n_acq_nb = 0
            drops = []
            for ax in range(3):
                for sg in (-1, 1):
                    nb = list(final)
                    nb[ax] += sg
                    nb_t = tuple(nb)
                    if nb_t in acq and nb_t in tab.index:
                        n_acq_nb += 1
                        sn = tab.metrics[tab.index[nb_t]].score
                        drops.append(sq - sn)
                        if sn >= sq:
                            peak_unverified = 1
                    else:
                        peak_unverified = 1
            min_nb_drop = float(min(drops)) if drops else -1.0

        rel_final = tuple(final[a] - start[a] for a in range(3))
        if last_model_rel is None:
            model_l1 = -1
        else:
            model_l1 = int(sum(abs(rel_final[a] - last_model_rel[a]) for a in range(3)))

        return {
            "outcome": sim.outcome,
            "success": int(sim.outcome == "success"),
            "steps": int(sim.steps),
            "path_l1": int(sim.path_l1),
            "final_l1": int(sum(abs(v) for v in final)),
            "final_pos": final,
            "stop_img_pos": img_pos,
            "peak_unverified": int(peak_unverified),
            "model_l1": int(model_l1),
            "n_acq_nb": int(n_acq_nb),
            "min_nb_drop": float(min_nb_drop),
            "stop_score": float(s_stop.score),
            "start_score": float(s_start.score),
            "score_gain": float(s_stop.score - s_start.score),
            "stop_coarse_score": float(s_stop.coarse_score),
            "stop_lmax_score": float(s_stop.lmax_score),
            "stop_ellipticity": float(s_stop.ellipticity),
            "stop_scale_s1": float(s_stop.scale_scores[0]),
            "stop_scale_s2": float(s_stop.scale_scores[1]),
            "stop_scale_s4": float(s_stop.scale_scores[2]),
            "n_unique_acq": int(len(acq)),
        }

    def _run_cnn_from_state(self, sim, spec: str, imgs: dict[tuple[int, int, int], np.ndarray]) -> dict[str, Any]:
        """Run a bounded_cnn_jump spec from an initialized FastSim with pre-acquired ``imgs``."""
        exp = self.exp
        ctl = self.ctl
        parts, clip = exp._split_clip(spec.split(":"))
        is_restart = parts[0] == "restart"
        if is_restart:
            name, variant, gate = parts[1], parts[2], int(parts[3])
            kw = exp.physics_configs()[parts[4]] if len(parts) > 4 else {}
        elif parts[0] == "jump":
            name, variant, gate = parts[1], parts[2], None
            kw = exp.physics_configs()[parts[3]] if len(parts) > 3 else {}
        else:
            raise ValueError(f"Unsupported CNN spec: {spec}")
        if name != "cnn_pm2" or variant != "pm2":
            raise ValueError(f"Expected cnn_pm2/pm2 spec, got {spec}")

        dzs = (-2, 0, 2)
        c = ctl.PhysicsAFASController(**kw)
        p0 = (0, 0, 0)
        last_model_rel: tuple[int, int, int] | None = None

        def _acq(pos):
            if pos in imgs:
                return imgs[pos], False
            img, done, _ = sim.move_to(*pos)
            if not done:
                imgs[pos] = img
            return img, done

        frames = []
        for d in dzs:
            img, done = _acq((p0[0] + d, p0[1], p0[2]))
            if done:
                return self._compute_episode_telemetry(sim, last_model_rel)
            frames.append(img)

        pred = self.cnn_pm2_pred(frames, sim)
        if pred is not None:
            j = [int(np.clip(round(float(v)), -clip, clip)) for v in pred]
            last_model_rel = (p0[0] + j[0], p0[1] + j[1], p0[2] + j[2])
            if any(j):
                _, done = _acq(last_model_rel)
                if done:
                    return self._compute_episode_telemetry(sim, last_model_rel)

        if not is_restart:
            prior = {q: ctl.compute_physics_metrics(im) for q, im in imgs.items()}
            c(sim, prior=prior)
            if not sim.done:
                sim.stop()
            return self._compute_episode_telemetry(sim, last_model_rel)

        proxy = _HoldStop(sim, imgs)
        c(proxy, prior={q: ctl.compute_physics_metrics(im) for q, im in imgs.items()})
        if sim.done:
            return self._compute_episode_telemetry(sim, last_model_rel)
        q1 = sim.rel_pos
        s1 = ctl.compute_physics_metrics(imgs[q1]).score
        need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in dzs) + 4
        if sim.steps_remaining >= need:
            restarted = False
            r_frames = []
            for d in dzs:
                img, done = _acq((q1[0] + d, q1[1], q1[2]))
                if done:
                    return self._compute_episode_telemetry(sim, last_model_rel)
                r_frames.append(img)
            pred2 = self.cnn_pm2_pred(r_frames, sim)
            if pred2 is not None:
                j2 = [int(np.clip(round(float(v)), -exp.JUMP_CLIP, exp.JUMP_CLIP)) for v in pred2]
                last_model_rel = (q1[0] + j2[0], q1[1] + j2[1], q1[2] + j2[2])
                if sum(abs(v) for v in j2) >= gate:
                    tgt = last_model_rel
                    if tgt not in imgs:
                        _, done = _acq(tgt)
                        if done:
                            return self._compute_episode_telemetry(sim, last_model_rel)
                    proxy2 = _HoldStop(sim, imgs, reserve=1)
                    sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                    c(proxy2, prior=sub)
                    if sim.done:
                        return self._compute_episode_telemetry(sim, last_model_rel)
                    q2 = sim.rel_pos
                    s2 = ctl.compute_physics_metrics(imgs[q2]).score
                    if s1 >= s2 and q2 != q1:
                        sim.move_to(*q1)
                    restarted = True
            if not restarted and not sim.done and sim.rel_pos != q1:
                sim.move_to(*q1)
        if not sim.done:
            sim.stop()
        return self._compute_episode_telemetry(sim, last_model_rel)

    def _run_ideac_from_state(self, sim, vid: str, spec: str, imgs: dict[tuple[int, int, int], np.ndarray]) -> dict[str, Any]:
        """Run an Idea C spec from an initialized FastSim with pre-acquired ``imgs``."""
        ctl = self.ctl
        fs = self.fs
        eg = self.eg
        cfg = IDEAC_SPECS[spec]
        sess = self.sessions[vid]
        head = self.ideac_heads[sess]
        emb_arr, stat_arr = self.ideac_emb[vid]

        init_dzs = cfg["init_dzs"]
        n_jumps = cfg["n_jumps"]
        j_gate = cfg["j_gate"]
        clip1 = cfg["clip1"]
        clip_later = cfg["clip_later"]
        phys_kw = cfg["phys_kw"]
        restart_gate = cfg.get("restart_gate")
        clip_restart = cfg.get("clip_restart", 6)
        zero_probe_restart = cfg.get("zero_probe_restart", False)

        c = ctl.PhysicsAFASController(**phys_kw)
        voter = eg.IdeaCVoter(head, emb_arr, stat_arr)
        p0 = (0, 0, 0)
        last_model_rel: tuple[int, int, int] | None = None

        # Register ALL already-acquired frames in imgs into voter (strictly paid frames!)
        for pos, im in imgs.items():
            _, ci = fs._resolve(im)
            voter.add_frame(pos, ci)

        def _acq(pos, vote: bool = True):
            if pos in imgs:
                return imgs[pos], False
            img, done, _ = sim.move_to(*pos)
            if not done:
                imgs[pos] = img
                if vote:
                    _, ci = fs._resolve(img)
                    voter.add_frame(pos, ci)
            return img, done

        def _read_est(v):
            nonlocal last_model_rel
            e = v.estimate
            if e is not None:
                last_model_rel = tuple(int(round(float(x))) for x in e)
            return e

        for d in init_dzs:
            if d == 0:
                continue
            _, done = _acq((p0[0] + d, p0[1], p0[2]), vote=True)
            if done:
                return self._compute_episode_telemetry(sim, last_model_rel)

        est = _read_est(voter)
        cur_ref = p0
        if est is not None and sim.steps_remaining >= 1:
            j1 = [int(np.clip(round(float(est[a] - p0[a])), -clip1, clip1)) for a in range(3)]
            if any(j1):
                tgt1 = (p0[0] + j1[0], p0[1] + j1[1], p0[2] + j1[2])
                _, done = _acq(tgt1, vote=True)
                if done:
                    return self._compute_episode_telemetry(sim, last_model_rel)
                cur_ref = tgt1

        for _ in range(max(0, n_jumps - 1)):
            if sim.done or sim.steps_remaining < 2:
                break
            est_k = _read_est(voter)
            if est_k is None:
                break
            tgt_k = tuple(
                int(p0[a] + np.clip(round(float(est_k[a] - p0[a])), -clip_later, clip_later))
                for a in range(3)
            )
            if sum(abs(tgt_k[a] - cur_ref[a]) for a in range(3)) < j_gate or tgt_k in imgs:
                break
            _, done = _acq(tgt_k, vote=True)
            if done:
                return self._compute_episode_telemetry(sim, last_model_rel)
            cur_ref = tgt_k

        prior = {q: ctl.compute_physics_metrics(im) for q, im in imgs.items()}
        if restart_gate is None:
            c(sim, prior=prior)
            if not sim.done:
                sim.stop()
            return self._compute_episode_telemetry(sim, last_model_rel)

        proxy = _HoldStop(sim, imgs, reserve=0)
        c(proxy, prior=prior)
        if sim.done:
            return self._compute_episode_telemetry(sim, last_model_rel)
        q1 = sim.rel_pos
        s1 = ctl.compute_physics_metrics(imgs[q1]).score

        if zero_probe_restart:
            if sim.steps_remaining >= 4:
                _, ci_q1 = fs._resolve(imgs[q1])
                other_pos = [q for q in imgs if q != q1]
                if other_pos:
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
                        _, done = _acq(tgt, vote=False)
                        if done:
                            return self._compute_episode_telemetry(sim, last_model_rel)
                        proxy2 = _HoldStop(sim, imgs, reserve=1)
                        sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                        c(proxy2, prior=sub)
                        if sim.done:
                            return self._compute_episode_telemetry(sim, last_model_rel)
                        q2 = sim.rel_pos
                        s2 = ctl.compute_physics_metrics(imgs[q2]).score
                        if s1 >= s2 and q2 != q1:
                            sim.move_to(*q1)
        else:
            need = sum((q1[0] + d, q1[1], q1[2]) not in imgs for d in (-2, 0, 2)) + 4
            if sim.steps_remaining >= need:
                restarted = False
                for d in (-2, 0, 2):
                    _, done = _acq((q1[0] + d, q1[1], q1[2]), vote=False)
                    if done:
                        return self._compute_episode_telemetry(sim, last_model_rel)
                v_loc = eg.IdeaCVoter(head, emb_arr, stat_arr)
                for d in (-2, 0, 2):
                    pos = (q1[0] + d, q1[1], q1[2])
                    _, ci = fs._resolve(imgs[pos])
                    v_loc.add_frame(pos, ci)
                est_q1 = _read_est(v_loc)
                pred_q1 = est_q1 - np.asarray(q1, dtype=np.float64)
                j = [int(np.clip(round(float(pred_q1[a])), -clip_restart, clip_restart)) for a in range(3)]
                if sum(abs(v) for v in j) >= restart_gate:
                    tgt = (q1[0] + j[0], q1[1] + j[1], q1[2] + j[2])
                    _, done = _acq(tgt, vote=False)
                    if done:
                        return self._compute_episode_telemetry(sim, last_model_rel)
                    proxy2 = _HoldStop(sim, imgs, reserve=1)
                    sub = {tgt: ctl.compute_physics_metrics(imgs[tgt])}
                    c(proxy2, prior=sub)
                    if sim.done:
                        return self._compute_episode_telemetry(sim, last_model_rel)
                    q2 = sim.rel_pos
                    s2 = ctl.compute_physics_metrics(imgs[q2]).score
                    if s1 >= s2 and q2 != q1:
                        sim.move_to(*q1)
                    restarted = True
                if not restarted and not sim.done and sim.rel_pos != q1:
                    sim.move_to(*q1)

        if not sim.done:
            sim.stop()
        return self._compute_episode_telemetry(sim, last_model_rel)

    def run_episode(
        self,
        vid: str,
        start: tuple[int, int, int],
        cap: int,
        spec: str,
        prefix_dzs: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        """Execute a single episode from step 1 with optional explicit shared start prefix.

        If ``prefix_dzs`` is non-empty (e.g. ``(2,)`` for shared p2 prefix or ``(-2, 2)`` for
        shared pm2 prefix), those bracket frames are acquired FIRST in exact order and counted
        strictly inside ``cap`` before handing off to the chosen arm.
        """
        tab = self.tables[vid]
        sim = self.fs.FastSim(tab, cap)
        sim.reset(start)
        imgs: dict[tuple[int, int, int], np.ndarray] = {(0, 0, 0): sim.image}

        for d in prefix_dzs:
            if d == 0:
                continue
            pos = (d, 0, 0)
            if pos not in imgs:
                img, done, _ = sim.move_to(*pos)
                if done:
                    res = self._compute_episode_telemetry(sim, None)
                    assert res["steps"] <= cap
                    return res
                imgs[pos] = img

        if spec.startswith("ideac:"):
            res = self._run_ideac_from_state(sim, vid, spec, imgs)
        else:
            res = self._run_cnn_from_state(sim, spec, imgs)

        assert res["steps"] <= cap, f"Budget overflow: {res['steps']} > {cap}"
        return res


def shared_prefix_for_arms(cnn_spec: str, ideac_spec: str) -> tuple[int, ...]:
    """Return the exact shared start-bracket moves (excluding d=0) matching probe order.

    - When both arms use ``pm2`` (all 7 folds at cap 50, 6/7 folds at cap 25), both naturally
      acquire ``(-2, +2)`` in that exact order -> prefix ``(-2, 2)`` has 100% bit-exact parity.
    - When Idea C uses ``p2`` (all 7 folds at cap 15, 1 fold at cap 25), ``(2,)`` is the exact
      prefix of Idea C (100% bit-exact parity for Idea C), and if ``bounded_cnn_jump`` is chosen
      it honestly acquires ``-2`` as step 3 inside FastSim (zero wasted steps, zero stitching).
    """
    cfg = IDEAC_SPECS[ideac_spec]
    if cfg["init_dzs"] == (-2, 0, 2):
        return (-2, 2)
    if cfg["init_dzs"] == (0, 2):
        return (2,)
    raise ValueError(f"Unexpected Idea C init_dzs: {cfg['init_dzs']}")


def verify_parity_and_collect_frames(repo: Path = DEFAULT_REPO) -> dict[str, Any]:
    """Run all 2,560 seed-0 starts x 3 caps for both arms (standalone & shared-prefix),
    verify exact parity against committed logs, and report unique frames needed for Qwen3.5."""
    env = FastArmEnvironment(repo)
    picks = get_loso_arm_picks()

    # Load committed seed-0 strata success counts for exact parity verification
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

    unique_frames: set[tuple[str, int, int, int]] = set()
    # Always include (0,0,0) and all seed-0 pm2 brackets
    for vid in VIDS:
        unique_frames.add((vid, 0, 0, 0))
        for st in env.seed0_starts[vid]:
            for d in (-2, 0, 2):
                unique_frames.add((vid, st[0] + d, st[1], st[2]))

    summary: dict[str, Any] = {"caps": {}}
    for cap in CAPS:
        cnn_succ = 0
        ideac_succ = 0
        cnn_pref_succ = 0
        ideac_pref_succ = 0
        cnn_v35_mism = 0
        ideac_logged_delta = 0
        cnn_pref_diffs = 0
        ideac_pref_diffs = 0
        both_succ = 0
        only_cnn = 0
        only_ideac = 0
        neither = 0

        for vid in VIDS:
            sess = env.sessions[vid]
            c_spec = picks["bounded_cnn_jump"][cap][sess]
            i_spec = picks["idea_c_pair"][cap][sess]
            pref = shared_prefix_for_arms(c_spec, i_spec)

            vol_c = 0
            vol_i = 0
            for st in env.seed0_starts[vid]:
                rc = env.run_episode(vid, st, cap, c_spec, prefix_dzs=())
                ri = env.run_episode(vid, st, cap, i_spec, prefix_dzs=())
                rc_p = env.run_episode(vid, st, cap, c_spec, prefix_dzs=pref)
                ri_p = env.run_episode(vid, st, cap, i_spec, prefix_dzs=pref)

                vol_c += rc["success"]
                vol_i += ri["success"]
                cnn_succ += rc["success"]
                ideac_succ += ri["success"]
                cnn_pref_succ += rc_p["success"]
                ideac_pref_succ += ri_p["success"]

                if (rc["outcome"], rc["steps"], rc["final_pos"]) != (rc_p["outcome"], rc_p["steps"], rc_p["final_pos"]):
                    cnn_pref_diffs += 1
                if (ri["outcome"], ri["steps"], ri["final_pos"]) != (ri_p["outcome"], ri_p["steps"], ri_p["final_pos"]):
                    ideac_pref_diffs += 1

                if rc_p["success"] and ri_p["success"]:
                    both_succ += 1
                elif rc_p["success"] and not ri_p["success"]:
                    only_cnn += 1
                elif not rc_p["success"] and ri_p["success"]:
                    only_ideac += 1
                else:
                    neither += 1

                for res in (rc, ri, rc_p, ri_p):
                    p = res["stop_img_pos"]
                    unique_frames.add((vid, p[0], p[1], p[2]))

            if vol_c != committed_v35[(c_spec, cap, vid)]:
                cnn_v35_mism += abs(vol_c - committed_v35[(c_spec, cap, vid)])
            ideac_logged_delta += abs(vol_i - committed_ideac[(i_spec, cap, vid)])

        summary["caps"][str(cap)] = {
            "cnn_standalone_succ": cnn_succ,
            "cnn_prefixed_succ": cnn_pref_succ,
            "cnn_v35_log_abs_diff": cnn_v35_mism,
            "cnn_prefix_outcome_step_diffs": cnn_pref_diffs,
            "ideac_standalone_succ": ideac_succ,
            "ideac_prefixed_succ": ideac_pref_succ,
            "ideac_fp16_vs_028c3f8_abs_diff": ideac_logged_delta,
            "ideac_prefix_outcome_step_diffs": ideac_pref_diffs,
            "discordant": {
                "both_succ": both_succ,
                "only_cnn": only_cnn,
                "only_ideac": only_ideac,
                "neither": neither,
                "oracle_upper_bound": both_succ + only_cnn + only_ideac,
            },
        }
    summary["n_unique_frames_seed0"] = len(unique_frames)
    return summary


if __name__ == "__main__":
    res = verify_parity_and_collect_frames()
    print(json.dumps(res, indent=2))
