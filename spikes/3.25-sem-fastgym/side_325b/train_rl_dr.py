#!/usr/bin/env python3
"""Train 5-fold LODO Lag-Domain-Randomized Organizer PPO (RL-DR) strictly on Train-26.

Uses the exact upstream ``plain47_64_64_32`` architecture ([64, 64, 32] tanh MLP),
exact 47-D ``ObservationBuilder`` feature layout, exact upstream ``OracleRewardConfig``
(on actual physical lens state), and exports verified ONNX bundles (``policy.onnx`` +
``deploy_meta.json`` with explicit ``train_volumes`` list and ``blind14_touched=false``).

Strictly design-data only: NEVER loads or touches any Blind-14 volume (vol_18..vol_31).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_V2_DIR = _SPIKE_DIR / "larmor_hysteresis_v2"
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fastsim as fs  # noqa: E402
import lens_sim_v2 as ls2  # noqa: E402
import sim_fair as sf  # noqa: E402

# Upstream action table (13 actions, exact match to deploy_meta.json)
MOVES_LIST: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),    # 0: STOP
    (-2, 0, 0),   # 1: FOCUS_NEG_COARSE
    (-1, 0, 0),   # 2: FOCUS_NEG_FINE
    (1, 0, 0),    # 3: FOCUS_POS_FINE
    (2, 0, 0),    # 4: FOCUS_POS_COARSE
    (0, -2, 0),   # 5: STIGX_NEG_COARSE
    (0, -1, 0),   # 6: STIGX_NEG_FINE
    (0, 1, 0),    # 7: STIGX_POS_FINE
    (0, 2, 0),    # 8: STIGX_POS_COARSE
    (0, 0, -2),   # 9: STIGY_NEG_COARSE
    (0, 0, -1),   # 10: STIGY_NEG_FINE
    (0, 0, 1),    # 11: STIGY_POS_FINE
    (0, 0, 2),    # 12: STIGY_POS_COARSE
)

DIRS_6: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0), (1, 0, 0),
    (0, -1, 0), (0, 1, 0),
    (0, 0, -1), (0, 0, 1),
)


class _FastVolData:
    """Compact array-backed volume table for fast lag-DR PPO rollouts."""

    def __init__(self, vid: str, frames_v1: Path, meta_row: dict[str, Any]) -> None:
        sf.assert_design_only(vid)
        tab = fs.VolumeTable(vid, frames_v1, meta_row)
        self.vid = vid
        self.half = tab.half
        self.dac_steps = tab.dac_steps
        self.starts = tab.lattice_starts()
        self.margin = fs.MARGIN
        # Dense 3D lookup grid for O(1) RL feature access
        hz, hx, hy = self.half[0] + self.margin, self.half[1] + self.margin, self.half[2] + self.margin
        self.off = (hz, hx, hy)
        self.shape = (2 * hz + 1, 2 * hx + 1, 2 * hy + 1)
        rl_grid = np.zeros(self.shape + (2,), dtype=np.float64)
        for idx, (z, x, y) in enumerate(tab.offsets):
            rl_grid[z + hz, x + hx, y + hy] = tab.rl[idx]
        self.log_rl = np.log(np.maximum(rl_grid, 1e-12)).astype(np.float64)

    def inside_open(self, o: tuple[int, int, int]) -> bool:
        return (
            abs(o[0]) <= self.half[0] + self.margin
            and abs(o[1]) <= self.half[1] + self.margin
            and abs(o[2]) <= self.half[2] + self.margin
        )

    def inside_dac_rail(self, o: tuple[int, int, int]) -> bool:
        z_dac = 30000.0 + float(o[0]) * float(self.dac_steps[0])
        x_dac = float(o[1]) * float(self.dac_steps[1])
        y_dac = float(o[2]) * float(self.dac_steps[2])
        return (
            (sf.FOCUS_MIN_DAC <= z_dac <= sf.FOCUS_MAX_DAC)
            and (-sf.STIG_MAX_DAC <= x_dac <= sf.STIG_MAX_DAC)
            and (-sf.STIG_MAX_DAC <= y_dac <= sf.STIG_MAX_DAC)
        )

    def log_feat(self, o: tuple[int, int, int]) -> np.ndarray:
        return self.log_rl[o[0] + self.off[0], o[1] + self.off[1], o[2] + self.off[2]]


class _LagDREnv:
    """Single-episode SEM-FASTGym lag-domain-randomized PPO environment (exact 47-D obs + upstream reward)."""

    def __init__(
        self,
        vols: list[_FastVolData],
        mean: np.ndarray,
        std: np.ndarray,
        aug_contrast_sd: np.ndarray,
        aug_noise_sd: np.ndarray,
        rng: random.Random,
        np_rng: np.random.Generator,
        max_steps: int = 50,
    ) -> None:
        self.vols = vols
        self.mean = mean.astype(np.float64)
        self.std = (std + 1e-8).astype(np.float64)
        self.aug_contrast_sd = aug_contrast_sd.astype(np.float64)
        self.aug_noise_sd = aug_noise_sd.astype(np.float64)
        self.rng = rng
        self.np_rng = np_rng
        self.max_steps = int(max_steps)

        # Episode state
        self.vol: _FastVolData = vols[0]
        self.start = (0, 0, 0)
        self.pos = (0, 0, 0)
        self.act = (0, 0, 0)
        self.act_f = [0.0, 0.0, 0.0]
        self.steps = 1
        self.d_scale = 1.0
        self.entered_center = False
        self.kind = "backlash"
        self.w = (0, 0, 0)
        self.sigma = 1
        self.alpha = 1.0
        self.eddy_axes: tuple[int, ...] = ()
        self.rate_z = 0.0
        # Spatial augmentation per episode (contrast scale + shift in log space, matching upstream)
        self.ep_scale = np.ones(2, dtype=np.float64)
        self.ep_shift = np.zeros(2, dtype=np.float64)
        # ObservationBuilder state (exact match to afas_rl_v2.ObservationBuilder)
        self._u = (0, 0, 0)
        self._seen: dict[tuple[int, int, int], np.ndarray] = {}
        self._past: list[tuple[tuple[int, int, int], np.ndarray]] = []
        self._obs_buf = np.zeros(47, dtype=np.float32)

    def _sample_regime(self) -> None:
        p = self.rng.random()
        if p < 0.25:
            self.kind = "backlash"
            self.w = (0, 0, 0)
            self.sigma = 1
        elif p < 0.50:
            self.kind = "backlash"
            wz = self.rng.choice((1, 2))
            self.w = (wz, 0, 0)
            self.sigma = self.rng.choice((-1, 1))
        elif p < 0.70:
            self.kind = "backlash"
            w0 = self.rng.choice((1, 2))
            self.w = (w0, w0, w0)
            self.sigma = self.rng.choice((-1, 1))
        elif p < 0.85:
            self.kind = "eddy"
            self.w = (0, 0, 0)
            self.alpha = self.rng.choice((0.40, 0.55, 0.75))
            self.eddy_axes = (0, 1, 2) if self.rng.random() < 0.5 else (0,)
        else:
            self.kind = "drift"
            self.w = (0, 0, 0)
            self.rate_z = self.rng.choice((0.02, 0.04))

    def _get_log_f(self, act_pos: tuple[int, int, int]) -> np.ndarray:
        lf = self.vol.log_feat(act_pos)
        # Log-space contrast scaling + small Gaussian measurement noise (matches upstream spatial_aug)
        aug = self.ep_shift + self.ep_scale * (lf - self.mean) + self.mean
        if self.aug_noise_sd[0] > 0.0:
            aug = aug + self.np_rng.normal(0.0, self.aug_noise_sd)
        return aug

    def _build_obs(self, log_f: np.ndarray, du: tuple[int, int, int] | None) -> np.ndarray:
        """Exact mirror of upstream afas_rl_v2.ObservationBuilder.build (plain47)."""
        if du is not None:
            self._u = (self._u[0] + du[0], self._u[1] + du[1], self._u[2] + du[2])
        u = self._u
        out = self._obs_buf
        out.fill(0.0)
        # Current z-scored (indices 0..1)
        out[0] = (log_f[0] - self.mean[0]) / self.std[0]
        out[1] = (log_f[1] - self.mean[1]) / self.std[1]
        # Ratio vs start frame (indices 2..3)
        if self._past:
            p0 = self._past[0][1]
            out[2] = log_f[0] - p0[0]
            out[3] = log_f[1] - p0[1]
        # 6 visited neighbors (indices 4..21, stride 3: [flag, rel0, rel1])
        for k, d in enumerate(DIRS_6):
            nb = self._seen.get((u[0] + d[0], u[1] + d[1], u[2] + d[2]))
            if nb is not None:
                off = 4 + k * 3
                out[off] = 1.0
                out[off + 1] = nb[0] - log_f[0]
                out[off + 2] = nb[1] - log_f[1]
        # Recent 5 history slots (indices 22..46, stride 5: [rel0, rel1, dz, dx, dy])
        recent = self._past[-5:]
        for i, (spot, values) in enumerate(reversed(recent)):
            off = 22 + i * 5
            out[off] = values[0] - log_f[0]
            out[off + 1] = values[1] - log_f[1]
            out[off + 2] = float(spot[0] - u[0])
            out[off + 3] = float(spot[1] - u[1])
            out[off + 4] = float(spot[2] - u[2])
        self._seen[u] = log_f.copy()
        self._past.append((u, log_f.copy()))
        return out.copy()

    def reset(self) -> np.ndarray:
        self.vol = self.rng.choice(self.vols)
        self.start = self.rng.choice(self.vol.starts)
        self.pos = self.start
        self.act = self.start
        self.act_f = [float(self.start[0]), float(self.start[1]), float(self.start[2])]
        self.steps = 1
        d0 = abs(self.start[0]) + abs(self.start[1]) + abs(self.start[2])
        self.d_scale = 15.0 / float(max(1, d0))
        self.entered_center = (d0 == 0)
        self._sample_regime()
        # Mild log-contrast augmentation
        self.ep_scale = np.clip(1.0 + self.np_rng.normal(0.0, 0.20 * self.aug_contrast_sd), 0.7, 1.3)
        self.ep_shift = self.np_rng.normal(0.0, 0.35 * self.aug_contrast_sd)
        self._u = (0, 0, 0)
        self._seen.clear()
        self._past.clear()
        return self._build_obs(self._get_log_f(self.act), None)

    def _clip_backlash(self, a_k: int, cmd_k: int, w_k: int) -> int:
        if self.sigma > 0:
            return min(max(a_k, cmd_k), cmd_k + w_k)
        return min(max(a_k, cmd_k - w_k), cmd_k)

    def _update_actual(self, cmd: tuple[int, int, int], du: tuple[int, int, int]) -> tuple[int, int, int]:
        if self.kind == "backlash":
            if not any(self.w):
                return cmd
            a = list(self.act)
            for k in range(3):
                if du[k] != 0:
                    a[k] = self._clip_backlash(a[k], cmd[k], self.w[k])
            return (a[0], a[1], a[2])
        if self.kind == "eddy":
            out = list(cmd)
            for k in range(3):
                if k in self.eddy_axes:
                    self.act_f[k] = self.act_f[k] + self.alpha * (float(cmd[k]) - self.act_f[k])
                    out[k] = ls2.round_half_away(self.act_f[k])
                else:
                    self.act_f[k] = float(cmd[k])
                    out[k] = cmd[k]
            return (out[0], out[1], out[2])
        # drift
        t = self.steps - 1
        dz_drift = ls2.round_half_away(self.rate_z * t)
        return (cmd[0] - dz_drift, cmd[1], cmd[2])

    def step(self, action: int) -> tuple[np.ndarray, float, bool, int]:
        prev_d = abs(self.act[0]) + abs(self.act[1]) + abs(self.act[2])
        if action == 0:
            if prev_d == 0:
                return self.reset(), 10.0, True, 1
            rew = -(8.0 + 0.5 * float(prev_d))
            return self.reset(), rew, True, 0

        if self.steps >= self.max_steps:
            return self.reset(), -8.0, True, 0

        du = MOVES_LIST[action]
        tgt = (self.pos[0] + du[0], self.pos[1] + du[1], self.pos[2] + du[2])
        self.steps += 1
        act = self._update_actual(tgt, du)
        self.pos = tgt
        self.act = act

        if (not self.vol.inside_dac_rail(tgt)) or (not self.vol.inside_open(act)):
            return self.reset(), -8.0, True, 0

        next_d = abs(act[0]) + abs(act[1]) + abs(act[2])
        rew = float(prev_d - next_d) * self.d_scale - 0.05
        if next_d == 0 and not self.entered_center:
            rew += 2.0
            self.entered_center = True

        obs = self._build_obs(self._get_log_f(act), du)
        return obs, rew, False, 0


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCriticPPO(nn.Module):
    """Exact upstream plain47_64_64_32 tanh MLP actor-critic."""

    def __init__(self, obs_dim: int = 47, n_actions: int = 13) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, 64), math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 64), math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 32), math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(32, n_actions), 0.01),
        )
        self.critic = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, 64), math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 64), math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(64, 32), math.sqrt(2.0)),
            nn.Tanh(),
            _ortho_init(nn.Linear(32, 1), 1.0),
        )

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        logits = self.actor(x)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(x).squeeze(-1)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)


def _verify_obs_parity(semfg_root: Path, fold_meta: dict[str, Any], vol: _FastVolData) -> None:
    """Assert _LagDREnv._build_obs matches upstream afas_rl_v2.ObservationBuilder to < 1e-5."""
    sys.path.insert(0, str(semfg_root / "scripts"))
    import afas_rl_v2

    builder = afas_rl_v2.ObservationBuilder(fold_meta)
    mean = np.asarray(fold_meta["normalizer"]["mean"], dtype=np.float64)
    std = np.asarray(fold_meta["normalizer"]["std"], dtype=np.float64)
    env = _LagDREnv([vol], mean, std, np.zeros(2), np.zeros(2), random.Random(0), np.random.default_rng(0))
    env.vol = vol
    env.ep_scale = np.ones(2)
    env.ep_shift = np.zeros(2)
    env.start = (0, 0, 0)
    env.pos = (0, 0, 0)
    env.act = (0, 0, 0)
    env._u = (0, 0, 0)
    env._seen.clear()
    env._past.clear()

    rng = random.Random(42)
    pos = (0, 0, 0)
    max_diff = 0.0
    o_env = env._build_obs(vol.log_feat(pos), None)
    o_up = builder.build(np.exp(vol.log_feat(pos)), last_action=None)
    max_diff = max(max_diff, float(np.max(np.abs(o_env - o_up))))
    for _ in range(30):
        a = rng.randint(1, 12)
        du = MOVES_LIST[a]
        nxt = (pos[0] + du[0], pos[1] + du[1], pos[2] + du[2])
        if not vol.inside_open(nxt):
            continue
        pos = nxt
        o_env = env._build_obs(vol.log_feat(pos), du)
        o_up = builder.build(np.exp(vol.log_feat(pos)), last_action=a)
        max_diff = max(max_diff, float(np.max(np.abs(o_env - o_up))))
    assert max_diff < 1e-5, f"ObservationBuilder parity failed: max_diff={max_diff}"
    print(f"[ok] ObservationBuilder 47-D parity verified: max_diff={max_diff:.2e}", flush=True)


def _compute_fold_normalizer(vols: list[_FastVolData]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact log-feature mean/std and contrast/noise scales strictly on fold train vols."""
    all_log = []
    vol_stds = []
    for v in vols:
        pts = np.stack([v.log_feat(s) for s in v.starts], axis=0)
        all_log.append(pts)
        vol_stds.append(pts.std(axis=0))
    cat = np.concatenate(all_log, axis=0)
    mean = cat.mean(axis=0)
    std = cat.std(axis=0)
    contrast_sd = np.std(vol_stds, axis=0) + 0.10
    noise_sd = np.array([0.025, 0.025], dtype=np.float64)
    return mean, std, contrast_sd, noise_sd


def train_one_fold(
    fold: dict[str, Any],
    *,
    semfg_root: Path,
    data_root: Path,
    frames_v1: Path,
    ref_meta_dir: Path,
    out_dir: Path,
    total_timesteps: int,
    seed: int,
    device_str: str,
    n_envs: int = 32,
    n_steps: int = 128,
) -> dict[str, Any]:
    held_day = str(fold["held_day"])
    train_vols_ids = list(fold["train_volumes"])
    for vid in train_vols_ids:
        sf.assert_design_only(vid)
    if set(train_vols_ids) & sf.BLIND14_FORBIDDEN:
        raise RuntimeError("Blind-14 leak detected in RL-DR fold training list!")

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device_str == "cuda":
        torch.cuda.manual_seed_all(seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    man = fs.load_manifest(data_root)
    vols = [_FastVolData(vid, frames_v1, man[vid]) for vid in train_vols_ids]
    mean, std, contrast_sd, noise_sd = _compute_fold_normalizer(vols)

    # Load template deploy_meta.json from existing lodo_<day> bundle for schema parity
    tpl_path = ref_meta_dir / f"lodo_{held_day}" / "deploy_meta.json"
    meta = json.loads(tpl_path.read_text(encoding="utf-8"))
    meta["model_id"] = f"plain47_64_64_32_rl_dr_lodo_{held_day}"
    meta["normalizer"] = {"mean": mean.tolist(), "std": std.tolist(), "eps": 1e-8}
    meta["spatial_aug_trained_with"] = {
        "contrast_sd": contrast_sd.tolist(),
        "noise_sd": noise_sd.tolist(),
    }
    meta["train_volumes"] = train_vols_ids
    meta["held_out_day"] = held_day
    meta["blind14_touched"] = False
    meta["lag_dr_distribution"] = {
        "H0": 0.25,
        "backlash_z_w1_w2_pm": 0.25,
        "backlash_3ax_w1_w2_pm": 0.20,
        "eddy_alpha_040_055_075": 0.15,
        "drift_z_002_004": 0.15,
    }
    meta["total_timesteps"] = int(total_timesteps)
    meta["seed"] = int(seed)

    _verify_obs_parity(semfg_root, meta, vols[0])

    envs = [
        _LagDREnv(
            vols, mean, std, contrast_sd, noise_sd,
            random.Random(seed * 1000 + i),
            np.random.default_rng(seed * 1000 + i),
        )
        for i in range(n_envs)
    ]

    model = ActorCriticPPO(47, 13).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    batch_size = n_envs * n_steps
    minibatch_size = 256
    n_epochs = 10
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    max_grad_norm = 0.5
    n_updates = max(1, total_timesteps // batch_size)

    obs_buf = np.zeros((n_steps, n_envs, 47), dtype=np.float32)
    act_buf = np.zeros((n_steps, n_envs), dtype=np.int64)
    logp_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    rew_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    done_buf = np.zeros((n_steps, n_envs), dtype=np.float32)
    val_buf = np.zeros((n_steps, n_envs), dtype=np.float32)

    cur_obs = np.stack([e.reset() for e in envs], axis=0)
    cur_done = np.zeros(n_envs, dtype=np.float32)
    ep_wins: list[int] = []

    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / float(n_updates)
        optimizer.param_groups[0]["lr"] = 3e-4 * (0.1 + 0.9 * frac)

        for t in range(n_steps):
            obs_buf[t] = cur_obs
            done_buf[t] = cur_done
            with torch.no_grad():
                x_t = torch.from_numpy(cur_obs).to(device)
                a_t, lp_t, _, v_t = model.get_action_and_value(x_t)
            a_np = a_t.cpu().numpy()
            act_buf[t] = a_np
            logp_buf[t] = lp_t.cpu().numpy()
            val_buf[t] = v_t.cpu().numpy()

            next_obs_list = []
            for i, env in enumerate(envs):
                nobs, rew, done, ok = env.step(int(a_np[i]))
                next_obs_list.append(nobs)
                rew_buf[t, i] = rew
                cur_done[i] = 1.0 if done else 0.0
                if done:
                    ep_wins.append(ok)
            cur_obs = np.stack(next_obs_list, axis=0)

        with torch.no_grad():
            next_val = model.get_value(torch.from_numpy(cur_obs).to(device)).cpu().numpy()

        adv_buf = np.zeros_like(rew_buf)
        last_gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(n_steps)):
            if t == n_steps - 1:
                next_nonterm = 1.0 - cur_done
                next_v = next_val
            else:
                next_nonterm = 1.0 - done_buf[t + 1]
                next_v = val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_v * next_nonterm - val_buf[t]
            last_gae = delta + gamma * gae_lambda * next_nonterm * last_gae
            adv_buf[t] = last_gae
        ret_buf = adv_buf + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, 47)).to(device)
        b_act = torch.from_numpy(act_buf.reshape(-1)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv_buf.reshape(-1)).to(device)
        b_ret = torch.from_numpy(ret_buf.reshape(-1)).to(device)

        inds = np.arange(batch_size)
        for _ in range(n_epochs):
            np.random.shuffle(inds)
            for start_i in range(0, batch_size, minibatch_size):
                mb = inds[start_i:start_i + minibatch_size]
                _, new_lp, ent, new_v = model.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = (new_lp - b_logp[mb]).exp()
                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_v - b_ret[mb]) ** 2).mean()
                loss = pg_loss - ent_coef * ent.mean() + vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if upd % max(1, n_updates // 10) == 0 or upd == n_updates:
            recent_ok = 100.0 * sum(ep_wins[-1000:]) / max(1, len(ep_wins[-1000:]))
            print(
                f"  [{held_day}] upd {upd:4d}/{n_updates} ({upd*batch_size:8d} steps) "
                f"rolling1k_ok={recent_ok:5.1f}%  wall={time.time()-t0:6.1f}s",
                flush=True,
            )

    # Export ONNX bundle matching afas_rl_v2.RLPolicy schema
    bundle_dir = out_dir / f"rl_dr_lodo_{held_day}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    actor_cpu = model.actor.to("cpu").eval()
    onnx_path = bundle_dir / "policy.onnx"
    dummy = torch.zeros(1, 47, dtype=torch.float32)
    torch.onnx.export(
        actor_cpu,
        dummy,
        str(onnx_path),
        input_names=["obs"],
        output_names=["logits"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=14,
        dynamo=False,
    )
    (bundle_dir / "deploy_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Verify 100% ONNX vs PyTorch parity on 4,096 random/observed states
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    check_x = obs_buf.reshape(-1, 47)[:4096].astype(np.float32)
    with torch.no_grad():
        pt_logits = actor_cpu(torch.from_numpy(check_x)).numpy()
    ort_logits = sess.run(None, {"obs": check_x})[0]
    agree = float(np.mean(np.argmax(pt_logits, axis=1) == np.argmax(ort_logits, axis=1)))
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    if agree != 1.0 or max_diff > 1e-4:
        raise RuntimeError(f"ONNX parity check failed: agree={agree}, max_diff={max_diff}")

    final_ok = round(100.0 * sum(ep_wins[-1000:]) / max(1, len(ep_wins[-1000:])), 2)
    summary = {
        "held_day": held_day,
        "n_train_volumes": len(train_vols_ids),
        "train_volumes": train_vols_ids,
        "blind14_touched": False,
        "total_timesteps": int(n_updates * batch_size),
        "seed": int(seed),
        "final_rolling1k_train_success_pct": final_ok,
        "onnx_action_agreement": agree,
        "onnx_max_abs_diff": max_diff,
        "wall_s": round(time.time() - t0, 1),
    }
    (bundle_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {held_day}: final_ok={final_ok:.2f}% onnx_agree={agree:.4f} max_diff={max_diff:.2e} wall={summary['wall_s']}s", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--semfg-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--frames-v1", type=Path, required=True)
    ap.add_argument("--ref-meta-dir", type=Path, default=_V2_DIR / "models")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "models_rl_dr")
    ap.add_argument("--timesteps", type=int, default=1_500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--folds", nargs="*", default=None, help="Optional subset of held_day strings")
    args = ap.parse_args()

    t0 = time.time()
    folds = sf.SPLIT_DOC["lodo_5day_folds"]
    if args.folds:
        want = set(args.folds)
        folds = [f for f in folds if f["held_day"] in want]
        if not folds:
            raise SystemExit(f"No matching folds for {args.folds}")

    summaries = []
    for idx, fold in enumerate(folds):
        summaries.append(
            train_one_fold(
                fold,
                semfg_root=args.semfg_root,
                data_root=args.data_root,
                frames_v1=args.frames_v1,
                ref_meta_dir=args.ref_meta_dir,
                out_dir=args.out_dir,
                total_timesteps=args.timesteps,
                seed=args.seed + idx,
                device_str=args.device,
            )
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "rl_dr_training_manifest.json").write_text(
        json.dumps({"blind14_touched": False, "total_wall_s": round(time.time() - t0, 1), "folds": summaries}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"ALL {len(summaries)} RL-DR FOLDS COMPLETE in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
