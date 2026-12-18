"""SEM lens-mechanics stress-test simulator v2 (disclosed side study; assumed lag magnitudes).

Extends ``../fastsim.py::FastSim`` with assumed FE-SEM actuator lag and noise
regimes while keeping episode accounting identical to upstream
``sem_fastgym.SEMSimulator`` (start frame = step 1, every move/dwell costs 1
step, a move at ``steps >= max_steps`` truncates without moving, ``stop()``
scores ``success`` iff the *actual* physical lens state equals ``(0, 0, 0)``).

Supported regimes (``LAG_CONDITIONS_V2``; all lag/drift/noise magnitudes are author-assumed):
- ``H0``: zero lag (bit-exact match with ``FastSim`` + move recording).
- ``H1z`` / ``H1z_m``: assumed Z-only static backlash ``w=(1, 0, 0)``,
  ``sigma=+1`` / ``sigma=-1``.
- ``H1p`` / ``H1m``: assumed 3-axis static backlash ``w=(1, 1, 1)``, ``sigma=+1`` / ``-1``.
- ``H2p`` / ``H2m``: assumed 3-axis wide static backlash ``w=(2, 2, 2)``, ``sigma=+1`` / ``-1``.
- ``H_DAC_Z30`` / ``H_DAC_Z30_m`` / ``H_DAC_Z30_bal``: assumed 30-DAC Z-only
  static backlash scaled by each volume's manifest DAC step size
  (``w_z = round(30 / step_dz_dac)``, ``w_x = w_y = 0``), evaluated at
  ``sigma=+1``, ``sigma=-1``, and balanced deterministic per-episode polarity
  ``sigma in {-1, +1}`` to eliminate polarity sign-alignment bias.
- ``H_Eddy45``: assumed 3-axis first-order lag
  ``a_t = a_{t-1} + 0.55 * (c_t - a_{t-1})`` decaying on every step (including
  zero-move dwell ``step(0, 0, 0)``).
- ``H_Eddy45_Z``: assumed Z-only first-order lag
  (``alpha=0.55`` on Z; X/Y instantaneous).
- ``H_Drift04``: assumed objective focus drift of ``0.04`` lattice
  steps per frame along Z (``a_z = c_z - round(0.04 * (steps - 1))``).
- ``H_Preisach_bal``: assumed deterministic minor-loop hysteresis on Z (30 DAC)
  with balanced per-episode polarity ``sigma in {-1, +1}``.
- ``Hq``: assumed stochastic reversal lag (``p=0.5``) kept for comparison.

Anti-cheat per-frame shot noise (``shot_noise_sigma > 0``):
- Every frame acquisition draws fresh deterministic seeded Gaussian samples
  (independent across steps, even when revisiting the exact same coordinate)
  and perturbs ALL perception paths symmetrically:
  1. ``controller.compute_physics_metrics`` (independent noise on score, coarse,
     lmax, scales, ellipticity, and major angle).
  2. ``afas_rl_v2.RLPolicy.features`` (independent multiplicative log-normal
     noise per RL channel so ``plain_ratio`` does NOT cancel out!).
  3. ``vendor_pcp_c3_065f6f2.describe`` and cached PCP spectrum lookup
     (deterministic per-bin multiplicative log-normal noise seeded by
     ``pol_rel_seed`` matching ``shot_noise_sigma``).

Variable-grid invariance (``override_half``):
- Crops or pads the open-world lattice half-width (``half in {3, 4, 5, 7}``)
  without exposing lattice dimensions to controllers. When ``override_half > t.half``,
  out-of-table queries clamp to ``t.half + margin`` (documented boundary artifact;
  KT-8 evaluates identical interior starts inside ``[-3, +3]^3``).
"""

from __future__ import annotations

import hashlib
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_SPIKE_DIR = Path(__file__).resolve().parent.parent
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_SPIKE_DIR), str(_PCP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import fastsim as fs  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]

LAG_CONDITIONS_V2: dict[str, dict[str, Any]] = {
    "H0": {"kind": "backlash", "w": (0, 0, 0), "sigma": 1},
    "H1z": {"kind": "backlash", "w": (1, 0, 0), "sigma": 1},
    "H1z_m": {"kind": "backlash", "w": (1, 0, 0), "sigma": -1},
    "H1p": {"kind": "backlash", "w": (1, 1, 1), "sigma": 1},
    "H1m": {"kind": "backlash", "w": (1, 1, 1), "sigma": -1},
    "H2p": {"kind": "backlash", "w": (2, 2, 2), "sigma": 1},
    "H2m": {"kind": "backlash", "w": (2, 2, 2), "sigma": -1},
    "H_DAC_Z30": {"kind": "dac_z", "h_dac": 30.0, "sigma": 1},
    "H_DAC_Z30_m": {"kind": "dac_z", "h_dac": 30.0, "sigma": -1},
    "H_DAC_Z30_bal": {"kind": "dac_z", "h_dac": 30.0, "sigma": "balanced"},
    "H_Eddy45": {"kind": "eddy", "alpha": 0.55, "axes": (0, 1, 2)},
    "H_Eddy45_Z": {"kind": "eddy", "alpha": 0.55, "axes": (0,)},
    "H_Drift04": {"kind": "drift", "rate_z": 0.04},
    "H_Preisach_bal": {"kind": "preisach", "h_dac": 30.0, "sigma": "balanced"},
    "Hq": {"kind": "prob", "w": (1, 1, 1), "sigma": 1, "prob": 0.5},
}


def round_half_away(x: float) -> int:
    """Symmetric half-away-from-zero integer rounding."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else -int(math.floor(-x + 0.5))


def episode_seed(vid: str, start: Pos, cap: int, cond: str, noise_sigma: float = 0.0) -> int:
    """Deterministic FNV-1a 64-bit seed (independent of PYTHONHASHSEED)."""
    s = f"{vid}|{start[0]},{start[1]},{start[2]}|{cap}|{cond}|{noise_sigma:.6f}"
    h = 1469598103934665603
    for ch in s.encode("utf-8"):
        h = ((h ^ ch) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


@dataclass(frozen=True)
class NoisyToken:
    """Opaque frame token carrying fresh per-acquisition i.i.d. shot noise for ALL perception paths."""

    base: np.ndarray
    sigma: float
    eps_score: float
    eps_coarse: float
    eps_lmax: float
    eps_scales: tuple[float, float, float]
    eps_ellip: float
    eps_angle: float
    eps_rl: tuple[float, float]
    pol_rel_seed: int


def unwrap_base_token(img: Any) -> Any:
    return img.base if isinstance(img, NoisyToken) else img


def perturb_pcp_polar(pol: np.ndarray, noise: float, tok: NoisyToken) -> tuple[np.ndarray, np.float32]:
    """Deterministically apply per-bin multiplicative log-normal shot noise to a PCP polar spectrum."""
    rng = np.random.default_rng(tok.pol_rel_seed)
    # Match log-space sharpness noise scale sigma on spectral bins and noise floor
    mult_pol = np.exp(rng.normal(0.0, tok.sigma, size=pol.shape))
    mult_noise = float(math.exp(float(rng.normal(0.0, tok.sigma))))
    return (pol.astype(np.float64) * mult_pol).astype(np.float32), np.float32(float(noise) * mult_noise)


_V2_PATCHED = False


def install_v2_patches() -> None:
    """Install FastSim feature patches plus symmetric NoisyToken support for Physics, RL, and PCP."""
    global _V2_PATCHED
    if _V2_PATCHED:
        return
    fs.install_patches()
    _V2_PATCHED = True

    prev_compute = ctl.compute_physics_metrics

    def _compute_with_noise(img, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
        if isinstance(img, NoisyToken):
            m = prev_compute(img.base, scales=scales, coarse_scales=coarse_scales)
            return ctl.PhysicsMetrics(
                score=m.score + img.eps_score,
                coarse_score=m.coarse_score + img.eps_coarse,
                lmax_score=m.lmax_score + img.eps_lmax,
                ellipticity=float(max(0.0, min(1.0, m.ellipticity + img.eps_ellip))),
                major_angle_rad=m.major_angle_rad + img.eps_angle,
                scale_scores=tuple(s + e for s, e in zip(m.scale_scores, img.eps_scales)),
            )
        return prev_compute(img, scales=scales, coarse_scales=coarse_scales)

    ctl.compute_physics_metrics = _compute_with_noise

    import afas_rl_v2

    prev_feats = afas_rl_v2.RLPolicy.features

    def _rl_feats_with_noise(self, img):
        if isinstance(img, NoisyToken):
            arr = prev_feats(self, img.base).copy()
            # Independent multiplicative log-normal perturbations per RL channel so plain_ratio does NOT cancel!
            if arr.shape[0] >= 2:
                arr[0] = arr[0] * float(math.exp(img.eps_rl[0]))
                arr[1] = arr[1] * float(math.exp(img.eps_rl[1]))
            else:
                arr = arr * float(math.exp(img.eps_rl[0]))
            return arr
        return prev_feats(self, img)

    afas_rl_v2.RLPolicy.features = _rl_feats_with_noise

    prev_describe = pcp.describe

    def _pcp_describe_with_noise(img):
        if isinstance(img, NoisyToken):
            if isinstance(img.base, np.ndarray) and img.base.ndim >= 2:
                pol, noise = prev_describe(img.base)
                return perturb_pcp_polar(pol, float(noise), img)
            raise TypeError(
                "NoisyToken wrapping a table index requires a table-backed describe_fn "
                "(e.g. make_noisy_pcp_describe) rather than raw-image pcp.describe"
            )
        return prev_describe(img)

    pcp.describe = _pcp_describe_with_noise


def make_pcp_describe_fn(table: fs.VolumeTable, pcp_npz: Any):
    """Build a table-backed PCP describe_fn that handles both clean tokens and NoisyToken symmetrically.

    - Clean token: returns integer cache index ``(j, noise[j])`` compatible with ``install_pcp_cache``.
    - ``NoisyToken``: returns freshly perturbed ``(pol_noisy, noise_noisy)`` array via ``perturb_pcp_polar``
      (never bypasses shot noise and never caches across noisy acquisitions!).
    """
    p_index = {tuple(int(v) for v in o): i for i, o in enumerate(pcp_npz["offsets"])}
    tab_to_pcp = [p_index[o] for o in table.offsets]
    pols = pcp_npz["pol"]
    noises = pcp_npz["noise"]

    def _describe(tok: Any):
        if isinstance(tok, NoisyToken):
            _, idx = fs._resolve(tok.base)
            j = tab_to_pcp[idx]
            return perturb_pcp_polar(pols[j], float(noises[j]), tok)
        _, idx = fs._resolve(tok)
        j = tab_to_pcp[idx]
        return (j, noises[j])

    return _describe


def make_v2_pcp_cache_installer(pcp_mod, ctl_mod, pcp_npz):
    """Memoize clean PCP calls while computing fresh frames on NoisyToken / ndarray inputs."""
    pols, noises, phys_arr = pcp_npz["pol"], pcp_npz["noise"], pcp_npz["phys"]
    metrics_list = [
        ctl_mod.PhysicsMetrics(
            score=float(r[0]), coarse_score=float(r[1]), lmax_score=float(r[2]),
            ellipticity=float(r[3]), major_angle_rad=float(r[4]),
            scale_scores=(float(r[5]), float(r[6]), float(r[7])),
        )
        for r in phys_arr
    ]
    orig_make = pcp_mod.make_frame
    orig_pair = pcp_mod.pair_blur
    orig_fit = pcp_mod.fit_blur_model
    parts_memo: dict = {}
    clean_s_to_idx: dict[int, int] = {}
    clean_pair_memo: dict = {}
    noisy_pair_memo: dict = {}
    fit_memo: dict = {}

    def _frame_digest(f) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(np.ascontiguousarray(f.s).tobytes())
        h.update(np.ascontiguousarray(f.var).tobytes())
        h.update(f"{f.K}|{f.lnn:.17g}".encode("ascii"))
        return h.digest()

    def _make_memo(pos, pol_or_tok, noise, p):
        if isinstance(pol_or_tok, (int, np.integer)):
            idx = int(pol_or_tok)
            t = parts_memo.get(idx)
            if t is None:
                f = orig_make(pos, pols[idx], float(noises[idx]), p)
                f.s.flags.writeable = False
                f.var.flags.writeable = False
                t = parts_memo[idx] = (f.s, f.var, f.K, f.lnn, f.band, f.ext)
                clean_s_to_idx[id(f.s)] = idx
            return pcp_mod.Frame(tuple(int(v) for v in pos), *t)
        return orig_make(pos, pol_or_tok, float(noise), p)

    def _pair_memo(fa, fb, p):
        p_key = (p["lmax"], p["init_snr"], p["gn_iters"])
        ia = clean_s_to_idx.get(id(fa.s))
        ib = clean_s_to_idx.get(id(fb.s))
        if (
            ia is not None
            and ib is not None
            and fa.s is parts_memo[ia][0]
            and fa.var is parts_memo[ia][1]
            and fa.K == parts_memo[ia][2]
            and fa.lnn == parts_memo[ia][3]
            and fb.s is parts_memo[ib][0]
            and fb.var is parts_memo[ib][1]
            and fb.K == parts_memo[ib][2]
            and fb.lnn == parts_memo[ib][3]
        ):
            ckey = (ia, ib, p_key)
            r = clean_pair_memo.get(ckey)
            if r is None:
                r = clean_pair_memo[ckey] = orig_pair(fa, fb, p)
            return r[0].copy(), r[1], r[2].copy()
        nkey = (_frame_digest(fa), _frame_digest(fb), p_key)
        r = noisy_pair_memo.get(nkey)
        if r is None:
            if len(noisy_pair_memo) >= 16384:
                noisy_pair_memo.clear()
            r = noisy_pair_memo[nkey] = orig_pair(fa, fb, p)
        return r[0].copy(), r[1], r[2].copy()

    def _fit_memo(pos, meas, ref, sT, sD, p, inits):
        key = (
            pos.tobytes(), meas.tobytes(), ref, sT.tobytes(), sD.tobytes(),
            tuple(np.asarray(i).tobytes() for i in inits),
        )
        r = fit_memo.get(key)
        if r is None:
            r = fit_memo[key] = orig_fit(pos, meas, ref, sT, sD, p, inits)
        return (None if r[0] is None else r[0].copy()), r[1]

    pcp_mod.make_frame = _make_memo
    pcp_mod.pair_blur = _pair_memo
    pcp_mod.fit_blur_model = _fit_memo

    def restore():
        pcp_mod.make_frame = orig_make
        pcp_mod.pair_blur = orig_pair
        pcp_mod.fit_blur_model = orig_fit

    return metrics_list, restore


class LensSimV2(fs.FastSim):
    """Hardware-faithful SEM simulator supporting backlash, DAC-Z, eddy, drift, noise, and grid scaling."""

    def __init__(
        self,
        table: fs.VolumeTable,
        max_steps: int,
        cond: str = "H0",
        open_world_margin: int = fs.MARGIN,
        shot_noise_sigma: float = 0.0,
        override_half: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__(table, max_steps, open_world_margin)
        if cond not in LAG_CONDITIONS_V2:
            raise KeyError(f"Unknown condition {cond!r}")
        spec = LAG_CONDITIONS_V2[cond]
        self.cond = cond
        self.kind = str(spec["kind"])
        self.shot_noise_sigma = float(shot_noise_sigma)
        self.override_half = tuple(int(v) for v in override_half) if override_half is not None else None
        self.sigma_spec = spec.get("sigma", 1)
        self.sigma: int = 1 if self.sigma_spec == "balanced" else int(self.sigma_spec)
        self.prob = spec.get("prob", None)
        self.eddy_alpha = float(spec.get("alpha", 0.55))
        self.eddy_axes: tuple[int, ...] = tuple(int(a) for a in spec.get("axes", (0, 1, 2)))
        self.drift_rate_z = float(spec.get("rate_z", 0.04))

        if self.kind in ("dac_z", "preisach"):
            wz = max(0, round_half_away(float(spec["h_dac"]) / float(table.dac_steps[0])))
            self.w0 = (wz, 0, 0)
        elif self.kind in ("backlash", "prob"):
            self.w0 = tuple(int(v) for v in spec["w"])
        else:
            self.w0 = (0, 0, 0)

        self.lag_on = (self.kind != "backlash") or any(self.w0)
        self._frame_token: Any = None
        self._rng_noise: random.Random | None = None

    def _effective_half(self) -> Pos:
        return self.override_half if self.override_half is not None else self.t.half

    def _inside_open(self, o: Pos) -> bool:
        h = self._effective_half()
        return all(abs(o[a]) <= h[a] + self.margin for a in range(3))

    def _clamp_to_table(self, o: Pos) -> Pos:
        return tuple(
            max(-self.t.half[a] - self.margin, min(self.t.half[a] + self.margin, int(o[a])))
            for a in range(3)
        )

    def reset(self, start: Pos) -> Any:
        super().reset(start)
        self._act: Pos = self._start
        self._act_f: list[float] = [float(v) for v in self._start]
        self.moves: list[Pos] = []
        self.margin_frames = 0
        self.w = list(self.w0)
        # Resolve per-episode balanced polarity deterministically from episode_seed (no +1 bias!)
        ep_sd = episode_seed(self.t.vid, self._start, self.max_steps, self.cond, 0.0)
        if self.sigma_spec == "balanced":
            self.sigma = 1 if (ep_sd & 1) == 0 else -1
        else:
            self.sigma = int(self.sigma_spec)
        self._lastdir = [self.sigma, self.sigma, self.sigma]
        self._excursion = [max(self.w0[k], 1) for k in range(3)]
        self._rng_prob = random.Random(ep_sd) if self.kind == "prob" else None
        if self._rng_prob is not None:
            self.w = [0, 0, 0]
        self._rng_noise = (
            random.Random(episode_seed(self.t.vid, self._start, self.max_steps, self.cond, self.shot_noise_sigma))
            if self.shot_noise_sigma > 0.0
            else None
        )
        self._frame_token = self._make_frame_token(self._img_pos)
        return self._frame_token

    def _make_frame_token(self, pos: Pos) -> Any:
        q = self._clamp_to_table(pos) if self.override_half is not None else pos
        base = self.t.token(q)
        if self._rng_noise is None:
            return base
        sig = self.shot_noise_sigma
        return NoisyToken(
            base=base,
            sigma=sig,
            eps_score=self._rng_noise.gauss(0.0, sig),
            eps_coarse=self._rng_noise.gauss(0.0, sig),
            eps_lmax=self._rng_noise.gauss(0.0, sig),
            eps_scales=(
                self._rng_noise.gauss(0.0, sig),
                self._rng_noise.gauss(0.0, sig),
                self._rng_noise.gauss(0.0, sig),
            ),
            eps_ellip=self._rng_noise.gauss(0.0, sig),
            eps_angle=self._rng_noise.gauss(0.0, sig),
            eps_rl=(
                self._rng_noise.gauss(0.0, sig),
                self._rng_noise.gauss(0.0, sig),
            ),
            pol_rel_seed=self._rng_noise.randrange(1, 2**31 - 1),
        )

    @property
    def actual(self) -> Pos:
        return self._act

    @property
    def image(self) -> Any:
        return self._frame_token

    def _clip_backlash(self, a_k: int, cmd_k: int, w_k: int) -> int:
        if self.sigma > 0:
            return min(max(a_k, cmd_k), cmd_k + w_k)
        return min(max(a_k, cmd_k - w_k), cmd_k)

    def _update_actual(self, cmd: Pos, du: Pos) -> Pos:
        if self.kind == "backlash":
            if not any(self.w0):
                return cmd
            a = list(self._act)
            for k in range(3):
                if du[k] == 0:
                    continue
                a[k] = self._clip_backlash(a[k], cmd[k], self.w[k])
            return (a[0], a[1], a[2])

        if self.kind == "dac_z":
            a = list(self._act)
            if du[0] != 0 and self.w[0] > 0:
                a[0] = self._clip_backlash(a[0], cmd[0], self.w[0])
            elif self.w[0] == 0:
                a[0] = cmd[0]
            a[1] = cmd[1]
            a[2] = cmd[2]
            return (a[0], a[1], a[2])

        if self.kind == "preisach":
            a = list(self._act)
            if du[0] != 0 and self.w0[0] > 0:
                s = 1 if du[0] > 0 else -1
                if s != self._lastdir[0]:
                    self.w[0] = min(self.w0[0], max(1, (self._excursion[0] + 1) // 2))
                    self._excursion[0] = abs(du[0])
                    self._lastdir[0] = s
                else:
                    self._excursion[0] += abs(du[0])
                a[0] = self._clip_backlash(a[0], cmd[0], self.w[0])
            elif self.w0[0] == 0:
                a[0] = cmd[0]
            a[1] = cmd[1]
            a[2] = cmd[2]
            return (a[0], a[1], a[2])

        if self.kind == "prob":
            a = list(self._act)
            for k in range(3):
                if du[k] == 0:
                    continue
                s = 1 if du[k] > 0 else -1
                if s != self._lastdir[k] and self.w0[k]:
                    self.w[k] = self.w0[k] if self._rng_prob.random() < self.prob else 0
                self._lastdir[k] = s
                a[k] = self._clip_backlash(a[k], cmd[k], self.w[k])
            return (a[0], a[1], a[2])

        if self.kind == "eddy":
            alpha = self.eddy_alpha
            out = list(cmd)
            for k in range(3):
                if k in self.eddy_axes:
                    self._act_f[k] = self._act_f[k] + alpha * (float(cmd[k]) - self._act_f[k])
                    out[k] = round_half_away(self._act_f[k])
                else:
                    self._act_f[k] = float(cmd[k])
                    out[k] = cmd[k]
            return (out[0], out[1], out[2])

        if self.kind == "drift":
            t = self._steps - 1
            dz_drift = round_half_away(self.drift_rate_z * t)
            return (cmd[0] - dz_drift, cmd[1], cmd[2])

        raise RuntimeError(f"Unsupported kind {self.kind!r}")

    def _inside_dac_rail(self, pos: Pos) -> bool:
        """Physical Hitachi SU7000 DAC rail limits (separate from image-field OOB)."""
        dz_dac, dx_dac, dy_dac = self.t.dac_steps
        z_dac = 30000.0 + float(pos[0]) * float(dz_dac)
        x_dac = float(pos[1]) * float(dx_dac)
        y_dac = float(pos[2]) * float(dy_dac)
        return (
            (0.0 <= z_dac <= 65535.0)
            and (-32768.0 <= x_dac <= 32767.0)
            and (-32768.0 <= y_dac <= 32767.0)
        )

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._done:
            raise RuntimeError("episode already done")
        if self._steps >= self.max_steps:
            self._done, self._outcome = True, "truncated"
            return self.image, True, {}
        du = (int(dz), int(dx), int(dy))
        tgt = (self._pos[0] + du[0], self._pos[1] + du[1], self._pos[2] + du[2])
        self.path_l1 += abs(du[0]) + abs(du[1]) + abs(du[2])
        self._steps += 1
        self.moves.append(du)
        act = self._update_actual(tgt, du) if self.lag_on else tgt
        self._pos = tgt
        self._act = act
        self.trace.append(tgt)
        # Physical image-field OOB is determined by actual lens state ``act``;
        # DAC command ``tgt`` is constrained only by physical SU7000 DAC rails.
        if not self._inside_dac_rail(tgt) or not self._inside_open(act):
            self._done, self._outcome = True, "left_area"
            return self.image, True, {}
        self._img_pos = act
        h = self._effective_half()
        if any(abs(act[k]) > h[k] for k in range(3)):
            self.margin_frames += 1
        self._frame_token = self._make_frame_token(act)
        return self._frame_token, False, {}

    def stop(self):
        if not self._done:
            self._done = True
            self._outcome = "success" if self._act == (0, 0, 0) else "wrong_stop"
        return self._outcome

    def result_row(self) -> dict[str, Any]:
        r = super().result_row()
        r["final"] = self._act
        r["final_l1"] = sum(abs(v) for v in self._act)
        r["final_cmd"] = self._pos
        r["sigma"] = self.sigma
        return r


def move_stats(moves: list[Pos]) -> dict[str, Any]:
    """Reversals, Manhattan travel, Euclidean travel, and move counts from commanded moves."""
    rev = [0, 0, 0]
    l1 = [0, 0, 0]
    last = [0, 0, 0]
    l2 = 0.0
    n_moves = 0
    n_dwell = 0
    max_stride = 0
    for du in moves:
        if du == (0, 0, 0):
            n_dwell += 1
            continue
        n_moves += 1
        l2 += math.sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2])
        max_stride = max(max_stride, abs(du[0]) + abs(du[1]) + abs(du[2]))
        for k in range(3):
            if du[k] == 0:
                continue
            s = 1 if du[k] > 0 else -1
            if last[k] == -s:
                rev[k] += 1
            last[k] = s
            l1[k] += abs(du[k])
    return {
        "rev": rev,
        "l1": l1,
        "l2_milli": int(round(1000.0 * l2)),
        "n_moves": n_moves,
        "n_dwell": n_dwell,
        "max_stride": max_stride,
    }
