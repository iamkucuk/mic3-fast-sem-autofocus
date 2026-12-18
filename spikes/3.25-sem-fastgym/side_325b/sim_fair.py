"""Bug-fixed, upstream-aligned SEM lens simulator & real-image adapter for Side Study 3.25-B.

Resolves every simulator and caching defect flagged in the mid-sprint audits:
1. Claude BLOCKER F2: replaces ``id(fa.s)`` keying in ``_pair_memo`` with immutable
   integer table-frame indices ``_cache_idx``; noisy frames bypass memoization completely.
2. Gemini BLOCKER #4: fixes ``H1z`` polarity sign in ``RealImageSimAdapterFair`` so
   ``sigma=+1`` clips to ``[cmd, cmd+w]`` and ``sigma=-1`` (``H1z_m``) clips to
   ``[cmd-w, cmd]``, matching ``LensSimV2`` bit-for-bit.
3. Claude F9 / Gemini Hunk 2: aligns stigmator DAC safety rails to upstream
   ``scripts/afas_rl_v2.py:83`` (``STIG_MAX_DAC = 2000.0`` instead of ``+-32768``).
4. Claude F5 & F7: adds explicit assumed parametric lag magnitude sweeps
   (``h_dac in {10, 30, 60}``, decoupled ``alpha in {0.25, 0.55, 0.80}``,
   drift ``rate_z in {0.02, 0.04, 0.08}``) AND a coupled physical eddy-settle model
   ``alpha_eff = 1 - exp(-(t_acq + t_settle_par) / tau_eddy)`` for
   ``tau_eddy in {0.5, 1.0, 2.0}`` s.
5. Gemini #8 / WORKER_CONTRACT Rule 1: raises loud ``ValueError`` on NaN, Inf,
   undersized, or constant/zero-variance (blank detector) raw micrographs.
6. Strict anti-peeking guard: raises ``RuntimeError`` if any Blind-14 volume
   (``vol_18..vol_31``) is ever passed to ``FairLensSim`` or ``RealImageSimAdapterFair``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_V2_DIR = _SPIKE_DIR / "larmor_hysteresis_v2"
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_V2_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import fastsim as fs  # noqa: E402
import lens_metrics_v2 as lm2  # noqa: E402
import lens_sim_v2 as ls2  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402

Pos = tuple[int, int, int]

SPLIT_PATH = _THIS_DIR / "train26_split.json"
SPLIT_DOC: dict[str, Any] = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
BLIND14_FORBIDDEN: frozenset[str] = frozenset(SPLIT_DOC["blind14_strictly_excluded"])
TRAIN26_VOLS: tuple[str, ...] = tuple(SPLIT_DOC["design_volumes"])
TRAIN26_DAYS: tuple[str, ...] = tuple(SPLIT_DOC["design_days"])

# Upstream Hitachi SU7000 DAC safety rails (scripts/afas_rl_v2.py:83-85)
FOCUS_MIN_DAC = 0.0
FOCUS_MAX_DAC = 65535.0
STIG_MAX_DAC = 2000.0

FAIR_LAG_CONDITIONS: dict[str, dict[str, Any]] = {
    # Core regimes (identical physics to LAG_CONDITIONS_V2)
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
    "H_Preisach_bal": {"kind": "preisach", "h_dac": 30.0, "sigma": "balanced"},
    "H_Eddy45": {"kind": "eddy", "alpha": 0.55, "axes": (0, 1, 2)},
    "H_Eddy45_Z": {"kind": "eddy", "alpha": 0.55, "axes": (0,)},
    "H_Drift04": {"kind": "drift", "rate_z": 0.04},
    # Assumed parametric magnitude sweep (resolving Claude F5)
    "H_DAC_Z10_bal": {"kind": "dac_z", "h_dac": 10.0, "sigma": "balanced"},
    "H_DAC_Z60_bal": {"kind": "dac_z", "h_dac": 60.0, "sigma": "balanced"},
    "H_Eddy25": {"kind": "eddy", "alpha": 0.25, "axes": (0, 1, 2)},
    "H_Eddy80": {"kind": "eddy", "alpha": 0.80, "axes": (0, 1, 2)},
    "H_Drift02": {"kind": "drift", "rate_z": 0.02},
    "H_Drift08": {"kind": "drift", "rate_z": 0.08},
    # Coupled physical eddy-settle model (resolving Claude F7: no double-counting)
    "H_EddyC_t05": {"kind": "eddy_coupled", "tau_eddy": 0.5, "axes": (0, 1, 2), "t_acq": lm2.T_ACQ_S},
    "H_EddyC_t10": {"kind": "eddy_coupled", "tau_eddy": 1.0, "axes": (0, 1, 2), "t_acq": lm2.T_ACQ_S},
    "H_EddyC_t20": {"kind": "eddy_coupled", "tau_eddy": 2.0, "axes": (0, 1, 2), "t_acq": lm2.T_ACQ_S},
    "H_EddyCZ_t10": {"kind": "eddy_coupled", "tau_eddy": 1.0, "axes": (0,), "t_acq": lm2.T_ACQ_S},
}


def assert_design_only(vid: str) -> None:
    """Hard anti-peeking guard: reject any Blind-14 volume loudly."""
    if vid in BLIND14_FORBIDDEN:
        raise RuntimeError(f"FORBIDDEN Blind-14 volume {vid!r} cannot be loaded or scored in Side Study 3.25-B")
    if vid not in SPLIT_DOC["volumes"]:
        raise ValueError(f"Volume {vid!r} is not in frozen Train-26 split ({SPLIT_PATH.name})")


def validate_raw_micrograph(img: Any, *, min_side: int = 16) -> None:
    """Fail-loud micrograph check (NaN/Inf, undersized, or zero-variance blank frame)."""
    if not isinstance(img, np.ndarray) or img.ndim < 2:
        return
    if img.ndim != 2:
        raise ValueError(f"Expected 2-D micrograph, got shape {img.shape}")
    h, w = img.shape
    if h < min_side or w < min_side:
        raise ValueError(f"Micrograph too small ({h}x{w} < {min_side}x{min_side})")
    arr = img.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Micrograph contains non-finite (NaN/Inf) pixel values")
    if float(arr.max() - arr.min()) == 0.0:
        raise ValueError("Constant/blank micrograph (zero variance)")


_FAIL_LOUD_PATCHED = False
_FAIR_PATCHED = False


def install_fail_loud_image_checks() -> None:
    """Install fail-loud NaN/Inf/size/zero-variance checks on raw micrographs (no semfg needed)."""
    global _FAIL_LOUD_PATCHED
    if _FAIL_LOUD_PATCHED:
        return
    _FAIL_LOUD_PATCHED = True

    prev_compute = ctl.compute_physics_metrics

    def _compute_checked(img, scales=ctl._SCALES, coarse_scales=ctl._COARSE_SCALES):
        if isinstance(img, np.ndarray) and img.ndim >= 2:
            validate_raw_micrograph(img, min_side=16)
        return prev_compute(img, scales=scales, coarse_scales=coarse_scales)

    ctl.compute_physics_metrics = _compute_checked

    prev_describe = pcp.describe

    def _describe_checked(img):
        if isinstance(img, np.ndarray) and img.ndim >= 2:
            validate_raw_micrograph(img, min_side=384)
        return prev_describe(img)

    pcp.describe = _describe_checked


def install_fair_v2_patches() -> None:
    """Install symmetric NoisyToken patches plus fail-loud zero-variance checks on raw micrographs."""
    global _FAIR_PATCHED
    if _FAIR_PATCHED:
        return
    ls2.install_v2_patches()
    _FAIR_PATCHED = True
    install_fail_loud_image_checks()


def make_fair_pcp_cache_installer(pcp_mod: Any, ctl_mod: Any, pcp_npz: Any):
    """Memoize ONLY clean table-indexed PCP calls; NEVER key by object id().

    Fixes Claude BLOCKER F2: noisy frames (``NoisyToken`` or freshly corrupted arrays)
    receive ``_cache_idx = None`` and bypass ``pair_memo`` completely so recycled
    Python object addresses can never return stale ``pair_blur`` values.
    """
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
    parts_memo: dict[int, tuple] = {}
    s_id_to_idx: dict[int, int] = {}
    pair_memo: dict[tuple[int, int], Any] = {}
    fit_memo: dict[tuple, Any] = {}

    def _make_memo(pos, pol_or_tok, noise, p):
        if isinstance(pol_or_tok, (int, np.integer)):
            idx = int(pol_or_tok)
            t = parts_memo.get(idx)
            if t is None:
                f = orig_make(pos, pols[idx], float(noises[idx]), p)
                t = parts_memo[idx] = (f.s, f.var, f.K, f.lnn, f.band, f.ext)
                s_id_to_idx[id(t[0])] = idx
            return pcp_mod.Frame(tuple(int(v) for v in pos), *t)
        return orig_make(pos, pol_or_tok, float(noise), p)

    def _pair_memo(fa, fb, p):
        ia = s_id_to_idx.get(id(fa.s))
        ib = s_id_to_idx.get(id(fb.s))
        if (
            ia is not None
            and ib is not None
            and (fa.s is parts_memo[ia][0])
            and (fb.s is parts_memo[ib][0])
        ):
            key = (ia, ib)
            r = pair_memo.get(key)
            if r is None:
                r = pair_memo[key] = orig_pair(fa, fb, p)
            return r
        return orig_pair(fa, fb, p)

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


class FairLensSim(ls2.LensSimV2):
    """Upstream-aligned SEM lag simulator with design-only guard and coupled eddy-settle physics."""

    def __init__(
        self,
        table: fs.VolumeTable,
        max_steps: int,
        cond: str = "H0",
        open_world_margin: int = fs.MARGIN,
        shot_noise_sigma: float = 0.0,
        override_half: tuple[int, int, int] | None = None,
        *,
        allow_synthetic_test: bool = False,
    ) -> None:
        if not allow_synthetic_test:
            assert_design_only(table.vid)
        if cond not in FAIR_LAG_CONDITIONS:
            raise KeyError(f"Unknown fair condition {cond!r}")
        spec = FAIR_LAG_CONDITIONS[cond]
        # Initialize base FastSim + LensSimV2 attributes cleanly without mutating ls2.LAG_CONDITIONS_V2
        fs.FastSim.__init__(self, table, max_steps, open_world_margin)
        self.cond = cond
        self.kind = str(spec["kind"])
        self.shot_noise_sigma = float(shot_noise_sigma)
        self.override_half = tuple(int(v) for v in override_half) if override_half is not None else None
        self.sigma_spec = spec.get("sigma", 1)
        self.sigma = 1 if self.sigma_spec == "balanced" else int(self.sigma_spec)
        self.prob = spec.get("prob", None)
        self.eddy_alpha = float(spec.get("alpha", 0.55))
        self.eddy_tau = float(spec.get("tau_eddy", 1.0))
        self.eddy_t_acq = float(spec.get("t_acq", lm2.T_ACQ_S))
        self.eddy_axes = tuple(int(a) for a in spec.get("axes", (0, 1, 2)))
        self.drift_rate_z = float(spec.get("rate_z", 0.04))

        vi = int(table.vid[4:]) if (table.vid.startswith("vol_") and table.vid[4:].isdigit()) else 1
        meta = lm2.VOLUME_META.get(vi)
        self._vol_mag = float(meta[3]) if meta is not None else 25000.0

        if self.kind in ("dac_z", "preisach"):
            wz = max(0, ls2.round_half_away(float(spec["h_dac"]) / float(table.dac_steps[0])))
            self.w0 = (wz, 0, 0)
        elif self.kind in ("backlash", "prob"):
            self.w0 = tuple(int(v) for v in spec["w"])
        else:
            self.w0 = (0, 0, 0)

        self.lag_on = (self.kind != "backlash") or any(self.w0)
        self._frame_token = None
        self._rng_noise = None

    def _inside_dac_rail(self, pos: Pos) -> bool:
        """Physical Hitachi SU7000 DAC rail limits aligned to upstream scripts/afas_rl_v2.py:83-85."""
        dz_dac, dx_dac, dy_dac = self.t.dac_steps
        z_dac = 30000.0 + float(pos[0]) * float(dz_dac)
        x_dac = float(pos[1]) * float(dx_dac)
        y_dac = float(pos[2]) * float(dy_dac)
        return (
            (FOCUS_MIN_DAC <= z_dac <= FOCUS_MAX_DAC)
            and (-STIG_MAX_DAC <= x_dac <= STIG_MAX_DAC)
            and (-STIG_MAX_DAC <= y_dac <= STIG_MAX_DAC)
        )

    def _update_actual(self, cmd: Pos, du: Pos) -> Pos:
        if self.kind == "eddy_coupled":
            dz_s, dx_s, dy_s = self.t.dac_steps
            tz = lm2.su7000_axis_settle_s(du[0] * dz_s, self._vol_mag) if du[0] != 0 else 0.0
            tx = lm2.su7000_axis_settle_s(du[1] * dx_s, self._vol_mag) if du[1] != 0 else 0.0
            ty = lm2.su7000_axis_settle_s(du[2] * dy_s, self._vol_mag) if du[2] != 0 else 0.0
            t_settle_par = max(tz, tx, ty)
            t_step = self.eddy_t_acq + t_settle_par
            alpha_eff = 1.0 - math.exp(-t_step / max(self.eddy_tau, 1e-6))
            out = list(cmd)
            for k in range(3):
                if k in self.eddy_axes:
                    self._act_f[k] = self._act_f[k] + alpha_eff * (float(cmd[k]) - self._act_f[k])
                    out[k] = ls2.round_half_away(self._act_f[k])
                else:
                    self._act_f[k] = float(cmd[k])
                    out[k] = cmd[k]
            return (out[0], out[1], out[2])
        return super()._update_actual(cmd, du)


class RealImageSimAdapterFair:
    """Real-image SEMSimulator adapter with FIXED H1z polarity sign and aligned +-2000 DAC rails.

    Fixes Gemini BLOCKER #4:
    - ``H1z`` (``sigma=+1``): ``act_k = min(max(act_k, cmd_k), cmd_k + w_k)`` (matches ``FairLensSim``)
    - ``H1z_m`` (``sigma=-1``): ``act_k = min(max(act_k, cmd_k - w_k), cmd_k)`` (matches ``FairLensSim``)
    """

    def __init__(
        self,
        sem_sim: Any,
        *,
        cond: str = "H0",
        poisson_gain: float = 0.0,
        read_sigma: float = 2.0,
        seed: int = 0,
        dac_steps: tuple[float, float, float] = (20.0, 20.0, 20.0),
        allow_synthetic_test: bool = False,
    ) -> None:
        if cond not in ("H0", "H1z", "H1z_m"):
            raise ValueError(f"Unsupported real-image condition {cond!r}")
        self._sem = sem_sim
        self.cond = cond
        self.poisson_gain = float(poisson_gain)
        self.read_sigma = float(read_sigma)
        self._dac_steps = tuple(float(v) for v in dac_steps)
        self._allow_synthetic_test = bool(allow_synthetic_test)
        self._rng = np.random.default_rng(seed)
        self._done = False
        self._outcome: str | None = None
        self._steps = 1
        self._max_steps = 50
        self._pos: Pos = (0, 0, 0)
        self._start: Pos = (0, 0, 0)
        self._act: Pos = (0, 0, 0)
        self._w_axis: Pos = (1, 0, 0) if cond in ("H1z", "H1z_m") else (0, 0, 0)
        self.sigma: int = 1 if cond != "H1z_m" else -1
        self._cur_img: np.ndarray | None = None
        self._visited_raw: dict[Pos, np.ndarray] = {}
        self.moves: list[Pos] = []

    def _corrupt(self, raw_u8: np.ndarray) -> np.ndarray:
        validate_raw_micrograph(raw_u8, min_side=16)
        if self.poisson_gain <= 0.0:
            return raw_u8
        lam = np.maximum(raw_u8.astype(np.float64) * self.poisson_gain, 0.0)
        counts = self._rng.poisson(lam).astype(np.float64) / self.poisson_gain
        if self.read_sigma > 0.0:
            counts = counts + self._rng.normal(0.0, self.read_sigma, size=raw_u8.shape)
        return np.clip(np.rint(counts), 0.0, 255.0).astype(np.uint8)

    def _inside_dac_rail(self, abs_pos: Pos) -> bool:
        dz_dac, dx_dac, dy_dac = self._dac_steps
        z_dac = 30000.0 + float(abs_pos[0]) * dz_dac
        x_dac = float(abs_pos[1]) * dx_dac
        y_dac = float(abs_pos[2]) * dy_dac
        return (
            (FOCUS_MIN_DAC <= z_dac <= FOCUS_MAX_DAC)
            and (-STIG_MAX_DAC <= x_dac <= STIG_MAX_DAC)
            and (-STIG_MAX_DAC <= y_dac <= STIG_MAX_DAC)
        )

    def reset(self, volume_id: str, start_pos: Pos, max_steps: int = 50, seed: int = 0) -> np.ndarray:
        if not self._allow_synthetic_test:
            assert_design_only(volume_id)
        self._rng = np.random.default_rng(seed)
        self._max_steps = int(max_steps)
        # On lagged regimes, inner SEMSimulator only steps when actual position changes,
        # so give it headroom while this adapter enforces exact max_steps.
        self._sem.max_steps = int(max_steps) if self.cond == "H0" else int(max_steps) + 100
        raw = self._sem.reset(volume_id=volume_id, start=start_pos)
        self._start = tuple(int(v) for v in start_pos)
        self._pos = (0, 0, 0)
        self._act = self._start
        self._steps = 1
        self._done = False
        self._outcome = None
        self._visited_raw = {self._act: raw.copy()}
        self.moves = []
        self._cur_img = self._corrupt(raw)
        return self._cur_img

    @property
    def rel_pos(self) -> Pos:
        return self._pos

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def steps_remaining(self) -> int:
        return max(0, self._max_steps - self._steps)

    @property
    def done(self) -> bool:
        return self._done

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def image(self) -> np.ndarray:
        if self._cur_img is None:
            raise RuntimeError("Adapter not reset")
        return self._cur_img

    def _clip_backlash(self, a_k: int, cmd_k: int, w_k: int) -> int:
        if self.sigma > 0:
            return min(max(a_k, cmd_k), cmd_k + w_k)
        return min(max(a_k, cmd_k - w_k), cmd_k)

    def step(self, dz: int = 0, dx: int = 0, dy: int = 0):
        if self._done:
            raise RuntimeError("episode already done")
        if self._steps >= self._max_steps:
            self._done, self._outcome = True, "truncated"
            return self.image, True, {}
        du = (int(dz), int(dx), int(dy))
        self._steps += 1
        self.moves.append(du)
        tgt = (self._pos[0] + du[0], self._pos[1] + du[1], self._pos[2] + du[2])
        cmd_abs = (self._start[0] + tgt[0], self._start[1] + tgt[1], self._start[2] + tgt[2])

        if self.cond == "H0":
            if not self._inside_dac_rail(cmd_abs):
                self._pos = tgt
                self._act = cmd_abs
                self._done, self._outcome = True, "left_area"
                return self.image, True, {}
            raw, done, info = self._sem.step(du[0], du[1], du[2])
            self._pos = tuple(int(v) for v in self._sem.rel_pos)
            self._act = (self._start[0] + self._pos[0], self._start[1] + self._pos[1], self._start[2] + self._pos[2])
            if done:
                self._done = True
                self._outcome = str(info.get("outcome", "left_area" if not info.get("in_bounds", True) else "truncated"))
                return self.image, True, {}
            self._visited_raw[self._act] = raw.copy()
            self._cur_img = self._corrupt(raw)
            return self._cur_img, False, {}

        # Exact static backlash play operator matching FairLensSim (fixed polarity!)
        act_list = list(self._act)
        for k in range(3):
            if du[k] == 0:
                continue
            w = self._w_axis[k]
            if w > 0:
                act_list[k] = self._clip_backlash(act_list[k], cmd_abs[k], w)
            else:
                act_list[k] = cmd_abs[k]
        act = (act_list[0], act_list[1], act_list[2])
        d_act = (act[0] - self._act[0], act[1] - self._act[1], act[2] - self._act[2])
        self._pos = tgt
        self._act = act
        if not self._inside_dac_rail(cmd_abs):
            self._done, self._outcome = True, "left_area"
            return self.image, True, {}
        if d_act == (0, 0, 0):
            raw = self._visited_raw[self._act]
            self._cur_img = self._corrupt(raw)
            return self._cur_img, False, {}
        raw, done, info = self._sem.step(d_act[0], d_act[1], d_act[2])
        if done:
            self._done = True
            self._outcome = str(info.get("outcome", "left_area"))
            return self.image, True, {}
        self._visited_raw[self._act] = raw.copy()
        self._cur_img = self._corrupt(raw)
        return self._cur_img, False, {}

    def move_to(self, rz: int, rx: int, ry: int):
        return self.step(int(rz) - self._pos[0], int(rx) - self._pos[1], int(ry) - self._pos[2])

    def stop(self) -> str:
        if not self._done:
            self._done = True
            self._outcome = "success" if self._act == (0, 0, 0) else "wrong_stop"
            if self.cond == "H0":
                self._sem.stop()
        return str(self._outcome)
