#!/usr/bin/env python3
"""Unit & physics parity tests for Side Study 3.25-B (run strictly before evaluation)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _THIS_DIR.parent
_V2_DIR = _SPIKE_DIR / "larmor_hysteresis_v2"
_PCP_DIR = _SPIKE_DIR / "pcp_fusion"
for _p in (str(_THIS_DIR), str(_V2_DIR), str(_PCP_DIR), str(_SPIKE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import controllers_fair as cf  # noqa: E402
import fastsim as fs  # noqa: E402
import sim_fair as sf  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402


class _MockVolumeTable:
    """Minimal VolumeTable stand-in for deterministic synthetic unit tests."""

    def __init__(self, vid: str = "vol_01", half=(3, 3, 3), dac_steps=(20.0, 180.0, 180.0)):
        self.vid = vid
        self.half = half
        self.dac_steps = dac_steps
        self.offsets = [
            (z, x, y)
            for z in range(-half[0] - 2, half[0] + 3)
            for x in range(-half[1] - 2, half[1] + 3)
            for y in range(-half[2] - 2, half[2] + 3)
        ]
        self._idx = {o: i for i, o in enumerate(self.offsets)}

    def token(self, o):
        return np.array([self._idx[o]], dtype=np.int64)


class _MockSEMSim:
    """Minimal upstream SEMSimulator stand-in for RealImageSimAdapterFair parity testing."""

    def __init__(self, half=(3, 3, 3), margin=2):
        self.half = half
        self.margin = margin
        self.max_steps = 50
        self._start = (0, 0, 0)
        self._pos = (0, 0, 0)
        self._steps = 1
        self._done = False
        self._rng = np.random.default_rng(42)
        # Non-constant 32x32 frame template (passes validate_raw_micrograph)
        yy, xx = np.mgrid[:32, :32]
        self._base_img = ((yy * 5 + xx * 3) % 200 + 20).astype(np.uint8)

    def reset(self, volume_id: str, start=(0, 0, 0)):
        self._start = tuple(int(v) for v in start)
        self._pos = (0, 0, 0)
        self._steps = 1
        self._done = False
        return self._base_img.copy()

    @property
    def rel_pos(self):
        return self._pos

    def step(self, dz=0, dx=0, dy=0):
        if self._steps >= self.max_steps:
            self._done = True
            return self._base_img.copy(), True, {"outcome": "truncated", "in_bounds": True}
        self._steps += 1
        nxt = (self._pos[0] + dz, self._pos[1] + dx, self._pos[2] + dy)
        abs_p = (self._start[0] + nxt[0], self._start[1] + nxt[1], self._start[2] + nxt[2])
        in_b = all(abs(abs_p[k]) <= self.half[k] + self.margin for k in range(3))
        self._pos = nxt
        if not in_b:
            self._done = True
            return self._base_img.copy(), True, {"outcome": "left_area", "in_bounds": False}
        return self._base_img.copy(), False, {"in_bounds": True}

    def stop(self):
        self._done = True


def test_blind14_guard() -> None:
    for i in range(18, 32):
        vid = f"vol_{i:02d}"
        try:
            sf.assert_design_only(vid)
            raise AssertionError(f"Failed to reject Blind-14 {vid}")
        except RuntimeError:
            pass
    for vid in sf.TRAIN26_VOLS:
        sf.assert_design_only(vid)
    print("[ok] test_blind14_guard: all 14 Blind-14 volumes rejected loudly; all 26 Train-26 accepted")


def test_fail_loud_inputs() -> None:
    sf.install_fail_loud_image_checks()
    bad_cases = [
        ("nan", np.full((388, 388), np.nan, dtype=np.float32)),
        ("inf", np.full((388, 388), np.inf, dtype=np.float32)),
        ("small", np.arange(100, dtype=np.uint8).reshape(10, 10)),
        ("blank_zero", np.zeros((388, 388), dtype=np.uint8)),
        ("blank_const", np.full((388, 388), 128, dtype=np.uint8)),
    ]
    for name, arr in bad_cases:
        for fn_name, fn in (("compute_physics_metrics", ctl.compute_physics_metrics), ("pcp.describe", pcp.describe)):
            try:
                fn(arr)
                raise AssertionError(f"{fn_name} silently accepted {name}!")
            except ValueError:
                pass
    print("[ok] test_fail_loud_inputs: NaN, Inf, 10x10, all-zero, and constant-128 all raise ValueError")


def test_pair_memo_no_stale_id() -> None:
    """Reproduce Claude BLOCKER F2 recycled-id() trap and verify 0/400 stale hits (synthetic frames)."""
    import cv2

    rng_img = np.random.default_rng(7)
    base = rng_img.normal(120.0, 35.0, size=(388, 388)).astype(np.float32)
    imgs = [
        np.clip(cv2.GaussianBlur(base, (0, 0), sigmaX=sx, sigmaY=sy), 0, 255).astype(np.uint8)
        for sx, sy in ((1.0, 1.0), (1.8, 1.2), (1.2, 2.0), (2.4, 2.4), (3.0, 1.6), (1.5, 2.8))
    ]
    pols = []
    noises = []
    for im in imgs:
        pol, n = pcp.describe(im)
        pols.append(pol)
        noises.append(n)
    mock_npz = {
        "pol": np.stack(pols, axis=0),
        "noise": np.asarray(noises, dtype=np.float32),
        "phys": np.zeros((len(imgs), 8), dtype=np.float32),
    }
    orig_pair = pcp.pair_blur
    orig_make = pcp.make_frame
    _ml, restore = sf.make_fair_pcp_cache_installer(pcp, ctl, mock_npz)
    rng = np.random.default_rng(123)
    mismatches = 0
    try:
        for t in range(400):
            i = t % len(pols)
            j = (t + 1) % len(pols)
            pa = (pols[i].astype(np.float64) * np.exp(rng.normal(0.0, 0.05, size=pols[i].shape))).astype(np.float32)
            pb = (pols[j].astype(np.float64) * np.exp(rng.normal(0.0, 0.05, size=pols[j].shape))).astype(np.float32)
            fa = pcp.make_frame((0, 0, 0), pa, float(noises[i]), pcp.DEFAULT_PARAMS)
            fb = pcp.make_frame((2, 0, 0), pb, float(noises[j]), pcp.DEFAULT_PARAMS)
            got = pcp.pair_blur(fa, fb, pcp.DEFAULT_PARAMS)
            fa_ref = orig_make((0, 0, 0), pa, float(noises[i]), pcp.DEFAULT_PARAMS)
            fb_ref = orig_make((2, 0, 0), pb, float(noises[j]), pcp.DEFAULT_PARAMS)
            ref = orig_pair(fa_ref, fb_ref, pcp.DEFAULT_PARAMS)
            if not (np.allclose(got[0], ref[0], atol=1e-12) and got[1] == ref[1]):
                mismatches += 1
        # Also verify clean indexed frames DO hit cache cleanly
        fc0 = pcp.make_frame((0, 0, 0), 0, float(noises[0]), pcp.DEFAULT_PARAMS)
        fc1 = pcp.make_frame((2, 0, 0), 1, float(noises[1]), pcp.DEFAULT_PARAMS)
        r_clean = pcp.pair_blur(fc0, fc1, pcp.DEFAULT_PARAMS)
        r_ref = orig_pair(
            orig_make((0, 0, 0), pols[0], float(noises[0]), pcp.DEFAULT_PARAMS),
            orig_make((2, 0, 0), pols[1], float(noises[1]), pcp.DEFAULT_PARAMS),
            pcp.DEFAULT_PARAMS,
        )
        assert np.allclose(r_clean[0], r_ref[0], atol=1e-12)
    finally:
        restore()
    assert mismatches == 0, f"Stale _pair_memo hits: {mismatches}/400"
    print("[ok] test_pair_memo_no_stale_id: 0/400 stale hits on recycled noisy arrays (Claude F2 fixed)")


def test_real_adapter_polarity_parity() -> None:
    """Verify RealImageSimAdapterFair matches FairLensSim bit-for-bit on H0, H1z, H1z_m."""
    tab = _MockVolumeTable(vid="vol_01", half=(3, 3, 3), dac_steps=(20.0, 60.0, 60.0))
    rng = random.Random(0)
    mismatches = 0
    total = 0
    for cond in ("H0", "H1z", "H1z_m"):
        for _ in range(200):
            start = (rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3))
            cap = rng.choice([15, 25, 50])
            moves = [(rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2)) for _ in range(cap + 2)]
            fsim = sf.FairLensSim(tab, cap, cond, allow_synthetic_test=True)
            fsim.reset(start)
            rsim = sf.RealImageSimAdapterFair(
                _MockSEMSim(half=(3, 3, 3)), cond=cond, dac_steps=tab.dac_steps, allow_synthetic_test=True
            )
            rsim.reset("vol_01", start, max_steps=cap)
            for du in moves:
                if fsim.done or rsim.done:
                    break
                fsim.step(*du)
                rsim.step(*du)
            if not fsim.done:
                fsim.stop()
            if not rsim.done:
                rsim.stop()
            total += 1
            if (fsim.outcome, fsim.steps, fsim.actual) != (rsim.outcome, rsim.steps, rsim._act):
                mismatches += 1
    assert mismatches == 0, f"Polarity/contract mismatches: {mismatches}/{total}"
    print(f"[ok] test_real_adapter_polarity_parity: 0/{total} mismatches across H0, H1z (+1), H1z_m (-1)")


def test_dac_rails_and_coupled_eddy() -> None:
    tab = _MockVolumeTable(vid="vol_12", half=(3, 3, 3), dac_steps=(80.0, 180.0, 180.0))
    sim = sf.FairLensSim(tab, 50, "H0", allow_synthetic_test=True)
    assert sim._inside_dac_rail((0, 11, 0)) is True   # 1980 <= 2000
    assert sim._inside_dac_rail((0, 12, 0)) is False  # 2160 > 2000
    assert sim._inside_dac_rail((0, 0, -12)) is False

    # Coupled eddy: tau=0.5s settles closer to target than tau=2.0s after 1 step
    s_fast = sf.FairLensSim(tab, 50, "H_EddyC_t05", allow_synthetic_test=True)
    s_slow = sf.FairLensSim(tab, 50, "H_EddyC_t20", allow_synthetic_test=True)
    s_fast.reset((-3, 0, 0))
    s_slow.reset((-3, 0, 0))
    s_fast.step(3, 0, 0)
    s_slow.step(3, 0, 0)
    assert abs(s_fast.actual[0]) <= abs(s_slow.actual[0]) and s_fast._act_f[0] > s_slow._act_f[0]
    print(f"[ok] test_dac_rails_and_coupled_eddy: +-2000 DAC enforced; coupled eddy tau=0.5s ({s_fast._act_f[0]:.2f}) settles faster than tau=2.0s ({s_slow._act_f[0]:.2f})")


def test_vendor_oneway_exact_cancellation() -> None:
    """Verify VendorOneWaySweepController cancels static backlash w <= preload_clear for BOTH sigmas."""
    tab = _MockVolumeTable(vid="vol_01", half=(3, 3, 3), dac_steps=(20.0, 60.0, 60.0))
    # Synthetic unimodal quadratic sharpness centered at actual (0, 0, 0)
    def quad_metrics(tok):
        o = tab.offsets[int(tok[0])]
        sc = -0.25 * (o[0] ** 2 + o[1] ** 2 + o[2] ** 2)
        return ctl.PhysicsMetrics(score=sc, coarse_score=sc, lmax_score=sc, ellipticity=0.0, major_angle_rad=0.0, scale_scores=(sc, sc, sc))

    ctrl = cf.VendorOneWaySweepController(sweep_half=3, preload_clear=2, n_passes=1, metrics_fn=quad_metrics)
    starts = [(-2, 1, -1), (2, -2, 2), (0, 0, 0), (-3, 2, -2), (1, -1, 1)]
    for cond in ("H0", "H1z", "H1z_m", "H1p", "H1m", "H2p", "H2m"):
        ok = 0
        for st in starts:
            sim = sf.FairLensSim(tab, 50, cond, allow_synthetic_test=True)
            sim.reset(st)
            ctrl.run(sim)
            ok += int(sim.outcome == "success")
        assert ok == len(starts), f"VendorOneWaySweep failed on {cond}: {ok}/{len(starts)}"
    print("[ok] test_vendor_oneway_exact_cancellation: 5/5 exact across H0, H1z, H1z_m, H1p, H1m, H2p, H2m")


if __name__ == "__main__":
    test_blind14_guard()
    test_fail_loud_inputs()
    test_pair_memo_no_stale_id()
    test_real_adapter_polarity_parity()
    test_dac_rails_and_coupled_eddy()
    test_vendor_oneway_exact_cancellation()
    print("ALL SIDE-325B UNIT TESTS PASSED")
