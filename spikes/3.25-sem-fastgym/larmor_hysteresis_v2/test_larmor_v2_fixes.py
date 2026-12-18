#!/usr/bin/env python3
"""Regression tests for Track 3.25 audit fixes (items 2 and 3).

Tests:
1. `_pair_memo` object-recycling test: frees noisy frames between calls so CPython
   reuses memory addresses (`id(fa.s)`). Asserts 0/400 stale mismatches under the
   fixed content-keyed `_pair_memo`, and confirms the legacy `id()`-keyed cache
   fails loudly on the exact same recycled workload.
2. `H1z` / `H1z_m` polarity parity: asserts `_RealImageSimAdapter` in
   `validate_larmor_v2.py` matches `LensSimV2._clip_backlash` bit-for-bit across
   200 random move trajectories.
3. Fail-loud constant/all-zero frame check: asserts `compute_physics_metrics` and
   `pcp.describe` raise `ValueError` on all-zero and constant-valued frames.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
PCP = SPIKE / "pcp_fusion"
for _p in (str(HERE), str(PCP), str(SPIKE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import controller as ctl  # noqa: E402
import lens_sim_v2 as ls2  # noqa: E402
import validate_larmor_v2 as val2  # noqa: E402
import vendor_pcp_c3_065f6f2 as pcp  # noqa: E402


def test_pair_memo_recycled_objects() -> None:
    demo = np.load(HERE / "demo_larmor_v2.npz", allow_pickle=False)
    imgs = demo["images"][:6]
    pols, noises, phys = [], [], []
    for im in imgs:
        pol, ns = pcp.describe(im)
        m = ctl.compute_physics_metrics(im)
        pols.append(pol)
        noises.append(ns)
        phys.append([m.score, m.coarse_score, m.lmax_score, m.ellipticity, m.major_angle_rad, *m.scale_scores])
    fake_npz = {"pol": np.array(pols), "noise": np.array(noises), "phys": np.array(phys)}

    orig_pair = pcp.pair_blur

    # Demonstrate that the old id()-keyed cache fails on recycled objects
    legacy_memo: dict[tuple[int, int], tuple] = {}
    rng_old = np.random.default_rng(0)
    legacy_stale = 0
    for i in range(400):
        pa = pols[i % 6] * np.exp(rng_old.normal(0, 0.05, size=pols[0].shape)).astype(np.float32)
        pb = pols[(i + 1) % 6] * np.exp(rng_old.normal(0, 0.05, size=pols[0].shape)).astype(np.float32)
        fa = pcp.make_frame((0, 0, 0), pa, float(noises[i % 6]), pcp.DEFAULT_PARAMS)
        fb = pcp.make_frame((2, 0, 0), pb, float(noises[(i + 1) % 6]), pcp.DEFAULT_PARAMS)
        k = (id(fa.s), id(fb.s))
        got = legacy_memo.get(k)
        if got is None:
            got = legacy_memo[k] = orig_pair(fa, fb, pcp.DEFAULT_PARAMS)
        fresh = orig_pair(fa, fb, pcp.DEFAULT_PARAMS)
        if not np.allclose(got[0], fresh[0]):
            legacy_stale += 1
        del fa, fb, pa, pb
    if legacy_stale == 0:
        raise AssertionError("Test harness did not trigger object-id reuse on legacy id() cache")

    # Verify fixed make_v2_pcp_cache_installer has 0 stale hits on the same recycled workload
    _, restore = ls2.make_v2_pcp_cache_installer(pcp, ctl, fake_npz)
    try:
        rng_new = np.random.default_rng(0)
        fixed_stale = 0
        for i in range(400):
            pa = pols[i % 6] * np.exp(rng_new.normal(0, 0.05, size=pols[0].shape)).astype(np.float32)
            pb = pols[(i + 1) % 6] * np.exp(rng_new.normal(0, 0.05, size=pols[0].shape)).astype(np.float32)
            fa = pcp.make_frame((0, 0, 0), pa, float(noises[i % 6]), pcp.DEFAULT_PARAMS)
            fb = pcp.make_frame((2, 0, 0), pb, float(noises[(i + 1) % 6]), pcp.DEFAULT_PARAMS)
            got = pcp.pair_blur(fa, fb, pcp.DEFAULT_PARAMS)
            fresh = orig_pair(fa, fb, pcp.DEFAULT_PARAMS)
            if not (np.allclose(got[0], fresh[0]) and got[1] == fresh[1] and np.allclose(got[2], fresh[2])):
                fixed_stale += 1
            del fa, fb, pa, pb
        # Also verify clean integer-token lookup stays exact and immutable
        fa0 = pcp.make_frame((0, 0, 0), 0, float(noises[0]), pcp.DEFAULT_PARAMS)
        fb1 = pcp.make_frame((2, 0, 0), 1, float(noises[1]), pcp.DEFAULT_PARAMS)
        got_c = pcp.pair_blur(fa0, fb1, pcp.DEFAULT_PARAMS)
        fresh_c = orig_pair(fa0, fb1, pcp.DEFAULT_PARAMS)
        if not (np.allclose(got_c[0], fresh_c[0]) and got_c[1] == fresh_c[1] and np.allclose(got_c[2], fresh_c[2])):
            raise AssertionError("Clean cached pair_blur disagreed with fresh computation")
    finally:
        restore()

    if fixed_stale != 0:
        raise AssertionError(f"Fixed _pair_memo returned {fixed_stale}/400 stale mismatches")
    print(f"[ok] test_pair_memo_recycled_objects: legacy_id_stale={legacy_stale}/400, fixed_content_stale={fixed_stale}/400")


def test_h1z_polarity_parity() -> None:
    class _FakeSEM:
        def __init__(self, half: int = 4, margin: int = 2) -> None:
            self.half = half
            self.margin = margin
            self.max_steps = 50
            self._pos = (0, 0, 0)
            self._start = (0, 0, 0)
            self.rel_pos = (0, 0, 0)
            self._img = np.arange(388 * 388, dtype=np.uint8).reshape(388, 388)

        def reset(self, volume_id: str, start: tuple[int, int, int]) -> np.ndarray:
            self._start = start
            self._pos = start
            self.rel_pos = (0, 0, 0)
            return self._img

        def step(self, dz: int, dx: int, dy: int):
            nxt = (self._pos[0] + dz, self._pos[1] + dx, self._pos[2] + dy)
            self._pos = nxt
            self.rel_pos = (nxt[0] - self._start[0], nxt[1] - self._start[1], nxt[2] - self._start[2])
            in_b = all(abs(v) <= self.half + self.margin for v in nxt)
            if not in_b:
                return self._img, True, {"outcome": "left_area", "in_bounds": False}
            return self._img, False, {"in_bounds": True}

        def stop(self):
            return "success" if self._pos == (0, 0, 0) else "wrong_stop"

    class _FakeTable:
        vid = "vol_01"
        half = (4, 4, 4)
        dac_steps = (20, 20, 20)

        def token(self, pos):
            return np.array([0], dtype=np.int64)

    rng = random.Random(42)
    checked_steps = 0
    for cond in ("H1z", "H1z_m"):
        for ep in range(100):
            start = (rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3))
            sim_v2 = ls2.LensSimV2(_FakeTable(), max_steps=50, cond=cond)
            sim_v2.reset(start)
            adp = val2._RealImageSimAdapter(_FakeSEM(), cond=cond)
            adp.reset("vol_01", start, max_steps=50)
            for _ in range(25):
                du = (rng.randint(-2, 2), rng.randint(-1, 1), rng.randint(-1, 1))
                _, d1, _ = sim_v2.step(*du)
                _, d2, _ = adp.step(*du)
                if d1 != d2 or sim_v2.actual != adp._act:
                    raise AssertionError(
                        f"Polarity mismatch on {cond} ep={ep} du={du}: "
                        f"LensSimV2(act={sim_v2.actual}, done={d1}) vs Adapter(act={adp._act}, done={d2})"
                    )
                checked_steps += 1
                if d1:
                    break
    print(f"[ok] test_h1z_polarity_parity: 0 mismatches across 200 trajectories ({checked_steps} steps) for H1z and H1z_m")


def test_constant_frame_fail_loud() -> None:
    cases = [
        ("all_zero_u8", np.zeros((388, 388), dtype=np.uint8)),
        ("const_128_u8", np.full((388, 388), 128, dtype=np.uint8)),
        ("const_255_u8", np.full((388, 388), 255, dtype=np.uint8)),
        ("const_float", np.full((388, 388), 42.5, dtype=np.float32)),
        ("nan_frame", np.full((388, 388), np.nan, dtype=np.float32)),
        ("tiny_frame", np.zeros((10, 10), dtype=np.uint8)),
    ]
    for name, arr in cases:
        for fn_name, fn in (("compute_physics_metrics", ctl.compute_physics_metrics), ("pcp.describe", pcp.describe)):
            raised = False
            try:
                fn(arr)
            except ValueError:
                raised = True
            if not raised:
                raise AssertionError(f"{fn_name} did not raise ValueError on {name}")
    print(f"[ok] test_constant_frame_fail_loud: {len(cases) * 2}/{len(cases) * 2} invalid/constant cases raised ValueError")


def main() -> int:
    test_pair_memo_recycled_objects()
    test_h1z_polarity_parity()
    test_constant_frame_fail_loud()
    print("ALL FIX REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
