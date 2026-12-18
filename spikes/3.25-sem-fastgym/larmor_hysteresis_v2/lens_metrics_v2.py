"""Hardware-faithful SEM settling wall-time metrics & day-cluster CIs (stdlib only).

Implements:
1. Actual Hitachi SU7000 FE-SEM DAC settling wall time (from upstream
   ``scripts/afas_rl_v2.py:396-404``):

       t_settle_axis(d_dac, mag) = clip(0.15 + 0.005 * |d_dac| * max(1.0, mag / 25000.0), 0.15, 2.0)

   - **Parallel DAC settling** (real SEM electronics: Z, X, Y DACs settle
     concurrently): ``sum_t max_{k: du_k != 0} t_settle_axis(|du_k| * step_k, mag)``.
   - **Serial DAC settling** (conservative upper bound):
     ``sum_t sum_{k: du_k != 0} t_settle_axis(|du_k| * step_k, mag)``.
   - **Inductance-weighted Parallel settling** (iron-core Z objective vs
     air-core X/Y stigmator coil inductance ratio ``tau_Z / tau_XY = 10``):
     X/Y settling scaled by ``0.1`` relative to Z.
   - Total episode wall time at ``t_acq = 0.50 s`` per frame acquisition:
     ``T_total = t_acq * N_steps + T_settle``.

2. Legacy linear settling-weighted wall-time scenarios (``lens_metrics.py``)
   for backward-compatible comparison:
   ``T / t_acq = N_steps + (alpha / t_acq) * L1 + (beta / t_acq) * N_rev``.

3. Day-cluster bootstrap CIs (10,000 resamples of acquisition days with
   replacement, ``random.Random(0)``), explicitly annotating ``N_days = 2`` on
   Blind-14, ``N_days = 5`` on Train-26, and ``N_days = 7`` on Full-40.
"""

from __future__ import annotations

import math
import random
from typing import Any

T_ACQ_S = 0.50
SETTLE_T_MIN = 0.15
SETTLE_ALPHA = 0.005  # exact upstream scripts/afas_rl_v2.py:88
SETTLE_MAX = 2.0
COIL_INDUCTANCE_RATIO = 10.0  # tau_Z / tau_XY (iron-core objective vs air-core stigmator)

# Volume hardware parameters from data/sem_fastgym_v1/volumes.csv (step_dz, step_dsx, step_dsy, mag, day)
# Volumes 1..7 have magnification='NA' in volumes.csv; upstream afas_rl_v2.py defaults NA -> 25000.0.
VOLUME_META: dict[int, tuple[float, float, float, float, str]] = {
    1: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    2: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    3: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    4: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    5: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    6: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    7: (20.0, 60.0, 60.0, 25000.0, "2026-03-29"),
    8: (40.0, 60.0, 60.0, 20000.0, "2026-04-03"),
    9: (40.0, 60.0, 60.0, 20000.0, "2026-04-03"),
    10: (40.0, 60.0, 60.0, 3500.0, "2026-04-03"),
    11: (80.0, 180.0, 180.0, 3500.0, "2026-04-03"),
    12: (80.0, 180.0, 180.0, 25000.0, "2026-04-03"),
    13: (80.0, 180.0, 180.0, 25000.0, "2026-04-03"),
    14: (15.0, 15.0, 15.0, 30000.0, "2026-08-24"),
    15: (15.0, 15.0, 15.0, 35000.0, "2026-08-24"),
    16: (15.0, 15.0, 15.0, 10000.0, "2026-08-27"),
    17: (15.0, 15.0, 15.0, 10000.0, "2026-08-27"),
    18: (15.0, 15.0, 15.0, 18000.0, "2026-10-08"),
    19: (15.0, 15.0, 15.0, 18000.0, "2026-10-08"),
    20: (15.0, 15.0, 15.0, 18000.0, "2026-10-08"),
    21: (15.0, 15.0, 15.0, 18000.0, "2026-10-08"),
    22: (15.0, 15.0, 15.0, 18000.0, "2026-10-08"),
    23: (12.0, 12.0, 12.0, 25000.0, "2026-10-08"),
    24: (10.0, 10.0, 10.0, 25000.0, "2026-10-08"),
    25: (20.0, 20.0, 20.0, 15000.0, "2026-10-29"),
    26: (30.0, 30.0, 30.0, 10000.0, "2026-10-29"),
    27: (30.0, 30.0, 30.0, 15000.0, "2026-10-29"),
    28: (30.0, 30.0, 30.0, 10000.0, "2026-10-29"),
    29: (30.0, 30.0, 30.0, 10000.0, "2026-10-29"),
    30: (30.0, 30.0, 30.0, 10000.0, "2026-10-29"),
    31: (30.0, 30.0, 30.0, 15000.0, "2026-10-29"),
    32: (30.0, 30.0, 30.0, 30000.0, "2026-10-31"),
    33: (15.0, 15.0, 15.0, 30000.0, "2026-10-31"),
    34: (10.0, 10.0, 10.0, 30000.0, "2026-10-31"),
    35: (40.0, 40.0, 40.0, 10000.0, "2026-10-31"),
    36: (30.0, 30.0, 30.0, 10000.0, "2026-10-31"),
    37: (8.0, 8.0, 8.0, 40000.0, "2026-10-31"),
    38: (40.0, 40.0, 40.0, 5000.0, "2026-10-31"),
    39: (40.0, 40.0, 40.0, 5000.0, "2026-10-31"),
    40: (20.0, 20.0, 20.0, 20000.0, "2026-10-31"),
}

BLIND14 = frozenset(range(18, 32))
TRAIN26 = frozenset(v for v in range(1, 41) if v not in BLIND14)
FULL40 = frozenset(range(1, 41))
SPLITS = {"blind14": BLIND14, "train26": TRAIN26, "full40": FULL40}

DAYS_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "blind14": ("2026-10-08", "2026-10-29"),
    "train26": ("2026-03-29", "2026-04-03", "2026-08-24", "2026-08-27", "2026-10-31"),
    "full40": (
        "2026-03-29",
        "2026-04-03",
        "2026-08-24",
        "2026-08-27",
        "2026-10-08",
        "2026-10-29",
        "2026-10-31",
    ),
}

VOL_DAY: dict[int, str] = {v: meta[4] for v, meta in VOLUME_META.items()}

LINEAR_SCENARIOS: dict[str, tuple[float, float]] = {
    "zero": (0.0, 0.0),
    "mild": (0.02, 0.25),
    "moderate": (0.05, 0.50),
    "heavy": (0.10, 1.00),
    "severe": (0.25, 2.00),
}


def su7000_axis_settle_s(delta_dac: float, mag: float) -> float:
    """Hitachi SU7000 single-axis DAC settling delay in seconds (afas_rl_v2.py:396-404)."""
    d = abs(float(delta_dac))
    if d == 0.0:
        return 0.0
    mag_scalar = max(1.0, float(mag) / 25000.0)
    return min(SETTLE_MAX, max(SETTLE_T_MIN, SETTLE_T_MIN + SETTLE_ALPHA * d * mag_scalar))


def su7000_episode_times_ms(
    moves: list[tuple[int, int, int]],
    steps: int,
    vol_id: int,
    t_acq: float = T_ACQ_S,
) -> tuple[int, int, int]:
    """Return (parallel_total_ms, serial_total_ms, ind_parallel_total_ms) for one episode.

    - parallel_total_ms: all 3 DACs settle in parallel with identical SU7000 delay law.
    - serial_total_ms: all 3 DACs settle serially (upper bound).
    - ind_parallel_total_ms: parallel settling with coil inductance ratio
      ``tau_Z / tau_XY = 10`` (air-core stigmator coils 10x faster than iron-core Z).
    """
    dz_s, dx_s, dy_s, mag, _ = VOLUME_META[int(vol_id)]
    par_s = 0.0
    ser_s = 0.0
    ind_s = 0.0
    for dz, dx, dy in moves:
        tz = su7000_axis_settle_s(dz * dz_s, mag) if dz != 0 else 0.0
        tx = su7000_axis_settle_s(dx * dx_s, mag) if dx != 0 else 0.0
        ty = su7000_axis_settle_s(dy * dy_s, mag) if dy != 0 else 0.0
        if tz or tx or ty:
            ser_s += tz + tx + ty
            par_s += max(tz, tx, ty)
            ind_s += max(tz, tx / COIL_INDUCTANCE_RATIO, ty / COIL_INDUCTANCE_RATIO)
    acq_s = float(steps) * float(t_acq)
    return (
        int(round(1000.0 * (acq_s + par_s))),
        int(round(1000.0 * (acq_s + ser_s))),
        int(round(1000.0 * (acq_s + ind_s))),
    )


def linear_hit(oc: int, steps: int, l1: int, rev: int, alpha: float, beta: float, budget: int) -> bool:
    """Legacy linear settling hit at equal wall-time budget B (exact integer x100)."""
    a100 = int(round(alpha * 100))
    b100 = int(round(beta * 100))
    return oc == 0 and (100 * steps + a100 * l1 + b100 * rev <= 100 * budget)


def day_cluster_bootstrap(
    day_counts_a: dict[str, tuple[int, int]],
    day_counts_b: dict[str, tuple[int, int]] | None = None,
    days: tuple[str, ...] | None = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Day-cluster bootstrap CI (10,000 resamples of recording days with replacement).

    If ``day_counts_b`` is None, returns pooled exact% and 95% CI for A alone.
    If ``day_counts_b`` is provided, returns pooled difference ``(A - B)`` in
    percentage points and 95% CI, plus per-day values.
    Explicitly records ``n_days`` and a low-cluster warning when ``n_days < 5``.
    """
    use_days = tuple(days) if days is not None else tuple(sorted(day_counts_a.keys()))
    n_days = len(use_days)
    rng = random.Random(seed)

    def _pooled(indices: list[int], counts: dict[str, tuple[int, int]]) -> float:
        ok = sum(counts[use_days[i]][0] for i in indices)
        tot = sum(counts[use_days[i]][1] for i in indices)
        return 100.0 * ok / max(1, tot)

    all_idx = list(range(n_days))
    per_day: dict[str, float] = {}
    if day_counts_b is None:
        point = _pooled(all_idx, day_counts_a)
        for d in use_days:
            ok, tot = day_counts_a[d]
            per_day[d] = round(100.0 * ok / max(1, tot), 2)
        samples = sorted(_pooled([rng.randrange(n_days) for _ in range(n_days)], day_counts_a) for _ in range(n_boot))
    else:
        point = _pooled(all_idx, day_counts_a) - _pooled(all_idx, day_counts_b)
        for d in use_days:
            oka, tota = day_counts_a[d]
            okb, totb = day_counts_b[d]
            per_day[d] = round(100.0 * oka / max(1, tota) - 100.0 * okb / max(1, totb), 2)
        samples = sorted(
            _pooled(idx, day_counts_a) - _pooled(idx, day_counts_b)
            for idx in ([rng.randrange(n_days) for _ in range(n_days)] for _ in range(n_boot))
        )

    lo = samples[int(math.floor(0.025 * n_boot))]
    hi = samples[int(math.ceil(0.975 * n_boot)) - 1]
    out: dict[str, Any] = {
        "n_days": n_days,
        "point_pct": round(point, 2),
        "ci95_lo": round(lo, 2),
        "ci95_hi": round(hi, 2),
        "per_day": per_day,
    }
    if n_days < 5:
        out["note"] = f"N_days={n_days} clusters only (discrete cluster bootstrap; interpret with 7-day LODO CV)"
    return out
