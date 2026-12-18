#!/usr/bin/env python3
"""Generate all three paper-style judge figures for Challenge 3.25 from raw logs and unmodified micrographs.

Follows submission_pack/figures/FIGURE_PLAN.md:
  1. fig1_system_diagram.png       - Paper-style visual pipeline with real Volume 31 thumbnails & colorbars
  2. fig2_micrograph_sidebyside.png - Unmodified Hitachi SU7000 micrographs on median-gain Volume 31
  3. fig3_headline_comparison.png  - Headline exact-optimum success + 95% paired volume bootstrap intervals

All figures share the Okabe-Ito color-blind-safe palette and DejaVu Sans typography,
contain zero text banners or suptitles (numbered captions live in SUMMARY_2PAGE.md),
and export at 450 dpi. Each figure is authored at the width it is printed in the one-column
summary (A4, 1.8 cm margins, text width 6.85 in), and _check_print_fonts() raises if any
label would print below 7 pt.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import gzip
import json
import os
import random
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
OUT_DIR = HERE / "figures"

# Consistent Okabe-Ito color-blind-safe palette
C_BLUE = "#0072B2"      # Blur-Jump with PhysicsAFAS polish (ours, 0 neural weights)
C_TEAL = "#009E73"      # Unified controller / verified peak
C_VERM = "#D55E00"      # Organizer quadratic line search
C_SLATE = "#59656F"     # Start input / neutral reference
C_MAG = "#CC79A7"       # Organizer RL + same PhysicsAFAS polish
C_AMBER = "#B87A00"     # Accent for Stage 3 structure-tensor polish
C_PURPLE = "#6B4696"    # Budget switch accent
C_DARK = "#1F2933"      # Primary text
C_MUTED = "#4B5563"     # Secondary text
C_GRID = "#E5E7EB"      # Subtle gridlines

T14_VOLS = list(range(18, 32))
CAPS = (50, 25, 15)


def _r1(val: float) -> str:
    d2 = Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return str(d2.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


TEXT_W_IN = 6.85       # A4 text width with 1.8 cm margins (one-column summary)
MIN_PRINT_PT = 7.0
SAVE_DPI = 450        # 450 dpi so the 1080p video can zoom into a figure without upscaling much


def _check_print_fonts(fig: plt.Figure, print_w_in: float) -> float:
    """Raise if any visible text would print below MIN_PRINT_PT when the figure is placed at print_w_in."""
    import matplotlib.text as mtext

    fig.canvas.draw()
    scale = print_w_in / fig.get_figwidth()
    sizes = [
        t.get_fontsize() * scale
        for t in fig.findobj(mtext.Text)
        if t.get_visible() and t.get_text().strip() and t.get_window_extent().width > 0
    ]
    smallest = min(sizes)
    if smallest < MIN_PRINT_PT - 1e-9:
        raise SystemExit(f"figure text prints at {smallest:.2f} pt (< {MIN_PRINT_PT} pt) at {print_w_in} in width")
    return smallest


def _setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.8,
            "xtick.color": C_DARK,
            "ytick.color": C_DARK,
            "text.color": C_DARK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _load_meta() -> dict[int, dict[str, str | int]]:
    meta: dict[int, dict[str, str | int]] = {}
    with (SPIKE / "logs" / "volumes_meta.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            v = int(r["volume_id"][4:])
            meta[v] = {
                "volume_id": r["volume_id"],
                "date": r["acquired_date"],
                "dz": int(r["step_dz_dac"]),
                "dx": int(r["step_dsx_dac"]),
                "dy": int(r["step_dsy_dac"]),
                "mag": r["magnification_x"],
            }
    return meta


def _load_episode_counts(
    gz_path: Path,
) -> tuple[
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int, int, int], tuple[int, int, tuple[int, int, int]]],
]:
    pv: dict[tuple[int, int], list[int]] = collections.defaultdict(lambda: [0, 0])
    ep50: dict[tuple[int, int, int, int], tuple[int, int, tuple[int, int, int]]] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cap = int(r["cap"])
            v = int(r["vol"])
            ok = int(r["oc"]) == 0
            pv[(cap, v)][0] += int(ok)
            pv[(cap, v)][1] += 1
            if cap == 50 and v in T14_VOLS:
                ep50[(v, int(r["sz"]), int(r["sx"]), int(r["sy"]))] = (
                    int(r["oc"]),
                    int(r["steps"]),
                    (int(r["fz"]), int(r["fx"]), int(r["fy"])),
                )
    return pv, ep50


def _load_qls_raw(
    meta: dict[int, dict[str, str | int]],
) -> tuple[
    dict[tuple[int, int], list[float]],
    dict[tuple[int, int, int, int], tuple[str, int, int, tuple[int, int, int], int]],
]:
    pv: dict[tuple[int, int], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    ep50: dict[tuple[int, int, int, int], tuple[str, int, int, tuple[int, int, int], int]] = {}
    pattern = str(SPIKE / "organizer_baselines" / "logs" / "upstream" / "quadratic_line_search" / "fold*" / "eval_val_final.csv")
    for fn in sorted(glob.glob(pattern)):
        with open(fn, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                v = int(r["grid_id"][4:])
                ok = 1.0 if r["outcome"] == "success" else 0.0
                pv[(50, v)][0] += ok
                pv[(50, v)][1] += 1.0
                if v in T14_VOLS:
                    dz, dx, dy = int(meta[v]["dz"]), int(meta[v]["dx"]), int(meta[v]["dy"])
                    sz = int(r["start_z"]) // dz
                    sx = int(r["start_x"]) // dx
                    sy = int(r["start_y"]) // dy
                    fz = int(r["final_iz"]) - 4
                    fx = int(r["final_ix"]) - 4
                    fy = int(r["final_iy"]) - 4
                    ep50[(v, sz, sx, sy)] = (r["outcome"], int(r["frames"]), int(r["steps"]), (fz, fx, fy), int(r["final_distance"]))
        bc_path = fn.replace("eval_val_final.csv", "budget_curve.json")
        bc = json.loads(Path(bc_path).read_text(encoding="utf-8"))
        for cap in (25, 15):
            for gid, rate in bc[str(cap)]["per_grid_success"].items():
                v = int(gid[4:])
                n = pv[(50, v)][1]
                pv[(cap, v)] = [rate * n, n]
    return pv, ep50


def _load_rl_oos_t14() -> dict[str, dict[tuple[int, int], list[int]]]:
    out: dict[str, dict[tuple[int, int], list[int]]] = {
        "rl_rtb_oos": collections.defaultdict(lambda: [0, 0]),
        "rl_oos_phys_polish": collections.defaultdict(lambda: [0, 0]),
    }
    path = SPIKE / "fairness_rl_polish" / "logs" / "rl_oos_polish_test14_per_volume.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            arm = r["arm"]
            if arm in out:
                cap, v = int(r["cap"]), int(r["vol"])
                out[arm][(cap, v)] = [int(r["exact"]), int(r["n"])]
    return out


def _load_h0_other_baselines() -> dict[str, dict[tuple[int, int], list[int]]]:
    for p in (str(SPIKE), str(SPIKE / "deepfocus5_loso")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import replay as R

    D = R.Data()
    b_lm = sorted({m for m, _ in D.agg if m.startswith("beacon:") and m.endswith(":rtb_lm")})
    out: dict[str, dict[tuple[int, int], list[int]]] = {
        "mapfost": collections.defaultdict(lambda: [0, 0]),
        "beacon": collections.defaultdict(lambda: [0, 0]),
        "df5_rtb": collections.defaultdict(lambda: [0, 0]),
    }
    for cap in CAPS:
        ch_map = R.choose(D, cap, lambda s: R.mapfost_cands(s, "rtb"))
        ch_bea = R.choose(D, cap, lambda _: b_lm)
        for v in T14_VOLS:
            vid = f"vol_{v:02d}"
            sess = D.session[vid]
            am = D.agg[(ch_map[sess], cap)][vid]
            ab = D.agg[(ch_bea[sess], cap)][vid]
            out["mapfost"][(cap, v)] = [int(am["success"]), int(am["n"])]
            out["beacon"][(cap, v)] = [int(ab["success"]), int(ab["n"])]

    df5_counts: dict[tuple[int, int], list[int]] = collections.defaultdict(lambda: [0, 0])
    with gzip.open(SPIKE / "deepfocus5_loso" / "logs" / "deepfocus5_episodes.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cap, v = int(r["cap"]), int(r["volume"])
            if v in T14_VOLS:
                df5_counts[(cap, v)][0] += int(r["df5:all:rtb"].startswith("S"))
                df5_counts[(cap, v)][1] += 1
    out["df5_rtb"] = df5_counts
    return out


def _pooled_pct(
    pv: dict[tuple[int, int], list[float]] | dict[tuple[int, int], list[int]],
    cap: int,
    vols: list[int],
) -> float:
    s = sum(pv[(cap, v)][0] for v in vols)
    n = sum(pv[(cap, v)][1] for v in vols)
    return 100.0 * s / n


def _paired_vol_boot(
    pa: dict[tuple[int, int], list[float]] | dict[tuple[int, int], list[int]],
    pb: dict[tuple[int, int], list[float]] | dict[tuple[int, int], list[int]],
    cap: int,
    vols: list[int],
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Pooled paired volume bootstrap matching replay_larmor_v2.py / replay_orgbase.py."""
    va = [(pa[(cap, v)][0], pa[(cap, v)][1]) for v in vols]
    vb = [(pb[(cap, v)][0], pb[(cap, v)][1]) for v in vols]
    pt = 100.0 * (sum(x[0] for x in va) / sum(x[1] for x in va) - sum(x[0] for x in vb) / sum(x[1] for x in vb))
    rng = random.Random(seed)
    k = len(vols)
    diffs = []
    for _ in range(n_boot):
        idxs = [rng.randrange(k) for _ in range(k)]
        sa = sum(va[i][0] for i in idxs)
        na = sum(va[i][1] for i in idxs)
        sb = sum(vb[i][0] for i in idxs)
        nb = sum(vb[i][1] for i in idxs)
        diffs.append(100.0 * (sa / na - sb / nb))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot) - 1]
    return pt, lo, hi


def _pick_median_sample(
    pcp_pv: dict[tuple[int, int], list[int]],
    pcp_ep50: dict[tuple[int, int, int, int], tuple[int, int, tuple[int, int, int]]],
    qls_pv: dict[tuple[int, int], list[float]],
    qls_ep50: dict[tuple[int, int, int, int], tuple[str, int, int, tuple[int, int, int], int]],
) -> dict[str, object]:
    vol_gains = []
    for v in T14_VOLS:
        p = 100.0 * pcp_pv[(50, v)][0] / pcp_pv[(50, v)][1]
        q = 100.0 * qls_pv[(50, v)][0] / qls_pv[(50, v)][1]
        vol_gains.append((p - q, v, p, q))
    vol_gains.sort()
    med_gain, med_v, med_p, med_q = vol_gains[len(vol_gains) // 2]

    cands = []
    for (v, sz, sx, sy), (poc, pst, pf) in sorted(pcp_ep50.items()):
        if v != med_v or poc != 0:
            continue
        qoc, qfr, qst, qf, qd = qls_ep50[(v, sz, sx, sy)]
        if qoc != "success" and all(abs(c) <= 4 for c in qf):
            cands.append((abs(sz) + abs(sx) + abs(sy), (sz, sx, sy), pst, pf, qoc, qfr, qst, qf, qd))
    cands.sort()
    pick_idx = (len(cands) - 1) // 2
    start_l1, start_pos, pcp_steps, pcp_fin, q_oc, q_frames, q_steps, q_fin, q_dist = cands[pick_idx]
    return {
        "med_v": med_v,
        "med_gain": med_gain,
        "med_p": med_p,
        "med_q": med_q,
        "pick_idx": pick_idx,
        "n_cands": len(cands),
        "start_l1": start_l1,
        "start_pos": start_pos,
        "pcp_steps": pcp_steps,
        "pcp_fin": pcp_fin,
        "q_oc": q_oc,
        "q_frames": q_frames,
        "q_steps": q_steps,
        "q_fin": q_fin,
        "q_dist": q_dist,
    }


def _load_png(vol_dir: Path, pt: tuple[int, int, int], dz: int, dx: int, dy: int) -> np.ndarray:
    fp = vol_dir / f"img_Z{pt[0]*dz}_X{pt[1]*dx}_Y{pt[2]*dy}.png"
    if not fp.is_file():
        raise FileNotFoundError(f"Missing raw micrograph: {fp}")
    return np.asarray(Image.open(fp).convert("L"), dtype=np.uint8)


def _add_scalebar(ax: plt.Axes, length_px: int = 100, label: str = "100 px", fontsize: float = 7.4) -> None:
    ax.plot([268, 268 + length_px], [362, 362], color="white", lw=2.3, solid_capstyle="butt")
    ax.text(
        268 + length_px / 2,
        347,
        label,
        color="white",
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="black", alpha=0.58, edgecolor="none"),
    )


def make_fig1_system_diagram(
    data_root: Path,
    meta: dict[int, dict[str, str | int]],
    sample: dict[str, object],
) -> Path:
    """Figure 1: Nature-Methods-style visual pipeline with real Volume 31 thumbnails and colorbars."""
    for p in (str(SPIKE), str(SPIKE / "pcp_fusion")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import controller as phys_ctl
    import vendor_pcp_c3_065f6f2 as pcp

    med_v = int(sample["med_v"])
    start_pos = tuple(sample["start_pos"])  # (-2, 4, -4)
    fin_pos = tuple(sample["pcp_fin"])      # (0, 0, 0)
    m = meta[med_v]
    dz, dx, dy = int(m["dz"]), int(m["dx"]), int(m["dy"])
    vol_dir = data_root / f"vol_{med_v:02d}"

    # 1. Real start micrograph, focus probe (+2z), and optimum micrograph
    img_start = _load_png(vol_dir, start_pos, dz, dx, dy)
    img_probe = _load_png(vol_dir, (start_pos[0] + 2, start_pos[1], start_pos[2]), dz, dx, dy)
    img_opt = _load_png(vol_dir, fin_pos, dz, dx, dy)

    # 2. Real polar Fourier log-spectral ratio (47 radial bins x 12 orientation bins)
    spec0, nf0 = pcp.describe(img_start)
    spec1, nf1 = pcp.describe(img_probe)
    s0 = np.maximum(spec0 / max(float(nf0), 1e-6), 1e-3)
    s1 = np.maximum(spec1 / max(float(nf1), 1e-6), 1e-3)
    log_ratio = np.log(s1 / s0)  # shape (47, 12)

    # 3. Real 9x9 (z, x) slice at y=0 of PhysicsAFAS multi-scale structure-tensor score
    st_grid = np.zeros((9, 9), dtype=np.float64)
    for iz, z in enumerate(range(-4, 5)):
        for ix, x in enumerate(range(-4, 5)):
            st_grid[ix, iz] = phys_ctl.compute_physics_metrics(_load_png(vol_dir, (z, x, 0), dz, dx, dy)).score

    out_path = OUT_DIR / "fig1_system_diagram.png"
    fig = plt.figure(figsize=(TEXT_W_IN, 3.20 * TEXT_W_IN / 9.6), dpi=300, facecolor="white")  # 9.6 x 3.2 layout units, printed at full text width

    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 9.6)
    bg.set_ylim(0, 3.20)
    bg.axis("off")

    card_w = 1.68
    gap = 0.25
    x_starts = [0.10 + i * (card_w + gap) for i in range(5)]
    card_y = 0.84
    card_h = 2.26

    stage_meta = [
        ("a", "Raw input", C_SLATE, "#F8F9FA"),
        ("b", "Fourier ratio", C_BLUE, "#F2F8FC"),
        ("c", "Blur-model jump", C_TEAL, "#F1FAF7"),
        ("d", "Sharpness polish", C_AMBER, "#FDF9F0"),
        ("e", "Sharp focus", C_TEAL, "#F1FAF7"),
    ]

    for x0, (plet, title, col, tint) in zip(x_starts, stage_meta):
        card = FancyBboxPatch(
            (x0, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=tint,
            edgecolor=col,
            linewidth=1.25,
            zorder=1,
        )
        bg.add_patch(card)
        bg.text(x0 + 0.08, card_y + card_h - 0.16, plet, ha="left", va="center", fontsize=8.5, fontweight="bold", color=C_DARK, zorder=3)
        bg.text(x0 + 0.24, card_y + card_h - 0.16, title, ha="left", va="center", fontsize=7.0, fontweight="bold", color=col, zorder=3)

    # Forward arrows between stages b->c->d->e (panel a routes cleanly through Budget switch below)
    for i in (1, 2, 3):
        xs = x_starts[i] + card_w + 0.03
        xe = x_starts[i + 1] - 0.03
        ym = card_y + card_h * 0.48
        bg.add_patch(
            FancyArrowPatch(
                (xs, ym),
                (xe, ym),
                arrowstyle="-|>,head_length=4.8,head_width=2.8",
                color=C_DARK,
                lw=1.35,
                zorder=4,
            )
        )

    def _card_axes(i: int, pad_l: float, pad_r: float, pad_b: float, pad_t: float) -> plt.Axes:
        x0 = x_starts[i]
        return fig.add_axes(
            [
                (x0 + pad_l) / 9.6,
                (card_y + pad_b) / 3.20,
                (card_w - pad_l - pad_r) / 9.6,
                (card_h - pad_b - pad_t) / 3.20,
            ]
        )

    # Panel a: Real unmodified blurry start micrograph
    ax_a = _card_axes(0, 0.11, 0.11, 0.16, 0.36)
    ax_a.imshow(img_start, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_edgecolor(C_SLATE)
        sp.set_linewidth(1.1)
    _add_scalebar(ax_a, fontsize=7.0)

    # Panel b: Real 47 x 12 polar Fourier log-spectral ratio + compact colorbar
    ax_b = _card_axes(1, 0.40, 0.42, 0.50, 0.36)
    im_b = ax_b.imshow(
        log_ratio,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-2.4,
        vmax=2.4,
        extent=[0, 180, 1, 47],
        interpolation="nearest",
    )
    ax_b.set_xticks([0, 90, 180])
    ax_b.set_yticks([10, 28, 46])
    ax_b.tick_params(labelsize=7.0, pad=1.5, length=2.5)
    ax_b.set_xlabel("Angle (°)", fontsize=7.0, labelpad=1.5)
    ax_b.set_ylabel("Radial bin", fontsize=7.0, labelpad=1.5)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(C_BLUE)
        sp.set_linewidth(0.9)
    cax_b = fig.add_axes([(x_starts[1] + card_w - 0.36) / 9.6, (card_y + 0.50) / 3.20, 0.055 / 9.6, (card_h - 0.86) / 3.20])
    cb_b = fig.colorbar(im_b, cax=cax_b, ticks=[-2, 0, 2])
    cb_b.ax.tick_params(labelsize=7.0, pad=1.0, length=2.0)

    # Panel c: Schematic 2D (z, x) projection over real Volume 31 sharpness contours
    ax_c = _card_axes(2, 0.46, 0.10, 0.50, 0.36)
    z_lin = np.arange(-4, 5)
    x_lin = np.arange(-4, 5)
    ax_c.contour(z_lin, x_lin, st_grid, levels=5, colors="#CBD5E1", linewidths=0.75, zorder=1)
    sz0, sx0 = int(start_pos[0]), int(start_pos[1])
    qz, qx = int(sample["q_fin"][0]), int(sample["q_fin"][1])
    # Schematic initial focus probe -> 3D jump -> local polish waypoints (from logged live episode)
    ax_c.plot([sz0, 0], [sx0, sx0], color=C_BLUE, lw=1.45, linestyle=":", zorder=3)
    ax_c.annotate(
        "",
        xy=(0, -1),
        xytext=(0, sx0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22", color=C_TEAL, lw=1.85),
        zorder=4,
    )
    ax_c.annotate(
        "",
        xy=(0, 0),
        xytext=(0, -1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.20", color=C_AMBER, lw=1.7),
        zorder=4,
    )
    # Organizer 1D line search final stop on the exact same start (q_fin = (-4, +4))
    ax_c.plot([sz0, qz], [sx0, qx], color=C_VERM, lw=1.4, linestyle="--", alpha=0.90, zorder=2)
    ax_c.scatter([qz], [qx], color=C_VERM, marker="x", s=34, linewidths=1.7, zorder=5)
    ax_c.scatter([sz0], [sx0], color=C_SLATE, s=26, zorder=5)
    ax_c.scatter([0], [0], color=C_TEAL, marker="*", s=68, edgecolors="white", linewidths=0.5, zorder=6)
    ax_c.set_xlim(-4.5, 4.5)
    ax_c.set_ylim(-4.5, 4.5)
    ax_c.set_xticks([-4, 0, 4])
    ax_c.set_yticks([-4, 0, 4])
    ax_c.tick_params(labelsize=7.0, pad=1.5, length=2.5)
    ax_c.set_xlabel("Focus z (steps)", fontsize=7.0, labelpad=1.5)
    ax_c.set_ylabel("Stig. x (steps)", fontsize=7.0, labelpad=1.5)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(C_TEAL)
        sp.set_linewidth(0.9)

    # Panel d: Real 9x9 (z, x) PhysicsAFAS structure-tensor sharpness peak map + compact colorbar
    ax_d = _card_axes(3, 0.46, 0.40, 0.50, 0.36)
    im_d = ax_d.imshow(
        st_grid,
        origin="lower",
        cmap="cividis",
        extent=[-4.5, 4.5, -4.5, 4.5],
        interpolation="nearest",
    )
    ax_d.scatter([1, -1, 0, 0], [0, 0, 1, -1], facecolors="none", edgecolors="white", s=24, linewidths=1.1, zorder=4)
    ax_d.scatter([0], [0], color="white", marker="*", s=58, edgecolors=C_DARK, linewidths=0.45, zorder=5)
    ax_d.set_xticks([-4, 0, 4])
    ax_d.set_yticks([-4, 0, 4])
    ax_d.tick_params(labelsize=7.0, pad=1.5, length=2.5)
    ax_d.set_xlabel("Focus z (steps)", fontsize=7.0, labelpad=1.5)
    ax_d.set_ylabel("Stig. x (steps)", fontsize=7.0, labelpad=1.5)
    for sp in ax_d.spines.values():
        sp.set_edgecolor(C_AMBER)
        sp.set_linewidth(0.9)
    fig.canvas.draw()
    pos_d = ax_d.get_position()
    cax_d = fig.add_axes([pos_d.x1 + 0.004, pos_d.y0, 0.055 / 9.6, pos_d.height])
    cb_d = fig.colorbar(im_d, cax=cax_d, ticks=[3.5, 4.3, 5.1])
    cb_d.ax.tick_params(labelsize=7.0, pad=1.0, length=2.0)

    # Panel e: Real unmodified crisp optimum micrograph
    ax_e = _card_axes(4, 0.11, 0.11, 0.16, 0.36)
    ax_e.imshow(img_opt, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_e.set_xticks([])
    ax_e.set_yticks([])
    for sp in ax_e.spines.values():
        sp.set_edgecolor(C_TEAL)
        sp.set_linewidth(1.2)
    _add_scalebar(ax_e, fontsize=7.0)

    # Clean bottom budget-switch branch directly fed from Panel a (Raw SEM input)
    pill_y = 0.14
    pill_h = 0.38
    p1_x, p1_w = x_starts[0] + 0.19, 1.30
    bg.add_patch(
        FancyBboxPatch(
            (p1_x, pill_y),
            p1_w,
            pill_h,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor="#F4EFFA",
            edgecolor=C_PURPLE,
            linewidth=1.15,
            zorder=2,
        )
    )
    bg.text(p1_x + p1_w / 2, pill_y + pill_h / 2, "Budget switch", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_PURPLE)

    # Vertical arrow from Panel a straight down into Budget switch
    a_cx = x_starts[0] + card_w / 2
    bg.add_patch(
        FancyArrowPatch(
            (a_cx, card_y - 0.02),
            (a_cx, pill_y + pill_h + 0.03),
            arrowstyle="-|>,head_length=4.4,head_width=2.6",
            color=C_DARK,
            lw=1.3,
            zorder=3,
        )
    )

    # Arrow Budget switch -> up into Panel b (< 20 frames: zero-weight Blur-Jump)
    b_cx = x_starts[1] + card_w * 0.45
    bg.add_patch(
        FancyArrowPatch(
            (p1_x + p1_w * 0.78, pill_y + pill_h + 0.02),
            (b_cx, card_y - 0.03),
            connectionstyle="arc3,rad=-0.18",
            arrowstyle="-|>,head_length=4.4,head_width=2.6",
            color=C_BLUE,
            lw=1.25,
            zorder=3,
        )
    )
    bg.text(2.30, 0.68, "< 20 frames", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_BLUE)

    # Trained jump CNN pill under panel c (for >= 20 frames)
    p2_x, p2_w = x_starts[2] + 0.09, 1.50
    bg.add_patch(
        FancyBboxPatch(
            (p2_x, pill_y),
            p2_w,
            pill_h,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor="#F4EFFA",
            edgecolor=C_PURPLE,
            linewidth=1.15,
            linestyle="--",
            zorder=2,
        )
    )
    bg.text(p2_x + p2_w / 2, pill_y + pill_h / 2, "Trained network", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_PURPLE)

    # Arrow Budget switch -> Trained jump CNN (>= 20 frames)
    bg.add_patch(
        FancyArrowPatch(
            (p1_x + p1_w + 0.03, pill_y + pill_h / 2),
            (p2_x - 0.03, pill_y + pill_h / 2),
            arrowstyle="-|>,head_length=4.4,head_width=2.6",
            color=C_PURPLE,
            lw=1.2,
            linestyle="--",
            zorder=3,
        )
    )
    bg.text((p1_x + p1_w + p2_x) / 2, pill_y + pill_h / 2 + 0.12, "≥ 20 frames", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_PURPLE)

    # Arrow Trained jump CNN -> up into Physics polish
    d_cx = x_starts[3] + card_w * 0.45
    bg.add_patch(
        FancyArrowPatch(
            (p2_x + p2_w + 0.03, pill_y + pill_h * 0.55),
            (d_cx, card_y - 0.03),
            connectionstyle="arc3,rad=0.18",
            arrowstyle="-|>,head_length=4.4,head_width=2.6",
            color=C_PURPLE,
            lw=1.2,
            linestyle="--",
            zorder=3,
        )
    )
    bg.text(6.15, 0.28, "≥ 38 frames", ha="left", va="center", fontsize=7.0, fontweight="bold", color=C_PURPLE)

    # Arrow Trained jump CNN -> up into panel c (20-37 frames: reach-clipped warm start ahead of Blur-Jump)
    w_cx = p2_x + p2_w / 2
    bg.add_patch(
        FancyArrowPatch(
            (w_cx, pill_y + pill_h + 0.02),
            (w_cx, card_y - 0.03),
            arrowstyle="-|>,head_length=4.4,head_width=2.6",
            color=C_PURPLE,
            lw=1.2,
            linestyle="--",
            zorder=3,
        )
    )
    bg.text(w_cx - 0.06, (pill_y + pill_h + card_y) / 2, "20–37: warm start", ha="right", va="center", fontsize=7.0, fontweight="bold", color=C_PURPLE)

    # Compact legend on bottom right for panel c markers
    leg_x = x_starts[4] - 0.32
    bg.plot([leg_x, leg_x + 0.25], [0.46, 0.46], color=C_TEAL, lw=1.8)
    bg.text(leg_x + 0.31, 0.46, "3D jump (this method)", ha="left", va="center", fontsize=7.0, color=C_DARK)
    bg.plot([leg_x, leg_x + 0.25], [0.25, 0.25], color=C_VERM, lw=1.4, linestyle="--")
    bg.text(leg_x + 0.31, 0.19, "1D line search\n(Zhang et al., 2026)", ha="left", va="center", fontsize=7.0, color=C_DARK)

    _check_print_fonts(fig, TEXT_W_IN)
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)
    return out_path


def make_fig2_micrograph_sidebyside(
    data_root: Path,
    meta: dict[int, dict[str, str | int]],
    sample: dict[str, object],
) -> tuple[Path, dict[str, object]]:
    """Figure 2: Clean side-by-side unmodified Hitachi SU7000 micrographs (zero banners/suptitles)."""
    med_v = int(sample["med_v"])
    start_pos = tuple(sample["start_pos"])
    q_fin = tuple(sample["q_fin"])
    pcp_fin = tuple(sample["pcp_fin"])
    start_l1 = int(sample["start_l1"])
    q_dist = int(sample["q_dist"])
    q_frames = int(sample["q_frames"])
    pcp_steps = int(sample["pcp_steps"])

    m = meta[med_v]
    dz, dx, dy = int(m["dz"]), int(m["dx"]), int(m["dy"])
    vol_dir = data_root / f"vol_{med_v:02d}"

    img_in = _load_png(vol_dir, start_pos, dz, dx, dy)
    img_qls = _load_png(vol_dir, q_fin, dz, dx, dy)
    img_ours = _load_png(vol_dir, pcp_fin, dz, dx, dy)

    out_path = OUT_DIR / "fig2_micrograph_sidebyside.png"
    fig2_w = 3.562  # printed at 3.562 in (0.52 of the 6.85 in text width)
    fig, axes = plt.subplots(1, 3, figsize=(fig2_w, 1.74), dpi=300)

    panels = [
        (
            axes[0],
            img_in,
            C_SLATE,
            "a",
            "Start",
            f"({start_pos[0]:+d}, {start_pos[1]:+d}, {start_pos[2]:+d}) steps\nL1 = {start_l1}",
        ),
        (
            axes[1],
            img_qls,
            C_VERM,
            "b",
            "Quadratic\nline search",
            f"({q_fin[0]:+d}, {q_fin[1]:+d}, {q_fin[2]:+d}) steps\nL1 = {q_dist}, {q_frames} frames",
        ),
        (
            axes[2],
            img_ours,
            C_BLUE,
            "c",
            "Training-free\ncontroller",
            f"(0, 0, 0) steps\nL1 = 0, {pcp_steps} frames",
        ),
    ]

    for ax, img, col, plet, title, sub in panels:
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)
        ax.text(0.0, 1.03, plet, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=C_DARK)
        ax.text(0.12, 1.03, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=col, linespacing=1.0)
        ax.set_xlabel(sub, fontsize=7.0, color=C_DARK, labelpad=3, linespacing=1.1)
        _add_scalebar(ax, fontsize=7.0)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.79, bottom=0.185, wspace=0.07)
    _check_print_fonts(fig, fig2_w)
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)

    info = {
        "volume": f"vol_{med_v:02d}",
        "rank": "8 of 14 (upper median by cap-50 gain over organizer quadratic line search)",
        "vol_gain_pp": round(float(sample["med_gain"]), 2),
        "pcp_vol_pct": round(float(sample["med_p"]), 2),
        "qls_vol_pct": round(float(sample["med_q"]), 2),
        "episode_rank": f"{int(sample['pick_idx']) + 1} of {int(sample['n_cands'])} (lower median by start L1 among episodes where ours succeeds and QLS fails in-grid)",
        "start_steps": start_pos,
        "start_dac": (start_pos[0] * dz, start_pos[1] * dx, start_pos[2] * dy),
        "qls_final_steps": q_fin,
        "qls_frames": q_frames,
        "qls_dist": q_dist,
        "pcp_final_steps": pcp_fin,
        "pcp_steps": pcp_steps,
    }
    return out_path, info


def make_fig3_headline_comparison(
    pcp_pv: dict[tuple[int, int], list[int]],
    uni_pv: dict[tuple[int, int], list[int]],
    qls_pv: dict[tuple[int, int], list[float]],
    rl_t14: dict[str, dict[tuple[int, int], list[int]]],
    other_t14: dict[str, dict[tuple[int, int], list[int]]],
) -> tuple[Path, dict[str, object]]:
    """Figure 3: Clean headline exact-optimum success + 95% paired bootstrap intervals (zero collisions)."""
    out_path = OUT_DIR / "fig3_headline_comparison.png"

    # Plain names as in SUMMARY_2PAGE.md; every baseline runs inside the return-to-best wrapper (caption).
    methods = [
        ("MAPFoSt\n(Binding et al., 2013)", other_t14["mapfost"]),
        ("BEACON\n(Pattison et al., 2025)", other_t14["beacon"]),
        ("5-crop DeepFocus, 32%\n(Schubert et al., 2024)", other_t14["df5_rtb"]),
        ("Reinforcement-learning\nbaseline", rl_t14["rl_rtb_oos"]),
        ("Quadratic line search\n(Zhang et al., 2026)", qls_pv),
        ("Reinforcement learning\n+ sharpness polish", rl_t14["rl_oos_phys_polish"]),
        ("Training-free\ncontroller", pcp_pv),
        ("Combined\ncontroller", uni_pv),
    ]

    rates = {name: [_pooled_pct(pv, cap, T14_VOLS) for cap in CAPS] for name, pv in methods}

    # (group header, row label, controller, baseline, cap, colour)
    G_QLS = "vs quadratic line search, 50 frames"
    G_RLP = "Training-free vs reinforcement learning + polish"
    G_RL = "Training-free vs reinforcement-learning baseline"
    comparisons = [
        (G_QLS, "Combined controller", uni_pv, qls_pv, 50, C_TEAL),
        (G_QLS, "Training-free controller", pcp_pv, qls_pv, 50, C_BLUE),
        (G_RLP, "50 frames", pcp_pv, rl_t14["rl_oos_phys_polish"], 50, C_MAG),
        (G_RLP, "25 frames", pcp_pv, rl_t14["rl_oos_phys_polish"], 25, C_MAG),
        (G_RLP, "15 frames", pcp_pv, rl_t14["rl_oos_phys_polish"], 15, C_MAG),
        (G_RL, "50 frames", pcp_pv, rl_t14["rl_rtb_oos"], 50, C_BLUE),
        (G_RL, "25 frames", pcp_pv, rl_t14["rl_rtb_oos"], 25, C_BLUE),
        (G_RL, "15 frames", pcp_pv, rl_t14["rl_rtb_oos"], 15, C_BLUE),
    ]
    boot_stats = []
    for group, label, pa, pb, cap, col in comparisons:
        pt, lo, hi = _paired_vol_boot(pa, pb, cap, T14_VOLS, n_boot=10000, seed=0)
        wins = sum(
            (pa[(cap, v)][0] / pa[(cap, v)][1]) > (pb[(cap, v)][0] / pb[(cap, v)][1]) + 1e-12
            for v in T14_VOLS
        )
        boot_stats.append((f"{group}: {label}", pt, lo, hi, col, wins))

    fig = plt.figure(figsize=(TEXT_W_IN, 2.55), dpi=300, facecolor="white")
    ax1 = fig.add_axes([0.200, 0.150, 0.265, 0.795])
    ax2 = fig.add_axes([0.680, 0.150, 0.315, 0.790])

    # Panel a: grouped horizontal bars for 50 / 25 / 15 frames
    y = np.arange(len(methods)) * 1.0
    bh = 0.32  # bar pitch prints at 5.8 pt, above the 5.1 pt digit height of 7 pt labels, so labels never touch
    cap_colors = [C_BLUE, "#56B4E9", "#A6D8F5"]
    cap_labels = ["50 frames", "25 frames", "15 frames"]

    ax1.set_xlim(0, 118)
    for ci, (cap, col, clab) in enumerate(zip(CAPS, cap_colors, cap_labels)):
        vals = [rates[name][ci] for name, _ in methods]
        offset = (1 - ci) * bh
        bars = ax1.barh(y + offset, vals, height=bh * 0.9, color=col, edgecolor="none", label=clab)
        for bi, bar in enumerate(bars):
            if bi >= 6 and ci == 0:
                bar.set_color(C_TEAL if bi == 7 else C_BLUE)
            ax1.text(
                vals[bi] + 1.0,
                bar.get_y() + bar.get_height() / 2,
                _r1(vals[bi]),
                va="center_baseline",
                ha="left",
                fontsize=7.0,
                fontweight="bold" if bi >= 6 else "normal",
                color=C_DARK,
            )

    ax1.set_yticks(y)
    ax1.set_yticklabels([m[0] for m in methods], fontsize=7.2, linespacing=1.0)
    for idx, tick in enumerate(ax1.get_yticklabels()):
        if idx >= 6:
            tick.set_fontweight("bold")
            tick.set_color(C_TEAL if idx == 7 else C_BLUE)
    ax1.tick_params(axis="x", labelsize=7.2)
    ax1.tick_params(axis="y", length=0, pad=3)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-0.55, y[-1] + 0.55)
    ax1.set_xlabel("Exact-optimum success (%)", fontsize=7.5, fontweight="bold", labelpad=2)
    ax1.text(-0.70, 1.0, "a", transform=ax1.transAxes, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=C_DARK)
    ax1.grid(axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=7.0,
               handlelength=1.2, borderpad=0.3, labelspacing=0.25)

    # Panel b: paired difference forest plot, rows grouped under a header line per comparison
    rows_y = []
    yy = 0.0
    header_y = {}
    for group, label, *_ in comparisons:
        if group not in header_y:
            header_y[group] = yy
            yy -= 1.0
        rows_y.append(yy)
        yy -= 1.0
    ax2.axvline(0.0, color=C_VERM, linestyle="--", linewidth=1.15, zorder=1)
    for row_i, (label, pt, lo, hi, col, wins) in enumerate(boot_stats):
        yi = rows_y[row_i]
        ax2.errorbar(pt, yi, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, ecolor=col,
                     elinewidth=1.6, capsize=2.6, markersize=4.2, zorder=3)
        ax2.text(hi + 2.0, yi, f"+{_r1(pt)} [+{_r1(lo)}, +{_r1(hi)}] ({wins}/14)",
                 va="center", ha="left", fontsize=7.0, color=C_DARK)
    for group, gy in header_y.items():
        ax2.text(-0.665, gy, group, transform=ax2.get_yaxis_transform(), ha="left", va="center",
                 fontsize=7.0, fontweight="bold", color=C_DARK, zorder=4,
                 bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"))
    ax2.set_yticks(rows_y)
    ax2.set_yticklabels([c[1] for c in comparisons], fontsize=7.0)
    for idx, tick in enumerate(ax2.get_yticklabels()):
        tick.set_color(comparisons[idx][5] if idx < 2 else C_DARK)
    ax2.tick_params(axis="x", labelsize=7.2)
    ax2.tick_params(axis="y", length=0, pad=3)
    ax2.set_xlim(-3, 148)
    ax2.set_xticks([0, 20, 40])
    ax2.set_ylim(yy + 0.5, 0.6)
    ax2.set_xlabel("Gain (percentage points, 95% CI)", fontsize=7.5, fontweight="bold", labelpad=2)
    ax2.text(-0.665, 1.0, "b", transform=ax2.transAxes, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=C_DARK)
    ax2.grid(axis="x", color=C_GRID, linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _check_print_fonts(fig, TEXT_W_IN)
    fig.savefig(out_path, dpi=SAVE_DPI, facecolor="white")
    plt.close(fig)

    return out_path, {"rates": rates, "boot": boot_stats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("SEM_FASTGYM_DATA", "/tmp/mic3-spike-325/data/sem_fastgym_v1")),
        help="Path to raw SEM-FASTGym V1.0 volumes directory (for Figure 1 & 2 real micrographs)",
    )
    args = ap.parse_args()

    _setup_rc()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = _load_meta()
    pcp_pv, pcp_ep50 = _load_episode_counts(SPIKE / "pcp_fusion" / "logs" / "pcp_polish_episodes.csv.gz")
    uni_pv, _ = _load_episode_counts(SPIKE / "side_325_next5" / "logs" / "unified_cnn_reachjump_cap25_full40_episodes.csv.gz")
    qls_pv, qls_ep50 = _load_qls_raw(meta)
    rl_t14 = _load_rl_oos_t14()
    other_t14 = _load_h0_other_baselines()
    sample = _pick_median_sample(pcp_pv, pcp_ep50, qls_pv, qls_ep50)

    f1 = make_fig1_system_diagram(args.data_root, meta, sample)
    f2, info2 = make_fig2_micrograph_sidebyside(args.data_root, meta, sample)
    f3, info3 = make_fig3_headline_comparison(pcp_pv, uni_pv, qls_pv, rl_t14, other_t14)

    print("Generated figures:")
    print(" ", f1)
    print(" ", f2, json.dumps(info2))
    print(" ", f3)
    for label, pt, lo, hi, _, wins in info3["boot"]:
        print(f"    {label:72s}: +{pt:.2f} [{lo:+.2f}, {hi:+.2f}] ({wins}/14)")


if __name__ == "__main__":
    main()
