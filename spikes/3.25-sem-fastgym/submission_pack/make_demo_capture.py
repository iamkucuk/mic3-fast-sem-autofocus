#!/usr/bin/env python3
"""Deterministic 75-second working-demo capture (1920x1080) for the Challenge 3.25 judge package.

    python3 make_demo_capture.py --capture-replays   # 1. run all README Verify-block stdlib replays, write the transcript
    python3 make_demo_capture.py                     # 2. render the demo and encode demo_capture_75s.mp4

Step 1 runs each replay exactly as a judge would (``env -i PATH=/usr/bin:/bin /usr/bin/python3 <args>`` as in the README
from ``spikes/3.25-sem-fastgym``) and writes ``demo_replay_transcript.txt``: the command, the replay's last 2 output
lines verbatim, and its exit code. It fails if any replay exits non-zero or any line holds an absolute path.

Step 2 renders, at 1920x1080 and 25 fps (VIDEO_SCRIPT_120S.md cues the 0:00-0:20 and 0:55-1:15 windows):

    0:00-0:23  closed loop: the 3 logged 50-frame episodes in bundle/demo_vol_25.npz, re-run live with live_demo.py's
               controller on the recorded micrographs (live outcome must equal the logged outcome); each step shows
               the acquired micrograph, the stage offset from the optimum and the controller's sharpness score
    0:23-0:35  Figure 3 (headline bars and paired gains) with the all-40-volume 50-frame values
    0:35-0:43  Figure 3 panel b alone (paired gains)
    0:43-0:55  assumed shot-noise stress test on the 26 training volumes (counts read from the committed results log)
    0:55-1:09  the README Verify-block stdlib replays: command, last output line, exit code (2 pages, wrapped, no truncation)
    1:09-1:15  end card: repository name, replay command, licences

Every number drawn is read from committed logs or the transcript; numbers that SUMMARY_2PAGE.md also states are
asserted to appear there verbatim (replay_larmor_v2.py asserts SUMMARY_2PAGE.md against raw logs). Needs numpy,
opencv-python, onnxruntime (live closed loop), matplotlib, Pillow and ffmpeg with libx264.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

PACK = Path(__file__).resolve().parent
SPIKE = PACK.parent
OUT = PACK / "demo_capture_75s.mp4"
TRANSCRIPT = PACK / "demo_replay_transcript.txt"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
REPO_NAME = "mic3-fast-sem-autofocus"
# Python arguments of every replay in the root README "## Verify" block, in the same order
# (replay_larmor_v2.py --replay asserts this list equals that block).
REPLAYS = (
    ("replay.py", "--replay"),
    ("replay_jev.py", "--replay"),
    ("pcp_fusion/replay_pcp_fusion.py", "--replay"),
    ("unified_3regime/replay_unified_3regime.py", "--replay"),
    ("side_325_next5/replay_side_325_next5.py", "--replay"),
    ("fairness_rl_polish/replay_rl_polish.py", "--replay"),
    ("day_cluster/day_cluster_bootstrap.py", "--replay"),
    ("deepfocus5_loso/replay_deepfocus5.py", "--replay"),
    ("larmor_hysteresis_v2/replay_larmor_v2.py", "--replay"),
    ("-O", "side_325b/replay_side325b.py"),
    ("-O", "organizer_baselines/replay_orgbase.py", "--replay"),
)
REPLAY_CMD = "env -i PATH=/usr/bin:/bin /usr/bin/python3 "
W, H, DPI, FPS = 1920, 1080, 100, 25
CAPS = (50, 25, 15)
_ROOTS = ("Us" + "ers", "ho" + "me", "pri" + "vate", "t" + "mp", "var/fol" + "ders")
_PRIVATE = re.compile("|".join(["/%s/" % r for r in _ROOTS] + ["\x40"]))
NAVY, BJ, RL, UNI = "#1f4e79", "#0072b2", "#d55e00", "#009e73"


def capture_replays() -> int:
    lines = ["# Real terminal output, captured by make_demo_capture.py --capture-replays",
             "# cwd: spikes/3.25-sem-fastgym   (all %d stdlib replays; last 2 output lines shown)" % len(REPLAYS)]
    n_judge_assertions: int | None = None
    body: list[str] = []
    for args in REPLAYS:
        rel = " ".join(args)
        cmd = REPLAY_CMD.split() + list(args)
        p = subprocess.run(cmd, cwd=SPIKE, capture_output=True, text=True, check=False)
        full_out = p.stdout + p.stderr
        out = [ln for ln in full_out.splitlines() if ln.strip()]
        if "larmor_hysteresis_v2/replay_larmor_v2.py" in args:
            m = re.search(r"judge-doc parity:\s+(\d+)\s+assertions", full_out)
            if m is None:
                raise SystemExit("could not parse judge-doc assertion count from %s output" % rel)
            n_judge_assertions = int(m.group(1))
        body.append("$ " + REPLAY_CMD + rel)
        body.extend("  " + ln for ln in out[-2:])
        body.append("  [exit %d]" % p.returncode)
        if p.returncode != 0:
            print("\n".join(lines + [""] + body))
            raise SystemExit("replay %s exited %d" % (rel, p.returncode))
    if n_judge_assertions is None:
        raise SystemExit("missing judge-doc assertion count from replay_larmor_v2.py")
    lines.append("# judge_doc_assertions: %d" % n_judge_assertions)
    lines.append("")
    lines.extend(body)
    bad = [ln for ln in lines if _PRIVATE.search(ln)]
    if bad:
        raise SystemExit("transcript holds a path or address: %r" % bad[:3])
    TRANSCRIPT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote %s (%d replays, %d judge-doc assertions, all exit 0)" % (TRANSCRIPT.name, len(REPLAYS), n_judge_assertions))
    return 0


def _pcp_polish_totals() -> dict:
    with (SPIKE / "logs" / "volumes_meta.csv").open(encoding="utf-8") as fh:
        session = {r["volume_id"]: r["acquired_date"] for r in csv.DictReader(fh)}
    blind = {v for v, d in session.items() if d in ("2026-10-08", "2026-10-29")}
    out = {"blind14": {c: [0, 0] for c in CAPS}, "full40": {c: [0, 0] for c in CAPS}}
    with gzip.open(SPIKE / "pcp_fusion" / "logs" / "pervolume_pcp_fusion.csv.gz", "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if (r["method"], r["subset"], r["stratum"]) != ("pcp_phys_polish", "all", "all"):
                continue
            c = int(r["cap"])
            for split in ("full40",) + (("blind14",) if r["volume"] in blind else ()):
                out[split][c][0] += int(r["success"])
                out[split][c][1] += int(r["n"])
    return out


def _closed_loop_episodes(cap: int = 50) -> tuple[dict, list[dict]]:
    """Re-run the logged ``cap``-frame demo episodes live and record every step (position, frame, sharpness)."""
    import numpy as np

    sys.path.insert(0, str(SPIKE))
    import live_demo as LD
    from controller import compute_physics_metrics

    path = SPIKE / "bundle" / "demo_vol_25.npz"
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    frames = {tuple(int(v) for v in o): d["frames"][i] for i, o in enumerate(d["offsets"])}

    class RecSim(LD.DemoSim):
        def reset(self, start):
            img = super().reset(start)
            self.trace = [(self._steps, self._pos, self.image)]
            return img

        def step(self, dz=0, dx=0, dy=0):
            out = super().step(dz, dx, dy)
            self.trace.append((self._steps, self._pos, self.image))
            return out

    eps = []
    ctl = {}
    for ep in meta["episodes"]:
        if ep["cap"] != cap:
            continue
        if ep["spec"] not in ctl:
            ctl[ep["spec"]], _ = LD.build_controller(ep["spec"], LD.BUNDLE / f"cnn_pm2_{meta['session']}.fp16.onnx")
        sim = RecSim(frames, tuple(meta["half"]), cap)
        sim.reset(ep["start"])
        ctl[ep["spec"]](sim)
        if not sim.done:
            sim.stop()
        live = [sim.outcome, sim._steps, sum(abs(v) for v in sim._pos)]
        if live != ep["logged"]:
            raise SystemExit("live closed loop %r differs from the logged outcome %r" % (live, ep["logged"]))
        trace = [(k, pos, img, float(compute_physics_metrics(np.asarray(img, dtype=np.float64)).score))
                 for k, pos, img in sim.trace]
        eps.append({"start": tuple(ep["start"]), "spec": ep["spec"], "live": live, "logged": ep["logged"], "trace": trace})
    if len(eps) != 3:
        raise SystemExit("expected 3 logged %d-frame demo episodes, got %d" % (cap, len(eps)))
    return meta, eps


def render(tmp: Path) -> list[tuple[Path, float]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    summary = (PACK / "SUMMARY_2PAGE.md").read_text(encoding="utf-8")
    spike_readme = (SPIKE / "README.md").read_text(encoding="utf-8")

    def in_summary(needle: str) -> str:
        if needle not in summary:
            raise SystemExit("on-screen value %r is not stated in SUMMARY_2PAGE.md" % needle)
        return needle

    def in_spike_readme(needle: str) -> str:
        if needle not in spike_readme:
            raise SystemExit("on-screen value %r is not stated in the 3.25 README" % needle)
        return needle

    pcp = _pcp_polish_totals()
    if [pcp["blind14"][c] for c in CAPS] != [[9649, 10206], [9446, 10206], [8103, 10206]]:
        raise SystemExit("Blur-Jump polish Test-14 counts changed; re-check the logs")
    bj14 = [100.0 * pcp["blind14"][c][0] / pcp["blind14"][c][1] for c in CAPS]
    bj40_50 = 100.0 * pcp["full40"][50][0] / pcp["full40"][50][1]
    n14, n40 = pcp["blind14"][50][1], pcp["full40"][50][1]
    # Table 1 states one quantity per column; the on-screen form stays "a / b / c%".
    in_summary("| **Training-free controller (0 weights)** | **%.2f** | **%.2f** | **%.2f** |" % tuple(bj14))
    bj14_s = "%.2f / %.2f / %.2f%%" % tuple(bj14)
    # All-40 values left the one-column summary; the 3.25 README table states them (asserted by replay_larmor_v2.py).
    in_spike_readme("%.2f / " % bj40_50)
    # Unified (combined controller) values: replay_larmor_v2.py asserts this SUMMARY_2PAGE.md Table 1 row against the raw Unified logs.
    m_uni = re.search(r"\| \*\*Combined controller\*\* \| \*\*([\d.]+)\*\* \| \*\*([\d.]+)\*\* \| \*\*([\d.]+)\*\* \|", summary)
    m_uni40 = re.search(r"lifts the combined controller to [\d.]+% exact focus on the evaluation volumes, and to ([\d.]+)% across the full dataset", summary)
    if m_uni is None or m_uni40 is None:
        raise SystemExit("Combined controller row or its all-40 sentence not found in SUMMARY_2PAGE.md")
    uni14_s, uni40_50 = "%s / %s / %s%%" % m_uni.groups(), m_uni40.group(1)
    # Reinforcement learning + the same polish, 50 frames: replay_larmor_v2.py asserts this Table 1 row against the raw logs.
    m_rlp = re.search(r"\| SEM-FASTGym reinforcement learning \+ sharpness polish \| ([\d.]+) \| ", summary)
    if m_rlp is None:
        raise SystemExit("reinforcement learning + sharpness polish row not found in SUMMARY_2PAGE.md Table 1")
    rlp50_s = m_rlp.group(1)

    lv2 = json.loads((SPIKE / "larmor_hysteresis_v2" / "logs" / "larmor_v2_results.json").read_text(encoding="utf-8"))
    poi = lv2["side_325b"]["poisson"]
    noise = []
    for cond, gain in (("h0_poisson_g050_r2", "0.50"), ("h0_poisson_g015_r2", "0.15")):
        a, b = poi[cond]["pcp_polish"], poi[cond]["rl_rtb_oos"]
        if a["n"] != b["n"]:
            raise SystemExit("shot-noise conditions have unequal start counts")
        pa, pb = 100.0 * a["exact"] / a["n"], 100.0 * b["exact"] / b["n"]
        # The one-column summary no longer states the shot-noise test; the 3.25 README does
        # (replay_larmor_v2.py asserts those README values against the raw side-study logs).
        in_spike_readme("**%.2f%%**" % pa)
        in_spike_readme("**%.2f%%**" % pb)
        in_spike_readme("`%+.2f [" % (pa - pb))
        in_spike_readme("`%s e-/gray`" % gain)
        noise.append((gain, a, b, pa, pb))

    pf_live = json.loads((SPIKE / "pcp_fusion" / "logs" / "pcp_fusion_results.json").read_text(encoding="utf-8"))["live_unmemoized_verification"]
    u3_live = json.loads((SPIKE / "unified_3regime" / "logs" / "eval_unified_3regime.json").read_text(encoding="utf-8"))["live_unmemoized_verification"]
    n_pf, mm_pf = pf_live["pcp_phys_polish"]["episodes"], pf_live["pcp_phys_polish"]["mismatches"]
    n_u3, mm_u3 = u3_live["unified"]["episodes"], u3_live["unified"]["mismatches"]
    if n_pf != n_u3:
        raise SystemExit("live parity episode counts differ between the two controllers")
    in_summary("I ran %d unmemoized simulator episodes for each controller across" % n_pf)
    parity_s = ("%d of %d live unmemoized simulator episodes for the training-free controller and %d of %d for the combined controller"
                % (n_pf, n_pf, n_u3, n_u3))
    if mm_pf or mm_u3:
        raise SystemExit("live parity logs report mismatches")

    transcript = TRANSCRIPT.read_text(encoding="utf-8").splitlines()
    cmds = [ln[2:] for ln in transcript if ln.startswith("$ ")]
    if cmds != [REPLAY_CMD + " ".join(a) for a in REPLAYS]:
        raise SystemExit("%s commands differ from REPLAYS; rerun --capture-replays" % TRANSCRIPT.name)

    meta, eps = _closed_loop_episodes(50)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "0"})
    slides: list[tuple[Path, float]] = []

    def new(title: str, subtitle: str = ""):
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        fig.patch.set_facecolor("white")
        fig.add_artist(plt.Rectangle((0, 0.915), 1, 0.085, transform=fig.transFigure, color=NAVY))
        fig.text(0.02, 0.957, title, color="white", fontsize=25, fontweight="bold", va="center")
        fig.text(0.98, 0.957, "Challenge 3.25", color="#dbe7f3", fontsize=17, va="center", ha="right")
        if subtitle:
            fig.text(0.02, 0.875, subtitle, fontsize=18, color="#333333", va="center")
        return fig

    def image_axes(fig, img, rect):
        ax = fig.add_axes(rect)
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        return ax

    def save(fig, name, dur):
        p = tmp / name
        fig.savefig(p, dpi=DPI, metadata={"Software": None})
        plt.close(fig)
        slides.append((p, dur))

    # 1. Closed loop on real micrographs (23 s): 3 logged episodes, one frame per acquired micrograph.
    n_frames = sum(len(e["trace"]) for e in eps)
    step_dur = 0.2
    hold = (23.0 - step_dur * (n_frames - len(eps))) / len(eps)
    if hold < 1.0:
        raise SystemExit("closed-loop sequence too long for its 23 s window")
    smin = min(t[3] for e in eps for t in e["trace"])
    smax = max(t[3] for e in eps for t in e["trace"])
    for ei, e in enumerate(eps):
        tr = e["trace"]
        for k in range(len(tr)):
            fig = new("Closed loop on real SEM micrographs (Volume 25, 50-frame budget)",
                      "Run %d of 3, start (focus z, stig. x, stig. y) = (%+d, %+d, %+d) steps from optimum.  "
                      "Jump network (trained on other sessions), then local sharpness polish" % ((ei + 1,) + e["start"]))
            step_k, pos, img, _ = tr[k]
            ax = fig.add_axes((0.02, 0.06, 0.42, 0.75))
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
            ax.set_axis_off()
            fig.text(0.23, 0.035, "micrograph %d of 50   position (%+d, %+d, %+d)" % ((step_k,) + pos),
                     ha="center", fontsize=17, color="#222222", family="DejaVu Sans Mono")
            xs = [t[0] for t in tr[:k + 1]]
            a1 = fig.add_axes((0.51, 0.47, 0.46, 0.33))
            for j, (lab, col) in enumerate((("focus z", NAVY), ("stig. x", RL), ("stig. y", UNI))):
                a1.plot(xs, [t[1][j] for t in tr[:k + 1]], "-o", color=col, lw=2.6, ms=5, label=lab)
            a1.axhline(0, color="#888888", lw=1, ls="--")
            a1.set_xlim(0.5, len(tr) + 0.5)
            a1.set_ylim(-5.5, 5.5)
            a1.set_ylabel("offset from optimum\n(steps)", fontsize=17)
            a1.tick_params(labelsize=15)
            a1.legend(fontsize=15, loc="upper right", ncol=3, frameon=False)
            a2 = fig.add_axes((0.51, 0.09, 0.46, 0.30))
            a2.plot(xs, [t[3] for t in tr[:k + 1]], "-o", color="#6a3d9a", lw=2.6, ms=5)
            a2.set_xlim(0.5, len(tr) + 0.5)
            pad = 0.05 * (smax - smin)
            a2.set_ylim(smin - pad, smax + pad)
            a2.set_xlabel("acquired micrograph (step)", fontsize=17)
            a2.set_ylabel("sharpness score\n(higher = sharper)", fontsize=17)
            a2.tick_params(labelsize=15)
            for a in (a1, a2):
                for s in ("top", "right"):
                    a.spines[s].set_visible(False)
            last = k == len(tr) - 1
            if last:
                fig.text(0.51, 0.825, "Exact optimum (0, 0, 0) after %d micrographs, as logged" % e["live"][1],
                         ha="left", fontsize=17, fontweight="bold", color=UNI)
            save(fig, "loop_%d_%02d.png" % (ei, k), hold if last else step_dur)

    # Slides 2-6 change at least every 1.5 s (the 120 s video stretches slide 2 by 1.5x; no hold may reach 3 s):
    # an amber box walks through the values the voice-over names, terminal blocks and end-card lines appear in turn.
    HL = "#e69f00"

    def box(ax, x0, y0, x1, y1, transform=None):
        kw = {"transform": transform} if transform is not None else {}
        add = ax.add_artist if transform is not None else ax.add_patch
        add(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=HL, alpha=0.16, edgecolor="none", clip_on=False, **kw))
        add(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=HL, lw=5, clip_on=False, **kw))

    # Figure 3 geometry from make_judge_figures.py (axes rectangles in figure fractions, data y-limits, row centres).
    fig3 = Image.open(PACK / "figures" / "fig3_headline_comparison.png").convert("RGB")
    if abs(fig3.width / fig3.height - 6.85 / 2.55) > 0.01:
        raise SystemExit("fig3_headline_comparison.png is not the 6.85 x 2.55 in layout this geometry assumes")
    F3_A, F3_A_Y = (0.200, 0.150, 0.265, 0.795), (-0.55, 7 + 0.55)
    F3_B, F3_B_Y = (0.680, 0.150, 0.315, 0.790), (-10.5, 0.6)
    F3_B_ROWS = [-1, -2, -4, -5, -6, -8, -9, -10]  # paired-gain rows, top to bottom
    B_X0 = 0.468  # panel b (headers, labels, points) starts right of this image fraction

    def frac_from_top(rect, ylim, v):
        return 1.0 - (rect[1] + rect[3] * (v - ylim[0]) / (ylim[1] - ylim[0]))

    def row_box(ax, panel, rows, crop_x0=0):
        """Amber box around Figure 3 rows; panel a rows 0..7 = Combined controller (top) .. MAPFoSt (bottom)."""
        if panel == "a":
            cs, half, rect, yl, x0, x1 = [float(7 - r) for r in rows], 0.49, F3_A, F3_A_Y, 0.004, B_X0 - 0.002
        else:
            cs, half, rect, yl, x0, x1 = [F3_B_ROWS[r] for r in rows], 0.48, F3_B, F3_B_Y, B_X0 + 0.004, 0.998
        top, bot = frac_from_top(rect, yl, max(cs) + half), frac_from_top(rect, yl, min(cs) - half)
        box(ax, x0 * fig3.width - crop_x0, top * fig3.height, x1 * fig3.width - crop_x0, bot * fig3.height)

    # 2. Figure 3 whole (12 s, 8 steps): training-free row, line search row, their paired gain, training-free at 50 frames,
    #    combined controller row, its paired gain, the all-40-volume line.
    f3_steps = [None, ("a", [1]), ("a", [3]), ("b", [1]), ("a", [1]), ("a", [0]), ("b", [0]), ("all40", None)]
    for si, st in enumerate(f3_steps):
        fig = new("Exact focus and stigmation, 14 development volumes (%s starts)" % format(n14, ","),
                  "Same zero-lag SEM-FASTGym simulator, starts and budgets for every controller; bars at 50 / 25 / 15 frames")
        ax3 = image_axes(fig, fig3, (0.02, 0.10, 0.96, 0.74))
        fig.text(0.5, 0.045, "All 40 volumes (%s starts), 50 frames:  combined controller %s%%   |   training-free controller %.2f%%"
                 % (format(n40, ","), uni40_50, bj40_50), ha="center", fontsize=21, fontweight="bold", color=NAVY)
        if st and st[0] in ("a", "b"):
            row_box(ax3, st[0], st[1])
        elif st:
            box(fig, 0.035, 0.022, 0.965, 0.078, transform=fig.transFigure)
        save(fig, "fig3_%d.png" % si, 1.5)

    # 3. Reinforcement learning + the same polish (8 s, 6 steps): step 0 is the whole Figure 3 with that row boxed
    #    (the voice names its 86.9% first); steps 1-5 show panel b alone, cropped in the white gap left of its headers.
    crop_x0 = int(B_X0 * fig3.width)
    pb = fig3.crop((crop_x0, 0, fig3.width, fig3.height))
    for si, rows in enumerate([None, [2], [3], [4], [5, 6, 7], [2, 3, 4]]):
        if si == 0:
            fig = new("Reinforcement learning given the identical sharpness polish",
                      "Same zero-lag SEM-FASTGym simulator; reinforcement learning + sharpness polish reaches %s%% at 50 frames"
                      % in_summary(rlp50_s))
            row_box(image_axes(fig, fig3, (0.02, 0.10, 0.96, 0.74)), "a", [2])
        else:
            fig = new("Paired gains over 14 volumes (95% bootstrap interval)",
                      "Pink rows: versus reinforcement learning + identical sharpness polish (%s%% at 50 frames); 10,000 resamples, seed 0"
                      % rlp50_s)
            axb = image_axes(fig, pb, (0.06, 0.05, 0.88, 0.78))
            row_box(axb, "b", rows, crop_x0=crop_x0)
        save(fig, "fig3b_%d.png" % si, 8.0 / 6)

    # 4. Assumed shot noise on the 26 training volumes (12 s, 8 steps): each bar, then each gap, in voice-over order.
    wbar = 0.34
    nz_steps = [None, ("bar", 0, 0), ("bar", 0, 1), ("gap", 0), ("bar", 1, 0), ("bar", 1, 1), ("gap", 1), ("gaps",)]
    for si, st in enumerate(nz_steps):
        fig = new("Assumed pixel shot noise, 26 training volumes, 50 frames",
                  "Assumed Poisson noise at 0.50 and 0.15 electrons per gray level; baseline without the sharpness polish; %d starts per condition"
                  % noise[0][1]["n"])
        ax = fig.add_axes((0.08, 0.12, 0.84, 0.66))
        for i, (gain, a, b, pa, pb_) in enumerate(noise):
            for j, (off, val, cnt, col, lab) in enumerate(((-wbar / 2, pa, a, BJ, "Training-free controller (0 neural weights)"),
                                                           (wbar / 2, pb_, b, RL, "SEM-FASTGym reinforcement-learning baseline (out-of-sample, return-to-best)"))):
                ax.bar(i + off, val, width=wbar * 0.92, color=col, label=lab if i == 0 else None)
                ax.text(i + off, val + 1.5, "%.2f%%\n(%d of %d)" % (val, cnt["exact"], cnt["n"]), ha="center", va="bottom", fontsize=20)
                if st and st[0] == "bar" and st[1:] == (i, j):
                    box(ax, i + off - wbar * 0.5, 0, i + off + wbar * 0.5, val + 14.5)
            ax.text(i, 112, "%+.2f percentage points" % (pa - pb_), ha="center", fontsize=22, fontweight="bold", color=NAVY)
            if st and (st == ("gap", i) or st[0] == "gaps"):
                box(ax, i - 0.42, 109, i + 0.42, 120.5)
        ax.set_xticks(range(len(noise)))
        ax.set_xticklabels(["%s electrons per gray level" % g for g, *_ in noise], fontsize=20)
        ax.set_xlim(-0.6, len(noise) - 0.4)
        ax.set_ylim(0, 125)
        ax.set_yticks(range(0, 101, 25))
        ax.tick_params(axis="y", labelsize=17)
        ax.set_ylabel("exact-optimum success (%)", fontsize=19)
        ax.legend(fontsize=18, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        save(fig, "noise_%d.png" % si, 1.5)

    # 5. Replay terminal, 2 pages (7 s each): command, last output line (wrapped, never cut), exit code; one more
    #    replay block appears every 7 s / (blocks on the page).
    blocks = []
    cur = None
    for ln in transcript:
        if ln.startswith("$ "):
            cur = {"cmd": ln, "out": []}
            blocks.append(cur)
        elif cur is not None and ln.strip():
            cur["out"].append(ln.strip())
    pages = (blocks[:6], blocks[6:])
    for pi, page in enumerate(pages):
        for nshow in range(1, len(page) + 1):
            fig = new("Verify it yourself: %d stdlib replays, real captured output (%d of 2)" % (len(REPLAYS), pi + 1),
                      "%s match offline logs, 0 mismatches" % parity_s.replace("simulator episodes", "episodes"))
            fig.add_artist(plt.Rectangle((0.02, 0.035), 0.96, 0.80, transform=fig.transFigure, color="#111417"))
            y = 0.815
            for bi, blk in enumerate(page):
                exit_ln = [o for o in blk["out"] if o.startswith("[exit")]
                last = [o for o in blk["out"] if not o.startswith("[exit")][-1:]
                rows = [(blk["cmd"], "#7ee787")]
                for o in last:
                    rows += [("  " + w, "#d0d7de") for w in textwrap.wrap(o, 118, break_on_hyphens=False)]
                rows += [("  " + o, "#f2cc60") for o in exit_ln]
                for text, col in rows:
                    if bi < nshow:
                        fig.text(0.03, y, text, fontsize=16, family="DejaVu Sans Mono", color=col, va="top")
                    y -= 0.0305
                y -= 0.012
            if y < 0.04:
                raise SystemExit("replay page %d overflows the frame" % (pi + 1))
            save(fig, "term_%d_%d.png" % (pi, nshow), 7.0 / len(page))

    # 6. End card (6 s, 5 steps): repository, headline, replay box, commands, licences appear in turn.
    for nshow in range(1, 6):
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        fig.patch.set_facecolor(NAVY)
        fig.text(0.5, 0.80, REPO_NAME, ha="center", fontsize=60, fontweight="bold", color="white", family="DejaVu Sans Mono")
        fig.text(0.5, 0.70, "Fast, low-dose SEM autofocus and autostigmation (Challenge 3.25, SEM-FASTGym)",
                 ha="center", fontsize=25, color="#dbe7f3")
        if nshow >= 2:
            fig.text(0.5, 0.60, "Exact optimum on 14 volumes at 50 / 25 / 15 frames:", ha="center", fontsize=22, color="white")
            fig.text(0.5, 0.545, "Training-free controller %s     Combined controller %s" % (bj14_s, uni14_s), ha="center", fontsize=22,
                     fontweight="bold", color="white")
        if nshow >= 3:
            fig.add_artist(plt.Rectangle((0.08, 0.25), 0.84, 0.25, transform=fig.transFigure, color="#111417"))
            fig.text(0.10, 0.455, "Replay every check offline (Python standard library only, no dataset):", fontsize=20, color="#d0d7de", va="top")
        if nshow >= 4:
            fig.text(0.10, 0.385, "$ cd spikes/3.25-sem-fastgym", fontsize=22, color="#7ee787", family="DejaVu Sans Mono", va="top")
            fig.text(0.10, 0.325, "$ " + REPLAY_CMD + " ".join(REPLAYS[0]), fontsize=22, color="#7ee787", family="DejaVu Sans Mono", va="top")
            fig.text(0.10, 0.27, "  + %d more replay scripts in README.md, section Verify" % (len(REPLAYS) - 1), fontsize=18,
                     color="#d0d7de", family="DejaVu Sans Mono", va="bottom")
        if nshow >= 5:
            fig.text(0.5, 0.12, "Code MIT   |   Dataset SEM-FASTGym V1.0, CC BY 4.0 (University of Toronto OCCAM)",
                     ha="center", fontsize=20, color="#dbe7f3")
        save(fig, "end_%d.png" % nshow, 1.2)
    return slides


def encode(slides: list[tuple[Path, float]], tmp: Path) -> None:
    lst = tmp / "concat.txt"
    rows = []
    for p, dur in slides:
        rows += ["file '%s'" % p.name, "duration %.3f" % dur]
    rows.append("file '%s'" % slides[-1][0].name)
    lst.write_text("\n".join(rows) + "\n", encoding="utf-8")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst.name,
           "-vf", "fps=%d,format=yuv420p" % FPS, "-t", "75", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
           "-threads", "1", "-movflags", "+faststart", "-map_metadata", "-1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", str(OUT)]
    subprocess.run(cmd, check=True, cwd=tmp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--capture-replays", action="store_true", help="run all README Verify-block replays and write the transcript")
    a = ap.parse_args(argv)
    if a.capture_replays:
        return capture_replays()
    tmp = Path(tempfile.mkdtemp(prefix="demo325_"))
    try:
        slides = render(tmp)
        if abs(sum(d for _, d in slides) - 75.0) > 1e-6:
            raise SystemExit("slide durations sum to %.3f s, not 75 s" % sum(d for _, d in slides))
        encode(slides, tmp)
    finally:
        shutil.rmtree(tmp)
    print("wrote %s (%d bytes)" % (OUT.relative_to(SPIKE.parent.parent), OUT.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
