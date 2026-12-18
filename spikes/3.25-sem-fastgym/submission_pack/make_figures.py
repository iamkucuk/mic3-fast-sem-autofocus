#!/usr/bin/env python3
"""Deterministic hero figure for the Challenge 3.25 judge package.

Writes `submission_pack/figures/hero_325_benchmark.png` strictly from committed logs (no images, no model):
  logs/pervolume_all_configs.csv.gz, logs/pervolume_beacon.csv.gz      MAPFoSt, BEACON, RL, PhysicsAFAS baselines
  logs/volumes_meta.csv, logs/folds_cv5.json (via replay.Data)          sessions; leave-session-out choices
  logs/pervolume_jev_system1.csv.gz                                     System-1 typed head (b2a1ae4)
  logs/jev_system1_results.json                                         stop-confidence AUROC with / without seam features
  pcp_fusion/logs/pervolume_pcp_c3_065f6f2_ref.csv.gz                   standalone PCP-C3
  pcp_fusion/logs/pervolume_pcp_fusion.csv.gz                           PCP-C3 -> PhysicsAFAS polish
  fairness_rl_polish/logs/rl_phys_polish_episodes.csv.gz                upstream RL -> the same PhysicsAFAS polish
  side_325_next5/logs/unified_cnn_reachjump_cap25_full40_episodes.csv.gz  submitted Unified controller (Cap-25 splice)
  deepfocus5_loso/ (via replay_deepfocus5.compute)                      DeepFocus5 rows and per-fold error vs predicting zero

Baseline choices reuse `replay.py`'s own leave-session-out code (`replay.Data`, `replay.choose`), so every
baseline bar is the same strictly held-out choice that the stdlib replay prints. Headline counts are asserted, so
a changed log fails loudly instead of drawing a different figure. Every value axis starts at 0. PNG metadata
carries no software version or date, so re-runs are byte-identical on the same matplotlib version.

Usage (from the repo root; needs matplotlib):
  python3 spikes/3.25-sem-fastgym/submission_pack/make_figures.py
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PACK = Path(__file__).resolve().parent
SPIKE = PACK.parent
sys.path.insert(0, str(SPIKE))
import replay as R  # noqa: E402  (stdlib judge replay; reused for its leave-session-out choices)
sys.path.insert(0, str(SPIKE / "deepfocus5_loso"))
import replay_deepfocus5 as DF5  # noqa: E402  (stdlib DeepFocus5 replay; reused for its tables)

OUT = PACK / "figures" / "hero_325_benchmark.png"
PNG_META = {"Software": None}
DPI = 200
CAPS = (50, 25, 15)
BLIND_SESSIONS = ("2026-10-08", "2026-10-29")  # 14 volumes, vol_18..vol_31
CAP_COLORS = {50: "#1f4e79", 25: "#4f8fc0", 15: "#a9cbe8"}
C_PCP, C_POLISH, C_NEURAL, C_GREY = "#c98b2b", "#2e8b57", "#7b4fa0", "#9aa5b1"
C_UNI = "#b03a2e"


def read_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def totals(rows, vids, **match) -> dict[int, tuple[int, int]]:
    """Sum successes and starts per cap over `vids` for rows matching every key=value in `match`."""
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["volume"] in vids and all(r[k] == v for k, v in match.items()):
            out[int(r["cap"])][0] += int(r["success"])
            out[int(r["cap"])][1] += int(r["n"])
    return {c: tuple(v) for c, v in out.items()}


def episode_totals(path: Path, vids) -> dict[int, tuple[int, int]]:
    """Sum successes (outcome code 0) and episodes per cap over `vids` from a per-episode log (columns cap, vol, oc)."""
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in read_gz(path):
        if f"vol_{int(r['vol']):02d}" in vids:
            out[int(r["cap"])][0] += r["oc"] == "0"
            out[int(r["cap"])][1] += 1
    return {c: tuple(v) for c, v in out.items()}


def loso_totals(D, vids, cands_of) -> dict[int, tuple[int, int]]:
    out = {}
    for cap in CAPS:
        ch = R.choose(D, cap, cands_of)
        s = sum(D.agg[(ch[D.session[v]], cap)][v]["success"] for v in vids)
        n = sum(D.agg[(ch[D.session[v]], cap)][v]["n"] for v in vids)
        out[cap] = (s, n)
    return out


def expect(name, got, want):
    if got != want:
        raise SystemExit(f"{name}: logs give {got}, figure expects {want}; re-check the logs before redrawing")


def main() -> int:
    D = R.Data()
    blind = {v for v in D.vids if D.session[v] in BLIND_SESSIONS}
    full = set(D.vids)
    expect("Blind-14 volumes", len(blind), 14)

    b_lm = sorted({m for m, _ in D.agg if m.startswith("beacon:") and m.endswith(":rtb_lm")})  # best BEACON variant (RESULTS top table)
    phys_c = sorted(D.phys_configs, key=lambda m: (m != "phys:default", m))
    jev = read_gz(SPIKE / "logs" / "pervolume_jev_system1.csv.gz")
    pcp = read_gz(SPIKE / "pcp_fusion" / "logs" / "pervolume_pcp_c3_065f6f2_ref.csv.gz")
    fus = read_gz(SPIKE / "pcp_fusion" / "logs" / "pervolume_pcp_fusion.csv.gz")
    stop = json.loads((SPIKE / "logs" / "jev_system1_results.json").read_text())["stop_confidence"]
    rl_pol = SPIKE / "fairness_rl_polish" / "logs" / "rl_phys_polish_episodes.csv.gz"
    uni = SPIKE / "side_325_next5" / "logs" / "unified_cnn_reachjump_cap25_full40_episodes.csv.gz"  # submitted controller (Cap-25 splice)
    df5 = DF5.compute(SPIKE / "deepfocus5_loso")
    lv2_pv = read_gz(SPIKE / "larmor_hysteresis_v2" / "logs" / "per_volume_eval.csv.gz")
    s1_t26_pv = read_gz(SPIKE / "larmor_hysteresis_v2" / "logs" / "system1_train26_blind14.csv.gz")

    def lv2_totals(rows, ctrl_name, vids):
        out: dict[int, tuple[int, int] | None] = {}
        for cap in (50, 25):
            s = sum(int(r["exact"]) for r in rows if r["regime"] == "H0" and r["ctrl"] == ctrl_name and int(r["cap"]) == cap and f"vol_{int(r['vol']):02d}" in vids)
            n = sum(int(r["n"]) for r in rows if r["regime"] == "H0" and r["ctrl"] == ctrl_name and int(r["cap"]) == cap and f"vol_{int(r['vol']):02d}" in vids)
            out[cap] = (s, n)
        out[15] = None
        return out

    def df5_totals(arm, vids):
        split = "blind14" if vids == blind else "full40"
        if vids not in (blind, full):
            raise ValueError("DeepFocus5 tables exist for Blind-14 and Full-40 only")
        return {c: tuple(df5["rates"][arm][split][str(c)][:2]) for c in CAPS}

    def systems(vids):
        rows = [
            ("MAPFoSt + RTB (Binding et al., 2013)", loso_totals(D, vids, lambda s: R.mapfost_cands(s, "rtb")), C_GREY),
            ("BEACON GP-BO + RTB (Pattison et al., 2025)", loso_totals(D, vids, lambda s: b_lm), C_GREY),
            ("DeepFocus5 + RTB (Schubert et al., 2024) (+)", df5_totals("lso_choice_iter", vids), C_GREY),
            ("SEM-FASTGym RL+RTB (Train-26 OOS)", lv2_totals(lv2_pv, "rl_rtb_oos", vids), C_GREY),
            ("DeepFocus5 -> PhysicsAFAS polish (+)", df5_totals("df5:3:polish", vids), C_GREY),
            ("PhysicsAFAS (thresholds leave-session-out)", loso_totals(D, vids, lambda s: phys_c), C_GREY),
            ("BA-Larmor-MU-HC v2.1 (side study; 2nd look)", lv2_totals(lv2_pv, "ba_larmor_mu_hc", vids), "#1b6ca8"),
            ("Blur-Jump -> PhysicsAFAS polish (0 neural wts)", totals(fus, vids, method="pcp_phys_polish", subset="all", stratum="all"), C_POLISH),
            ("System-1 Idea-C pm2 (Train-26, stub router)" if vids == blind else "System-1 typed head (7-fold LOSO)", lv2_totals(s1_t26_pv, "system1_t26", vids) if vids == blind else totals(jev, vids), C_NEURAL),
            ("Unified 3-regime (<20 0-wt, \u226520 7-fold CNN)", episode_totals(uni, vids), C_UNI),
        ]
        return rows

    sb, sf = systems(blind), systems(full)
    bd = {name: t for name, t, _ in sb}
    fd = {name: t for name, t, _ in sf}
    DFR, RLO, DFP, PHY, BAL, POL, S1B, UNI = (sb[k][0] for k in (2, 3, 4, 5, 6, 7, 8, 9))
    S1F = sf[8][0]
    pcp_full = totals(pcp, full, method="pcp_c3_frozen", subset="all", stratum="all")
    expect("Polish Test-14", [bd[POL][c] for c in CAPS], [(9649, 10206), (9446, 10206), (8103, 10206)])
    expect("Polish Full-40", [fd[POL][c] for c in CAPS], [(24367, 25346), (24039, 25346), (21437, 25346)])
    expect("System-1 Full-40", [fd[S1F][c] for c in CAPS], [(24915, 25346), (23572, 25346), (18328, 25346)])
    expect("RL OOS Test-14", [bd[RLO][50], bd[RLO][25]], [(8052, 10206), (7584, 10206)])
    expect("RL OOS Full-40", [fd[RLO][50], fd[RLO][25]], [(19332, 25346), (18549, 25346)])
    expect("System-1 T26 Test-14", [bd[S1B][50], bd[S1B][25]], [(9643, 10206), (9272, 10206)])
    expect("Unified Test-14", [bd[UNI][c] for c in CAPS], [(9906, 10206), (9628, 10206), (8103, 10206)])
    expect("Unified Full-40", [fd[UNI][c] for c in CAPS], [(24915, 25346), (24325, 25346), (21437, 25346)])
    expect("DeepFocus5 + rtb Test-14", [bd[DFR][c] for c in CAPS], [(2904, 10206), (2367, 10206), (1326, 10206)])
    expect("DeepFocus5 -> polish Test-14", [bd[DFP][c] for c in CAPS], [(8073, 10206), (7433, 10206), (3455, 10206)])
    folds = df5["folds"]
    expect("DeepFocus5 folds worse than zero", [f["session"] for f in folds if f["worse_than_zero"]], ["2026-04-03"])

    fig = plt.figure(figsize=(17.6, 9.8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.62, 1.0], left=0.22, right=0.985, top=0.875, bottom=0.17,
                          wspace=0.30, hspace=0.62)
    fig.suptitle("Challenge 3.25 SEM-FASTGym: zero-lag (H0) autofocus + autostigmation benchmark (development)",
                 fontsize=14.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.935, "Exact-optimum success on zero-lag H0 (all numbers development, not blind: 19 Test-14 looks; PhysicsAFAS thresholds on all 40 vols [controller.py:5-7]; cross-day LOSO).",
             ha="center", fontsize=9.1, color="#333333")

    # Panel A: Test-14, 10 systems x 3 caps, horizontal grouped bars
    ax = fig.add_subplot(gs[:, 0])
    names = [n for n, _, _ in sb]
    h = 0.26
    for i, cap in enumerate(CAPS):
        ys = [k + (i - 1) * h for k in range(len(names))]
        vals = [(100.0 * bd[n][cap][0] / bd[n][cap][1]) if bd[n][cap] is not None else 0.0 for n in names]
        bars = ax.barh(ys, vals, height=h * 0.92, color=CAP_COLORS[cap], label=f"cap {cap}", edgecolor="white",
                       linewidth=0.4)
        for b, v, n in zip(bars, vals, names):
            if bd[n][cap] is not None:
                ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.6)
            else:
                ax.text(0.8, b.get_y() + b.get_height() / 2, "n/a", va="center", fontsize=6.8, color="#888888")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9.0)
    for lbl, (_, _, col) in zip(ax.get_yticklabels(), sb):
        lbl.set_color(col if col != C_GREY else "#333333")
        if col != C_GREY:
            lbl.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Exact-optimum success, % of 10,206 starts")
    ax.set_title("(A) Test-14 (development): 14 volumes (2 sessions, 10,206 starts), step caps 50 / 25 / 15",
                 fontsize=10.6, loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, title="Step cap", title_fontsize=9, frameon=False)
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.6)
    ax.set_axisbelow(True)
    notes = [
        "SEM-FASTGym RL+RTB uses upstream plain47_64_64_32 PPO retrained Train-26 OOS / 5-day LODO + RTB (78.89% Test-14 / 76.27% F40; legacy in-sample all40 = 88.17% Test-14, +9.28 pt leak; RL->polish all40 = 90.74%).",
        "Disclosed lag side study (larmor_hysteresis_v2, blue): Test-14 was scored by v2.0 (53e6d56); v2.1 numbers are a second look, not blind; KT-9 = KILL; lag magnitudes are assumed (not calibrated).",
        "All numbers are development (not blind): 19 Test-14 looks; PhysicsAFAS thresholds chosen on all 40 volumes (controller.py:5-7); System-1 (Train-26) uses constant stub router; 7-fold System-1 crosses Test-14 days.",
        "(+) DeepFocus5 (32% sample schedule) MAE vs zero: "
        + ", ".join(f"{f['session'][5:]} {f['deepfocus5_mae_3dp']:.3f}/{f['predict_zero_mae_3dp']:.3f}" + ("*" if f["worse_than_zero"] else "") for f in folds) + " (*worse than zero: 2026-04-03).",
        "(B3) Stop-confidence AUROC is for 7-fold LOSO System-1; 5 drift-seam features read recording order indirectly, so both rows are shown. Cap-15 n/a = evaluated on caps 50 & 25 only.",
    ]
    for k, line in enumerate(notes):
        fig.text(0.02, 0.088 - 0.017 * k, line, fontsize=8.0, color="#555555")

    # Panel B1: vol_25 rescue by the polish stage
    ax = fig.add_subplot(gs[0, 1])
    v25 = {"vol_25"}
    p25 = totals(pcp, v25, method="pcp_c3_frozen", subset="all", stratum="all")
    q25 = totals(fus, v25, method="pcp_phys_polish", subset="all", stratum="all")
    expect("vol_25 PCP-C3", [p25[c][0] for c in CAPS], [0, 3, 30])
    expect("vol_25 polish", [q25[c][0] for c in CAPS], [729, 723, 454])
    x = range(len(CAPS))
    w = 0.38
    for off, d, col, lab in ((-w / 2, p25, C_PCP, "Blur-Jump alone"), (w / 2, q25, C_POLISH, "+ PhysicsAFAS polish")):
        vals = [100.0 * d[c][0] / d[c][1] for c in CAPS]
        bars = ax.bar([k + off for k in x], vals, width=w, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"cap {c}" for c in CAPS])
    ax.set_ylim(0, 132)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("% of 729 starts")
    ax.set_title("(B1) vol_25: a tie-break flip fixed by the polish", fontsize=10.2, loc="left", fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", frameon=False, ncol=2)
    ax.text(0.0, -0.36, "424 of the 426 extra Test-14 cap-15 successes come from this one volume.",
            transform=ax.transAxes, fontsize=8, color="#555555")

    # Panel B2: Full-40 caps 25 and 15
    ax = fig.add_subplot(gs[1, 1])
    expect("Unified equals polish at cap 15", [fd[UNI][15]], [fd[POL][15]])
    keys = [(fd[PHY], "PhysicsAFAS", C_GREY), (fd[BAL], "BA-Larmor", "#1b6ca8"), (fd[S1F], "System-1", C_NEURAL),
            (pcp_full, "Blur-Jump", C_PCP), (fd[POL], "Polish", C_POLISH), (fd[UNI], "Unified", C_UNI)]
    w = 0.14
    for j, (tot, short, col) in enumerate(keys):
        vals = [(100.0 * tot[c][0] / tot[c][1]) if tot[c] is not None else 0.0 for c in (25, 15)]
        xs = [k + (j - 2.5) * w for k in range(2)]
        bars = ax.bar(xs, vals, width=w * 0.92, color=col, label=short, edgecolor="white", linewidth=0.4)
        for b, v, cap_c in zip(bars, vals, (25, 15)):
            lbl_v = f"{v:.0f}" if tot[cap_c] is not None else "n/a"
            ax.text(b.get_x() + b.get_width() / 2, v + 2.5, lbl_v, ha="center", fontsize=7.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["cap 25", "cap 15"])
    ax.set_ylim(0, 132)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("% of 25,346 starts")
    ax.set_title("(B2) Full-40: all 40 volumes, tight budgets", fontsize=10.2, loc="left", fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper center", frameon=False, ncol=6, handlelength=1.0, columnspacing=0.65)

    # Panel B3: stop-confidence AUROC with / without seam features
    ax = fig.add_subplot(gs[2, 1])
    full_a = [stop[str(c)]["heads"]["stop_full"]["auroc"] for c in CAPS]
    ns_a = [stop[str(c)]["heads"]["stop_no_seam"]["auroc"] for c in CAPS]
    expect("AUROC with seam", [round(a, 3) for a in full_a], [0.984, 0.911, 0.900])
    expect("AUROC without seam", [round(a, 3) for a in ns_a], [0.697, 0.761, 0.826])
    w = 0.38
    for off, vals, col, lab in ((-w / 2, full_a, C_NEURAL, "with 5 drift-seam features"),
                                (w / 2, ns_a, "#c3b1d6", "without seam features")):
        bars = ax.bar([k + off for k in range(3)], vals, width=w, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=8)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=0.9)
    ax.text(2.97, 0.515, "chance", fontsize=7.5, color="#666666", ha="right", va="bottom")
    ax.set_xlim(-0.55, 3.0)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"cap {c}" for c in CAPS])
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("AUROC")
    ax.set_title("(B3) System-1 stop confidence: is this stop wrong?", fontsize=10.2, loc="left", fontweight="bold")
    ax.legend(fontsize=8, loc="upper center", frameon=False, ncol=2)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=DPI, metadata=PNG_META)
    print(f"wrote {OUT.relative_to(SPIKE.parent.parent)}")
    for name, t, _ in sb:
        print(f"  Test-14  {name:52s} " + " / ".join((f"{100.0 * t[c][0] / t[c][1]:.2f}%" if t[c] is not None else "n/a") for c in CAPS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
