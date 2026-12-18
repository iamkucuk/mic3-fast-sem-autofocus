#!/usr/bin/env python3
"""Generate clean, non-overlapping 4-panel side-study figure from raw logs (larmor_hysteresis_v2.png)."""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"

COLORS = {
    "ba_larmor_mu_hc": "#1b6ca8",
    "mu_hc_v3": "#2a9d8f",
    "ba2_pcp_polish": "#e9a825",
    "ba2_rl_rtb": "#9b5de5",
    "pcp_polish": "#d95f02",
    "rl_rtb_oos": "#7f7f7f",
    "system1": "#333333",
}

LABELS = {
    "ba_larmor_mu_hc": "BA-Larmor-MU-HC",
    "mu_hc_v3": "MU-HC-v3",
    "ba2_pcp_polish": "BA2 + PCP-Polish",
    "ba2_rl_rtb": "BA2 + RL-RTB OOS",
    "pcp_polish": "PCP-Polish (0-wt)",
    "rl_rtb_oos": "RL+RTB (PPO OOS)",
    "system1": "System-1 (7-fold LOSO)",
}


def _fmt1(x: float) -> str:
    """Consistent half-up rounding to 1 decimal place (avoids Python round-to-even drift)."""
    return f"{Decimal(str(x)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}"


def main() -> int:
    res = json.loads((LOGS / "larmor_v2_results.json").read_text(encoding="utf-8"))
    tables = res["tables"]
    nt26 = res["noisy_train26_fixed"]
    poi = res["real_poisson_shot_noise"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8), dpi=180, constrained_layout=True)

    # ------------------------------------------------------------------ #
    # Panel A: Assumed-Lag Side Study on Blind-14 (2nd look, cap 50)
    # ------------------------------------------------------------------ #
    ax = axes[0, 0]
    regs = ["H0", "H1z", "H_DAC_Z30_bal", "H1p", "H1m", "H2p", "H_Eddy45", "H_Drift04"]
    reg_lbls = ["H0\n(zero)", "H1z\n(Z=1*)", "DAC Z30\n(bal.*)", "H1p\n(+1*)", "H1m\n(-1*)", "H2p\n(w=2*)", "Eddy45\n(3-ax*)", "Drift04\n(Z*)"]
    ctrls_a = ["ba_larmor_mu_hc", "mu_hc_v3", "ba2_rl_rtb", "ba2_pcp_polish", "pcp_polish", "rl_rtb_oos"]
    x = np.arange(len(regs))
    w = 0.135
    for i, c in enumerate(ctrls_a):
        vals = [tables[f"{r}:c50"][c]["blind14"]["exact_pct"] for r in regs]
        ax.bar(x + (i - 2.5) * w, vals, width=w, color=COLORS[c], label=LABELS[c], edgecolor="white", linewidth=0.35)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_lbls)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Test-14 Exact Focus+Stig (%)")
    ax.set_title("A. Test-14 Assumed-Lag Side Study (Development, 2nd Look, Not Blind; *Assumed)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------ #
    # Panel B: Modelled SU7000 Wall-Time vs H0 Exact% (t_acq=0.5s assumed)
    # ------------------------------------------------------------------ #
    ax = axes[0, 1]
    ax.axvspan(13.5, 15.0, ymin=(93.0 - 58.0) / (106.0 - 58.0), ymax=1.0, color="#d8f3dc", alpha=0.65, label="KT-1/KT-2 pass zone")
    ax.axvline(15.0, color="#2d6a4f", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.axhline(93.0, color="#2d6a4f", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(13.65, 104.2, "KT-1/2 pass\n(<=15s, >=93%)", fontsize=7.2, color="#1b4332", va="top", ha="left")

    ctrls_b = ["ba_larmor_mu_hc", "mu_hc_v3", "ba2_pcp_polish", "ba2_rl_rtb", "pcp_polish", "rl_rtb_oos", "system1"]
    placements = {
        "rl_rtb_oos": (-6, 16, "center", "bottom"),
        "ba2_rl_rtb": (4, -18, "center", "top"),
        "pcp_polish": (-12, 8, "right", "bottom"),
        "ba_larmor_mu_hc": (14, -4, "left", "center"),
        "system1": (-10, 8, "right", "bottom"),
        "mu_hc_v3": (12, -10, "left", "top"),
        "ba2_pcp_polish": (-10, -10, "right", "top"),
    }
    for c in ctrls_b:
        d = tables["H0:c50"][c]["blind14"]
        t_par, ex, rev = d["mean_par_s"], d["exact_pct"], d["mean_rev"]
        mk = "*" if c == "ba_larmor_mu_hc" else "o"
        ms = 14 if c == "ba_larmor_mu_hc" else 8
        ax.plot(t_par, ex, marker=mk, markersize=ms, color=COLORS[c], markeredgecolor="black", markeredgewidth=0.6, zorder=4)
        dx, dy, ha, va = placements[c]
        short = LABELS[c].split(" (")[0]
        ax.annotate(
            f"{short}\n({_fmt1(t_par)}s, {_fmt1(ex)}%, {_fmt1(rev)} rev)",
            xy=(t_par, ex),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7.3,
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7, shrinkA=0, shrinkB=4),
            zorder=5,
        )
    ax.set_xlim(13.5, 28.5)
    ax.set_ylim(58.0, 106.0)
    ax.set_xlabel("Modelled SU7000 Parallel Wall Time (s; t_acq=0.5s assumed, alpha=0.005)")
    ax.set_ylabel("Test-14 H0 Cap-50 Exact (%)")
    ax.set_title("B. Modelled SU7000 Parallel Wall Time vs Zero-Lag Accuracy (KT-1/KT-2)")
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------ #
    # Panel C: KT-7 Online 8-Param Stigmator-Angle 1-Jump L1 Error (B14)
    # ------------------------------------------------------------------ #
    ax = axes[1, 0]
    pv_k7 = res["kt7"]["blind14_live"]["per_vol"]
    vids_sorted = sorted(pv_k7.keys(), key=lambda v: -abs(((pv_k7[v]["target_phi_deg"] - 180.0 + 180.0) % 360.0) - 180.0))
    xv = np.arange(len(vids_sorted))
    l1_8 = [pv_k7[v]["l1_larmor"] for v in vids_sorted]
    l1_7 = [pv_k7[v]["l1_fix180"] for v in vids_sorted]
    ax.bar(xv - 0.19, l1_7, width=0.38, color="#d95f02", alpha=0.85, label="Fixed phi=180 deg (PCP-C3 model)")
    ax.bar(xv + 0.19, l1_8, width=0.38, color="#1b6ca8", alpha=0.92, label="Online 8-param angle fit (BA-Larmor)")
    ax.set_xticks(xv)
    ax.set_xticklabels([f"{v.replace('vol_', 'v')}\n{pv_k7[v]['target_phi_deg']:.0f}°" for v in vids_sorted], fontsize=7.5)
    ax.set_ylabel("Mean 1-Jump L1 Error (lattice steps, lower=better)")
    b14_wins = res["kt7"]["blind14_live"]["vols_larmor_beats_fix180"]
    b14_mae = res["kt7"]["blind14_live"]["phi_mae_deg"]
    ax.set_title(f"C. Online 8-Param Angle 1-Jump L1 on Test-14 (Wins {b14_wins}/14, MAE={b14_mae:.1f} deg)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------ #
    # Panel D: Fixed Train-26 Shot Noise (Scalar + Pixel Poisson; 0 B14)
    # ------------------------------------------------------------------ #
    ax = axes[1, 1]
    rows_d = [
        ("T26 Scalar H0\n(N=15,140)", tables["H0:c50"]["ba_larmor_mu_hc"]["train26"]["exact_pct"], nt26["H0_n015:c50"]["ba_larmor_mu_hc"]["exact_pct"], "scalar"),
        ("T26 Scalar H1z\n(N=15,140)", tables["H1z:c50"]["ba_larmor_mu_hc"]["train26"]["exact_pct"], nt26["H1z_n015:c50"]["ba_larmor_mu_hc"]["exact_pct"], "scalar"),
        ("T26 Scalar H1p\n(N=15,140)", tables["H1p:c50"]["ba_larmor_mu_hc"]["train26"]["exact_pct"], nt26["H1p_n015:c50"]["ba_larmor_mu_hc"]["exact_pct"], "scalar"),
        ("T26 Poisson H0\n(0.50 e-/g, N=936)", poi["clean"]["ba_larmor_mu_hc"]["exact_pct"], poi["poisson_g050_r2"]["ba_larmor_mu_hc"]["exact_pct"], "poisson"),
        ("T26 Poisson H1z\n(sigma=+1, N=936)", poi["h1z_clean"]["ba_larmor_mu_hc"]["exact_pct"], poi["h1z_poisson_g050_r2"]["ba_larmor_mu_hc"]["exact_pct"], "poisson"),
    ]
    y = np.arange(len(rows_d))
    h = 0.34
    for idx, (_lbl, va, vb, kind) in enumerate(rows_d):
        if kind == "scalar":
            ca, cb = "#1b6ca8", "#64b5f6"
            la = "Clean (Train-26)" if idx == 0 else None
            lb = "Fixed-cache scalar noise (0.015*)" if idx == 0 else None
        else:
            ca, cb = "#2a9d8f", "#e9a825"
            la = "Clean 388x388 PNGs (Train-26)" if idx == 3 else None
            lb = "Pixel Poisson 0.50 e-/g + read=2" if idx == 3 else None
        ax.barh(y[idx] + h / 2, va, height=h, color=ca, label=la)
        ax.barh(y[idx] - h / 2, vb, height=h, color=cb, label=lb)
        ax.text(va + 1.0, y[idx] + h / 2, f"{_fmt1(va)}%", va="center", fontsize=7.9)
        ax.text(vb + 1.0, y[idx] - h / 2, f"{_fmt1(vb)}%", va="center", fontsize=7.9)
    ax.axhline(2.5, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows_d])
    ax.set_xlim(0, 110)
    ax.set_ylim(-0.6, 5.65)
    ax.set_xlabel("Train-26 Cap-50 Exact (%) — BA-Larmor-MU-HC (0 Test-14 vols)")
    ax.set_title("D. Train-26 Shot Noise (Fixed Cache & H1z Polarity; Test-14 Not Re-Scored)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.2)

    out_png = HERE / "larmor_hysteresis_v2.png"
    fig.savefig(out_png, dpi=180, metadata={"Software": None})
    plt.close(fig)
    print(f"Wrote {out_png} ({out_png.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
