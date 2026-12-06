"""Figure 2 of the report: the error ladder behind rho, with base-setting numbers at h = 6.

Reads the 20-seed summary of the main sweep (summaries/main_sweep) and draws the four errors
R_uni, R_own, R_grp, R_all, the available spatial information G, the Chronos-2 gain rho*G,
and the split of R_grp - R_all into a temporal and a spatial gap.

    python scripts/fig_section3.py
Output: outputs/figures/fig_ladder.pdf / .png
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

SUMMARY = ROOT / "summaries" / "main_sweep" / "summary.csv"
SETTING, H = "v0.05_phi0.1_nsr0.1_k0", 6


def load_row():
    with open(SUMMARY) as f:
        for r in csv.DictReader(f):
            if r["setting_id"] == SETTING and int(r["h"]) == H:
                return {k: float(r[k]) for k in ("R_own_th", "R_all_th", "R_uni", "R_grp", "G_th", "rho")}
    raise SystemExit(f"{SETTING} h={H} not in {SUMMARY}")


def darrow(ax, x, y0, y1, color, lw=1.1):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="<|-|>", mutation_scale=6,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0))


def main():
    fs.setup()
    r = load_row()
    own, all_, uni, grp, G, rho = (r["R_own_th"], r["R_all_th"], r["R_uni"], r["R_grp"], r["G_th"], r["rho"])
    gain, temporal, spatial = uni - grp, uni - own, (1 - rho) * G
    blue, orange, ink, ink2 = fs.COLORS[0], fs.COLORS[1], fs.TEXT, fs.TEXT2

    fig, ax = plt.subplots(figsize=(3.25, 2.05))
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xticks([])
    ax.set_xlim(-0.1, 4.5)
    ax.set_ylim(all_ - 0.12, uni + 0.16)
    ax.set_yticks([3.3, 3.5, 3.7, 3.9])
    ax.tick_params(axis="y", length=0, pad=1)
    ax.set_ylabel("MSE at $h=6$ (base setting)", color=ink2, labelpad=2)

    xo, xc, xb = 0.72, 2.2, 3.6            # oracle column, Chronos-2 column, gap bar
    w = 0.38                                  # half width of a level mark
    levels = [(xo, own, r"$R_{\mathrm{own}}$", "own past only", ink),
              (xo, all_, r"$R_{\mathrm{all}}$", "all stations", ink),
              (xc, uni, r"$R_{\mathrm{uni}}$", "alone", blue),
              (xc, grp, r"$R_{\mathrm{grp}}$", "grouped", blue)]
    # faint guide lines across the panel at each level
    for x, y, *_ in levels:
        ax.plot([x + w, 3.8], [y, y], color=fs.GRID, lw=0.6, zorder=0, ls=(0, (2, 2)))
    for x, y, sym, desc, c in levels:
        ax.plot([x - w, x + w], [y, y], color=c, lw=2.0, solid_capstyle="round", zorder=3)
        ax.text(x - w - 0.04, y, sym, ha="right", va="center", color=ink, fontsize=8)
        ax.text(x, y + 0.025, desc, ha="center", va="bottom", color=ink2, fontsize=6.5)

    # column titles
    ax.text(xo, uni + 0.13, "exact oracles", ha="center", va="top", color=ink, fontsize=7.5, fontweight="bold")
    ax.text(xc, uni + 0.13, "Chronos-2", ha="center", va="top", color=ink, fontsize=7.5, fontweight="bold")
    ax.text(xb + 0.3, uni + 0.13, "gap to best", ha="center", va="top", color=ink, fontsize=7.5, fontweight="bold")

    # G between the oracles, rho*G between the Chronos-2 forecasts
    darrow(ax, xo + w + 0.07, all_, own, ink)
    ax.text(xo + w + 0.12, 0.5 * (own + all_), f"$G={G:.2f}$", ha="left", va="center", color=ink, fontsize=7.5)
    darrow(ax, xc + w + 0.07, grp, uni, blue)
    ax.text(xc + w + 0.12, 0.5 * (uni + grp), f"gain $\\rho G={gain:.2f}$\n$\\rho={rho:.2f}$",
            ha="left", va="center", color=ink, fontsize=7, linespacing=1.1)

    # R_grp - R_all = temporal gap + spatial gap, as one stacked difference bar
    bw = 0.2
    ax.add_patch(Rectangle((xb - bw / 2, all_), bw, spatial, facecolor=blue, edgecolor="white", lw=1.0))
    ax.add_patch(Rectangle((xb - bw / 2, all_ + spatial), bw, temporal, facecolor=orange,
                           edgecolor="white", lw=1.0))
    ax.text(xb + bw / 2 + 0.05, all_ + spatial / 2, f"spatial\n$(1-\\rho)G={spatial:.2f}$",
            ha="left", va="center", color=ink, fontsize=6.5, linespacing=1.05)
    ax.text(xb + bw / 2 + 0.05, all_ + spatial + temporal / 2, f"temporal\n$R_{{\\mathrm{{uni}}}}-R_{{\\mathrm{{own}}}}={temporal:.2f}$",
            ha="left", va="center", color=ink, fontsize=6.5, linespacing=1.05)
    fs.save(fig, "fig_ladder")
    print(f"G={G:.4f} gain={gain:.4f} rho={rho:.4f} temporal={temporal:.4f} spatial={spatial:.4f}")


if __name__ == "__main__":
    main()
