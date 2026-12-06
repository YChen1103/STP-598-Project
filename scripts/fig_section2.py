"""Figure 1 of the report (data): outputs/figures/fig_data.pdf

(a) one snapshot of the simulated field (base setting) with the 12 stations and the wind;
(b) exact cross-correlation corr(Z_i(t+k), Z_j(t)) for station pairs aligned with the wind,
    with the advective lag d/|v| marked;
(c) Beijing sites (km from the network centroid) and hours per wind regime;
(d) daily log(1+PM2.5) at four Beijing sites over the test year (value one hour after each
    forecast origin; gaps where origins were dropped).

    python scripts/fig_section2.py
Inputs: configs/sweep_main.yaml (base setting), summaries/beijing/{forecasts.npz, leadlag.json}.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import figstyle as fs  # noqa: E402
from stpsim import beijing as bj  # noqa: E402
from stpsim.experiment import expand_settings, load_config, to_ide_config  # noqa: E402
from stpsim.oracles import cross_cov  # noqa: E402
from stpsim.simulator import IDEModel  # noqa: E402

BASE = "v0.05_phi0.1_nsr0.1_k0"
BJ = ROOT / "summaries" / "beijing"


def aligned_pairs(xy, v, max_cross=0.06, min_par=0.1):
    vh = np.asarray(v) / np.linalg.norm(v)
    out = []
    for i in range(len(xy)):
        for j in range(len(xy)):
            d = xy[i] - xy[j]                         # j upwind of i if d . vh > 0
            par, perp = d @ vh, abs(d[0] * vh[1] - d[1] * vh[0])
            if par > min_par and perp < max_cross:
                out.append((par, i, j))
    out.sort()
    # keep up to three pairs with clearly different distances
    keep = []
    for p in out:
        if all(abs(p[0] - q[0]) > 0.1 for q in keep):
            keep.append(p)
    return keep[:3]


def main():
    fs.setup()
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    cfg = load_config(str(ROOT / "configs" / "sweep_main.yaml"))
    params = expand_settings(cfg)[BASE]["params"]
    c = to_ide_config(params)
    # first seed whose layout has at least two pairs aligned with the wind
    for seed in range(50):
        model = IDEModel.build(c, np.random.default_rng(seed))
        pairs = aligned_pairs(model.station_xy, c.v)
        if len(pairs) >= 2:
            break
    G = c.grid_size
    X = model._run_field(300, np.random.default_rng(100000 + seed), np.arange(model.N))[-1].reshape(G, G)
    C = cross_cov(model, 40)
    sd = np.sqrt(np.diag(C[0]))
    speed = np.linalg.norm(c.v)

    BOX = 0.62                                      # every panel has the same height / width ratio
    fig = plt.figure(figsize=(6.0, 3.87))
    gs = GridSpec(2, 2, wspace=0.30, hspace=0.50, figure=fig)

    # (a) field snapshot
    ax = fig.add_subplot(gs[0, 0])
    lim = np.abs(X).max()
    ax.imshow(X, origin="lower", extent=[0, 1, 0, 1], cmap=fs.DIVERGING, vmin=-lim, vmax=lim, interpolation="bilinear")
    xy = model.station_xy
    ax.scatter(xy[:, 0], xy[:, 1], s=11, c="white", edgecolors=fs.TEXT, linewidths=0.6, zorder=3)
    for k, (par, i, j) in reversed(list(enumerate(pairs))):     # short pairs drawn on top
        ax.plot([xy[j, 0], xy[i, 0]], [xy[j, 1], xy[i, 1]], color=fs.COLORS[k], lw=2.4 if k else 3.0, zorder=4 + (2 - k),
                solid_capstyle="round")
    ax.annotate("", xy=(0.30, 0.235), xytext=(0.04, 0.235),
                arrowprops=dict(arrowstyle="-|>", color=fs.TEXT, lw=1.0, mutation_scale=8))
    ax.text(0.04, 0.26, "wind", fontsize=7, color=fs.TEXT)
    ax.set_xlim(0, 1); ax.set_ylim(0.19, 0.81); ax.set_aspect("equal")        # 1 x 0.62 window
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0.25, 0.5, 0.75]); ax.grid(False)
    ax.set_title("(a) Simulated field", loc="left", color=fs.TEXT)

    # (b) cross-correlation with the advective lag marked
    ax = fig.add_subplot(gs[0, 1])
    ax.set_box_aspect(BOX)
    lags = np.arange(C.shape[0])
    for k, (par, i, j) in enumerate(pairs):
        r = C[:, i, j] / (sd[i] * sd[j])
        ax.plot(lags, r, color=fs.COLORS[k], label=f"{par / speed:.0f} h")
        ax.axvline(par / speed, color=fs.COLORS[k], lw=0.8, ls="--")
    ax.set_xlabel("lag $k$ (hours)")
    ax.set_ylabel("cross-correlation")
    ax.set_xlim(0, 40)
    ax.legend(loc="upper right", handlelength=1.2, title="pair, $d/|v|$", title_fontsize=6.5)
    ax.set_title("(b) Upwind station leads", loc="left", color=fs.TEXT)

    # (c) Beijing sites
    ax = fig.add_subplot(gs[1, 0])
    bxy = bj.xy_km()
    urban = ["Aotizhongxin", "Dongsi", "Guanyuan", "Nongzhanguan", "Tiantan", "Wanshouxigong"]
    for (x, y), s_ in zip(bxy, bj.STATION_ORDER):
        ax.scatter(x, y, s=14, c=fs.COLORS[0], edgecolors="white", linewidths=0.5, zorder=3)
        if s_ not in urban:
            left = s_ in ("Gucheng", "Wanliu")
            ax.annotate(s_, (x, y), xytext=(-3 if left else 3, 2), textcoords="offset points", fontsize=6,
                        color=fs.TEXT2, ha="right" if left else "left")
    uxy = bxy[[bj.STATION_ORDER.index(u) for u in urban]]
    ax.annotate("6 urban sites", uxy.mean(0), xytext=(22, 2), textcoords="offset points", fontsize=6,
                color=fs.TEXT2, arrowprops=dict(arrowstyle="-", color=fs.TEXT2, lw=0.5))
    ax.set_xlim(-43, 43); ax.set_ylim(-20, 33.3); ax.set_aspect("equal")        # 86 x 53 km window
    ax.set_xlabel("east (km)"); ax.set_ylabel("north (km)")
    ax.set_title("(c) Beijing sites", loc="left", color=fs.TEXT)

    # (d) daily log PM2.5 at four sites
    ax = fig.add_subplot(gs[1, 1])
    ax.set_box_aspect(BOX)
    d = np.load(BJ / "forecasts.npz")
    t = np.array(d["time"], dtype="datetime64[h]")
    Y = d["Y"][:, :, 0]
    gap = np.concatenate([[False], np.diff(t).astype(int) > 24])
    sites = ["Huairou", "Dongsi", "Gucheng"]
    win = (t >= np.datetime64("2016-11-01T00")) & (t < np.datetime64("2017-03-01T00"))
    t, Y, gap = t[win], Y[win], gap[win]
    for k, s in enumerate(sites):
        i = bj.STATION_ORDER.index(s)
        yv = Y[:, i].astype(float).copy()
        tt, yy = [], []
        for n in range(len(t)):                         # break the line at dropped origins
            if gap[n]:
                tt.append(t[n] - np.timedelta64(12, "h")); yy.append(np.nan)
            tt.append(t[n]); yy.append(yv[n])
        ax.plot(np.array(tt, dtype="datetime64[h]"), yy, color=fs.COLORS[k], lw=1.0, label=s)
    ax.set_ylabel(r"$\log(1+\mathrm{PM2.5})$")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.legend(loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.8)
    ax.set_ylim(0.5, 7.6)
    ax.set_title("(d) Beijing, winter 2016/17 (daily, 01:00)", loc="left", color=fs.TEXT)

    fs.save(fig, "fig_data")
    print(f"seed {seed}; pairs (along-wind distance, i, j):", [(round(p, 2), i, j) for p, i, j in pairs])
    for k, (par, i, j) in enumerate(pairs):
        r = C[:, i, j] / (sd[i] * sd[j])
        print(f"pair {k}: d/|v| = {par / speed:.1f} h, peak at lag {int(np.argmax(r))} h, corr {r.max():.2f}")


if __name__ == "__main__":
    main()
