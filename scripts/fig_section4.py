"""Figures 3-6 of the report (results and appendix).

Reads the result summaries in summaries/ (no model runs) and writes into outputs/figures/:
  fig_regime      regime map of rho at h = 1, 6 (main sweep) and the lag experiment
  fig_attention   learned vs uniform attention, per-head rank agreement and upwind share
  fig_beijing     lead-lag on Beijing and measured vs predicted rho (Beijing-like worlds)
  fig_covariance  empirical and fitted space-time covariance on Beijing, for the appendix

    python scripts/fig_section4.py
The per-head panel needs the per-run files of the per-head attention runs; they are unpacked from
summaries/attention_heads/runs.tar.gz into a temporary folder.
"""

from __future__ import annotations

import csv
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = ROOT / "summaries"
WINDS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
RANGES = [0, 0.05, 0.1, 0.2, 0.3]
BLUE, ORANGE, AQUA, YELLOW = fs.COLORS[:4]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main_sweep():
    """(setting_id, h) -> row of the 20-seed summary of the main sweep."""
    return {(r["setting_id"], int(r["h"])): r for r in read_csv(OUT / "main_sweep" / "summary.csv")}


def sid(v, phi, nsr=0.1, k=0):
    f = lambda x: f"{x:g}"  # noqa: E731
    return f"v{f(v)}_phi{f(phi)}_nsr{f(nsr)}_k{k}"


# ------------------------------------------------------------------ Figure 3
def heatmap(ax, M, h, norm, cmap):
    for a, phi in enumerate(RANGES):
        for b, v in enumerate(WINDS):
            r = M[(sid(v, phi), h)]
            if r["small_G"] == "True":
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, facecolor="#f3f3f3", edgecolor="#c8c8c8",
                                           hatch="////", lw=0))
                continue
            rho = float(r["rho"])
            c = cmap(norm(rho))
            ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, facecolor=c, edgecolor="white", lw=1.0))
            lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            ax.text(b, a, f"{rho:.2f}", ha="center", va="center", fontsize=6.3,
                    color="white" if lum < 0.5 else fs.TEXT)
    ax.set_xlim(-0.5, len(WINDS) - 0.5)
    ax.set_ylim(-0.5, len(RANGES) - 0.5)
    lags = {0: "∞", 0.005: "25", 0.01: "12.5", 0.02: "6.3", 0.05: "2.5", 0.1: "1.3", 0.2: "0.6"}
    ax.set_xticks(range(len(WINDS)), [f"{v:g}\n{lags[v]}" for v in WINDS], fontsize=6)
    ax.set_yticks(range(len(RANGES)), [f"{p:g}" for p in RANGES])
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"$h={h}$", pad=3)


def fig_regime():
    M = main_sweep()
    h1 = read_csv(OUT / "lag_experiment" / "summary.csv")
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 1.7))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1, 1, 0.05, 0.22, 1.05], wspace=0.22)
    norm = Normalize(0.3, 0.7)
    cmap = fs.SEQUENTIAL
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
    for ax, h, lab in zip(axes, (1, 6), ("a", "b")):
        heatmap(ax, M, h, norm, cmap)
        fs.panel_label(ax, lab, x=-0.2 if lab == "a" else -0.06, y=1.03)
    axes[1].set_yticklabels([])
    axes[0].set_ylabel(r"range $\phi$")
    for ax in axes:
        ax.set_xlabel(r"wind $|v|$ / median lag (h)", labelpad=2)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.ax.set_title(r"$\rho$", fontsize=8, pad=3)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2)
    cax.grid(False)

    ax = fig.add_subplot(gs[0, 4])
    fs.panel_label(ax, "c", x=-0.17, y=1.03)
    taus = sorted({int(r["tau"]) for r in h1})
    for h, ls, mk in ((6, "-", "o"), (24, "--", "s")):
        rows = sorted([r for r in h1 if int(r["h"]) == h], key=lambda r: int(r["tau"]))
        for key, se, c in (("rho_grp", "se_grp", BLUE), ("rho_aligned", "se_aligned", ORANGE)):
            y = np.array([float(r[key]) for r in rows])
            e = np.array([float(r[se]) for r in rows])
            ax.errorbar(taus, y, yerr=e, color=c, ls=ls, marker=mk, ms=3.2, lw=1.2, capsize=1.5, elinewidth=0.7,
                        mec="white", mew=0.5)
    ax.axvline(16, color=fs.TEXT2, lw=0.7, ls=":")
    ax.text(16.6, 0.41, "patch\n(16 h)", fontsize=6, color=fs.TEXT2, va="bottom")
    ax.set_xticks(taus)
    ax.set_xlabel(r"lag $\tau$ between upwind and target (h)", labelpad=2)
    ax.set_ylabel(r"$\rho$", labelpad=1)
    ax.set_ylim(0.4, 1.3)
    ax.set_title("lag experiment", pad=3)
    handles = [Line2D([], [], color=BLUE, lw=1.4, label="grouped"),
               Line2D([], [], color=ORANGE, lw=1.4, label="aligned"),
               Line2D([], [], color=fs.TEXT2, lw=1.0, ls="-", marker="o", ms=3, label="$h=6$"),
               Line2D([], [], color=fs.TEXT2, lw=1.0, ls="--", marker="s", ms=3, label="$h=24$")]
    ax.legend(handles=handles, loc="upper right", ncol=2, fontsize=6, handlelength=1.8, columnspacing=0.8,
              borderaxespad=0.2, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    fs.save(fig, "fig_regime")


# ------------------------------------------------------------------ Figure 4
def per_head_scores():
    from q3_attention import head_scores  # same definitions as the per-head analysis
    tmp = Path(tempfile.mkdtemp())
    with tarfile.open(OUT / "attention_heads" / "runs.tar.gz") as t:
        t.extractall(tmp, filter="data")
    sp_all, up = [], {"all": [], "best": [], "opt": [], "chance": []}
    best = {}
    for line in (OUT / "attention_heads" / "table_heads.txt").read_text().splitlines():
        p = line.split()
        if p and p[0].startswith("v0"):
            l, k = p[2].strip("()").split(",")
            best[(p[0], p[1])] = (int(l), int(k))
            up["all"].append(float(p[6]))
            up["best"].append(float(p[7]))
            up["opt"].append(float(p[8]))
            up["chance"].append(float(p[9]))
    for f in sorted((tmp / "runs").glob("*/seed*.json")):
        r = json.load(open(f))
        for h in ("1", "6"):
            sp_all.append(head_scores(r, h)["spearman"])
    return np.nanmean(sp_all, axis=0), best, up


def fig_attention():
    M = main_sweep()
    q3 = read_csv(OUT / "attention" / "summary.csv")
    sp, best, up = per_head_scores()
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 1.75))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1, 1.0, 0.05, 0.3, 1.0], wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    fs.panel_label(ax, "a", x=-0.2, y=1.03)
    for h, c, mk in (("1", BLUE, "o"), ("6", ORANGE, "s")):
        pts = [(float(r["rho_grp"]), float(r["rho_uniform"])) for r in q3
               if r["h"] == h and M[(r["setting_id"], int(h))]["small_G"] == "False"]
        x, y = np.array(pts).T
        ax.scatter(x, y, s=12, color=c, marker=mk, edgecolor="white", lw=0.4, label=f"$h={h}$", zorder=3)
    ax.plot([0, 1.1], [0, 1.1], color=fs.TEXT2, lw=0.7, ls=":")
    ax.text(0.80, 0.86, "equal", rotation=38, fontsize=6, color=fs.TEXT2)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel(r"$\rho$ with learned attention", labelpad=2)
    ax.set_ylabel(r"$\rho$ with uniform pooling", labelpad=1)
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.2, borderaxespad=0.2)
    ax.set_title("learned vs plain average", pad=3)

    ax = fig.add_subplot(gs[0, 1])
    fs.panel_label(ax, "b", x=-0.16, y=1.03)
    norm = Normalize(-0.8, 0.8)
    im = ax.imshow(sp, cmap=fs.DIVERGING, norm=norm, origin="lower", aspect="auto")
    chosen = {}
    for (l, k) in best.values():
        chosen[(l, k)] = chosen.get((l, k), 0) + 1
    for (l, k), cnt in chosen.items():
        ax.add_patch(plt.Rectangle((k - 0.5, l - 0.5), 1, 1, fill=False, edgecolor=fs.TEXT, lw=0.9))
    ax.set_yticks(range(12), [str(i + 1) for i in range(12)], fontsize=5.5)      # 1-based in the report
    ax.set_xticks(range(12), [str(i + 1) for i in range(12)], fontsize=5.5)
    ax.set_xlabel("head", labelpad=2)
    ax.set_ylabel("layer", labelpad=1)
    ax.tick_params(length=0, pad=1.5)
    ax.grid(False)
    ax.set_title("agreement per head", pad=3)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.set_label("Spearman", labelpad=2)

    ax = fig.add_subplot(gs[0, 4])
    fs.panel_label(ax, "c", x=-0.2, y=1.03)
    cats = [("all heads", "all", fs.TEXT2), ("best head", "best", BLUE), ("optimal", "opt", ORANGE)]
    rng = np.random.default_rng(1)
    for i, (lab, key, c) in enumerate(cats):
        y = np.array(up[key])
        x = i + rng.uniform(-0.14, 0.14, len(y))
        ax.scatter(x, y, s=10, color=c, edgecolor="white", lw=0.3, zorder=3)
        ax.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color=fs.TEXT, lw=1.2, zorder=4)
    ch = np.mean(up["chance"])
    ax.axhline(ch, color=fs.TEXT2, lw=0.7, ls=":")
    ax.text(2.45, ch - 0.012, f"chance {ch:.2f}", fontsize=6, color=fs.TEXT2, ha="right", va="top")
    ax.set_xticks(range(3), [c[0] for c in cats])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.4, 0.9)
    ax.set_ylabel("weight share on upwind sites", labelpad=1)
    ax.set_title("where the weight goes", pad=3)
    ax.grid(axis="x", visible=False)
    fs.save(fig, "fig_attention")
    print("selected heads (layer index from 0, head):", chosen)
    print("per-head mean Spearman: min %.2f max %.2f, head-average %.3f" % (np.nanmin(sp), np.nanmax(sp), np.nanmean(sp)))
    print("share of heads with mean Spearman > 0.3: %.2f, < -0.3: %.2f" % (np.mean(sp > 0.3), np.mean(sp < -0.3)))


# ------------------------------------------------------------------ Figure 5
def fig_beijing():
    from stpsim import beijing as bj
    ll = json.load(open(OUT / "beijing" / "leadlag.json"))
    xy = bj.xy_km(ll["stations"])
    twin = read_csv(OUT / "beijing_like_worlds" / "summary.csv")
    # point estimates and 95% block-bootstrap intervals (scripts/beijing_bootstrap.py)
    bs = json.load(open(OUT / "beijing" / "bootstrap.json"))
    rho_g, rho_w = bs["point"]["grp"], bs["point"]["grp_wind"]
    ci_g, ci_w = bs["ci95"]["grp"], bs["ci95"]["grp_wind"]

    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN * 0.86, 1.75))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    fs.panel_label(ax, "a", x=-0.13, y=1.03)
    names = {"N": "from north", "S": "from south", "E": "from east", "W": "from west"}
    for reg, c in zip(("N", "S", "E", "W"), fs.COLORS[:4]):
        r = ll[reg]
        w = np.array(r["mean_wind_toward_kmh"])
        u = w / np.linalg.norm(w)
        d = np.array([(xy[p["i"]] - xy[p["j"]]) @ u for p in r["pairs"]])
        k = np.array([p["peak_lag_h"] for p in r["pairs"]])
        ax.scatter(d, k, s=7, color=c, edgecolor="white", lw=0.25, alpha=0.9, label=names[reg], zorder=3)
    spd = np.mean([np.linalg.norm(ll[r]["mean_wind_toward_kmh"]) for r in "NSEW"])
    xs = np.linspace(-60, 60, 2)
    ax.plot(xs, xs / spd, color=fs.TEXT2, lw=0.8, ls="--")
    ax.text(-9, 2.7, f"moving with the mean\nwind outside calm\nhours ({spd:.0f} km/h)", fontsize=6, color=fs.TEXT2,
            ha="right", va="top")
    ax.axhline(0, color="#b3b3b3", lw=0.5)
    ax.set_xlim(-60, 60)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("distance of site $i$ downwind of site $j$ (km)", labelpad=2)
    ax.set_ylabel("peak lag of $i$ behind $j$ (h)", labelpad=1)
    ax.legend(loc="lower right", fontsize=6, ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2,
              markerscale=1.4)
    ax.set_title("Beijing: lead-lag by wind regime", pad=3)

    ax = fig.add_subplot(gs[0, 1])
    fs.panel_label(ax, "b", x=-0.17, y=1.03)
    for j, h in enumerate((1, 6)):
        rows = [r for r in twin if int(r["h"]) == h and r["small_G"] == "False"]
        ex = np.array([float(r["rho"]) for r in rows])
        px = np.array([float(r["rho_proxy"]) for r in rows])
        ax.scatter(j - 0.18 + np.linspace(-0.05, 0.05, len(ex)), ex, s=11, color=BLUE, edgecolor="white", lw=0.3,
                   zorder=3, label="simulated, exact $G$" if j == 0 else None)
        ax.scatter(j - 0.02 + np.linspace(-0.05, 0.05, len(px)), px, s=11, facecolor="white", edgecolor=BLUE, lw=0.8,
                   zorder=3, label="simulated, proxy $\\hat G$" if j == 0 else None)
        for x, r, ci in ((j + 0.17, rho_g[j], ci_g[j]), (j + 0.3, rho_w[j], ci_w[j])):
            ax.plot([x, x], ci, color=ORANGE, lw=0.9, zorder=3, solid_capstyle="butt")
        ax.scatter([j + 0.17], [rho_g[j]], s=30, marker="D", color=ORANGE, edgecolor="white", lw=0.4, zorder=4,
                   label="Beijing, grouped" if j == 0 else None)
        ax.scatter([j + 0.3], [rho_w[j]], s=30, marker="D", facecolor="white", edgecolor=ORANGE, lw=1.0, zorder=4,
                   label="Beijing, + wind" if j == 0 else None)
    ax.set_xticks([0, 1], ["$h=1$", "$h=6$"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.4)
    ax.set_ylabel(r"$\rho$", labelpad=1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.3)
    ax.set_title("predicted vs measured share", pad=3)
    fs.save(fig, "fig_beijing")


# ------------------------------------------------------------------ Appendix: covariance
def fig_covariance():
    from stpsim import classical as cl
    cov = json.load(open(OUT / "beijing" / "covariance.json"))
    e = cov["empirical"]
    d = np.array(e["distance_km"])
    C = np.array(e["cov_sym"])
    lags = np.array(e["lags"])
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN * 0.8, 1.7), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    dd = np.linspace(0, 62, 100)
    for k, c in zip((0, 6, 24), fs.COLORS[:3]):
        ax.scatter(d, C[k], s=6, color=c, edgecolor="none", alpha=0.8, label=f"lag {k} h")
        for name, ls in (("separable", "--"), ("gneiting", "-")):
            th = cov["fits"][name]["theta"]
            f = cl.MODELS[name] if hasattr(cl, "MODELS") else None
            fn = f[0] if isinstance(f, tuple) else f
            y = fn(dd, np.full_like(dd, k), th)
            if k == 0:
                y = y - th[-1] * (dd == 0)
            ax.plot(dd, y, color=c, ls=ls, lw=0.9)
    ax.set_xlabel("distance (km)", labelpad=2)
    ax.set_ylabel("covariance of residuals", labelpad=1)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.3), fontsize=6, ncol=3, handletextpad=0.1, columnspacing=0.8,
              markerscale=1.5)
    ax.set_title("space (dashed: separable, solid: Gneiting)", pad=3, fontsize=7)
    ax = axes[1]
    same = d == 0
    ax.plot(lags, C[:, same].mean(1), color=fs.TEXT, lw=1.2, label="empirical, same site")
    for name, ls in (("separable", "--"), ("gneiting", "-")):
        th = cov["fits"][name]["theta"]
        f = cl.MODELS[name]
        fn = f[0] if isinstance(f, tuple) else f
        y = fn(np.zeros_like(lags, dtype=float), lags.astype(float), th)
        y[0] -= th[-1]
        ax.plot(lags, y, color=BLUE, ls=ls, lw=1.0, label={"separable": "separable", "gneiting": "Gneiting"}[name])
    ax.set_xlabel("time lag (h)", labelpad=2)
    ax.set_ylabel("covariance", labelpad=1)
    ax.legend(fontsize=6)
    ax.set_title("time (distance 0)", pad=3, fontsize=7)
    fs.save(fig, "fig_covariance")


if __name__ == "__main__":
    fs.setup()
    which = sys.argv[1:] or ["regime", "attention", "beijing", "covariance"]
    for w in which:
        globals()[f"fig_{w}"]()
