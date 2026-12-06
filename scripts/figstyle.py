"""Shared look for the report figures (matplotlib, saved as vector PDF and PNG into outputs/figures/).

Categorical colors: fixed order blue, orange, aqua, yellow (validated: adjacent-pair CVD
separation >= 11.8, normal-vision >= 23.8; orange / aqua / yellow are below 3:1 contrast on
white, so lines carry direct labels or a legend). Diverging map: blue - light gray - orange.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "outputs" / "figures"

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bgo", ["#1b64be", "#84b9f3", "#efefef", "#f6a57a", "#c4501a"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

TEXT_WIDTH_IN = 7.0      # 8.5 in letter paper minus 2 x 0.75 in margins


def setup():
    for f in ["/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
              "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
              "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf"]:
        if Path(f).exists():
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": "#b3b3b3", "axes.linewidth": 0.6, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def panel_label(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", color=TEXT, ha="left", va="bottom")


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    print("saved", FIG_DIR / f"{name}.pdf")
