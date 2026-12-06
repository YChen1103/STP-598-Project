"""LaTeX rows for the appendix table of Beijing sites (Section 2): coordinates and data summary.

    python scripts/tab_section2.py > outputs/tables/beijing_sites.tex
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stpsim import beijing as bj  # noqa: E402

e = json.load(open(ROOT / "summaries" / "beijing" / "eda.json"))
xy = np.array(e["xy_km"])
print(r"\begin{tabular}{@{}lrrrrrrrr@{}}")
print(r"\toprule")
print(r"Site & Lon & Lat & East (km) & North (km) & Mean & Median & 95\% & Missing / filled (\%) \\")
print(r"\midrule")
for i, s in enumerate(e["stations"]):
    lon, lat = bj.STATIONS[s]
    print(f"{s} & {lon:.3f} & {lat:.3f} & {xy[i, 0]:.1f} & {xy[i, 1]:.1f} & {e['pm25_mean_train'][i]:.1f} & "
          f"{e['pm25_median_all'][i]:.0f} & {e['pm25_p95_all'][i]:.0f} & "
          f"{100 * e['raw_missing_frac'][i]:.1f} / {100 * e['filled_frac'][i]:.1f} \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
