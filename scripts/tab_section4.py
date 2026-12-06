"""LaTeX tables for the results section and appendix of the report, from the summaries in summaries/.

    python scripts/tab_section4.py
Writes outputs/tables/<name>.tex (booktabs tabular only, no float).
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "summaries"
TAB = ROOT / "outputs" / "tables"
WINDS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
RANGES = [0, 0.05, 0.1, 0.2, 0.3]


def num(x):
    """Two decimals, with a proper minus sign for negative values."""
    return f"${x:.2f}$" if x < 0 else f"{x:.2f}"


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def sid(v, phi, nsr=0.1, k=0):
    f = lambda x: f"{x:g}"  # noqa: E731
    return f"v{f(v)}_phi{f(phi)}_nsr{f(nsr)}_k{k}"


def write(name, body):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / f"{name}.tex").write_text(body)
    print(f"--- {name}\n{body}")


M = {(r["setting_id"], int(r["h"])): r for r in read_csv(OUT / "main_sweep" / "summary.csv")}


def q1_by_horizon():
    """Table 3: rho split with the cross-learning control (readable settings, medians)."""
    rows = read_csv(OUT / "cross_learning_control" / "summary.csv")
    f = lambda R, k: np.array([float(r[k]) for r in R])  # noqa: E731
    lines = [r"\begin{tabular}{@{}crccccc@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{$\rho$ split into} & \multicolumn{2}{c}{remaining gap} \\",
             r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"$h$ & settings & $\rho$ & neighbors & cross-learning & temporal & spatial \\", r"\midrule"]
    for h in (1, 6, 12, 24):
        R = [r for r in rows if int(r["h"]) == h and r["small_G"] == "False"]
        if not R:
            lines.append(rf"{h} & 0 of 35 & \multicolumn{{5}}{{c}}{{no setting with $G/R_{{\text{{own}}}}\ge0.05$}} \\")
            continue
        G, own, ctl = f(R, "G_th"), f(R, "R_own_th"), f(R, "R_ctrl")
        sp, cl, rho = f(R, "rho_spatial_ctrl"), f(R, "rho_cross_ctrl"), f(R, "rho")
        lines.append(rf"{h} & {len(R)} of 35 & {np.median(rho):.2f} & {np.median(sp):.2f} ({sp.min():.2f}--{sp.max():.2f}) & "
                     rf"{num(np.median(cl))} & {np.median(ctl - own):.2f} & {np.median((1 - sp) * G):.2f} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("q1_by_horizon", "\n".join(lines) + "\n")


def app_control():
    """Appendix: both controls by horizon, and the split of the gap when all of rho counts as spatial."""
    rows = read_csv(OUT / "cross_learning_control" / "summary.csv")
    f = lambda R, k: np.array([float(r[k]) for r in R])  # noqa: E731
    lines = [r"\begin{tabular}{@{}ccccccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{independent field} & \multicolumn{2}{c}{time-shifted} & "
             r"\multicolumn{2}{c}{gap, all of $\rho$ spatial} & \multicolumn{2}{c}{gap, time-shifted} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
             r"$h$ & neighbors & cross & neighbors & cross & temporal & spatial & temporal & spatial \\", r"\midrule"]
    for h in (1, 6, 12):
        R = [r for r in rows if int(r["h"]) == h and r["small_G"] == "False"]
        G, own, uni = f(R, "G_th"), f(R, "R_own_th"), f(R, "R_uni")
        rho, shf = f(R, "rho"), f(R, "R_ctrl_shift")
        sp, cl = f(R, "rho_spatial_ctrl"), f(R, "rho_cross_ctrl")
        sps, cls = f(R, "rho_spatial_ctrl_shift"), f(R, "rho_cross_ctrl_shift")
        c = [np.median(sp), np.median(cl), np.median(sps), np.median(cls), np.median(uni - own),
             np.median((1 - rho) * G), np.median(shf - own), np.median((1 - sps) * G)]
        lines.append(f"{h} & " + " & ".join(num(x) for x in c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_control", "\n".join(lines) + "\n")


def beijing_forecasts():
    def parse(path):
        out = {}
        for line in Path(path).read_text().splitlines():
            p = line.split()
            if len(p) >= 9 and p[0] not in ("method", "Beijing,", "G_proxy", "rho_real", "time", "separable",
                                            "gneiting", "wind", "timings", "Synthetic", "setting"):
                try:
                    out[p[0]] = [float(x) for x in p[1:9]]
                except ValueError:
                    pass
        return out
    T = parse(OUT / "beijing" / "table.txt")
    T["timesfm_uni"] = parse(OUT / "timesfm" / "table.txt")["timesfm_uni"]
    order = [("persistence", "Persistence"), ("seasonal_mean", "Seasonal mean"),
             ("ar_own", "AR (own past)"), ("var_yw", "VAR (all sites)"),
             ("kriging_separable", "Kriging, separable"), ("kriging_gneiting", "Kriging, Gneiting"),
             ("chronos_uni", "Chronos-2, alone"), ("chronos_grp", "Chronos-2, grouped"),
             ("chronos_grp_wind", "Chronos-2, grouped + wind"), ("timesfm_uni", "TimesFM 2.5, alone")]
    A = np.array([T[k] for k, _ in order])
    best = A.argmin(0)
    lines = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{MSE} & \multicolumn{4}{c}{CRPS} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
             r"Method & $h=1$ & 6 & 12 & 24 & $h=1$ & 6 & 12 & 24 \\", r"\midrule"]
    for i, (k, lab) in enumerate(order):
        cells = []
        for j, x in enumerate(A[i]):
            s = f"{x:.3f}"
            cells.append(rf"\textbf{{{s}}}" if best[j] == i else s)
        if k in ("ar_own", "chronos_uni"):
            lines.append(r"\addlinespace[2pt]")
        lines.append(lab + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("beijing_forecasts", "\n".join(lines) + "\n")


def app_noise_distractors():
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r"Setting & $G/R_{\text{own}}$ at $h=1$ & $\rho$, $h=1$ & $\rho$, $h=6$ & $\rho$, $h=12$ \\",
             r"\midrule"]
    for lab, s in [("noise ratio 0.01", sid(0.05, 0.1, 0.01)), ("noise ratio 0.1 (base)", sid(0.05, 0.1)),
                   ("noise ratio 0.5", sid(0.05, 0.1, 0.5)), ("noise ratio 1", sid(0.05, 0.1, 1)),
                   ("4 distractors", sid(0.05, 0.1, 0.1, 4)), ("12 distractors", sid(0.05, 0.1, 0.1, 12)),
                   ("24 distractors", sid(0.05, 0.1, 0.1, 24))]:
        if lab == "4 distractors":
            lines.append(r"\addlinespace[2pt]")
        c = [f"{float(M[(s, 1)]['G_rel']):.3f}"]
        for h in (1, 6, 12):
            r = M[(s, h)]
            mark = r"$^\dagger$" if r["small_G"] == "True" else ""
            c.append(f"{float(r['rho']):.2f} ({float(r['rho_se']):.2f}){mark}")
        lines.append(lab + " & " + " & ".join(c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_noise_distractors", "\n".join(lines) + "\n")


def app_grel_grid():
    lines = [r"\begin{tabular}{@{}l" + "c" * len(WINDS) + "@{}}", r"\toprule",
             r"$\phi$ $\backslash$ $|v|$ & " + " & ".join(f"{v:g}" for v in WINDS) + r" \\", r"\midrule"]
    for p in RANGES[::-1]:
        c = [f"{100 * float(M[(sid(v, p), 1)]['G_rel']):.0f} / {100 * float(M[(sid(v, p), 6)]['G_rel']):.0f}"
             for v in WINDS]
        lines.append(f"{p:g} & " + " & ".join(c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_grel_grid", "\n".join(lines) + "\n")


def app_h1():
    rows = read_csv(OUT / "lag_experiment" / "summary.csv")
    lines = [r"\begin{tabular}{@{}c" + "ccc" * 3 + "@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{$h=1$} & \multicolumn{3}{c}{$h=6$} & \multicolumn{3}{c}{$h=24$} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r"$\tau$ & $G/R_{\text{own}}$ & grouped & aligned & $G/R_{\text{own}}$ & grouped & aligned & "
             r"$G/R_{\text{own}}$ & grouped & aligned \\", r"\midrule"]
    for tau in (4, 8, 16, 24, 32):
        c = []
        for h in (1, 6, 24):
            r = [x for x in rows if int(x["tau"]) == tau and int(x["h"]) == h][0]
            c += [f"{float(r['G_rel']):.2f}", f"{float(r['rho_grp']):.2f}", f"{float(r['rho_aligned']):.2f}"]
        lines.append(f"{tau} & " + " & ".join(c) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_h1", "\n".join(lines) + "\n")


def app_heads():
    lines = [r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
             r"$|v|$ & $\phi$ & $h$ & best head & \multicolumn{3}{c}{rank agreement} & \multicolumn{3}{c}{upwind share} \\",
             r"\cmidrule(lr){5-7}\cmidrule(l){8-10}",
             r" & & & (layer, head) & chosen & held out & all heads & all heads & best head & optimal \\",
             r"\midrule"]
    for line in (OUT / "attention_heads" / "table_heads.txt").read_text().splitlines():
        p = line.split()
        if not p or not p[0].startswith("v0"):
            continue
        v = p[0].split("_")[0][1:]
        phi = p[0].split("_")[1][3:]
        l, k = (int(x) + 1 for x in p[2].strip("()").split(","))
        lines.append(f"{v} & {phi} & {p[1]} & ({l}, {k}) & " + " & ".join(f"{float(x):.2f}" for x in p[3:9]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_heads", "\n".join(lines) + "\n")


def app_twin():
    rows = read_csv(OUT / "beijing_like_worlds" / "summary.csv")
    lines = [r"\begin{tabular}{@{}cccccccccc@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{$h=1$} & \multicolumn{3}{c}{$h=6$} \\",
             r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
             r"$|v|$ & $\phi$ & lag (h) & $G/R_{\text{own}}$ & $\rho$ (exact $G$) & $\rho$ (proxy $\hat G$) & "
             r"$G/R_{\text{own}}$ & $\rho$ (exact $G$) & $\rho$ (proxy $\hat G$) \\", r"\midrule"]
    for v in (0.07, 0.15, 0.3):
        for p in (0.5, 1):
            s = f"v{v:g}_phi{p:g}_nsr0.05_k0"
            c = [f"{v:g}", f"{p:g}"]
            for h in (1, 6):
                r = [x for x in rows if x["setting_id"] == s and int(x["h"]) == h][0]
                if h == 1:
                    c.append(f"{float(r['upwind_lag_median']):.1f}")
                mark = r"$^\dagger$" if r["small_G"] == "True" else ""
                c += [f"{float(r['G_rel']):.3f}", f"{float(r['rho']):.2f}{mark}", f"{float(r['rho_proxy']):.2f}{mark}"]
            lines.append(" & ".join(c) + r" \\")
    lines[1] = lines[1]
    lines[0] = r"\begin{tabular}{@{}ccccccccc@{}}"
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_twin", "\n".join(lines) + "\n")


def app_leadlag():
    ll = json.load(open(OUT / "beijing" / "leadlag.json"))
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"Wind from & hours & mean wind (km/h) & fitted transport (km/h) & angle between & "
             r"median $|$lag$|$ (h) & pairs \\", r"\midrule"]
    names = {"N": "north", "S": "south", "E": "east", "W": "west"}
    for reg in "NSEW":
        r = ll[reg]
        w, a = np.array(r["mean_wind_toward_kmh"]), np.array(r["advection_kmh"])
        ang = np.degrees(np.arctan2(a[1], a[0]) - np.arctan2(w[1], w[0]))
        ang = (ang + 180) % 360 - 180
        lines.append(f"{names[reg]} & {r['hours']:,} & {np.linalg.norm(w):.1f} & {np.linalg.norm(a):.1f} & "
                     f"{abs(ang):.0f}$^\\circ$ & {r['median_abs_peak_lag_h']:.1f} & {len(r['pairs'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_leadlag", "\n".join(lines) + "\n")


def app_synth():
    def rows(path):
        out = {}
        for line in Path(path).read_text().splitlines():
            p = line.split()
            if p and p[0].startswith("chronos_"):
                out[p[0]] = [float(x) for x in p[1:9]]
        return out
    a = rows(OUT / "beijing" / "table.txt")
    s = rows(OUT / "chronos_synth" / "table.txt")
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"Input & Pretraining & MSE $h=1$ & $h=6$ & $h=12$ & $h=24$ \\", r"\midrule"]
    for k, lab in (("chronos_uni", "alone"), ("chronos_grp", "grouped"), ("chronos_grp_wind", "grouped + wind")):
        lines.append(f"{lab} & real + synthetic & " + " & ".join(f"{x:.3f}" for x in a[k][:4]) + r" \\")
        lines.append(f" & synthetic only & " + " & ".join(f"{x:.3f}" for x in s[k][:4]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("app_synth", "\n".join(lines) + "\n")


if __name__ == "__main__":
    q1_by_horizon()
    app_control()
    beijing_forecasts()
    app_noise_distractors()
    app_grel_grid()
    app_h1()
    app_heads()
    app_twin()
    app_leadlag()
    app_synth()
