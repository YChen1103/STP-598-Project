"""UCI Beijing Multi-Site Air Quality data: download, load, preprocess.

Source: Zhang et al. (2017), UCI ML Repository, DOI 10.24432/C5RK5G (CC BY 4.0).
12 sites, hourly, 2013-03-01 00:00 to 2017-02-28 23:00 (35,064 hours per site).

Station coordinates are not in the files. The values below are the Beijing Municipal
Environmental Monitoring Center site locations as listed in the KDD Cup 2018 station
table (lon, lat in degrees; accurate to roughly 1 km, which is enough for distances
of 5-50 km between sites).
"""

from __future__ import annotations

import glob
import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np

UCI_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"

STATIONS = {  # name: (lon, lat)
    "Aotizhongxin": (116.397, 39.982),
    "Changping": (116.230, 40.217),
    "Dingling": (116.220, 40.292),
    "Dongsi": (116.417, 39.929),
    "Guanyuan": (116.339, 39.929),
    "Gucheng": (116.184, 39.914),
    "Huairou": (116.628, 40.328),
    "Nongzhanguan": (116.461, 39.937),
    "Shunyi": (116.655, 40.127),
    "Tiantan": (116.407, 39.886),
    "Wanliu": (116.287, 39.987),
    "Wanshouxigong": (116.352, 39.878),
}
STATION_ORDER = list(STATIONS)

# wind direction (the direction the wind blows FROM), degrees clockwise from north
COMPASS = {d: 22.5 * k for k, d in enumerate(
    ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}

TRAIN_END = np.datetime64("2016-03-01T00:00")     # train: [start, TRAIN_END), test: [TRAIN_END, end]


def download(data_dir: str) -> None:
    """Fetch the UCI archive (zip in a zip) and extract the 12 CSV files into data_dir."""
    os.makedirs(data_dir, exist_ok=True)
    if glob.glob(os.path.join(data_dir, "**", "PRSA_Data_*_20130301-20170228.csv"), recursive=True):
        return
    with urllib.request.urlopen(UCI_URL, timeout=120) as r:
        outer = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in outer.namelist():
        if name.endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(outer.read(name)))
            inner.extractall(data_dir)
        elif name.endswith(".csv"):
            outer.extract(name, data_dir)


def xy_km(names=None) -> np.ndarray:
    """Equirectangular projection to km around the network centroid, shape (n, 2) = (east, north)."""
    names = STATION_ORDER if names is None else names
    ll = np.array([STATIONS[s] for s in names])
    lon0, lat0 = ll.mean(axis=0)
    x = (ll[:, 0] - lon0) * 111.32 * np.cos(np.radians(lat0))
    y = (ll[:, 1] - lat0) * 110.57
    return np.column_stack([x, y])


@dataclass
class Panel:
    """Hourly panel, arrays of shape (T, n) in STATION_ORDER."""

    time: np.ndarray          # datetime64[h], (T,)
    pm25: np.ndarray          # raw PM2.5 (ug/m3) with NaN
    y: np.ndarray             # log(1 + PM2.5), gaps <= max_gap interpolated, longer gaps NaN
    u: np.ndarray             # wind toward east (m/s), gaps interpolated
    v: np.ndarray             # wind toward north (m/s)
    wspm: np.ndarray
    stations: list
    raw_missing_frac: np.ndarray    # (n,) share of missing PM2.5 before interpolation
    filled_frac: np.ndarray         # (n,) share filled by interpolation

    @property
    def n(self):
        return len(self.stations)

    @property
    def train_mask(self):
        return self.time < TRAIN_END


def fill_short_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate NaN runs of length <= max_gap that have data on both sides (per column)."""
    x = x.copy()
    T = x.shape[0]
    for j in range(x.shape[1]):
        col = x[:, j]
        isn = np.isnan(col)
        if not isn.any():
            continue
        d = np.diff(np.concatenate([[0], isn.astype(int), [0]]))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]          # run = [start, end)
        for s, e in zip(starts, ends):
            if e - s <= max_gap and s > 0 and e < T:
                col[s:e] = np.interp(np.arange(s, e), [s - 1, e], [col[s - 1], col[e]])
    return x


def load(data_dir: str, max_gap: int = 3) -> Panel:
    import pandas as pd

    files = sorted(glob.glob(os.path.join(data_dir, "**", "PRSA_Data_*_20130301-20170228.csv"), recursive=True))
    if len(files) != 12:
        raise FileNotFoundError(f"expected 12 PRSA_Data_*.csv files under {data_dir}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    t_index = pd.date_range(df["time"].min(), df["time"].max(), freq="h")

    def pivot(col):
        p = df.pivot(index="time", columns="station", values=col).reindex(t_index)
        return p[STATION_ORDER].to_numpy(dtype=float)

    pm = pivot("PM2.5")
    ws = pivot("WSPM")
    wd = df.pivot(index="time", columns="station", values="wd").reindex(t_index)[STATION_ORDER]
    theta = np.radians(wd.apply(lambda c: c.map(COMPASS)).to_numpy(dtype=float))
    u = -ws * np.sin(theta)                                 # blowing toward = opposite of "from"
    v = -ws * np.cos(theta)

    y_raw = np.log1p(pm)
    y = fill_short_gaps(y_raw, max_gap)
    return Panel(
        time=t_index.to_numpy().astype("datetime64[h]"),
        pm25=pm,
        y=y,
        u=fill_short_gaps(u, max_gap),
        v=fill_short_gaps(v, max_gap),
        wspm=fill_short_gaps(ws, max_gap),
        stations=list(STATION_ORDER),
        raw_missing_frac=np.isnan(pm).mean(axis=0),
        filled_frac=(np.isnan(y_raw) & ~np.isnan(y)).mean(axis=0),
    )


def test_origins(panel: Panel, stride: int = 24, need: int = 48, L: int = 512, hmax: int = 24) -> np.ndarray:
    """Forecast origins t0 (index of the last observed hour) in the test year, every `stride` hours.

    An origin is kept when every station has no missing value in the last `need` hours
    (the classical predictors use up to 48 lags) and t0 - L + 1 >= 0. Targets that are
    missing are masked at scoring time, not dropped here.
    """
    T = len(panel.time)
    first = int(np.argmax(panel.time >= TRAIN_END))
    cand = np.arange(max(first, L - 1), T - hmax, stride)
    ok = np.array([not np.isnan(panel.y[t0 - need + 1 : t0 + 1]).any() for t0 in cand])
    return cand[ok]
