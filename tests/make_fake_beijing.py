"""Write fake data in the UCI Beijing CSV format, for testing scripts/beijing_run.py offline.

The fake field is a regional series carried by the wind: under northerly wind the northern
stations lead, under southerly wind the southern ones do, so the lead-lag analysis has a
known answer. Usage: python tests/make_fake_beijing.py OUT_DIR
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stpsim import beijing as bj  # noqa: E402


def main(out_dir: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    time = pd.date_range("2013-03-01 00:00", "2017-02-28 23:00", freq="h")
    T = len(time)
    xy = bj.xy_km()
    north = xy[:, 1]
    speed = 10.0                                              # km/h
    regime = np.repeat(rng.choice([1, -1], size=T // 72 + 1), 72)[:T]   # +1: wind from N, -1: from S
    r = np.zeros(T + 200)
    for t in range(1, len(r)):
        r[t] = 0.97 * r[t - 1] + rng.normal(0, 0.25)
    hours = np.arange(T)
    cols = {}
    for i, st in enumerate(bj.STATION_ORDER):
        # from N: signal reaches southern stations later; lag grows as north decreases
        lag = np.where(regime == 1, (north.max() - north[i]) / speed, (north[i] - north.min()) / speed)
        sig = np.interp(hours - lag + 100, np.arange(len(r)), r)
        local = np.zeros(T)
        for t in range(1, T):
            local[t] = 0.8 * local[t - 1] + rng.normal(0, 0.15)
        daily = 0.3 * np.cos(2 * np.pi * (time.hour.to_numpy() - 20) / 24)
        ylog = 4.0 + sig + local + daily
        pm = np.expm1(ylog).round(1)
        miss = rng.random(T) < 0.01
        gap_starts = rng.choice(T - 30, size=8, replace=False)
        for g in gap_starts:
            miss[g:g + rng.integers(4, 24)] = True
        pm[miss] = np.nan
        wd = np.where(regime == 1, "N", "S").astype(object)
        wd[rng.random(T) < 0.002] = np.nan
        cols[st] = pd.DataFrame({
            "No": np.arange(1, T + 1), "year": time.year, "month": time.month, "day": time.day,
            "hour": time.hour, "PM2.5": pm, "PM10": pm * 1.3, "SO2": 10.0, "NO2": 40.0, "CO": 900.0,
            "O3": 50.0, "TEMP": 12.0, "PRES": 1010.0, "DEWP": 2.0, "RAIN": 0.0, "wd": wd,
            "WSPM": np.round(speed / 3.6 + rng.normal(0, 0.3, T), 1), "station": st,
        })
    d = Path(out_dir) / "PRSA_Data_20130301-20170228"
    d.mkdir(parents=True, exist_ok=True)
    for st, df in cols.items():
        df.to_csv(d / f"PRSA_Data_{st}_20130301-20170228.csv", index=False)
    print(f"wrote {len(cols)} files to {d}")


if __name__ == "__main__":
    main(sys.argv[1])
