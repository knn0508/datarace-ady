"""build_features(df, origin): leak-free features indexed by id.

df holds history AND rows to predict (train and/or test rows, `occupancy` may be NaN/absent
for rows to predict). Only rows with trip_date <= origin and a known occupancy are used as
history. Rows with trip_date <= origin get leave-one-trip-out profile encodings so their own
target never enters their features; rows after origin see the whole history.
"""
import numpy as np
import pandas as pd

K_SHRINK = 5.0          # empirical-Bayes prior strength (pseudo-observations)
DAILY_START = pd.Timestamp("2024-06-14")   # daily service starts (weekend-only before)

# profile levels, coarse -> fine; each is shrunk towards its parent
LEVELS = [
    ("ts", ["train_n", "segment_order"]),
    ("tsd", ["train_n", "segment_order", "dow"]),
    ("tsm", ["train_n", "segment_order", "month"]),
    ("tsdm", ["train_n", "segment_order", "dow", "month"]),
    ("td", ["train_n", "dow"]),
]


def _static(d):
    f = pd.DataFrame(index=d.index)
    dt = d["trip_date"]
    f["train_n"] = d["train_n"]
    f["route"] = d["route"].map(
        {"Bakı-Qəbələ-Bakı": 0, "Bakı-Qazax-Bakı": 1, "Gəncə-Qəbələ-Gəncə": 2}).fillna(-1)
    f["direction"] = d["direction"].map(
        {"Bakı-Qəbələ": 0, "Qəbələ-Bakı": 1, "Bakı-Qazax": 2, "Qazax-Bakı": 3,
         "Gəncə-Qəbələ": 4, "Qəbələ-Gəncə": 5}).fillna(-1)
    f["segment_order"] = d["segment_order"]
    f["n_segments"] = d["n_segments"]
    f["rel_pos"] = (d["segment_order"] - 1) / (d["n_segments"] - 1).clip(lower=1)
    f["from_station_id"] = d["from_station_id"]
    f["to_station_id"] = d["to_station_id"]
    t = d["departure_time"].str.split(":", expand=True).astype(float)
    f["dep_hour"] = t[0] + t[1] / 60.0
    f["capacity"] = d["capacity"]
    f["dow"] = d["dow"]
    f["month"] = d["month"]
    f["doy"] = dt.dt.dayofyear
    f["is_weekend"] = (d["dow"] >= 5).astype(int)
    f["daily_regime"] = (dt >= DAILY_START).astype(int)
    return f


def _profiles(d, hist, loo):
    """Shrunk target encodings. loo: mask of rows in d that are history; their whole trip is left out."""
    out = {}
    gmean = hist["occupancy"].mean()
    for name, keys in LEVELS:
        g = hist.groupby(keys)["occupancy"].agg(["sum", "count"])
        m = d[keys].merge(g, left_on=keys, right_index=True, how="left")
        s = m["sum"].fillna(0.0).to_numpy()
        c = m["count"].fillna(0.0).to_numpy()
        # leave-one-TRIP-out: remove this row's whole trip (train_n, trip_date) from the group
        tg = hist.groupby(keys + ["trip_date"])["occupancy"].agg(["sum", "count"])
        tm = d[keys + ["trip_date"]].merge(tg, left_on=keys + ["trip_date"], right_index=True, how="left")
        ts_ = tm["sum"].fillna(0.0).to_numpy()
        tc_ = tm["count"].fillna(0.0).to_numpy()
        s = s - np.where(loo, ts_, 0.0)
        c = c - np.where(loo, tc_, 0.0)
        c = c.astype(float)
        out[name + "_n"] = c
        out[name + "_raw"] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
        out[name + "_s"], out[name + "_c"] = s, c
    f = pd.DataFrame(out, index=d.index)
    # hierarchical shrinkage: global -> ts -> tsd / tsm -> tsdm
    parent = pd.Series(gmean, index=d.index)
    for name in ["ts", "tsd", "tsm"]:
        f[name + "_mean"] = (f[name + "_s"] + K_SHRINK * parent) / (f[name + "_c"] + K_SHRINK)
        if name == "ts":
            parent = f["ts_mean"]
    f["tsdm_mean"] = (f["tsdm_s"] + K_SHRINK * f["tsd_mean"]) / (f["tsdm_c"] + K_SHRINK)
    f["td_mean"] = (f["td_s"] + K_SHRINK * gmean) / (f["td_c"] + K_SHRINK)
    keep = [c for c in f.columns if c.endswith("_mean") or c.endswith("_n")]
    return f[keep]


def _last_year(d, hist):
    """Same train/segment 364 days earlier (same DOW) and +-7 day window mean 364 days earlier."""
    f = pd.DataFrame(index=d.index)
    key = ["train_n", "segment_order"]
    h = hist[key + ["trip_date", "occupancy"]]
    ly = d[key].copy()
    ly["trip_date"] = d["trip_date"] - pd.Timedelta(days=364)
    m = ly.merge(h.drop_duplicates(key + ["trip_date"]), on=key + ["trip_date"], how="left")
    f["ly_same_day"] = m["occupancy"].to_numpy()
    # +-7 day window: join on week offsets
    acc = np.zeros(len(d)); cnt = np.zeros(len(d))
    for off in range(-7, 8):
        q = d[key].copy()
        q["trip_date"] = d["trip_date"] - pd.Timedelta(days=364 + off)
        mm = q.merge(h.drop_duplicates(key + ["trip_date"]), on=key + ["trip_date"], how="left")
        v = mm["occupancy"].to_numpy()
        ok = ~np.isnan(v)
        acc[ok] += v[ok]; cnt[ok] += 1
    f["ly_win_mean"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return f


def _yoy(d, hist, origin):
    """Per-train YoY growth: last 56 days up to origin vs same window a year earlier."""
    w = pd.Timedelta(days=56)
    cur = hist[hist["trip_date"] > origin - w].groupby("train_n")["occupancy"].mean()
    prev = hist[(hist["trip_date"] > origin - w - pd.Timedelta(days=364)) &
                (hist["trip_date"] <= origin - pd.Timedelta(days=364))].groupby("train_n")["occupancy"].mean()
    ratio = (cur / prev).clip(0.3, 3.0)
    f = pd.DataFrame(index=d.index)
    f["yoy_ratio"] = d["train_n"].map(ratio).to_numpy()
    f["recent_level"] = d["train_n"].map(cur).to_numpy()
    return f


def build_features(df, origin):
    origin = pd.Timestamp(origin)
    d = df.copy()
    d["trip_date"] = pd.to_datetime(d["trip_date"])
    if "occupancy" not in d:
        d["occupancy"] = np.nan
    # hide every target after origin so nothing downstream can see it
    d.loc[d["trip_date"] > origin, "occupancy"] = np.nan
    d["dow"] = d["trip_date"].dt.dayofweek
    d["month"] = d["trip_date"].dt.month
    d = d.set_index("id", drop=False)
    hist = d[d["occupancy"].notna()]
    d["_y"] = d["occupancy"].fillna(0.0)
    loo = (d["occupancy"].notna()).to_numpy()
    feats = [_static(d), _profiles(d, hist, loo), _last_year(d, hist), _yoy(d, hist, origin)]
    f = pd.concat(feats, axis=1)
    f["horizon"] = (d["trip_date"] - origin).dt.days.clip(lower=0)
    # TODO(01): join calendar features (holidays, transfers, school breaks) once loader merged
    return f


FEATURE_COLS = None  # all columns returned by build_features are model inputs
