"""Two-stage alt model: trip-level demand x segment shape (shrunk).

Stage 1: trip mean occupancy via StatMean on a trip-level frame, times a pooled holiday multiplier.
Stage 2: per (train_n, segment[, weekend]) ratio y / trip_mean, recency weighted, shrunk toward 1.
Uses only rows with trip_date <= origin.
"""
import numpy as np
import pandas as pd

from .stat_mean import StatMean, _holiday_flag

CFG = dict(half_life=240.0, season_bonus=3.0, k=3.0, k_shape=5.0, shape_hl=365.0, hol_mult=True, hol_k=30.0, regime=False,
           damp=False, hl_long=720.0, hl_short=45.0, alpha=1.0, phi=0.8)


def _trips(df):
    g = df.assign(from_station_id=0, to_station_id=0).groupby(["train_n", "trip_date"], as_index=False)
    return g.agg(occupancy=("occupancy", "mean"), n_segments=("n_segments", "first"),
                 from_station_id=("from_station_id", "first"), to_station_id=("to_station_id", "first"))


def _qtrips(df):
    return (df[["train_n", "trip_date"]].drop_duplicates().assign(from_station_id=0, to_station_id=0))


class TwoStage:
    def __init__(self, **kw):
        self.cfg = {**CFG, **kw}

    def fit(self, train_df, origin):
        c = self.cfg
        o = pd.Timestamp(origin)
        df = train_df[pd.to_datetime(train_df["trip_date"]) <= o].copy()
        self.o = o
        tr = _trips(df)
        self.lvl = StatMean(half_life=c["half_life"], season_bonus=c["season_bonus"], k=c["k"], hol=False, regime=c["regime"]).fit(tr, origin)
        self.lvl_s = self.lvl_l = None
        if c["damp"]:
            kw = dict(season_bonus=c["season_bonus"], k=c["k"], hol=False, regime=c["regime"])
            self.lvl_s = StatMean(half_life=c["hl_short"], **kw).fit(tr, origin)
            self.lvl_l = StatMean(half_life=c["hl_long"], **kw).fit(tr, origin)
        # pooled holiday multiplier from in-sample trip ratios
        self.hm = {0: 1.0, 1: 1.0, 2: 1.0}
        if c["hol_mult"]:
            base = self.lvl.predict(tr)
            f = _holiday_flag(pd.to_datetime(tr["trip_date"])).to_numpy()
            y = tr["occupancy"].to_numpy()
            for h in (1, 2):
                m = f == h
                n = m.sum()
                r = y[m].sum() / max(base[m].sum(), 1e-9) if n else 1.0
                self.hm[h] = (n * r + c["hol_k"]) / (n + c["hol_k"])
        # shape
        tm = df.groupby(["train_n", "trip_date"])["occupancy"].transform("mean")
        ok = (tm > 0.02).to_numpy()
        d = pd.DataFrame({
            "train_n": df["train_n"].to_numpy(),
            "seg": (df["from_station_id"].astype(str) + "_" + df["to_station_id"].astype(str)).to_numpy(),
            "we": (pd.to_datetime(df["trip_date"]).dt.dayofweek >= 4).astype(int).to_numpy(),
            "r": (df["occupancy"] / tm.where(tm > 0.02, np.nan)).to_numpy(),
            "w": 0.5 ** ((o - pd.to_datetime(df["trip_date"])).dt.days.to_numpy() / c["shape_hl"]),
        })[ok]
        d["wr"] = d["w"] * d["r"]
        self.s1 = d.groupby(["train_n", "seg"])[["w", "wr"]].sum()
        self.s2 = d.groupby(["train_n", "seg", "we"])[["w", "wr"]].sum()
        return self

    def predict(self, df):
        c = self.cfg
        q = _qtrips(df)
        q["lvl"] = self.lvl.predict(q)
        if c["damp"]:
            h = (pd.to_datetime(q["trip_date"]) - self.o).dt.days.clip(lower=0).to_numpy()
            ls, ll = self.lvl_s.predict(q), self.lvl_l.predict(q)
            q["lvl"] = ll + c["alpha"] * c["phi"] ** (h / 30.0) * (ls - ll)
        dt = pd.to_datetime(q["trip_date"])
        hf = _holiday_flag(dt).to_numpy()
        q["lvl"] = q["lvl"].to_numpy() * np.array([self.hm[h] for h in hf])
        m = df[["train_n", "trip_date"]].merge(q[["train_n", "trip_date", "lvl"]], how="left", on=["train_n", "trip_date"])
        key = pd.DataFrame({
            "train_n": df["train_n"].to_numpy(),
            "seg": (df["from_station_id"].astype(str) + "_" + df["to_station_id"].astype(str)).to_numpy(),
            "we": (pd.to_datetime(df["trip_date"]).dt.dayofweek >= 4).astype(int).to_numpy(),
        })
        a = key.merge(self.s1, how="left", left_on=["train_n", "seg"], right_index=True)
        s1 = ((a["wr"].fillna(0) + c["k_shape"] * 1.0) / (a["w"].fillna(0) + c["k_shape"])).to_numpy()
        b = key.merge(self.s2, how="left", left_on=["train_n", "seg", "we"], right_index=True)
        s2 = ((b["wr"].fillna(0) + c["k_shape"] * s1) / (b["w"].fillna(0) + c["k_shape"])).to_numpy()
        return np.maximum(m["lvl"].to_numpy() * s2, 0.0)


_M = None


def fit(train_df, origin, **kw):
    global _M
    _M = TwoStage(**kw).fit(train_df, origin)
    return _M


def predict(df):
    return _M.predict(df)
