import os, numpy as np, pandas as pd

D = "analysis/network/"
O = "analysis/network/second_program/"
T = O + "tmp/"
CHANNELS = ["ND", "LP725", "LP780", "SP775"]
SIN = [0, 2, 9, 17, 69, 81, 102]
BLK = np.diff(SIN)
SECONDS = BLK * 7 / 3.0


def meta():
    m = pd.read_csv(D + "meta.csv")
    f = m.FF_forward.replace([np.inf, -np.inf], np.nan)
    m["FF"] = f
    m["row"] = np.arange(len(m))
    m["base"] = (m.ratio == 1) & (m.molarity == 0.67) & (m.evac_duration == 720)
    m["ok"] = m.base & m.FF.between(20, 90) & m.PCE_forward.notna() & (m.date != 20230425)
    g = m[m.ok].groupby("date").film.nunique()
    d12 = list(g[g >= 6].index)
    m["main"] = m.ok & m.date.isin(d12)
    return m


from scipy.stats import t as tdag


def tq(df):
    return tdag.ppf(0.975, df)


def jk(complete, removed):
    s = np.asarray(removed, float)
    k = len(s)
    se = np.sqrt((k - 1) / k * ((s - s.mean(0)) ** 2).sum(0))
    q = tq(k - 1)
    return complete, se, complete - q * se, complete + q * se
