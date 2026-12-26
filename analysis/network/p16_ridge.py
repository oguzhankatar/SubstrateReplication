import glob
from network import *
from scipy.stats import t as tq

m = pd.read_csv(O + "meta.csv")
d, _ = primary(*data())
dm = d.groupby("date").y.mean()
out = []
s = pd.concat([pd.read_csv(OUT + f"scores_centred_{r}.csv.gz").assign(rep=r) for r in range(3)])
s = s[(s.label == "real") & s.model.isin(["network", "ridge"])]
s["date"] = m.date.to_numpy()[s.row]
s["yc"] = s.y - s.date.map(dm)
s["e"] = (s.yc - s.p) ** 2
s["t"] = s.yc**2


def jack(name, f, days):
    J = np.array([f(k) for k in days])
    n = len(days)
    a = f(None)
    h = tq.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())
    out.append((name, a, a - h, a + h))


G = s.groupby(["split", "model", "rep", "date"])[["e", "t"]].sum()
days = np.unique(s.date)


def r2(sp, mo, k):
    q = G.loc[(sp, mo)]
    q = q if k is None else q[q.index.get_level_values("date") != k]
    q = q.groupby("rep").sum()
    return (1 - q.e / q.t).mean()


for sp in "abc":
    jack(f"network - ridge, {sp}", lambda k: r2(sp, "network", k) - r2(sp, "ridge", k), days)
d["yc"] = d.y - d.date.map(dm)
g = d.groupby("patchID").yc
f = d.groupby(["patchID", "film"]).yc
d["p"] = (g.transform("sum") - f.transform("sum")) / (g.transform("size") - f.transform("size"))
c = lambda q, v: q[v] - q.groupby("film")[v].transform("mean")
w = lambda k: d if k is None else d[d.date != k]
jack("position label, r within films", lambda k: np.corrcoef(c(w(k), "yc"), c(w(k), "p"))[0, 1], days)
jack("position label, R2", lambda k: 1 - ((w(k).yc - w(k).p) ** 2).sum() / (w(k).yc ** 2).sum(), days)
o = pd.DataFrame(out, columns="what value lo hi".split())
o.to_csv(OUT + "ridge.csv", index=False, float_format="%.6f")
print(len(d), "cells", d.patchID.nunique(), "labels")
print(o.round(4).to_string())
