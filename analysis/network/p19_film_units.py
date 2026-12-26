from job_lists import *
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from scipy.stats import t as tq

AL = np.logspace(-1, 4, 16)
out = []


def fit(F, y, w=None):
    s = StandardScaler().fit(F, sample_weight=w)
    m = RidgeCV(AL).fit(s.transform(F), y, sample_weight=w)
    return lambda Q: m.predict(s.transform(Q))


for r in range(3):
    d, _, Xc, target, J, N = jobs(r)
    F = features(Xc)
    y, g, fi = d.y.to_numpy(), d.date.to_numpy(), d.film.to_numpy()
    yc = y - d.groupby("date").y.transform("mean").to_numpy()
    s = pd.read_csv(f"{O}run1/scores_centred_{r}.csv.gz")
    s = s[(s.label == "real") & (s.model == "network")]
    for sp, k, tr, te in J:
        if sp == "a":
            continue
        yt = centre_train(y, g, tr)
        w = 1 / pd.Series(1, fi[tr]).groupby(level=0).transform("sum").to_numpy()
        M = pd.DataFrame(np.c_[F[tr], yt]).groupby(fi[tr]).mean().to_numpy()
        P = {
            "cells": fit(F[tr], yt)(F[te]),
            "weighted cells": fit(F[tr], yt, w)(F[te]),
            "film means": fit(M[:, :-1], M[:, -1])(F[te]),
            "network": s[(s.split == sp) & (s.fold == k)].p.to_numpy(),
        }
        for a, p in P.items():
            q = (
                pd.DataFrame(dict(film=fi[te], date=g[te], y=yc[te], p=p))
                .groupby(["date", "film"])
                .mean()
                .reset_index()
            )
            out.append(q.assign(split=sp, rep=r, form=a))
o = pd.concat(out)
days = np.unique(o.date)
n = len(days)
rows = []
o["e"], o["t"] = (o.y - o.p) ** 2, o.y**2
S = o.groupby(["split", "form", "rep", "date"])[["e", "t"]].sum()


def r2(sp, a, k=None):
    q = S.loc[(sp, a)]
    q = q if k is None else q[q.index.get_level_values("date") != k]
    q = q.groupby("rep").sum()
    return (1 - q.e / q.t).mean()


def add(sp, name, f):
    J = np.array([f(k) for k in days])
    a = f(None)
    h = tq.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((J - J.mean()) ** 2).sum())
    rows.append((sp, name, a, a - h, a + h))


for sp in "bc":
    for a in ("cells", "weighted cells", "film means", "network"):
        add(sp, a, lambda k: r2(sp, a, k))
    for a in ("weighted cells", "film means"):
        add(sp, a + " - cells", lambda k: r2(sp, a, k) - r2(sp, "cells", k))
q = pd.DataFrame(rows, columns="split what value lo hi".split())
q.to_csv(OUT + "film_units.csv", index=False, float_format="%.6f")
print(q.round(4).to_string())
