from common import *

m = meta()
W = np.load(T + "windows.npy").reshape(-1, 24)
a = m[m.main]
X = W[a.row]
f = a.film.values
g = a.date.values
y = a.PCE_forward.values.copy()
Xc = X.copy()
for d in np.unique(g):
    i = g == d
    Xc[i] -= np.mean([X[f == q].mean(0) for q in np.unique(f[i])], 0)
yc = y - pd.Series(y).groupby(g).transform("mean").values
rg = np.random.default_rng(5)
o = []
from numpy.linalg import solve


def rid(A, b, l=300.0):
    s = A.std(0)
    m0 = A.mean(0)
    Z = (A - m0) / s
    c = solve(Z.T @ Z + l * np.eye(24), Z.T @ (b - b.mean()))
    return lambda Q: ((Q - m0) / s) @ c


for t in range(3):
    s = pd.read_csv(f"{D}run1/scores_centred_{t}.csv.gz")
    s = s[(s.label == "real") & (s.split == "b") & (s.model == "network")]
    is_target = np.isin(a.row.values, s.row.values)
    fo = pd.Series(s.fold.values, index=m.film.values[s.row.values]).groupby(level=0).first()
    k = fo.reindex(f).values
    for label_ in "abc":
        p = np.full(len(y), np.nan)
        for q in range(5) if label_ != "c" else np.unique(g):
            te = (k == q) if label_ != "c" else g == q
            tr = ~te if label_ != "a" else ~(te & is_target)
            yt = y.copy()
            fm = pd.Series(y[tr]).groupby(f[tr]).mean()
            dm = fm.groupby(fm.index.str[:8]).mean()
            yt = y - pd.Series(g.astype(str)).map(dm).values
            p[te] = rid(Xc[tr], yt[tr])(Xc[te])
        e = is_target
        o.append((t, label_, 1 - ((yc - p)[e] ** 2).sum() / ((yc[e] - yc[e].mean()) ** 2).sum()))
r = pd.DataFrame(o, columns=["repeat", "split", "R2"])
r.to_csv(O + "t5_ridge_own.csv", index=False)
print(r.pivot(index="repeat", columns="split", values="R2").round(4), r.groupby("split").R2.mean())
