from common import *
from numba import njit
from coverage_kernel import *

m = meta()
a = m[m.main]
a = a[a.groupby("film").film.transform("size") >= 25]
f = np.sort(a.film.values)
u, b0, cn = np.unique(f, return_index=True, return_counts=True)
ic = np.repeat(np.arange(len(u)), cn)
P = np.array([0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 1.0])
rg = np.random.default_rng(77)
TW = np.full(80000, 2.0)
K = (4, 8, 16, 32, 100)
S = {(k, q): 0 for k in K for q in (0, 1)}
NP = 1500
for n in range(NP):
    V = np.sqrt(P) * rg.standard_normal(len(u))[ic][:, None] + np.sqrt(1 - P) * rg.standard_normal(len(f))[:, None]
    T = (np.add.reduceat(V, b0, 0) / cn[:, None]).mean(0)
    T = np.stack([T, T])
    for k, q in S:
        S[k, q] = (
            S[k, q]
            + draw_test(
                V,
                b0,
                cn,
                np.arange(len(u)),
                k,
                40,
                int(rg.integers(2**31)),
                bool(q),
                T,
                np.array([tq(99), tq(k - 1)]),
                np.full(len(P), 1e-9),
                TW,
                0.002,
            )[:2]
            / NP
        )
import itertools

CP = list(itertools.combinations(range(4), 2))
q = np.array([])
row = np.load(D + "run1/attributions_0.npz")["row"]
fr = m.film.values[row]
ok = pd.Series(fr).groupby(fr).transform("size").values >= 25
sh = np.zeros((10, 6))
for r in range(10):
    c = np.abs(np.load(D + f"run1/attributions_{r}.npz")["eg_trained"].astype(float)).sum(2)[ok]
    for j, (x, y) in enumerate(CP):
        v = c[:, x] - c[:, y]
        g = pd.Series(v).groupby(fr[ok])
        n, mu = g.size().values, g.mean().values
        N = n.sum()
        A = len(n)
        ssb = (n * (mu - v.mean()) ** 2).sum()
        ssw = ((v - g.transform("mean").values) ** 2).sum()
        mw = ssw / (N - A)
        s = (ssb / (A - 1) - mw) / ((N - (n**2).sum() / N) / (A - 1))
        sh[r, j] = s / (s + mw)
print("film share: mean", sh.mean(), "by pair", sh.mean(0).round(3))
o = pd.DataFrame(
    [
        (
            k,
            q,
            np.interp(sh, P, v[0]).mean(),
            np.interp(sh, P, v[1]).mean(),
            np.interp(0.39, P, v[0]),
            np.interp(0.39, P, v[1]),
        )
        for (k, q), v in S.items()
    ],
    columns="k replace exp_cells exp_films at039_cells at039_films".split(),
)
o["share"] = sh.mean()
o.to_csv(O + "u_expected.csv", index=False)
print(o.round(4).to_string())
