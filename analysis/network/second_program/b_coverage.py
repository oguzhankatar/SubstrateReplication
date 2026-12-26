import sys
from common import *
import itertools, time
from numba import njit

K, seed, B, BJ = map(int, sys.argv[1:5])
m = meta()
CP = list(itertools.combinations(range(4), 2))
V = []
for r in range(10):
    z = np.load(D + f"run1/attributions_{r}.npz")
    c = np.abs(z["eg_trained"].astype(float)).sum(2)
    V += [c[:, a] - c[:, b] for a, b in CP]
    if r == 0:
        row = z["row"]
    assert (row == z["row"]).all()
V = np.stack(V, 1)
q = m.iloc[row]
assert q.main.all()
f = q.film.values
g = q.date.values
i = pd.Series(f).groupby(f).transform("size").values >= 25
V, f, g = V[i], f[i], g[i]
o = np.argsort(f, kind="stable")
V, f, g = V[o], f[o], g[o]
u, b0, cn = np.unique(f, return_index=True, return_counts=True)
gf = g[b0]
FM = np.add.reduceat(V, b0, 0) / cn[:, None]
print("films", len(u), "cells", len(f), "days", len(np.unique(gf)))

from coverage_kernel import *

dW = 0.002
gr = np.arange(1, 140, dW)
TW = np.r_[1.0, tdag.ppf(0.975, gr)]
out = []
t0 = time.time()
days = np.unique(gf)
for d in [0, *days]:
    use = np.where(gf != d)[0]
    th = FM[use].mean(0).reshape(10, 6)
    an = np.stack([np.delete(th, r, 0).mean(0) for r in range(10)])
    vt = np.stack([np.delete(th, r, 0).var(0, ddof=1) for r in range(10)]) * (1 + 1 / 9)
    T = np.stack([th.ravel(), an.ravel()])
    for repl in (True, False):
        if K > len(use) and not repl:
            continue
        H = draw_test(
            V,
            b0,
            cn,
            use,
            K,
            B if d == 0 else BJ,
            seed + 1000 * K + 7 * int(np.searchsorted(days, d) + (d > 0)) + 500 * repl,
            repl,
            T,
            np.array([tq(99), tq(K - 1)]),
            vt.ravel(),
            TW,
            dW,
        )
        for r in range(10):
            for c in range(6):
                out.append((K, d, int(repl), r, c, *H[:, 6 * r + c]))
o = pd.DataFrame(
    out,
    columns="k deleted replace refit pair cells films cells_other films_other films_wide w_cells w_films w_wide different".split(),
)
o.to_csv(O + f"tmp/b_coverage_{K}_{seed}.csv", index=False)
print(K, round(time.time() - t0), "s")
print(o[o.deleted == 0].groupby("replace").mean().round(4).to_string())
if K == 4:
    th = FM.mean(0).reshape(10, 6)
    sf = FM.std(0, ddof=1).reshape(10, 6)
    t = pd.DataFrame(
        dict(
            pair=[f"{CHANNELS[a]}-{CHANNELS[b]}" for a, b in CP],
            mean=th.mean(0),
            sd_trainings=th.std(0, ddof=1),
            sd_films=sf.mean(0),
        )
    )
    for k in (4, 8, 16, 32, 118):
        t[f"se_{k}"] = sf.mean(0) / np.sqrt(k)
    t.loc[len(t)] = ["mean", *t.iloc[:, 1:].mean()]
    t.to_csv(O + "u_n6_sd.csv", index=False)
    print(t.round(4).to_string())
