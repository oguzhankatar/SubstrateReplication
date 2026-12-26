from network import *
from math import factorial
from sklearn.ensemble import HistGradientBoostingRegressor

r = int(sys.argv[1])
dev = "dev" in sys.argv
d, X = primary(*data(dev))
g, fi, cp, y0 = d.date.to_numpy(), d.film.to_numpy(), d.coupon.to_numpy(), d.y.to_numpy()
PH = [(0, 9), (9, 17), (17, 69), (69, 102)]
F = [np.concatenate([X[:, :, a : (a + b) // 2].mean(2), X[:, :, (a + b) // 2 : b].mean(2)], 1) for a, b in PH]
s = pd.read_csv(OUT + f'scores_centred_{r}{"_dev" * dev}.csv.gz')
s = s[(s.model == "mean") & (s.label == "real") & (s.split == "b")]
row = pd.Series(np.arange(len(d)), index=d.row)
target = np.zeros(len(d), bool)
target[row[s.row].to_numpy()] = True
fo = np.full(len(d), -1)
ff = dict(zip(fi[row[s.row].to_numpy()], s.fold))
fo = np.array([ff.get(f, 9) for f in fi])
rng = np.random.default_rng(9000 + r)
N = min((fo != k).sum() for k in range(5))
days = np.unique(g)
m = pd.Series(y0).groupby(fi).mean()
fd = pd.Series(g).groupby(fi).first()
ex = y0.copy()
for q in days:
    u = fd.index[fd == q].to_numpy()
    v = pd.Series(m[u].to_numpy()[rng.permutation(len(u))], index=u)
    k = g == q
    ex[k] = y0[k] - m[fi[k]].to_numpy() + v[fi[k]].to_numpy()
J = []
for k in range(5):
    te = np.flatnonzero((fo == k) & target)
    b = np.sort(rng.permutation(np.flatnonzero(fo != k))[:N])
    add = rng.permutation(np.flatnonzero((fo == k) & ~target))[: N // 2]
    drop = []
    for q in np.unique(g[add]):
        j = np.flatnonzero(g[b] == q)
        drop += list(rng.permutation(j)[: (g[add] == q).sum()])
    drop += list(rng.permutation(np.setdiff1d(np.arange(len(b)), drop))[: len(add) - len(drop)])
    J += [("a", np.sort(np.r_[np.delete(b, drop), add]), te), ("b", b, te)]
out = []
for lab, y in (("real", y0), ("exchanged", ex)):
    yc = day_centre(y[:, None], g)[:, 0]
    R = {}
    for S in range(16):
        U = [i for i in range(4) if S >> i & 1]
        for sp in "ab":
            sse = sst = 0
            for _, tr, te in (j for j in J if j[0] == sp):
                p = (
                    0
                    if not U
                    else HistGradientBoostingRegressor(
                        max_iter=150,
                        learning_rate=0.05,
                        max_leaf_nodes=8,
                        min_samples_leaf=40,
                        l2_regularization=5.0,
                        random_state=r,
                    )
                    .fit(np.concatenate([F[i] for i in U], 1)[tr], centre_train(y, g, tr))
                    .predict(np.concatenate([F[i] for i in U], 1)[te])
                )
                sse += ((yc[te] - p) ** 2).sum()
                sst += (yc[te] ** 2).sum()
            R[sp, S] = 1 - sse / sst
    for sp in "ab":
        for i in range(4):
            out.append(
                (
                    r,
                    lab,
                    sp,
                    i + 1,
                    sum(
                        factorial(bin(S).count("1"))
                        * factorial(3 - bin(S).count("1"))
                        / 24
                        * (R[sp, S | 1 << i] - R[sp, S])
                        for S in range(16)
                        if not S >> i & 1
                    ),
                    R[sp, 15],
                )
            )
o = pd.DataFrame(out, columns="repeat label split period shapley R2_all".split())
o.to_csv(OUT + f'shapley_{r}{"_dev" * dev}.csv', index=False, float_format="%.5f")
print(o.round(4).to_string())
