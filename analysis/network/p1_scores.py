import time
from network import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor

r = int(sys.argv[1])
dev = "dev" in sys.argv
D, Z0 = data(dev)
t0 = time.time()
out = []


def features(Z):
    F = [Z[:, :, a:b].mean(2) for a, b in ((0, 10), (10, 28), (28, 72), (72, 102))]
    t = np.diff(Z[:, :, :20], axis=2)
    return np.concatenate(F + [np.abs(t[:, :1]).argmax(2), t[:, 1:].argmax(2)], 1)


def dark(X, tr):
    Y = np.repeat(X[tr].mean(0, keepdims=True), len(X), 0)
    Y[:, :, : WIN[0][1]] = X[:, :, : WIN[0][1]]
    return Y


def models(X, F, y, tr, te, seed, real):
    m = {
        "mean": np.full(len(te), y.mean()),
        "network": np.mean([train(X[tr], y, seed + s)(X[te]) for s in range(3)], 0),
    }
    m["ridge"] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 4, 16))).fit(F[tr], y).predict(F[te])
    m["boosting"] = (
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=seed,
        )
        .fit(F[tr], y)
        .predict(F[te])
    )
    if real and form == "centred":
        XD = dark(X, tr)
        m["network, window 1"] = np.mean([train(XD[tr], y, seed + s + 5)(XD[te]) for s in range(3)], 0)
    return m


for form in (sys.argv[2],):
    d, X = primary(D, Z0) if form == "centred" else (D, Z0)
    F = features(X)
    g, fi, cp, y0 = d.date.to_numpy(), d.film.to_numpy(), d.coupon.to_numpy(), d.y.to_numpy()
    rng = np.random.default_rng(200 + r)
    fo = folds(fi, g, 100 + r)
    target = np.zeros(len(d), bool)
    for f in np.unique(fi):
        k = np.flatnonzero(fi == f)
        u = np.unique(cp[k])
        target[k[np.isin(cp[k], rng.permutation(u)[: min(4, len(u) // 2)])]] = True
    days = np.unique(g)
    N = min([(fo != k).sum() for k in range(5)] + [(g != q).sum() for q in days])
    jobs = []
    for k in range(5):
        te = np.flatnonzero((fo == k) & target)
        b = np.flatnonzero(fo != k)
        add = np.flatnonzero((fo == k) & ~target)
        b = np.sort(rng.permutation(b)[:N])
        add = rng.permutation(add)[: N // 2]
        if form == "centred":
            drop = []
            for q in np.unique(g[add]):
                j = np.flatnonzero(g[b] == q)
                drop += list(rng.permutation(j)[: (g[add] == q).sum()])
            rest = len(add) - len(drop)
            if rest:
                drop += list(rng.permutation(np.setdiff1d(np.arange(len(b)), drop))[:rest])
        else:
            drop = rng.permutation(len(b))[: len(add)]
        a = np.sort(np.r_[np.delete(b, drop), add])
        assert len(a) == len(b) == N and not np.isin(te, a).any() and not np.isin(fi[te], fi[b]).any()
        jobs += [("a", k, a, te), ("b", k, b, te)]
    for q in days:
        jobs.append(("c", q, np.sort(rng.permutation(np.flatnonzero(g != q))[:N]), np.flatnonzero((g == q) & target)))
    ex = y0.copy()
    m = pd.Series(y0).groupby(fi).mean()
    fd = pd.Series(g).groupby(fi).first()
    for q in days:
        u = fd.index[fd == q].to_numpy()
        v = pd.Series(m[u].to_numpy()[rng.permutation(len(u))], index=u)
        k = g == q
        ex[k] = y0[k] - m[fi[k]].to_numpy() + v[fi[k]].to_numpy()
    for lab, y in (("real", y0), ("exchanged", ex)):
        for n, (split, k, tr, te) in enumerate(jobs):
            yt = centre_train(y, g, tr) if form == "centred" else y[tr]
            for name, p in models(X, F, yt, tr, te, 1000 * (r + 1) + 10 * n, lab == "real").items():
                out.append(
                    pd.DataFrame(
                        dict(
                            form=form,
                            label=lab,
                            split=split,
                            fold=k,
                            model=name,
                            row=d.row.to_numpy()[te],
                            p=p,
                            y=y[te],
                        )
                    )
                )
    print(
        form,
        "cells",
        len(d),
        "films",
        len(np.unique(fi)),
        "days",
        len(days),
        "targets",
        int(target.sum()),
        "training cells",
        N,
        "added",
        len(add),
        round(time.time() - t0),
        "s",
        flush=True,
    )
pd.concat(out).to_csv(
    OUT + f'scores_{form}_{r}{"_dev" * dev}.csv.gz',
    index=False,
    float_format="%.6f",
    compression=dict(method="gzip", mtime=0),
)
