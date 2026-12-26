from network import *


def jobs(r):
    D, Z0 = data()
    d, Xc = primary(D, Z0)
    X = Z0[(D.nday >= 6).to_numpy()]
    g, fi, cp = d.date.to_numpy(), d.film.to_numpy(), d.coupon.to_numpy()
    rng = np.random.default_rng(200 + r)
    fo = folds(fi, g, 100 + r)
    target = np.zeros(len(d), bool)
    for f in np.unique(fi):
        k = np.flatnonzero(fi == f)
        u = np.unique(cp[k])
        target[k[np.isin(cp[k], rng.permutation(u)[: min(4, len(u) // 2)])]] = True
    days = np.unique(g)
    N = min([(fo != k).sum() for k in range(5)] + [(g != q).sum() for q in days])
    J = []
    for k in range(5):
        te = np.flatnonzero((fo == k) & target)
        b = np.flatnonzero(fo != k)
        add = np.flatnonzero((fo == k) & ~target)
        b = np.sort(rng.permutation(b)[:N])
        add = rng.permutation(add)[: N // 2]
        drop = []
        for q in np.unique(g[add]):
            j = np.flatnonzero(g[b] == q)
            drop += list(rng.permutation(j)[: (g[add] == q).sum()])
        rest = len(add) - len(drop)
        if rest:
            drop += list(rng.permutation(np.setdiff1d(np.arange(len(b)), drop))[:rest])
        a = np.sort(np.r_[np.delete(b, drop), add])
        assert len(a) == len(b) == N and not np.isin(te, a).any() and not np.isin(fi[te], fi[b]).any()
        J += [("a", k, a, te), ("b", k, b, te)]
    for q in days:
        J.append(("c", q, np.sort(rng.permutation(np.flatnonzero(g != q))[:N]), np.flatnonzero((g == q) & target)))
    s = pd.read_csv(f"{O}run1/scores_centred_{r}.csv.gz")
    s = s[(s.label == "real") & (s.model == "mean")]
    for sp, k, tr, te in J:
        assert (s[(s.split == sp) & (s.fold == k)].row.to_numpy() == d.row.to_numpy()[te]).all(), (sp, k)
    return d, X, Xc, target, J, N


def features(Z):
    F = [Z[:, :, a:b].mean(2) for a, b in ((0, 10), (10, 28), (28, 72), (72, 102))]
    t = np.diff(Z[:, :, :20], axis=2)
    return np.concatenate(F + [np.abs(t[:, :1]).argmax(2), t[:, 1:].argmax(2)], 1)
