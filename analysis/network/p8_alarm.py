from network import *
from input_reference import input_abs
from scipy.stats import t as tq

dev = "dev" in sys.argv
tag = "_dev" * dev
D = 20000
d, X = primary(*data(dev))
g, fi, y = d.date.to_numpy(), d.film.to_numpy(), d.y.to_numpy()
pos = d.patchID.to_numpy()
days = np.unique(g)
z = dict(np.load(OUT + f"attributions_0{tag}.npz"))
rng = np.random.default_rng(8999)
P, E = np.zeros(len(d)), np.zeros((len(d), 4, NW))
for i, q in enumerate(days):
    tr, te = np.flatnonzero(g != q), np.flatnonzero(g == q)
    for s in range(3):
        f = train(X[tr], centre_train(y, g, tr), 600000 + 10 * i + s)
        P[te] += f(X[te]) / 3
        E[te] += expected_gradients(f, X[te], X[tr], rng, 50) / 3
V = dict(
    PCE=y[:, None],
    input=input_abs(X, z["fold"]),
    prediction=z["pred_trained"],
    importance=np.abs(z["eg_trained"]),
    importance_random=np.abs(z["eg_random"]),
    prediction_day_out=P[:, None],
    importance_day_out=np.abs(E),
)
out = []


def rates(n, S, Q, k, F):
    a, b = F[:, :3], F[:, 3:]
    N1, N2 = n[a].sum(1)[:, None], n[b].sum(1)[:, None]
    m1, m2 = S[a].sum(1) / N1, S[b].sum(1) / N2
    v = (Q[a].sum(1) - N1 * m1**2 + Q[b].sum(1) - N2 * m2**2) / (N1 + N2 - 2)
    rc = np.abs(m1 - m2) > tq.ppf(0.975, N1 + N2 - 2) * np.sqrt(v * (1 / N1 + 1 / N2))
    M = S / n[:, None]
    x, w = M[a], M[b]
    rf = np.abs(x.mean(1) - w.mean(1)) > tq.ppf(0.975, 4) * np.sqrt((x.var(1, ddof=1) + w.var(1, ddof=1)) / 3)
    return rc.mean(0), rf.mean(0)


def stats(v, k):
    return np.stack([v[k & (fi == f)].sum(0) for f in np.unique(fi[k])]), np.stack(
        [(v[k & (fi == f)] ** 2).sum(0) for f in np.unique(fi[k])]
    )


DR = {}
for i, q in enumerate(days):
    r = np.random.default_rng(8000 + i)
    m = len(np.unique(fi[g == q]))
    DR[q] = np.argsort(r.random((D, m)), 1)[:, :6]
W = {q: len(np.unique(fi[g == q])) - 1 for q in days}
NN = {q: np.array([(fi == f).sum() for f in np.unique(fi[g == q])]) for q in days}


def run(v):
    R = [rates(NN[q], *stats(v, g == q), None, DR[q]) for q in days]
    w = np.array([W[q] for q in days], float)
    return [np.average([r[u] for r in R], axis=0, weights=w) for u in (0, 1)]


def ficc(v):
    s = w = 0
    e = []
    for q in days:
        k = g == q
        S = np.stack([v[k & (fi == f)].mean(0) for f in np.unique(fi[k])])
        e.append((np.concatenate([v[k & (fi == f)] - v[k & (fi == f)].mean(0) for f in np.unique(fi[k])]) ** 2).sum(0))
        s = s + (S - S.mean(0)).__pow__(2).sum(0)
        w += len(S) - 1
    e = np.sum(e, 0) / (len(v) - len(np.unique(fi)))
    b = np.maximum(s / w - e / 30, 0)
    return b / (b + e)


grid = np.arange(0, 0.96, 0.05)
r0 = np.random.default_rng(8500)
C = 60
EX = []
for q in grid:
    u = r0.normal(size=(len(np.unique(fi)), C))
    EX.append(
        run(np.sqrt(q) * u[np.unique(fi, return_inverse=True)[1]] + np.sqrt(1 - q) * r0.normal(size=(len(d), C)))[
            0
        ].mean()
    )
for n, v in V.items():
    v = v.reshape(len(d), -1).astype("f8")
    v = v - pd.DataFrame(v).groupby(pos).transform("mean").to_numpy()
    c, f = run(v)
    s = ficc(v)
    out.append(
        (n, v.shape[1], np.median(c), c.min(), c.max(), np.median(f), np.median(s), np.median(np.interp(s, grid, EX)))
    )
o = pd.DataFrame(out, columns="quantity values cells cells_min cells_max film_means film_share expected_cells".split())
o.to_csv(OUT + f"alarm{tag}.csv", index=False, float_format="%.5f")
print(o.round(3).to_string())
