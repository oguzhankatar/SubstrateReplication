import sys

sys.path.insert(0, "analysis/network/second_program")
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

AL = np.logspace(-1, 4, 16)
m = meta()
a = m[m.main]
row = a.row.values
fi = a.film.values
g = a.date.values
cp = a.coupon.values
y = a.PCE_forward.values
Z = np.load(D + "restored.npz")["L"][row].astype("f8")
u, k = np.unique(g, return_inverse=True)
X = (Z - np.stack([Z[k == j].mean(0) for j in range(len(u))])[k]).astype("f4")
S = [X[:, :, p:q].mean(2) for p, q in ((0, 10), (10, 28), (28, 72), (72, 102))]
t = np.diff(X[:, :, :20], axis=2)
F = np.concatenate([*S, np.abs(t[:, :1]).argmax(2), t[:, 1:].argmax(2)], 1).astype("f8")
assert F.shape[1] == 20
yday = y - np.array([y[k == j].mean() for j in range(len(u))])[k]
films = np.unique(fi)
ic = np.searchsorted(films, fi)
fday = np.array([g[ic == j][0] for j in range(len(films))])


def job_lists(r, split_a=False):
    q = np.random.default_rng(100 + r)
    p = q.permutation(5)
    n = 0
    fo = {}
    for d in q.permutation(np.unique(g)):
        for f in q.permutation(np.unique(fi[g == d])):
            fo[f] = p[n % 5]
            n += 1
    fo = np.array([fo[f] for f in fi])
    rg = np.random.default_rng(200 + r)
    is_target = np.zeros(len(fi), bool)
    for f in films:
        c = np.unique(cp[fi == f])
        is_target |= np.isin(cp, rg.permutation(c)[: min(4, len(c) // 2)]) & (fi == f)
    N = min(min((fo != j).sum() for j in range(5)), min((g != d).sum() for d in u))
    J = []
    for j in range(5):
        b = np.sort(rg.permutation(np.where(fo != j)[0])[:N])
        add = rg.permutation(np.where((fo == j) & ~is_target)[0])[: N // 2]
        nd = 0
        dr = []
        for d in np.unique(g[add]):
            s = np.where(g[b] == d)[0]
            w = rg.permutation(s)[: (g[add] == d).sum()]
            dr += list(w)
        if len(add) > len(dr):
            dr += list(rg.permutation(np.setdiff1d(np.arange(N), dr))[: len(add) - len(dr)])
        if split_a:
            J.append(("a", j, np.sort(np.r_[np.delete(b, dr), add]), np.where((fo == j) & is_target)[0]))
        J.append(("b", j, b, np.where((fo == j) & is_target)[0]))
    for d in u:
        J.append(("c", d, np.sort(rg.permutation(np.where(g != d)[0])[:N]), np.where((g == d) & is_target)[0]))
    return J
