from common2 import *
from numba import njit
from itertools import combinations
import statsmodels.api as sm
from c_alarm import pick, jse

o = Out()

c, _ = row_cells("A2_F1_f")
eA = estimate(c, True, True)
raw = base("A2")
films = c[eA.keep].groupby("film").grp.first()
NP = 5000
vals = {"pce": c.assign(y=eA.y).groupby("film").y.mean(), "plqy": raw.groupby("film").plqy.mean()}
halves = [h for h in combinations(range(6), 3)]
W = np.zeros((2 + len(halves), 6))
W[0] = [1, 1, 1, -1, -1, -1]
W[1] = [1, -1, 1, -1, 1, -1]
for i, h in enumerate(halves):
    W[2 + i] = [1 if j in h else -1 for j in range(6)]
W /= 3


def win(v):
    q = np.lib.stride_tricks.sliding_window_view(v, 6)
    q = q[np.isfinite(q).all(1)]
    s = (q @ W.T) ** 2
    return np.array([s[:, 0].sum(), s[:, 1].sum(), s[:, 2:].mean(1).sum() if len(q) else 0.0, len(q)])


for iv, (nm, v) in enumerate(vals.items()):
    rng = np.random.default_rng([7, iv])
    days = []
    for g in np.unique(films):
        f = films.index[films == g]
        a = np.full(26, np.nan)
        for x in f:
            a[ord(x[2]) - 65] = v[x]
        if np.isfinite(a).sum() > 5 and win(a)[3] > 0:
            days.append(a)
    T = np.array([win(a) for a in days])
    tot = T.sum(0)
    con, alt = tot[0] / tot[2], tot[1] / tot[2]
    lo = [(tot - t) for t in T]
    k = np.zeros(2)
    for _ in range(NP):
        s = np.zeros(4)
        for a in days:
            b = a.copy()
            j = np.flatnonzero(np.isfinite(a))
            b[j] = rng.permutation(a[j])
            s += win(b)
        k += [s[0] / s[2] >= con, s[1] / s[2] <= alt]
    b = f"order.{nm}"
    pm = lambda h: math.sqrt(h / NP * (1 - h / NP) / NP)
    o.add(b + ".con", con)
    o.add(b + ".alt", alt)
    o.add(b + ".nwin", int(tot[3]))
    o.add(b + ".ndate", len(days))
    o.add(b + ".con_se", jse([z[0] / z[2] for z in lo]))
    o.add(b + ".alt_se", jse([z[1] / z[2] for z in lo]))
    o.add(b + ".con_p", (1 + k[0]) / (1 + NP), pm(k[0]))
    o.add(b + ".alt_p", (1 + k[1]) / (1 + NP), pm(k[1]))


@njit
def lub(seed, nd, y, cel, cum, ptr, S, n, S0, SQ):
    np.random.seed(seed)
    nf = len(ptr)
    fl = np.arange(nf)
    al = cel.copy()
    N = len(y)
    mu = y.mean()
    tot = y.sum()
    h = np.zeros(3)
    x = np.empty(16)
    for _ in range(nd):
        pick(fl, S)
        out = 0.0
        no = 0
        for j in range(S):
            f = fl[j]
            ix = np.arange(ptr[f], ptr[f] + cum[f])
            pick(ix, n)
            x[j * n : (j + 1) * n] = y[ix[:n]]
            out += y[ptr[f] : ptr[f] + cum[f]].sum()
            no += cum[f]
        se = np.sqrt(((x - x.mean()) ** 2).sum() / 15) / 4
        h[0] += abs(x.mean() - mu) > 1.96 * se
        h[1] += abs(x.mean() - (tot - out) / (N - no)) > 1.96 * se
        pick(al, 16)
        x[:] = y[al[:16]]
        se = np.sqrt(((x - x.mean()) ** 2).sum() / 15) / 4
        h[2] += abs(x.mean() - mu) > 1.96 * se
    return h


d = c.sort_values(["grp", "film", "pos"], kind="stable")
for ip, (S, n) in enumerate(((1, 16), (2, 8), (4, 4))):
    H, w = [], []
    ND, R = 20000, 10
    for ig, (g, x) in enumerate(d.groupby("grp")):
        y = x.y.to_numpy()
        z = x.groupby("film").size().to_numpy()
        st = np.r_[0, np.cumsum(z)[:-1]]
        u = z >= n
        if u.sum() < S + 1:
            continue
        cel = np.concatenate([np.arange(a, a + b) for a, b in zip(st[u], z[u])])
        H.append([lub(5000 + 100 * ip + 10**4 * ig + r, ND, y, cel, z[u], st[u], S, n, 0, 0) / ND for r in range(R)])
        w.append(u.sum() - 1)
    H, w = np.array(H), np.array(w, float)
    P = H.mean(1)
    q = w / w.sum()
    mc = np.sqrt((q[:, None] ** 2 * P * (1 - P) / (ND * R)).sum(0))
    G = len(w)
    jk = lambda p: jse([(np.delete(w, i) @ np.delete(p, i)) / np.delete(w, i).sum() for i in range(G)])
    b = f"luber_{S}x{n}"
    for k, s in enumerate(("", "_oth", "_sh")):
        o.add(b + s, q @ P[:, k], mc[k])
    o.add(b + "_ng", G)
    o.add(b + "_se", jk(P[:, 0]), np.std([jk(H[:, r, 0]) for r in range(R)], ddof=1) / math.sqrt(R))

SET = [20, 30, 60, 120, 180, 240, 600]
PAIR = list(combinations(range(7), 2))
NSH = 4000
q0 = load_A2(True)
q0 = q0[(q0.mol == 0.67) & (q0.ratio == 1) & (q0.date >= 20230816)].assign(
    s=lambda t: (t.evac / 3 - 60).round().astype(int)
)
assert set(q0.s) <= set(SET)
C = np.zeros((21, 7))
C[range(21), [b for a, b in PAIR]] = 1
C[range(21), [a for a, b in PAIR]] -= 1


def design(date, s):
    return np.column_stack([date[:, None] == np.unique(date), np.equal.outer(s, SET)[:, 1:]]).astype(float)


def holm(p):
    k = 0
    for i, x in enumerate(np.sort(p)):
        if x >= 0.05 / (len(p) - i):
            break
        k += 1
    return k


for iv, (nm, fl, drop) in enumerate(
    (("Q_F1", "F1", 0), ("Q_F2", "F2", 0), ("Q_F1_drop", "F1", 1), ("Q_F2_drop", "F2", 1))
):
    x = q0[valid(q0, fl, "f")]
    x = x[~x.film.isin(["DEM", "DEP"])] if drop else x
    fm = x.groupby("film").agg(y=("pf", "mean"), n=("pf", "size"), date=("date", "first"), s=("s", "first"))
    nd = fm.date.nunique()
    L = np.hstack([np.zeros((21, nd)), C[:, 1:]])

    def fit(y, date, s, cov=None):
        r = sm.OLS(y, design(date, s)).fit()
        r = r.get_robustcov_results(cov, use_t=True) if cov else r
        assert np.linalg.matrix_rank(r.model.exog) == nd + 6
        t = r.t_test(L)
        ci = t.conf_int()
        return t.effect, t.sd, np.atleast_1d(t.pvalue), ci[:, 0], ci[:, 1], r

    F = fit(fm.y.to_numpy(), fm.date.to_numpy(), fm.s.to_numpy())
    H = fit(fm.y.to_numpy(), fm.date.to_numpy(), fm.s.to_numpy(), "HC3")
    K = fit(x.pf.to_numpy(), x.date.to_numpy(), x.s.to_numpy())
    print(nm, "max leverage", round(F[5].get_influence().hat_matrix_diag.max(), 6), file=sys.stderr)
    print(fm.groupby(["s", "date"]).size().unstack(), file=sys.stderr)
    o.add(nm + ".n_sub", len(fm))
    o.add(nm + ".n_cells", len(x))
    for t, r in (("film", F), ("cell", K)):
        o.add(f"{nm}.sig_{t}", int((r[2] < 0.05).sum()))
        o.add(f"{nm}.holm_{t}", holm(r[2]))
    o.add(nm + ".sig_hc3", int((H[2] < 0.05).sum()))
    o.add(nm + ".ratio_med", float(np.median(F[1] / K[1])))
    for i, (a, b) in enumerate(PAIR):
        z = f"_{SET[a]}_{SET[b]}"
        for k, v in (
            ("d", F[0]),
            ("lo", F[3]),
            ("hi", F[4]),
            ("hlo", H[3]),
            ("hhi", H[4]),
            ("dc", K[0]),
            ("clo", K[3]),
            ("chi", K[4]),
        ):
            o.add(f"{nm}.{k}{z}", v[i])
    y, n, date, s = fm.y.to_numpy(), fm.n.to_numpy(float), fm.date.to_numpy(), fm.s.to_numpy()
    rng = np.random.default_rng([9, iv])
    wss = ((x.pf - x.film.map(fm.y)) ** 2).sum()
    idx = [np.flatnonzero(date == g) for g in np.unique(date)]
    p = nd + 6

    def stat(s, w, extra, df):
        X = design(date, s)
        Q = np.linalg.inv((X.T * w) @ X)
        b = Q @ (X.T @ (w * y))
        rss = (w * (y - X @ b) ** 2).sum() + extra
        return np.abs(L @ b) / np.sqrt(np.einsum("ij,jk,ik->i", L, Q, L) * rss / df)

    cfg = (("film", np.ones(len(y)), 0.0, len(y) - p), ("cell", n, wss, len(x) - p))
    for t, w, ex, df in cfg:
        ref = F if t == "film" else K
        assert np.allclose(stat(s, w, ex, df), np.abs(ref[0] / ref[1]), rtol=1e-8)
    R = {t: np.zeros((NSH, 2)) for t in ("film", "cell")}
    for i in range(NSH):
        s2 = s.copy()
        for j in idx:
            s2[j] = rng.permutation(s[j])
        for t, w, ex, df in cfg:
            a = stat(s2, w, ex, df)
            R[t][i] = (a > stats.t.ppf(0.975, df)).mean(), a.max() > stats.t.ppf(1 - 0.025 / 21, df)
    for j, l in enumerate(("sh", "shany")):
        for t in ("film", "cell"):
            o.add(f"{nm}.{l}_{t}", R[t][:, j].mean(), R[t][:, j].std(ddof=1) / math.sqrt(NSH))
o.write("other")
