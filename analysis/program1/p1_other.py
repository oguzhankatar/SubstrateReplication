from common import *
from p1_alarm import matrix, draw_test, valid
from p1_main import batch_interval
import itertools
import statsmodels.api as sm

rng = np.random.default_rng(303)
z = two_or_more(sec(A2(), "F1"))
v = grouped(z, by_coupon=True)
y = v.centre()
average_of = np.bincount(v.f, y) / np.bincount(v.f)
pq = pd.read_csv("data/laboratory_A/set2_identity.csv.gz").groupby("expID").PLQY.mean()
SP = [c for c in itertools.combinations(range(6), 3)]
A = np.array([[1 / 3 if i in c else -1 / 3 for i in range(6)] for c in SP])
con = A[SP.index((0, 1, 2))]
alt = A[SP.index((0, 2, 4))]
for label_, val in (("pce", average_of), ("plqy", pq.loc[v.fu].values)):
    G = []
    for g in range(len(v.gu)):
        i = np.where((v.gf == g) & np.isfinite(val))[0]
        if len(i) <= 5:
            continue
        h = np.array([ord(v.fu[k][2]) - 65 for k in i])
        o = np.argsort(h)
        h, i = h[o], i[o]
        W = [[a + j for j in range(6)] for a in range(len(h) - 5) if h[a + 5] - h[a] == 5]
        if W:
            G.append((val[i], np.array(W)))

    def order_statistics(X, W):
        q = X[..., W]
        return ((q @ con) ** 2).sum(-1), ((q @ alt) ** 2).sum(-1), ((q @ A.T) ** 2).mean(-1).sum(-1)

    t = np.array([order_statistics(x, W) for x, W in G])
    s = t.sum(0)
    r = s[:2] / s[2]
    write("order.%s.con" % label_, r[0])
    write("order.%s.alt" % label_, r[1])
    write("order.%s.nwin" % label_, sum(len(W) for _, W in G))
    write("order.%s.ndate" % label_, len(G))
    J = np.array([(s - q)[:2] / (s - q)[2] for q in t])
    write("order.%s.con_se" % label_, jk(J[:, 0]))
    write("order.%s.alt_se" % label_, jk(J[:, 1]))
    P = 0
    for x, W in G:
        P = P + np.stack(order_statistics(rng.permuted(np.tile(x, (5000, 1)), axis=1), W), -1)
    P = P[:, :2] / P[:, 2:]
    for n, k in (("con", (P[:, 0] >= r[0] - 1e-12).sum()), ("alt", (P[:, 1] <= r[1] + 1e-12).sum())):
        p = (1 + k) / 5001
        write("order.%s.%s_p" % (label_, n), p, math.sqrt(p * (1 - p) / 5000))
Ms = matrix(z.reset_index(drop=True), z.y.values, True)
for S, n in ((1, 16), (2, 8), (4, 4)):
    p = "%dx%d" % (S, n)
    o = []
    w = []
    R = 4000
    NB = 10
    for g, M in Ms.items():
        u = valid(M, p, n)
        if u.sum() < S + 1:
            continue
        U = M[u]
        T0 = np.nansum(M)
        N0 = np.isfinite(M).sum()
        sU = np.nansum(U, (1, 2))
        nU = np.isfinite(U).sum((1, 2))
        al = U[np.isfinite(U)]
        f = lambda X, m: (abs(X.mean(1) - m) / (X.std(1, ddof=1) / 4) > 1.96).mean()
        q = []
        for _ in range(NB):
            ix = rng.random((R, len(U))).argsort(1)[:, :S]
            X = draw_test(U[ix], n, p).reshape(R, 16)
            mo = (T0 - sU[ix].sum(1)) / (N0 - nU[ix].sum(1))
            Y = al[np.argpartition(rng.random((R, len(al))), 16, axis=1)[:, :16]]
            q.append((f(X, T0 / N0), f(X, mo), f(Y, T0 / N0)))
        o.append(q)
        w.append(len(U) - 1)
    o = np.array(o)
    w = np.array(w, float)
    sj = lambda r: jk([np.delete(w * r, i).sum() / np.delete(w, i).sum() for i in range(len(w))])
    for k, e in enumerate(("", "_oth", "_sh")):
        r = o[:, :, k].mean(1)
        write("luber_%s%s" % (p, e), (w * r).sum() / w.sum(), math.sqrt((w**2 * r * (1 - r) / R / NB).sum()) / w.sum())
        if e != "_sh":
            write("luber_%s%s_se" % (p, e), sj(r), np.std([sj(o[:, b, k]) for b in range(NB)], ddof=1) / NB**0.5)
    write("luber_%s_ng" % p, len(w))
from scipy.integrate import quad
from p1_main import batch_part


def coverage_of(b, s, c):
    b, s, c = max(b, 0), max(s, 0), c
    A = 3540 * (b / 3 + s / 12 + c / 60) / T.ppf(0.975, 59) ** 2
    l = np.array([20 * (b + s / 4 + c / 20), 5 * (s + c / 5), c, -A])
    h = np.array([2, 9, 48, 1.0])
    l = l / abs(l).max()
    f = lambda u: math.sin(0.5 * (h * np.arctan(l * u)).sum()) / (u * math.exp((h / 4 * np.log1p((l * u) ** 2)).sum()))
    return (
        0.5
        + sum(
            quad(f, a, e, limit=500, epsabs=1e-13, epsrel=1e-12)[0]
            for a, e in ((0, 1), (1, 10), (10, 100), (100, np.inf))
        )
        / math.pi
    )


def component_parts(z):
    h = grouped(z, by_coupon=False).components()
    e, U = batch_part(z, False, "bot")
    return (e, h[0], h[2]), U


b = B()
R = 400000
L = lambda p: np.log(p / (1 - p))
for F in ("F1", "F2"):
    q = sec(b, F)
    c, U = component_parts(q)
    e = coverage_of(*c)
    J = [coverage_of(*component_parts(q[q.unit != u])[0]) for u in U]
    s = jk(L(np.array(J))) * T.ppf(0.975, len(U) - 1)
    n = "B_%s_f.goetz60" % F
    write(n, e)
    write(n + "_lo", 1 / (1 + math.exp(-(L(e) - s))))
    write(n + "_hi", 1 / (1 + math.exp(-(L(e) + s))))
    v = grouped(q, by_coupon=False)
    g, K, ok, _ = v.g3(v.y)
    gb = (g[ok, 2] * (K[ok] - 1)).sum() / (K[ok] - 1).sum()
    write(n + "_old", coverage_of(batch_interval(q, False, "bot") - gb, c[1], c[2]))
    X = [rng.chisquare(k, R) for k in (1, 2, 9, 48)]
    p = (
        3540 * (c[0] / 3 + c[1] / 12 + c[2] / 60) / T.ppf(0.975, 59) ** 2 * X[0]
        < 20 * (c[0] + c[1] / 4 + c[2] / 20) * X[1] + 5 * (c[1] + c[2] / 5) * X[2] + c[2] * X[3]
    ).mean()
    assert abs(p - e) < 4 * math.sqrt(p * (1 - p) / R), (p, e)
a = pd.read_csv("data/laboratory_A/set2_identity.csv.gz")
a = a[(a.molarity.round(3) == 0.67) & (a.ratio == 1) & (a.date >= 20230816)].copy()
qs = (a.evac_duration / 3 - 60).round().astype(int)
SR = [20, 30, 60, 120, 180, 240, 600]
C = list(itertools.combinations(range(7), 2))
q0 = tidy(a)
q0["s"] = qs


def holm(p):
    o = np.argsort(p)
    h = np.maximum.accumulate(p[o] * (21 - np.arange(21)))
    r = np.empty(21)
    r[o] = np.minimum(h, 1)
    return r


for F in ("F1", "F2"):
    for extra in ("", "_drop"):
        z = sec(q0, F)
        z = z[~z.film.isin(["DEM", "DEP"])] if extra else z
        f = z.groupby(["g", "film", "s"]).y.agg(["mean", "size", lambda v: ((v - v.mean()) ** 2).sum()]).reset_index()
        f.columns = ["g", "film", "s", "m", "n", "ss"]
        Gd = pd.get_dummies(f.g).values.astype(float)
        on = "Q_" + F + extra
        LC = np.zeros((21, Gd.shape[1] + 7))
        for i, (p, r) in enumerate(C):
            LC[i, Gd.shape[1] + p] = -1
            LC[i, Gd.shape[1] + r] = 1

        def model(s, hc=False):
            X = np.c_[Gd, (s[:, None] == np.array(SR)).astype(float)]
            o = []
            for w, ss, N in ((np.ones(len(f)), 0.0, len(f)), (f.n.values.astype(float), f.ss.sum(), f.n.sum())):
                P = np.linalg.pinv((X * w[:, None]).T @ X)
                be = P @ (X.T @ (w * f.m.values))
                e = f.m.values - X @ be
                df = N - np.linalg.matrix_rank(X)
                s2 = ((w * e * e).sum() + ss) / df
                d = LC @ be
                se = np.sqrt(np.einsum("ij,jk,ik->i", LC, P, LC) * s2)
                o.append((d, se, df, 2 * T.sf(abs(d / se), df)))
                if hc and w[0] == 1 and ss == 0:
                    h = np.einsum("ij,jk,ik->i", X, P, X)
                    M = LC @ P @ X.T * (e / (1 - h))
                    hs = np.sqrt((M**2).sum(1))
            return (o, hs) if hc else o

        (o, hs) = model(f.s.values, True)
        (d, se, df, p), (dc, sc, dfc, pc) = o
        write(on + ".n_sub", len(f))
        write(on + ".n_cells", f.n.sum())
        for n, x in (
            ("sig_film", (p < 0.05).sum()),
            ("sig_cell", (pc < 0.05).sum()),
            ("holm_film", (holm(p) < 0.05).sum()),
            ("holm_cell", (holm(pc) < 0.05).sum()),
            ("sig_hc3", (2 * T.sf(abs(d / hs), df) < 0.05).sum()),
            ("ratio_med", np.median(se / sc)),
        ):
            write(on + "." + n, x)
        k = T.ppf(0.975, df)
        kc = T.ppf(0.975, dfc)
        for i, (u, w) in enumerate(C):
            for n, x in (
                ("d", d[i]),
                ("lo", d[i] - k * se[i]),
                ("hi", d[i] + k * se[i]),
                ("hlo", d[i] - k * hs[i]),
                ("hhi", d[i] + k * hs[i]),
                ("dc", dc[i]),
                ("clo", dc[i] - kc * sc[i]),
                ("chi", dc[i] + kc * sc[i]),
            ):
                write("%s.%s_%d_%d" % (on, n, SR[u], SR[w]), x)
        gi = list(f.groupby("g").indices.values())
        H = []
        for _ in range(4000):
            s = f.s.values.copy()
            for i in gi:
                s[i] = rng.permutation(s[i])
            m = model(s)
            H.append(
                [
                    (m[0][3] < 0.05).mean(),
                    (m[1][3] < 0.05).mean(),
                    holm(m[0][3]).min() < 0.05,
                    holm(m[1][3]).min() < 0.05,
                ]
            )
        H = np.array(H, float)
        for i, n in enumerate(("sh_film", "sh_cell", "shany_film", "shany_cell")):
            write(on + "." + n, H[:, i].mean(), H[:, i].std(ddof=1) / 4000**0.5)
