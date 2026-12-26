from common import *
from numba import njit
from scipy import optimize

SET = {"A2": A2, "A2i": lambda: A2(True), "A1": A1, "B": B}
PR = {"A": (4, 1), "B": (1, 6)}
PRI = lambda s: PR[s[0]]


def data_row(s, F):
    return two_or_more(sec(SET[s](), F)).reset_index(drop=True)


def contributing(z, by_coupon):
    v = Data(z, by_coupon)
    ok = v.g3(v.centre())[2]
    g = v.gu[ok]
    return z.g.isin(g).values, pd.unique(z.unit[z.g.isin(g)])


@njit(cache=False)
def estimate(y, f, k, p, gf, uf, m, c, by_coupon, single):
    N = len(y)
    nf = len(gf)
    ng = gf.max() + 1
    n = np.zeros(nf)
    for i in range(N):
        if m[i] and c[uf[f[i]]] > 0:
            n[f[i]] += 1
    K = np.zeros(ng)
    for j in range(nf):
        if n[j] > 0:
            K[gf[j]] += c[uf[j]] if single else 1
    z = y.copy()
    if by_coupon:
        ps = np.zeros(32)
        pn = np.zeros(32)
        for i in range(N):
            j = f[i]
            if m[i] and c[uf[j]] > 0 and K[gf[j]] > 1:
                ps[p[i]] += c[uf[j]] * y[i]
                pn[p[i]] += c[uf[j]]
        for i in range(N):
            if pn[p[i]] > 0:
                z[i] = y[i] - ps[p[i]] / pn[p[i]]
    s = np.zeros((nf, 8))
    q = np.zeros(nf)
    cn = np.zeros((nf, 8))
    cq = np.zeros((nf, 8))
    for i in range(N):
        if m[i] and c[uf[f[i]]] > 0:
            s[f[i], k[i]] += z[i]
            cn[f[i], k[i]] += 1
            cq[f[i], k[i]] += z[i] * z[i]
    W = np.zeros(ng)
    H = np.zeros(ng)
    Wn = np.zeros(ng)
    Hn = np.zeros(ng)
    SE = np.zeros(ng)
    SM = np.zeros(ng)
    S2 = np.zeros(ng)
    SC = np.zeros(ng)
    SC2 = np.zeros(ng)
    for j in range(nf):
        if n[j] == 0 or K[gf[j]] <= 1:
            continue
        g = gf[j]
        a = 0.0
        b = 0.0
        t = 0.0
        Q = 0.0
        for u in range(8):
            a += cn[j, u] * cq[j, u] - s[j, u] ** 2
            b += cn[j, u] * (cn[j, u] - 1)
            t += s[j, u]
            Q += cq[j, u]
        e = float(c[uf[j]]) if single else 1.0
        T_ = n[j] * Q - t * t
        P = n[j] * (n[j] - 1)
        if by_coupon:
            if b > 0:
                W[g] += e * a / 2 / (b / 2)
                Wn[g] += e
            if P - b > 0:
                H[g] += e * (T_ - a) / (P - b)
                Hn[g] += e
        elif P > 0:
            W[g] += e * T_ / P
            Wn[g] += e
            H[g] += e * T_ / P
            Hn[g] += e
        E = Q / n[j]
        M = t / n[j]
        SE[g] += e * E
        SM[g] += e * M
        S2[g] += e * e * (E - M * M)
        SC[g] += e
        SC2[g] += e * e
    w = 0.0
    r = np.zeros(3)
    count = 0
    ug = np.zeros(ng)
    for j in range(nf):
        ug[gf[j]] = c[uf[j]]
    for g in range(ng):
        if K[g] > 1 and Wn[g] > 0 and Hn[g] > 0 and SC[g] ** 2 - SC2[g] > 0:
            gb = (SC[g] * SE[g] - SM[g] ** 2 - S2[g]) / (SC[g] ** 2 - SC2[g])
            e = (SC[g] - 1) * (1.0 if single else ug[g])
            w += e
            count += 1
            r[0] += e * (gb - H[g] / Hn[g])
            r[1] += e * (H[g] / Hn[g] - W[g] / Wn[g])
            r[2] += e * W[g] / Wn[g]
    return r / w if count > 0 else np.full(3, np.nan)


class Fast:
    def __init__(s, z, label_):
        s.by_coupon = label_[0] == "A"
        s.single = label_ == "A1"
        s.y = z.y.values.astype(float)
        s.f, s.fu = pd.factorize(z.film)
        i = z.drop_duplicates("film").set_index("film").loc[s.fu]
        s.gf = pd.factorize(i.g)[0].astype(np.int64)
        s.uf, s.un = pd.factorize(i.unit)
        s.uf = s.uf.astype(np.int64)
        s.f = s.f.astype(np.int64)
        s.k = (z.coupon.values.astype(np.int64) - 1) if s.by_coupon else np.zeros(len(z), np.int64)
        s.p = (
            ((z.pos.values // 10 - 1) * 4 + z.pos.values % 10 - 1).astype(np.int64)
            if s.by_coupon
            else np.zeros(len(z), np.int64)
        )
        s.c1 = np.ones(len(s.un), np.int64)
        s.m1 = np.ones(len(z), np.bool_)

    def __call__(s, y=None, c=None, m=None):
        return estimate(
            s.y if y is None else y,
            s.f,
            s.k,
            s.p,
            s.gf,
            s.uf,
            s.m1 if m is None else m,
            s.c1 if c is None else c,
            s.by_coupon,
            s.single,
        )


def th(b, K, m):
    v = V_(b, K, m)
    t = b.sum()
    r = b[0] / t if t > 0 else np.nan
    return np.array([math.log(v) if v > 0 else np.nan, math.atanh(r) if abs(r) < 1 else np.nan])


class Reml:
    def __init__(s, y, X, f, k):
        X = np.asarray(X, float).reshape(len(y), -1)
        q, r = np.linalg.qr(X)
        cols = []
        for j in range(X.shape[1]):
            if np.linalg.matrix_rank(X[:, cols + [j]], tol=1e-8 * np.sqrt(len(y))) == len(cols) + 1:
                cols.append(j)
        X = X[:, cols]
        s.cols = cols
        s.N, s.p = X.shape
        s.y0 = y.mean()
        Z = np.c_[X, y]
        s.ZZ = Z.T @ Z
        c = pd.factorize(pd.Series(f * 100 + k))[0]
        nc = c.max() + 1
        s.S = np.stack([np.bincount(c, Z[:, j], nc) for j in range(s.p + 1)], 1)
        s.nc = np.bincount(c).astype(float)
        s.cf = np.zeros(nc, int)
        s.cf[c] = f
        s.nf = f.max() + 1

    def part(s, a, b):
        w = 1 / (1 + b * s.nc)
        A = s.ZZ - (s.S * (b * w)[:, None]).T @ s.S
        u = np.stack([np.bincount(s.cf, w * s.S[:, j], s.nf) for j in range(s.p + 1)], 1)
        d = np.bincount(s.cf, w * s.nc, s.nf)
        e = 1 + a * d
        A = A - (u * (a / e)[:, None]).T @ u
        return A, -np.log(w).sum() + np.log(e).sum()

    def solve_components(s, a, b):
        A, ld = s.part(a, b)
        p = s.p
        L = np.linalg.cholesky(A[:p, :p])
        h = np.linalg.solve(L, A[:p, p])
        Q = A[p, p] - h @ h
        return (
            (s.N - p) * math.log(Q / (s.N - p)) + ld + 2 * np.log(np.diag(L)).sum(),
            Q / (s.N - p),
            np.linalg.solve(L.T, h),
        )

    def fit(s):
        h = lambda a, b: s.solve_components(a, b)[0]
        iz = np.r_[-9:4.01:0.5]
        candidates = [(h(0, 0), 0.0, 0.0)]
        for i in (0, 1):
            g = (lambda t: h(math.exp(t), 0.0)) if i == 0 else (lambda t: h(0.0, math.exp(t)))
            v = [g(t) for t in iz]
            j = int(np.argmin(v))
            r = optimize.minimize_scalar(
                g, bounds=(iz[max(j - 1, 0)], iz[min(j + 1, len(iz) - 1)]), method="bounded", options=dict(xatol=1e-10)
            )
            candidates.append((r.fun, math.exp(r.x), 0.0) if i == 0 else (r.fun, 0.0, math.exp(r.x)))
        g = lambda t: h(math.exp(min(t[0], 20)), math.exp(min(t[1], 20)))
        b = min((g((x, y)), x, y) for x in (-6, -4, -3, -2, -1, 0) for y in (-5, -3, -2, -1, 0))
        r = optimize.minimize(g, b[1:], method="BFGS", options=dict(gtol=1e-9))
        x = r.x
        for _ in range(2):
            r = optimize.minimize(
                g,
                x,
                method="Nelder-Mead",
                options=dict(
                    xatol=1e-10,
                    fatol=1e-13,
                    maxiter=2000,
                    maxfev=2000,
                    initial_simplex=np.array([x, x + [1e-3, 0], x + [0, 1e-3]]),
                ),
            )
            x = r.x
        candidates.append((r.fun, math.exp(x[0]), math.exp(x[1])))
        l, a, b = min(candidates, key=lambda q: q[0])
        _, ve, be = s.solve_components(a, b)
        return np.array([a * ve, b * ve, ve]), be
