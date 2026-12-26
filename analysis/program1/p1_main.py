from common import *
from scipy.optimize import minimize

rng = np.random.default_rng(101)


def reml(v, y, by_coupon):
    g, K, ok, _ = v.g3(y)
    m = ok[v.gf][v.f]
    y = y[m]
    f = pd.factorize(v.f[m])[0]
    gf = pd.factorize(v.gf[pd.unique(v.f[m])])[0]
    code = f * 100 + (v.coupon_no[m] if by_coupon else 0)
    u, c = np.unique(code, return_inverse=True)
    fc = u // 100
    nc = np.bincount(c).astype(float)
    yb = np.bincount(c, y) / nc
    ss = ((y - yb[c]) ** 2).sum()
    N = len(y)

    def L(q):
        a = np.exp(q)
        vs, vk, vc = (a[0], a[1], a[2]) if by_coupon else (a[0], 0.0, a[1])
        w = nc / (vc + nc * vk)
        W = np.bincount(fc, w)
        mu = np.bincount(fc, w * yb) / W
        p = W / (1 + vs * W)
        P = np.bincount(gf, p)
        M = np.bincount(gf, p * mu) / P
        return (
            (N - len(nc)) * np.log(vc)
            + ss / vc
            + np.log(vc + nc * vk).sum()
            + (w * (yb - mu[fc]) ** 2).sum()
            + np.log(1 + vs * W).sum()
            + (p * (mu - M[gf]) ** 2).sum()
            + np.log(P).sum()
        )

    k = 3 if by_coupon else 2
    en = min(
        (
            minimize(
                L, np.log(b), method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=8000, maxfev=8000)
            )
            for b in (np.ones(k), np.r_[3.0, np.ones(k - 1)], np.r_[0.1, 2 * np.ones(k - 1)])
        ),
        key=lambda r: r.fun,
    )
    a = np.exp(en.x)
    return (a[0], a[1], a[2]) if by_coupon else (a[0], 0.0, a[1])


def verify(v, y, by_coupon, S, R=40000):
    S3 = 3 * math.ceil(S / 3)
    G = S3 // 3
    df = 2 * S3 - G - 1
    g, K, ok, n = v.g3(y)
    fm = np.bincount(v.f, y) / n
    gm = np.bincount(v.gf, fm) / np.bincount(v.gf)
    ol = np.sqrt(K / (K - 1.0))
    Q = []
    for i in range(len(n)):
        if not ok[v.gf[i]]:
            continue
        m = v.f == i
        c0, o = gm[v.gf[i]], ol[v.gf[i]]
        if by_coupon:
            ks = [y[m & (v.coupon_no == q)] for q in np.unique(v.coupon_no[m])]
            if len(ks) < 4:
                continue
            Q.append(
                [
                    o * (np.mean([rng.choice(ks[j]) for j in rng.choice(len(ks), 4, replace=False)]) - c0)
                    for _ in range(400)
                ]
            )
        else:
            Q.append([o * (fm[i] - c0)] * 2)
    Q = np.array(Q)
    r = [0, 0]
    pa = 20
    for _ in range(pa):
        n_ = R // pa
        ix = np.argpartition(rng.random((n_ * G, len(Q))), 6, axis=1)[:, :6]
        ix = rng.permuted(ix, axis=1).reshape(n_, G, 6)
        Y0 = Q[ix, rng.integers(Q.shape[1], size=ix.shape)]
        for D in (0, 1):
            Y = Y0.copy()
            Y[..., :3] += D
            e = Y - Y.mean(2, keepdims=True)
            d = e[..., :3].mean((1, 2)) - e[..., 3:].mean((1, 2))
            rs = (e**2).sum((1, 2)) - d**2 * S3 / 2
            r[D] += (abs(d) / np.sqrt(rs / df * 2 / S3) > T.ppf(0.975, df)).sum()
    return r[1] / R, r[0] / R, R


def batch_interval(z, by_coupon, column):
    v = grouped(z, by_coupon=by_coupon)
    y = z.y.values.astype(float)
    if by_coupon:
        q = two_or_more(z)
        pm = q.groupby("pos").y.mean()
        y = y - z.pos.map(pm).values
    w = pd.DataFrame(dict(g=z.g.values, film=z.film.values, y=y, q=y * y))
    f = w.groupby(["g", "film"])[["y", "q"]].mean()
    h = f.groupby(level=0).mean()
    b = z.drop_duplicates("g").set_index("g")[column].loc[h.index] if column else pd.Series(0, index=h.index)
    A = 0
    W = 0
    for _, x in h.groupby(b):
        k = len(x)
        if k < 2:
            continue
        p = ((k - 1) * x.q.sum() - (x.y.sum() ** 2 - (x.y**2).sum())) / (k * (k - 1))
        A += (k - 1) * p
        W += k - 1
    return A / W


def batch_part(z, by_coupon, column):
    v = grouped(z, by_coupon=by_coupon)
    y = v.centre()
    g, K, ok, n = v.g3(y)
    m = np.bincount(v.f, y) / n
    b = z.drop_duplicates("g").set_index("g")[column].loc[v.gu].values if column else np.zeros(len(v.gu))
    A = W = 0
    M = np.bincount(v.gf, m) / K
    s2 = np.bincount(v.gf, (m - M[v.gf]) ** 2) / (K - 1)
    for u in np.unique(b[ok]):
        i = ok & (b == u)
        k = i.sum()
        if k > 1:
            A += (k - 1) * (M[i].var(ddof=1) - (s2[i] / K[i]).mean())
            W += k - 1
    return A / W, pd.unique(v.uf[ok[v.gf]])


if __name__ == "__main__":
    for label_, x, by_coupon in (("A2", A2(), True), ("A2i", A2(True), True), ("A1", A1(), True), ("B", B(), False)):
        for F in ("F1",) if label_ == "A2i" else ("F1", "F2"):
            r = "%s_%s_f" % (label_, F)
            z = sec(x, F)
            v = grouped(z, by_coupon=by_coupon)
            y = v.centre()
            h = v.components()
            V = V_(h, *((4, 1) if by_coupon else (1, 6)))
            for b in (1, 2, 6):
                write("%s.S_b%d" % (r, b), S_(V, 1.0, b))
            for a, t in (("0", 0), ("025", 0.25), ("05", 0.5)):
                write("%s.S_tau%s" % (r, a), S_tau(V, t))
            S = S_(V)
            if not by_coupon:
                g, K, ok, n = v.g3(y)
                S = S_(max(h[0], 0) + h[2] * (1 / n[ok[v.gf]]).mean())
                write(r + ".S_remain", S)
            q = reml(v, y, by_coupon)
            for a, b in zip(("sub", "coup", "cell"), q):
                write("%s.reml_%s" % (r, a), b)
            write(r + ".reml_S", S_(V_(q, *((4, 1) if by_coupon else (1, 6)))))
            count = 0
            for _ in range(1000):
                if by_coupon:
                    u, ii = np.unique(v.f * 100 + v.coupon_no, return_inverse=True)
                    fu = u // 100
                    kn = u % 100
                    ye = fu.copy()
                    gr = v.gf[fu] * 100 + kn
                    o = np.lexsort((rng.random(len(u)), gr))
                    s = np.lexsort((np.arange(len(u)), gr))
                    ye[s] = fu[o]
                    count += v.components(y, f=ye[ii], is_centred=True)[0] >= h[0]
                else:
                    gr = v.gf[v.f]
                    o = np.lexsort((rng.random(len(y)), gr))
                    s = np.argsort(gr, kind="stable")
                    yy = y.copy()
                    yy[s] = y[o]
                    count += v.components(yy, is_centred=True)[0] >= h[0]
            p = (1 + count) / 1001
            write(r + ".p_shuffle", p, math.sqrt(p * (1 - p) / 1000))
            a, b, R = verify(v, y, by_coupon, S)
            write(r + ".chk_power", a, math.sqrt(a * (1 - a) / R))
            write(r + ".chk_false", b, math.sqrt(b * (1 - b) / R))
            if label_ in ("A2", "B"):
                g, K, ok, _ = v.g3(y)
                gb = (g[ok, 2] * (K[ok] - 1)).sum() / (K[ok] - 1).sum()
                write(r + ".v_batch_old", batch_interval(z, by_coupon, None if by_coupon else "bot") - gb)
                su = None if by_coupon else "bot"
                e, U = batch_part(z, by_coupon, su)
                t = jk([batch_part(z[z.unit != q], by_coupon, su)[0] for q in U]) * T.ppf(0.975, len(U) - 1)
                write(r + ".v_batch", e)
                write(r + ".v_batch_lo", e - t)
                write(r + ".v_batch_hi", e + t)
