from extra_common import *

s = sys.argv[1]
K, m = PRI(s)
by_coupon = s[0] == "A"


def back_transform(j, x):
    return math.exp(x) if j == 0 else math.tanh(x)


def uc(o, j, q, f, B, p):
    d = math.sqrt(p * (1 - p) / B)
    e = [back_transform(j, f(np.quantile(q, x))) for x in (p, p - d, p + d)]
    write(o, e[0], abs(e[1] - e[2]) / 2)
    if j == 0:
        sv = [S_(x) for x in e]
        write(o.replace(".V_", ".S_"), sv[0], max(abs(sv[1] - sv[2]) / 2, 0.5))


for F in ("F1", "F2"):
    z = data_row(s, F)
    ok, un = contributing(z, by_coupon)
    z = z[ok].reset_index(drop=True) if not by_coupon else z
    h = Fast(z, s)
    G = len(h.un)
    assert G == len(un)
    b = h()
    r = Data(z, by_coupon).components()
    assert np.allclose(b, r, rtol=1e-10), (b, r)
    t0 = th(b, K, m)
    jj = []
    for i in range(G):
        c = h.c1.copy()
        c[i] = 0
        jj.append(th(h(c=c), K, m))
    se = np.array([jk(np.array(jj)[:, i]) for i in (0, 1)])
    on = "R5.%s_%s_f." % (s, F)
    rng = np.random.default_rng([5, ord(s[0]), len(z)])
    B = 10000
    q = np.array([th(h(c=np.bincount(rng.integers(0, G, G), minlength=G)), K, m) for _ in range(B)])
    for j, n in ((0, "V"), (1, "icc")):
        uc(on + n + "_perc_lo", j, q[:, j], lambda x: x, B, 0.025)
        uc(on + n + "_perc_hi", j, q[:, j], lambda x: x, B, 0.975)
    B = 4000
    t = []
    redrawn = 0
    while len(t) < B:
        c = np.bincount(rng.integers(0, G, G), minlength=G)
        if (c > 0).sum() < 2:
            redrawn += 1
            continue
        e = th(h(c=c), K, m)
        v = []
        w = []
        for i in np.flatnonzero(c):
            d = c.copy()
            d[i] -= 1
            v.append(th(h(c=d), K, m))
            w.append(c[i])
        v, w = np.array(v), np.array(w, float)[:, None]
        mu = (w * v).sum(0) / G
        sb = np.sqrt((G - 1) / G * (w * (v - mu) ** 2).sum(0))
        if not (np.isfinite(sb).all() and (sb > 0).all() and np.isfinite(e).all()):
            redrawn += 1
            continue
        t.append((e - t0) / sb)
    t = np.array(t)
    write(on + "nredraw", redrawn)
    for j, n in ((0, "V"), (1, "icc")):
        uc(on + n + "_stud_lo", j, t[:, j], lambda x: t0[j] - x * se[j], B, 0.975)
        uc(on + n + "_stud_hi", j, t[:, j], lambda x: t0[j] - x * se[j], B, 0.025)
    B = 10000
    v = np.sqrt(np.maximum(b, 0))
    c0 = th(np.maximum(b, 0), K, m)
    kc = h.f * 8 + h.k
    q = []
    for _ in range(B):
        q.append(
            th(
                h(
                    y=rng.normal(size=len(h.fu))[h.f] * v[0]
                    + rng.normal(size=len(h.fu) * 8)[kc] * v[1]
                    + rng.normal(size=len(h.y)) * v[2]
                ),
                K,
                m,
            )
        )
    q = np.array(q)
    for j, n in ((0, "V"), (1, "icc")):
        uc(on + n + "_par_lo", j, q[:, j], lambda x: c0[j] + t0[j] - x, B, 0.975)
        uc(on + n + "_par_hi", j, q[:, j], lambda x: c0[j] + t0[j] - x, B, 0.025)
