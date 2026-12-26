from extra_common import *
from scipy import integrate

rng = np.random.default_rng(808)
w = pd.read_pickle("data/wafer/thresholds.pkl")
w.columns = ["x", "y", "g", "v"]
w["die"] = w.x.astype(str) + "_" + w.y.astype(str)
sr = {g: i for i, g in enumerate(w.g.iloc[:27])}
q = w.g.map(sr)
w["dev"] = ((w.die != w.die.shift()) | (q <= q.shift())).cumsum()
w = w[w.dev <= 232].copy()
w["r"] = 1000 * (w.v - w.groupby("g").v.transform("mean"))
c = w.groupby("dev").agg(die=("die", "first"), x=("x", "first"), y=("y", "first"), r=("r", "mean")).reset_index()
di = pd.unique(c.die)
d = c.drop_duplicates("die")
u = d.x.values - 6.5
v = d.y.values - 5.0
Y = np.array([c.r[c.die == k].values for k in di])
assert Y.shape == (58, 4)
n = 58
o1 = np.ones(n)
D2 = (u[:, None] - u) ** 2 + (v[:, None] - v) ** 2
ij = np.triu_indices(n, 1)
W = ((D2 > 0) & (D2 <= 2)).astype(float)
kl = np.array(
    [next((k for k in range(1, 30) if k * k - k + 1 <= q <= k * k + k), 0) for q in np.round(D2[ij]).astype(int)]
)
XS = dict(
    none=np.c_[o1],
    lin=np.c_[o1, u, v],
    rad=np.c_[o1, u * u + v * v],
    radp=np.c_[o1, u * u + (1.27 * v) ** 2],
    quad=np.c_[o1, u, v, u * u, v * v, u * v],
)
vdev = Y.var(1, ddof=1).mean()
m0 = Y.mean(1)
vd0 = None


def components(R):
    ve = R.var(1, ddof=1).mean()
    return R.mean(1).var(ddof=1) - ve / 4, ve


def imhof(l):
    l = l[abs(l) > 1e-12 * abs(l).max()]
    l = l / abs(l).max()
    g = lambda t: math.sin(0.5 * np.arctan(l * math.exp(t)).sum()) * math.exp(
        -0.25 * np.log1p((l * math.exp(t)) ** 2).sum()
    )
    e = np.linspace(-30, 30, 61)
    return (
        0.5
        + sum(integrate.quad(g, a, b, epsabs=1e-13, epsrel=1e-11, limit=200)[0] for a, b in zip(e[:-1], e[1:]))
        / math.pi
    )


bx = np.where(d.x <= 4, 0, np.where(d.x <= 8, 1, 2))
by = np.where(d.y <= 3, 0, np.where(d.y <= 6, 1, 2))
block_id = 3 * bx + by
assert sorted(np.bincount(block_id)) == sorted([3, 8, 3, 9, 12, 9, 3, 8, 3])
MM = {}
for a, X in XS.items():
    H = X @ np.linalg.pinv(X)
    M = np.eye(n) - H
    MM[a] = M
    res = Y - (H @ m0)[:, None]
    vd, ve = components(res)
    if a == "none":
        vd, ve = components(Y)
        vd0 = vd
    o = "R8.%s." % a
    write(o + "v_die", vd)
    write(o + "v_dev", ve)
    write(o + "icc", vd / (vd + ve))
    write(o + "sd_die", max(vd, 0) ** 0.5)
    z = M @ m0
    df = (z @ z) / (n - X.shape[1]) - ve / 4
    write(o + "v_die_df", df)
    write(o + "red", 1 - vd / vd0)
    write(o + "red_df", 1 - df / vd0)
    if a == "quad":
        J = []
        for i in range(n):
            k = np.arange(n) != i
            x = X[k]
            r = Y[k] - (x @ np.linalg.lstsq(x, m0[k], rcond=None)[0])[:, None]
            p, e = components(r)
            J.append(math.atanh(p / (p + e)))
        h = T.ppf(0.975, n - 1) * jk(J)
        write(o + "icc_lo", math.tanh(math.atanh(vd / (vd + ve)) - h))
        write(o + "icc_hi", math.tanh(math.atanh(vd / (vd + ve)) + h))
    for label_, g in (("die", np.arange(n)), ("block", block_id)):
        s1 = s2 = 0.0
        for b in np.unique(g):
            k = g != b
            be = np.linalg.lstsq(X[k], m0[k], rcond=None)[0]
            s1 += ((m0[~k] - X[~k] @ be) ** 2).sum()
            s2 += ((m0[~k] - m0[k].mean()) ** 2).sum()
        write(o + "r2_" + label_, 1 - s1 / s2)
    I = n / W.sum() * (z @ W @ z) / (z @ z)
    write(o + "moran", I)
    A = M @ W @ M
    t1 = np.trace(A)
    k = round(np.trace(M))
    t2 = np.trace(A @ A)
    f = n / W.sum()
    write(o + "moran_e", f * t1 / k)
    write(o + "moran_sd", f * math.sqrt((2 * t2 + t1**2) / (k * (k + 2)) - (t1 / k) ** 2))
    if a == "none":
        s = sum((f * (q_ @ W @ q_) / (q_ @ q_) >= I - 1e-12) for q_ in (rng.permutation(z) for _ in range(10000)))
        p = (1 + s) / 10001
        write(o + "moran_p", p, math.sqrt(p * (1 - p) / 10000))
    else:
        p = imhof(np.linalg.eigvalsh(A - I / f * M))
        write(o + "moran_p", p)
        q_ = rng.normal(size=(10000, n)) @ M
        s = (f * np.einsum("ij,jk,ik->i", q_, W, q_) / (q_**2).sum(1) >= I).mean()
        write(o + "moran_psim", s, math.sqrt(max(s * (1 - s), 1e-4) / 10000))


def semi(m, sw):
    h = 0.5 * (m[:, None] - m) ** 2 + 0.5 * (sw[:, None] + sw)
    return h[ij]


sw = ((Y - Y.mean(1, keepdims=True)) ** 2).mean(1)
count = np.bincount(kl)
snf = [k for k in range(1, len(count)) if count[k] >= 30]
for k in snf:
    write("R8.svn_%d" % k, count[k])
or_ = lambda h: np.array([h[kl == k].mean() for k in snf])
for a, X in (("raw", "none"), ("quad", "quad")):
    m = MM[X] @ m0 if a == "quad" else m0
    write("R8.sv_%s_same" % a, vdev)
    E = or_(semi(m, sw))
    sim = []
    for _ in range(10000):
        if a == "raw":
            i = rng.permutation(n)
            sim.append(or_(semi(m[i], sw[i])))
        else:
            q_ = MM[X] @ rng.normal(size=n)
            sim.append(or_(semi(q_ * math.sqrt((m @ m) / (q_ @ q_)), sw)))
    sim = np.array(sim)
    for i, k in enumerate(snf):
        write("R8.sv_%s_%d" % (a, k), E[i])
        for n_, p in (("lo", 0.025), ("hi", 0.975)):
            dd = math.sqrt(p * (1 - p) / 10000)
            write(
                "R8.sv_%s_%d_%s" % (a, k, n_),
                np.quantile(sim[:, i], p),
                (np.quantile(sim[:, i], p + dd) - np.quantile(sim[:, i], p - dd)) / 2,
            )
