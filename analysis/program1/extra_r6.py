from extra_common import *

s, F = sys.argv[1], sys.argv[2]
K, m = PRI(s)
by_coupon = s[0] == "A"
z = data_row(s, F)
ok, _ = contributing(z, by_coupon)
z = z[ok].reset_index(drop=True)
h = Fast(z, s)
b = np.maximum(h(), 0)
sd = np.sqrt(b)
R = 2000
N = len(z)
nf = len(h.fu)
kc = h.f * 8 + h.k
G = len(h.un)
gh = h.gf[h.f]
ng = h.gf.max() + 1
vb = 0.0
if s == "A2":
    vb = max(
        pd.concat([pd.read_csv("analysis/results/p1_%s.csv" % q) for q in ("design", "main")])
        .set_index("id")
        .value["A2_%s_f.v_batch" % F],
        0,
    )


def one_set(y, m_):
    n = np.bincount(h.f[m_], minlength=nf) > 0
    e = th(h(y=y, m=m_), K, m)
    if not np.isfinite(e).all():
        return None
    kg = np.bincount(h.gf[n], minlength=ng) > 1
    U = [u for u in range(G) if check(m_, u, kg)]
    if len(U) < 3:
        return None
    J = []
    for u in U:
        c = h.c1.copy()
        c[u] = 0
        J.append(th(h(y=y, m=m_, c=c), K, m))
    J = np.array(J)
    if not np.isfinite(J).all():
        return None
    g = len(U)
    return e, T.ppf(0.975, g - 1) * np.sqrt((g - 1) / g * ((J - J.mean(0)) ** 2).sum(0))


uh = h.uf[h.f]


def check(m_, u, kg):
    if h.single:
        return (m_ & (uh == u)).any()
    for g in np.unique(h.gf[h.uf == u]):
        if not kg[g]:
            continue
        i = m_ & (gh == g)
        cc = np.bincount(kc[i], minlength=nf * 8)
        nfl = np.bincount(h.f[i], minlength=nf)
        w = (cc > 1).any() if by_coupon else (nfl > 1).any()
        q = ((nfl**2 - cc.reshape(nf, 8).__pow__(2).sum(1)) > 0).any() if by_coupon else w
        if w and q:
            return True
    return False


for i, sc in enumerate(("n", "t5", "skew", "het", "mis", "fail")):
    if sc == "het" and s == "A1":
        continue
    rng = np.random.default_rng([6, i, ord(s[0]), len(z)])
    v = b.copy()
    if sc == "fail":
        v[0] += 0.05 * 0.95 * 16
    tr = np.array([math.log(V_(v, K, m)), math.atanh(v[0] / v.sum())])
    top = np.zeros(3)
    rat = []
    no = 0
    extra = (
        (lambda n: rng.standard_t(5, n) / math.sqrt(5 / 3))
        if sc == "t5"
        else (
            (lambda n: (0.6 * rng.normal(size=n) - 4 * (rng.random(n) < 0.06) + 0.24) / math.sqrt(1.2624))
            if sc == "skew"
            else (lambda n: rng.normal(size=n))
        )
    )
    for _ in range(R):
        e = extra(nf)[h.f] * sd[0] + extra(nf * 8)[kc] * sd[1] + extra(N) * sd[2]
        if sc == "het":
            e = e * np.exp(0.4 * rng.normal(size=G) - 0.16)[uh]
        if sc == "fail":
            e = e - 4 * (rng.random(nf) < 0.05)[h.f]
        mk = h.m1
        if sc == "mis":
            mk = rng.random(N) >= 1 / (1 + np.exp(2.5642215 + e / math.sqrt(b.sum())))
        r = one_set(e + (rng.normal(size=G) * math.sqrt(vb))[uh], mk)
        if r is None:
            no += 1
            continue
        a, w = r
        top[:2] += abs(a - tr) <= w
        top[2] += a[0] + w[0] < tr[0]
        q = np.tanh(a[1])
        rat.append((math.exp(a[0] - tr[0]), q / math.tanh(tr[1])))
    o = "R6.%s_%s_f.%s." % (s, F, sc)
    p = top / R
    rat = np.array(rat)
    for n, x in zip(("cov_V", "cov_icc", "low_V"), p):
        write(o + n, x, math.sqrt(max(x * (1 - x), 1 / R) / R))
    for j, n in enumerate(("ratio_V", "ratio_icc")):
        d = math.sqrt(0.25 / len(rat))
        write(o + n, np.median(rat[:, j]), (np.quantile(rat[:, j], 0.5 + d) - np.quantile(rat[:, j], 0.5 - d)) / 2)
    write(o + "nofit", no, max(1.0, math.sqrt(no)))
