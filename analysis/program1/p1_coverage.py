from common import *

s, F, R = sys.argv[1], sys.argv[2], int(sys.argv[3])
by_coupon = s != "B"
z = two_or_more(sec({"A2": A2, "A1": A1, "B": B}[s](), F)).copy()
if s != "A1":
    z = z[
        z.g.isin(grouped(z, by_coupon=by_coupon).gu[grouped(z, by_coupon=by_coupon).g3(z.y.values.astype(float))[2]])
    ].copy()
complete = Data(z, by_coupon)
h = np.maximum(complete.components(), 0)
K, m = (4, 1) if by_coupon else (1, 6)
V0 = V_(h, K, m)
icc0 = h[0] / h.sum()
unit = z.unit.values
alt = []
for u in pd.unique(unit):
    k = unit != u
    alt.append((k, Data(z[k], by_coupon)))
G = len(alt)
t = T.ppf(0.975, G - 1)
rng = np.random.default_rng(2026)
f = pd.factorize(z.film)[0]
c = pd.factorize(pd.Series(f * 100 + (z.coupon.values if by_coupon else 0)))[0]
p = [0, 0, 0, 0]


def q(b):
    return math.log(max(V_(b, K, m), 1e-9)), math.atanh(np.clip(b[0] / b.sum(), -0.999, 0.999))


for _ in range(R):
    y = (
        rng.normal(size=f.max() + 1)[f] * h[0] ** 0.5
        + rng.normal(size=c.max() + 1)[c] * h[1] ** 0.5
        + rng.normal(size=len(f)) * h[2] ** 0.5
    )
    e = q(complete.components(y))
    d = np.array([q(v.components(y[k])) for k, v in alt])
    for i, w in enumerate((math.log(V0), math.atanh(icc0))):
        a = t * jk(d[:, i])
        p[i] += abs(e[i] - w) <= a
        p[2 + i] += e[i] + a < w if i == 0 else e[i] - a > 0
r = "%s_%s_f" % (s, F)
for i, n in enumerate(("cov_V", "cov_icc", "low_V", "icc_above0")):
    write("%s.%s" % (r, n), p[i] / R, math.sqrt(p[i] / R * (1 - p[i] / R) / R))
