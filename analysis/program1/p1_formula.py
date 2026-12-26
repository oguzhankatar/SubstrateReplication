from common import *
from p1_alarm import matrix, draw_test, valid

rng = np.random.default_rng(505)
for label_, x, by_coupon, (K, m), p, n in (
    ("A2", A2(), True, (4, 1), "1x4s", 4),
    ("A1", A1(), True, (4, 1), "1x4s", 4),
    ("B", B(), False, (1, 6), "1x6", 6),
):
    z = two_or_more(sec(x, "F1")).reset_index(drop=True)
    v = Data(z, by_coupon)
    Ms = matrix(z, v.centre(), by_coupon)
    U = {g: M[valid(M, p, n)] for g, M in Ms.items()}
    zz = []
    for S in (1, 3, 5):
        o = []
        w = []
        for g, M in U.items():
            if len(M) < 2 * S:
                continue
            r = 8000 if len(U) > 1 else 80000
            ix = rng.random((r, len(M))).argsort(1)[:, : 2 * S]
            q = draw_test(M[ix], n, p).mean(2)
            d = q[:, :S].mean(1) - q[:, S:].mean(1)
            o.append((d**2).mean() * S / 2)
            w.append(len(M) - 1)
        zz.append("S=%d: %.3f (%d groups)" % (S, np.average(o, weights=w) if o else np.nan, len(o)))
    print(label_, "formula V=%.3f | drawn %s" % (V_(v.components(), K, m), "; ".join(zz)))
