from extra_common import *

for s in ("A2", "A1"):
    for F in ("F1", "F2"):
        z = data_row(s, F)
        ok, _ = contributing(z, True)
        z = z[ok].reset_index(drop=True)
        X = np.c_[pd.get_dummies(z.g).values.astype(float), pd.get_dummies(z.pos).values[:, 1:].astype(float)]
        c, _ = Reml(z.y.values.astype(float), X, pd.factorize(z.film)[0], z.coupon.values).fit()
        o = "R7.%s_%s_f." % (s, F)
        for n, x in zip(("sub", "coup", "cell"), c):
            write(o + n, x)
        for K, m in ((4, 1), (1, 4)):
            v = V_(c, K, m)
            write(o + "V_%dx%d" % (K, m), v)
            write(o + "S_%dx%d" % (K, m), S_(v))
