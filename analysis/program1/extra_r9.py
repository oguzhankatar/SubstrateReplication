from extra_common import *

for s in ("A2", "A1", "B"):
    a = (A2(True) if s == "A2" else SET[s]()).replace([np.inf, -np.inf], np.nan)
    for F in ("F1", "F2"):
        lo, hi = FF[F]
        label_ = [a]
        x = a[a.g != 20230425] if s == "A2" else a
        label_.append(x)
        x = x[x.pf.notna()]
        label_.append(x)
        x = x[x.pf.between(0, 30)]
        label_.append(x)
        x = x[x.ff.between(lo, hi)]
        label_.append(x)
        x = two_or_more(x)
        label_.append(x)
        z = x.assign(y=x.pf)
        label_.append(z[contributing(z, s[0] == "A")[0]])
        for i, x in enumerate(label_, 1):
            for n, v in (
                ("cells", len(x)),
                ("subs", x.film.nunique()),
                ("groups", x.g.nunique()),
                ("units", x.unit.nunique()),
            ):
                write("R9.%s_%s.step%d_%s" % (s, F, i, n), v)
