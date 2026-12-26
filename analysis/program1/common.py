import sys, math, re, warnings, numpy as np, pandas as pd
from scipy.stats import nct, t as T

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")


def write(i, v, se=""):
    print("%s,%s,%s" % (i, repr(float(v)), se if se == "" else repr(float(se))), flush=True)


percent = lambda x: x * 100 if x.abs().median() < 2 else x
FF = {"F1": (20, 90), "F2": (40, 82)}


def A2(with_excluded=False):
    a = pd.read_csv("data/laboratory_A/set2_identity.csv.gz")
    a = a[(a.evac_duration == 720) & (a.molarity.round(3) == 0.67) & (a.ratio == 1)]
    if not with_excluded:
        a = a[a.date != 20230425]
    return tidy(a)


def tidy(a):
    return pd.DataFrame(
        dict(
            g=a.date,
            film=a.expID,
            pos=a.patchID.astype(int),
            coupon=a.patchID.astype(int) // 10,
            pf=a.PCE_forward,
            pb=a.PCE_backward,
            ff=percent(a.FF_forward),
            fb=percent(a.FF_backward),
            voc=a.VOC_forward,
            jsc=a.JSC_forward.abs(),
            unit=a.date,
        )
    )


def A1():
    a = pd.read_csv("data/laboratory_A/set1_labels.csv")
    return pd.DataFrame(
        dict(
            g=0,
            film=a["sub"],
            pos=a.patch.astype(int),
            coupon=a.patch.astype(int) // 10,
            pf=a.pce_forward,
            pb=a.pce_backward,
            ff=percent(a.ff_forward),
            fb=percent(a.ff_backward),
            voc=a.voc_forward,
            jsc=a.jsc_forward.abs(),
            unit=a["sub"],
        )
    )


def B(merged=False):
    d = pd.read_excel("data/laboratory_B/nz2c00463_si_004.xlsx").iloc[2:]
    d.columns = ["f", "batch", "m", "sup", "bot", "voc", "jsc", "ff", "pf", "vb", "jb", "fb", "pb"]
    d = d[d.f.notna()].copy()
    p = d.f.astype(str).str.extract(r"^(\d{6})_[A-Za-z]*\d+[A-Za-z]*_(.+?)_p(\d+)_IV")
    assert p.notna().all().all()
    for c in ("m", "voc", "jsc", "ff", "pf", "fb", "pb"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["jsc"] = d.jsc.abs()
    d["unit"] = p[0] + "|" + d.batch.astype(str)
    d["g"] = d.unit + "|" + d.bot.astype(str)
    d["label_"] = p[1]
    d["cell"] = p[2]
    key = d.g + "|" + p[1]
    copies = {}
    o = []
    for f, s, n in zip(d.f.astype(str), key, p[1]):
        c, g = copies.get(s, (0, set()))
        if f in g and not ("A35" in f and n == "d4"):
            c, g = c + 1, set()
        g.add(f)
        copies[s] = (c, g)
        o.append("%s#%d" % (s, c))
    d["film"] = key if merged else o
    d = d.sort_values("m", kind="stable").drop_duplicates(["film", "cell"]).copy()
    d["records"] = d.groupby("film").f.transform("size")
    return d


def sec(x, F, direction="f", gt=None):
    ic = lambda e: e.between(0, 30)

    def fo(c):
        return x[c].between(*FF[F]) if F in FF else pd.Series(True, index=x.index)

    if direction == "f":
        y = x.pf
        m = ic(x.pf) & fo("ff")
    elif direction == "b":
        y = x.pb
        m = ic(x.pb) & fo("fb")
    else:
        y = (x.pf + x.pb) / 2
        m = ic(x.pf) & ic(x.pb) & fo("ff") & fo("fb")
    if gt is not None:
        m &= y > gt
    z = x[m].copy()
    z["y"] = y[m]
    return z


def two_or_more(z):
    return z[z.groupby("g").film.transform("nunique") > 1]


class Data:
    def __init__(s, z, by_coupon, position=True, equal_weights=False):
        s.by_coupon, s.position, s.equal_weights = by_coupon, position and by_coupon, equal_weights
        s.y = z.y.values.astype(float)
        s.f, fu = pd.factorize(z.film)
        first_rows = z.drop_duplicates("film").set_index("film")
        s.gf, s.gu = pd.factorize(first_rows.g.loc[fu])
        s.fu = fu
        s.uf = first_rows.unit.loc[fu].values
        if by_coupon:
            s.p = pd.factorize(z.pos)[0]
            s.coupon_no = z.coupon.values
            s.c = pd.factorize(pd.Series(s.f * 100 + s.coupon_no))[0]

    def centre(s, y=None, m=None):
        y = s.y if y is None else y
        if not s.position:
            return y
        n = np.bincount(s.p)
        return y - (np.bincount(s.p, y) / n)[s.p]

    def g3(s, y, f=None, m=None):
        f = s.f if f is None else f
        nf = len(s.fu)
        n = np.bincount(f, minlength=nf).astype(float)
        Sf = np.bincount(f, y, nf)
        Q = np.bincount(f, y * y, nf)
        total = (n * Q - Sf**2) / 2
        pairs = n * (n - 1) / 2
        with np.errstate(all="ignore"):
            if s.by_coupon:
                k = f * 100 + s.coupon_no
                u, c = np.unique(k, return_inverse=True)
                nc = np.bincount(c).astype(float)
                A = (nc * np.bincount(c, y * y) - np.bincount(c, y) ** 2) / 2
                fc = u // 100
                a = np.bincount(fc, A, nf)
                b = np.bincount(fc, nc * (nc - 1) / 2, nf)
                w = np.where(b > 0, a / b, np.nan)
                r = pairs - b
                h = np.where(r > 0, (total - a) / r, np.nan)
            else:
                w = np.where(pairs > 0, total / pairs, np.nan)
                h = w
            v = n > 0
            E = np.where(v, Q / n, 0)
            M = np.where(v, Sf / n, 0)
            G = len(s.gu)
            K = np.bincount(s.gf, v, G)
            gb = (np.bincount(s.gf, E, G) * (K - 1) - (np.bincount(s.gf, M, G) ** 2 - np.bincount(s.gf, M**2, G))) / (
                K * (K - 1)
            )
            average_of = lambda q: np.bincount(s.gf, np.nan_to_num(q), G) / np.bincount(s.gf, np.isfinite(q), G)
            W, H = average_of(w), average_of(h)
        ok = (K > 1) & np.isfinite(W) & np.isfinite(H) & np.isfinite(gb)
        return np.c_[W, H, gb], K, ok, n

    def components(s, y=None, f=None, is_centred=False):
        y = s.y if y is None else y
        if not is_centred:
            y = s.centre(y)
        g, K, ok, n = s.g3(y, f)
        w = np.where(ok, 1.0 if s.equal_weights else K - 1.0, 0)
        r = (np.nan_to_num(g) * w[:, None]).sum(0) / w.sum()
        return np.array([r[2] - r[1], r[1] - r[0], r[0]])


def grouped(z, **k):
    return Data(two_or_more(z), **k)


V_ = lambda c, K, m: max(c[0], 0) + max(c[1], 0) / K + c[2] / (K * m)
dfb = lambda S, b=3: 2 * S - math.ceil(S / b) - 1


def power(var, df, D):
    k = T.ppf(0.975, df)
    q = D / math.sqrt(var)
    a = nct.cdf(k, df, q)
    b = nct.cdf(-k, df, q)
    return 1 - a + (b if np.isfinite(b) else 0)


def search(ok, bas):
    if ok(bas):
        return bas
    a = bas
    b = bas * 2
    while not ok(b):
        a, b = b, b * 2
    while b - a > 1:
        o = (a + b) // 2
        if ok(o):
            b = o
        else:
            a = o
    return b


S_ = lambda V, D=1.0, b=3: search(lambda S: dfb(S, b) > 0 and power(2 * V / S, dfb(S, b), D) >= 0.8, 2)


def S_tau(V, tau):
    def ok(S):
        G = math.ceil(S / 3)
        return G >= 2 and power(2 * V / S + tau**2 / G, G - 1, 1.0) >= 0.8

    return search(ok, 4)


def gain(V, S):
    a, b = 0.0, 1.0
    while power(2 * V / S, dfb(S), b) < 0.8:
        b *= 2
    for _ in range(60):
        o = (a + b) / 2
        if power(2 * V / S, dfb(S), o) < 0.8:
            a = o
        else:
            b = o
    return b


def jk(v):
    v = np.asarray(v, float)
    G = len(v)
    return math.sqrt((G - 1) / G * ((v - v.mean(0)) ** 2).sum())


PLACEMENTS = {"A": [(1, 1), (1, 4), (4, 1), (8, 1), (8, 2)], "B": [(1, 1), (1, 4), (1, 6), (1, 8)]}
