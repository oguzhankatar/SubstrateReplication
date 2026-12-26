from extra_common import *

print("id,value,mc_se")
C = lambda a: (a - 1) // 2 + 1
R = lambda a: (a - 1) % 2 + 1


def grouped(a, b):
    d2 = (C(a) - C(b)) ** 2 + (R(a) - R(b)) ** 2
    return "near" if d2 <= 2 else "mid" if d2 <= 5 else "far"


PAIRS = [(a, b) for a in range(1, 9) for b in range(a + 1, 9)]
SIN = {k: [i for i, p in enumerate(PAIRS) if grouped(*p) == k] for k in ("near", "mid", "far")}
ix = lambda L: [PAIRS.index(tuple(sorted(p))) for p in L]
M1 = ix([(1, 7), (1, 8), (2, 7), (2, 8)])
M0 = ix([(1, 2), (7, 8)])
F1_ = ix([(a, b) for a in (1, 2) for b in (7, 8)])
F0 = ix([(a, b) for a in (5, 6) for b in (7, 8)])
assert len(SIN["near"]) + len(SIN["mid"]) + len(SIN["far"]) == 28


def average_of(v):
    return np.nanmean(v) if np.isfinite(v).any() else np.nan


def compute(z):
    y = z.y - z.groupby("pos").y.transform("mean")
    k = (
        pd.DataFrame(dict(film=z.film, coupon=z.coupon, y=y, y2=y * y))
        .groupby(["film", "coupon"])
        .agg(n=("y", "size"), s=("y", "sum"), q=("y2", "sum"))
    )
    m = (k.s / k.n).unstack()
    q = (k.q / k.n).unstack()
    f = z.drop_duplicates("film").set_index("film").g
    f = f.loc[m.index]
    P = np.full((len(m), 28), np.nan)
    for i, (a, b) in enumerate(PAIRS):
        if a in m and b in m:
            P[:, i] = (q[a] + q[b]) / 2 - m[a] * m[b]
    X = {"g_" + s: np.array([average_of(r) for r in P[:, SIN[s]]]) for s in SIN}
    X["far_near"] = X["g_far"] - X["g_near"]
    four = np.isfinite(m[[1, 2, 7, 8]].values).all(1)
    X["matched"] = np.where(four, [average_of(r) for r in P[:, M1]], np.nan) - np.where(
        four, [average_of(r) for r in P[:, M0]], np.nan
    )
    X["far_near_c4"] = np.array([average_of(r) for r in P[:, F1_]]) - np.array([average_of(r) for r in P[:, F0]])
    W = f.value_counts() - 1
    out = {}
    for s, v in X.items():
        d = pd.Series(v, index=f.values).dropna().groupby(level=0).mean()
        w = W.loc[d.index].astype(float)
        out[s] = (d * w).sum() / w.sum()
    count = {**{"np_" + s: np.isfinite(P[:, SIN[s]]).sum() for s in SIN}, "np_matched": four.sum()}
    return out, count


def pattern(z, cols):
    v = z[cols].astype(float)
    yy = v - v.groupby(z.film).transform("mean")
    c = C(z.coupon)
    g = yy.groupby(z.pos)
    n = len(z)
    P = z.pos.nunique()
    q = (g.size() * g.mean() ** 2).sum() / (yy**2).sum()
    o = {"posshare": 1 - (1 - q) * n / (n - P)}
    fm = pd.DataFrame(dict(film=z.film, c=c, y=yy))
    u = fm.groupby(["film", "c"]).y.mean().unstack()
    for j in range(1, 5):
        o["m_c%d" % j] = u[j].mean()
    a = fm[fm.c == 4].groupby("film").y.mean()
    b = fm[fm.c < 4].groupby("film").y.mean()
    o["end"] = (a - b).dropna().mean()
    for p, v_ in g.mean().items():
        o["m_p%d" % p] = v_
    return o


for s in ("A2", "A1"):
    for F in ("F1", "F2"):
        x = SET[s]()
        if s == "A1":
            x["T"] = pd.read_csv("data/laboratory_A/set1_labels.csv").meanThickness / 100
        z = two_or_more(sec(x, F)).reset_index(drop=True)
        r = "R11.%s_%s." % (s, F)
        U = z.unit.unique()
        t = T.ppf(0.975, len(U) - 1)
        o, count = compute(z)
        alt = [z[z.unit != u] for u in U]
        J = [compute(w)[0] for w in alt]
        for k, v in o.items():
            h = t * jk([j[k] for j in J])
            write(r + k, v)
            write(r + k + "_lo", v - h)
            write(r + k + "_hi", v + h)
        for k, v in count.items():
            write(r + k, v)
        for cols, on in (("y", ""),) + ((("T", "T_"),) if s == "A1" else ()):
            d = pattern(z, cols)
            JJ = [pattern(w, cols)["end"] for w in alt]
            h = t * jk(JJ)
            write(r + on + "end_lo", d["end"] - h)
            write(r + on + "end_hi", d["end"] + h)
            for k, v in d.items():
                write(r + on + k, v)
