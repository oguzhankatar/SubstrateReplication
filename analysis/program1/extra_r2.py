from extra_common import *

F = sys.argv[1]
a = pd.read_csv("data/laboratory_A/set1_labels.csv")
x = A1()
x["T"] = a.meanThickness / 100
x["rms"] = np.log10(a.rmsThickness)
x["p2v"] = np.log10(a.peak2valleyThickness)
z = two_or_more(sec(x, F)).reset_index(drop=True)
z["pce"] = z.y
z["voc"] = 1000 * z.voc
z["jsc"] = z.jsc.abs()
position = lambda w, v: v - v.groupby(w.pos).transform("mean")
MD = {
    "0": [],
    "1": ["Tb", "Tw"],
    "2": ["Tb", "Tw", "Qw"],
    "3a": ["Tb", "Tw", "Rb", "Rw"],
    "3b": ["Tb", "Tw", "Pb", "Pw"],
}
AD = dict(Rb="Lb", Rw="Lw", Pb="Lb", Pw="Lw")


def prepared(w, steps=True):
    w = w.copy()
    c = (lambda v: position(w, v)) if steps else (lambda v: v)
    fm = lambda v: v.groupby(w.film).transform("mean")
    t = c(w["T"])
    w["Tb"] = fm(t)
    w["Tw"] = t - w.Tb
    q = position(w, (w["T"] - w["T"].mean()) ** 2)
    w["Qw"] = q - fm(q)
    for a_, b_ in (("rms", "R"), ("p2v", "P")):
        l = position(w, w[a_])
        w[b_ + "b"] = fm(l)
        w[b_ + "w"] = l - fm(l)
    return w


def uy(w, q, cols, steps=True, extra=None):
    y = position(w, w[q]) if steps else w[q]
    X = np.c_[np.ones(len(w)), w[cols].values] if extra is None else np.c_[extra, w[cols].values]
    f = pd.factorize(w.film)[0]
    r = Reml(y.values.astype(float), X, f, w.coupon.values)
    c, b = r.fit()
    i0 = X.shape[1] - len(cols)
    assert all(i0 + j in r.cols for j in range(len(cols)))
    return c, {k: b[r.cols.index(i0 + j)] for j, k in enumerate(cols)}


fs = z.film.unique()
t = T.ppf(0.975, len(fs) - 1)
complete = prepared(z)
alt = [prepared(z[z.film != f]) for f in fs]


def emit(o, e, J):
    h = t * jk(J)
    write(o, e)
    write(o + "_lo", e - h)
    write(o + "_hi", e + h)


for q in ("pce", "voc", "jsc", "ff"):
    store = {}
    for M, cols in MD.items():
        c, b = uy(complete, q, cols)
        R = [uy(w, q, cols) for w in alt]
        store[M] = (c, [r[0] for r in R])
        o = "R2.%s_%s.m%s." % (F, q, M)
        for i, n in enumerate(("film", "coup", "cell")):
            write(o + n, c[i])
            if M != "0":
                emit(o + "d_" + n, store["0"][0][i] - c[i], [p[i] - r[0][i] for p, r in zip(store["0"][1], R)])
                if store["0"][0][i] > 0:
                    write(o + "pct_" + n, 100 * (1 - c[i] / store["0"][0][i]))
        for k in cols:
            emit(o + "b_" + AD.get(k, k), b[k], [r[1][k] for r in R])
        if M != "0":
            emit(o + "diff", b["Tb"] - b["Tw"], [r[1]["Tb"] - r[1]["Tw"] for r in R])
        if M == "2":
            write(o + "T_opt", z["T"].mean() - b["Tw"] / (2 * b["Qw"]))
write(
    "R2.%s.T_posshare" % F,
    ((z["T"].groupby(z.pos).transform("mean") - z["T"].mean()) ** 2).sum() / ((z["T"] - z["T"].mean()) ** 2).sum(),
)
write("R2.%s.T_p5" % F, z["T"].quantile(0.05))
write("R2.%s.T_p95" % F, z["T"].quantile(0.95))
write("R2.%s.T_mean" % F, z["T"].mean())
if F == "F1":
    k = ["Tb", "Tw"]
    pre = lambda w: pd.get_dummies(w.film.str[:2]).values.astype(float)
    pd_ = lambda w: pd.get_dummies(w.pos).values.astype(float)
    raw = lambda w: prepared(w[["film", "coupon", "pos", "T", "rms", "p2v", "pce"]], False)
    for n, f in (
        ("i", lambda w: uy(w, "pce", k, extra=pre(w))),
        ("ii", lambda w: uy(raw(w), "pce", k, steps=False)),
        ("iii", lambda w: uy(raw(w), "pce", k, steps=False, extra=pd_(w))),
    ):
        e = f(complete)[1]
        R = [f(w)[1] for w in alt]
        for v in k:
            emit("R2.F1_pce.s%s.b_%s" % (n, v), e[v], [r[v] for r in R])
