from common import *

rng = np.random.default_rng(404)
w0 = pd.read_pickle("data/wafer/thresholds.pkl")
w0.columns = ["x", "y", "g", "v"]
w0["die"] = w0.x.astype(str) + "_" + w0.y.astype(str)
sr = {g: i for i, g in enumerate(w0.g.iloc[:27])}
q = w0.g.map(sr)
w0["dev"] = ((w0.die != w0.die.shift()) | (q <= q.shift())).cumsum()


def solve_components(c, det, at=None):
    c = c if at is None else c[c.die != at]
    r = c.r.values
    if det:
        X = np.c_[np.ones(len(c)), c.x, c.y, c.x**2, c.y**2, c.x * c.y].astype(float)
        r = r - X @ np.linalg.lstsq(X, r, rcond=None)[0]
    v = Data(pd.DataFrame(dict(y=r, g=0, film=c.die.values, unit=c.die.values)), by_coupon=False)
    h = v.components()
    return r, h[0], h[2]


for on, sc, nd in (("si", None, 232), ("si12", "P", 232), ("si246", None, 246)):
    w = w0[w0.dev <= nd]
    w = w[w.g.str.match(r"^P\d+$")] if sc else w
    w = w.copy()
    w["r"] = 1000 * (w.v - w.groupby("g").v.transform("mean"))
    c = (
        w.groupby("dev")
        .agg(
            die=("die", "first"), x=("x", "first"), y=("y", "first"), r=("r", "mean"), gv=("r", "var"), J=("r", "size")
        )
        .reset_index()
    )
    for label_, det in (("raw", False), ("det", True)):
        o = "%s_%s." % (on, label_)
        r, vd, ve = solve_components(c, det)
        write(o + "v_die", vd)
        write(o + "v_dev", ve)
        ic = vd / (vd + ve)
        write(o + "icc", ic)
        if det:
            U = c.die.unique()
            J = [solve_components(c, True, u) for u in U]
            s = jk(np.arctanh([a[1] / (a[1] + a[2]) for a in J])) * T.ppf(0.975, len(U) - 1)
            write(o + "icc_lo", np.tanh(np.arctanh(ic) - s))
            write(o + "icc_hi", np.tanh(np.arctanh(ic) + s))
        write(o + "sd_gate", c.gv.mean() ** 0.5)
        write(o + "sd_dev3", max(0, ve - (c.gv / c.J).mean()) ** 0.5)
        write(o + "sd_die", max(0, vd) ** 0.5)
        k = pd.DataFrame(dict(die=c.die, r=r, x=c.x, y=c.y))
        m = k.groupby("die").agg(r=("r", "mean"), x=("x", "first"), y=("y", "first"))
        i, j = np.triu_indices(len(m), 1)
        f = abs(m.r.values[i] - m.r.values[j])
        u = np.hypot(m.x.values[i] - m.x.values[j], m.y.values[i] - m.y.values[j])
        for b, ma in enumerate((u < 1.5, (u >= 1.5) & (u < 3), (u >= 3) & (u <= 5), u > 5), 1):
            write(o + "gap_%d" % b, np.median(f[ma]))
            write(o + "gapn_%d" % b, ma.sum())
        if on != "si246":
            M = np.array([a.r.values for _, a in k.groupby("die")])
            fl = abs(M[i].mean(1) - M[j].mean(1)) / np.sqrt((M[i].var(1, ddof=1) + M[j].var(1, ddof=1)) / 4) > T.ppf(
                0.975, 6
            )
            write(o + "fa_1x4", fl.mean())
            write(o + "fa_1x4_se", jk([fl[(i != a) & (j != a)].mean() for a in range(len(M))]))
            Y = r[np.argpartition(rng.random((40000, len(r))), 8, axis=1)[:, :8]]
            Y = rng.permuted(Y, axis=1)
            p = (
                abs(Y[:, :4].mean(1) - Y[:, 4:].mean(1))
                / np.sqrt((Y[:, :4].var(1, ddof=1) + Y[:, 4:].var(1, ddof=1)) / 4)
                > T.ppf(0.975, 6)
            ).mean()
            write(o + "fa_1x4_sh", p, math.sqrt(p * (1 - p) / 40000))
