from common import *

D = {"A2": A2(), "A2i": A2(True), "A1": A1(), "B": B()}
BB = B(True)


def deletions(z, kw):
    v = grouped(z, **kw)
    h = v.components()
    g, K, ok, n = v.g3(v.centre(v.y))
    U = pd.unique(v.uf[ok[v.gf]])
    return v, h, ok, n, np.array([grouped(z[z.unit != u], **kw).components() for u in U])


def data_row(label_, z, by_coupon, complete=True, **kw):
    kw = dict(by_coupon=by_coupon, **kw)
    v, h, ok, n, J = deletions(z, kw)
    kf = ok[v.gf]
    G = len(J)
    tq = T.ppf(0.975, G - 1)
    tp = h.sum()
    ic = h[0] / tp
    se = jk(np.arctanh(J[:, 0] / J.sum(1)))
    if not complete:
        for a, b in (
            ("icc", ic),
            ("icc_lo", np.tanh(np.arctanh(ic) - tq * se)),
            ("icc_hi", np.tanh(np.arctanh(ic) + tq * se)),
        ):
            write(label_ + "." + a, b)
        return
    for a, b in (
        ("n_cells", n[kf].sum()),
        ("n_sub", kf.sum()),
        ("n_groups", ok.sum()),
        ("v_sub", h[0]),
        ("v_coup", h[1]),
        ("v_cell", h[2]),
        ("icc", ic),
        ("icc_coupon", (h[0] + h[1]) / tp),
        ("G", G),
        ("icc_lo", np.tanh(np.arctanh(ic) - tq * se)),
        ("icc_hi", np.tanh(np.arctanh(ic) + tq * se)),
    ):
        write(label_ + "." + a, b)
    main = label_ in ("A2_F1_f", "A2_F2_f", "A2i_F1_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f")
    for K, m in PLACEMENTS["A" if by_coupon else "B"]:
        p = "%dx%d" % (K, m)
        V = V_(h, K, m)
        s = jk(np.log([V_(c, K, m) for c in J]))
        u = [V, V * math.exp(-tq * s), V * math.exp(tq * s)]
        for e, q in zip(("", "_lo", "_hi"), u):
            write(label_ + ".S_" + p + e, S_(q))
            if main:
                write(label_ + ".S05_" + p + e, S_(q, 0.5))
                write(label_ + ".S2_" + p + e, S_(q, 2.0))
                for S in (3, 5, 10, 20):
                    write("%s.gain%d_%s%s" % (label_, S, p, e), gain(q, S))
        if main:
            t = sum(np.maximum(h, 0))
            N = search(lambda N: power(2 * t / N, 2 * N - 2, 1.0) >= 0.8, 2)
            Si = max(2, math.ceil(N / (K * m)))
            write(label_ + ".Nind_" + p, N)
            write(label_ + ".Sind_" + p, Si)
            write(label_ + ".pow_" + p, power(2 * V / Si, dfb(Si), 1.0))


for s, x in D.items():
    for F in ("F1", "F2"):
        for y in "fbm":
            data_row("%s_%s_%s" % (s, F, y), sec(x, F, y), s != "B")
for s in ("A2", "A1", "B"):
    data_row(s + "_F0_f", sec(D[s], "F0"), s != "B")
for s in ("A2", "A1"):
    data_row(s + "_G8_f", sec(D[s], "F0", gt=8), True)
b = D["B"]
for F in ("F1", "F2"):
    data_row("A2_%s_f_eqw" % F, sec(D["A2"], F), True, equal_weights=True)
    data_row("B_%s_f_eqw" % F, sec(b, F), False, equal_weights=True)
    for s in ("A2", "A1"):
        data_row("%s_%s_f_nopos" % (s, F), sec(D[s], F), True, position=False)
    z = sec(D["A1"], F)
    z["g"] = z.film.str[:2]
    data_row("A1_%s_f_pref" % F, z, True)
    data_row("B_%s_f_merged" % F, sec(BB, F), False)
    z = sec(b, F)
    data_row("B_%s_f_no30" % F, z[~z.label_.str.contains("3,0", regex=False)], False)
    data_row("B_%s_f_rec6" % F, z[z.records >= 6], False)
    n = z.groupby("film").y.transform("size")
    for k in (5, 6, 7):
        data_row("B_%s_f_val%d" % (F, k), z[n >= k], False)
    o = b[b.index.isin(sec(b, F, "f").index) & b.index.isin(sec(b, F, "b").index)]
    for y in "fb":
        data_row("B_%s_%s_same" % (F, y), sec(o, F, y), False)
for s in ("A2", "A1", "B"):
    for q in ("voc", "jsc", "ff"):
        z = sec(D[s], "F1")
        z["y"] = z[q]
        z = z[z.y.notna()]
        data_row("%s_F1_%s" % (s, q), z, s != "B", complete=False)
for s, x in D.items():
    e = x.pf.between(0, 30)
    write("cnt.%s.outside" % s, (~e).sum())
    for F in FF:
        write("cnt.%s_%s.eligible" % (s, F), e.sum())
        write("cnt.%s_%s.removed" % (s, F), (e & ~x.ff.between(*FF[F])).sum())
