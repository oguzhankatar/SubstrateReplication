from extra_common import *

D0 = dict(voc=20.0, jsc=1.0, ff=2.0, pce=1.0)
for s in ("A2", "A1", "B"):
    by_coupon = s[0] == "A"
    K, m = PRI(s)
    for F in ("F1", "F2"):
        z = data_row(s, F)
        z["pce"] = z.y
        z["voc"] = 1000 * z.voc.astype(float)
        z["jsc"] = z.jsc.astype(float).abs()
        z["ff"] = z.ff.astype(float)
        ok, un = contributing(z, by_coupon)
        z = z.reset_index(drop=True)
        G = len(un)
        t = T.ppf(0.975, G - 1)
        on = "R1.%s_%s" % (s, F)
        alt = [(z.unit != u).values for u in un]

        def all_values(w):
            v = Data(w, by_coupon)
            r = {q: v.components(w[q].values.astype(float)) for q in D0}
            g = w.groupby("g")
            o = dict(r)
            for q in ("voc", "jsc", "ff"):
                x = w[q] * g.pce.transform("mean") / g[q].transform("mean")
                c = lambda y: v.components(np.asarray(y, float))[0]
                o["s_" + q] = (c(w.pce + x) - c(w.pce) - c(x)) / 2 / r["pce"][0]
            o["s_rest"] = 1 - o["s_voc"] - o["s_jsc"] - o["s_ff"]
            return o

        e = all_values(z)
        J = [all_values(z[a]) for a in alt]
        mp = z.pce[ok].mean()
        ic = lambda r: r[0] / r.sum()
        for q in ("voc", "jsc", "ff", "pce"):
            r = e[q]
            mu = z[q][ok].mean()
            V = V_(r, K, m)
            h = t * jk([math.log(V_(j[q], K, m)) for j in J])
            hi = t * jk([math.atanh(ic(j[q])) for j in J])
            o = "%s_%s." % (on, q)
            for a, b in (
                ("mean", mu),
                ("cv", 100 * V**0.5 / mu),
                ("v_sub", r[0]),
                ("v_coup", r[1]),
                ("v_cell", r[2]),
                ("icc", ic(r)),
                ("icc_lo", math.tanh(math.atanh(ic(r)) - hi)),
                ("icc_hi", math.tanh(math.atanh(ic(r)) + hi)),
                ("icc_coupon", (r[0] + r[1]) / r.sum()),
                ("Da_rel", 100 * D0[q] / mu),
                ("Da_pce", D0[q] * mp / mu),
                ("Db", mu / mp),
            ):
                write(o + a, b)
            for a, D in (("Sa", D0[q]), ("Sb", mu / mp)):
                for b, w in (("", V), ("_lo", V * math.exp(-h)), ("_hi", V * math.exp(h))):
                    write(o + a + b, S_(w, D))
        for a, b in (("voc", "pce"), ("jsc", "pce"), ("ff", "pce"), ("jsc", "voc"), ("jsc", "ff")):
            d = ic(e[a]) - ic(e[b])
            h = t * jk([ic(j[a]) - ic(j[b]) for j in J])
            write("%s.dicc_%s_%s" % (on, a, b), d)
            write("%s.dicc_%s_%s_lo" % (on, a, b), d - h)
            write("%s.dicc_%s_%s_hi" % (on, a, b), d + h)
        position_ = min([e["pce"][0]] + [j["pce"][0] for j in J]) > 0
        for q in ("voc", "jsc", "ff", "rest"):
            h = t * jk([j["s_" + q] for j in J])
            d = e["s_" + q]
            write("%s.share_%s" % (on, q), d)
            if position_:
                write("%s.share_%s_lo" % (on, q), d - h)
                write("%s.share_%s_hi" % (on, q), d + h)
