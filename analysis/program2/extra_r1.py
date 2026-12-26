from extra_common import *

o = ExtraOut()
arc = archive()
COL = dict(voc="voc", jsc="jsc", ff="ff", pce="pf")
Da = dict(voc=20.0, jsc=1.0, ff=2.0, pce=1.0)
notes = []
for st in ("A2", "A1", "B"):
    for fl in ("F1", "F2"):
        r = f"{st}_{fl}_f"
        c = used(r)
        L = Lay(c, st)
        c = L.c
        K, m = L.K, L.m
        R = {}
        X = {}
        for q, k in COL.items():
            X[q] = c[k].to_numpy(float) * (1000 if q == "voc" else 1)
            assert np.isfinite(X[q]).all()
            R[q] = L.g(X[q])
        for q in ("pce", "voc"):
            e = estimate(c.assign(y=X[q]), L.A, L.A)
            s, k_, w, gb = comps(R[q])
            assert all(close(a, b) for a, b in zip((s[0], k_[0], w[0]), (e.sub, e.coup, e.cell)))
        mean = {q: X[q].mean() for q in X}
        G = len(R["pce"]) - 1
        ic = {}
        for q in COL:
            b = f"R1.{st}_{fl}_{q}"
            s, k_, w, gb = comps(R[q])
            V = V_of(s, k_, w, K, m)
            ic[q] = s / gb
            o.add(b + ".mean", mean[q])
            o.add(b + ".cv", 100 * math.sqrt(V[0]) / mean[q])
            o.add(b + ".v_sub", s[0])
            o.add(b + ".v_coup", k_[0] if L.A else 0.0)
            o.add(b + ".v_cell", w[0])
            lo, hi = jack_ends(ic[q][0], ic[q][1:], "atanh")
            o.add(b + ".icc", ic[q][0])
            o.add(b + ".icc_lo", lo)
            o.add(b + ".icc_hi", hi)
            o.add(b + ".icc_coupon", (s[0] + k_[0]) / gb[0])
            Vl, Vh = jack_ends(V[0], V[1:], "log")
            for t, D in (("a", Da[q]), ("b", mean[q] / mean["pce"])):
                S = [S_need(v, D) for v in (V[0], Vl, Vh)]
                o.add(f"{b}.S{t}", S[0])
                o.add(f"{b}.S{t}_lo", S[1])
                o.add(f"{b}.S{t}_hi", S[2])
                if t == "a":
                    o.add(b + ".Da_rel", 100 * D / mean[q])
                    o.add(b + ".Da_pce", D * mean["pce"] / mean[q])
                else:
                    o.add(b + ".Db", D)
                if q == "pce":
                    p = f"{r}.S_{K}x{m}"
                    assert S == [arc[p], arc[p + "_lo"], arc[p + "_hi"]], (r, S)
            a = f"{r}.icc" if q == "pce" else f"{st}_{fl}_{q}.icc"
            if a in arc:
                for z, v in zip(("", "_lo", "_hi"), (ic[q][0], lo, hi)):
                    assert close(v, arc[a + z], 1e-8), (a + z, v, arc[a + z])
                notes.append(a)
        for a, b in (("voc", "pce"), ("jsc", "pce"), ("ff", "pce"), ("jsc", "voc"), ("jsc", "ff")):
            d = ic[a] - ic[b]
            lo, hi = tint(d[0], d[1:])
            z = f"R1.{st}_{fl}.dicc_{a}_{b}"
            o.add(z, d[0])
            o.add(z + "_lo", lo)
            o.add(z + "_hi", hi)
        grp = c.grp.to_numpy()
        unit = c.unit.to_numpy()
        share = []
        for u in [None, *L.units]:
            ok = np.ones(len(c), bool) if u is None else unit != u
            gf = c.assign(p=X["pce"], **{f"x_{q}": X[q] for q in ("voc", "jsc", "ff")})[ok].groupby("grp")
            P = X["pce"]
            y = lambda v: comps(
                np.array(
                    kernel(
                        v,
                        L.pos,
                        L.npos,
                        L.cpn,
                        L.fptr,
                        L.fgrp,
                        L.funit,
                        L.forig,
                        L.ng,
                        L.nu,
                        ok,
                        L.A,
                        L.A,
                        -1,
                        np.zeros(L.nu, bool),
                    )[:3]
                )
            )[0]
            sp = y(P)
            z = []
            for q in ("voc", "jsc", "ff"):
                f = c.grp.map(gf.p.mean() / gf[f"x_{q}"].mean()).fillna(0.0).to_numpy()
                Xs = X[q] * f
                z.append((y(P + Xs) - sp - y(Xs)) / 2 / sp)
            share.append([*z, 1 - sum(z), sp])
        share = np.array(share)
        good = (share[:, 4] > 0).all()
        assert close(share[0, 4], comps(R["pce"])[0][0])
        for i, q in enumerate(("voc", "jsc", "ff", "rest")):
            z = f"R1.{st}_{fl}.share_{q}"
            o.add(z, share[0, i])
            if good:
                lo, hi = tint(share[0, i], share[1:, i])
                o.add(z + "_lo", lo)
                o.add(z + "_hi", hi)
            else:
                notes.append(f"{z}: sub(PCE) not positive in a deletion, no interval")
        assert G == int(arc[r + ".G"])
print("equal to the archive:", "; ".join(notes))
o.write("R1")
