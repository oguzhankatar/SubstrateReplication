from common2 import *

o = Out()
rows = [f"{s}_{f}_{d}" for s in ("A2", "A2i", "A1", "B") for f in ("F1", "F2") for d in "fbm"]
rows += ["A2_F0_f", "A1_F0_f", "B_F0_f", "A2_G8_f", "A1_G8_f"]
for f in ("F1", "F2"):
    rows += [
        f"{s}_{f}_f_{v}"
        for s, vs in (
            ("A2", ["eqw", "nopos"]),
            ("A1", ["nopos", "pref"]),
            ("B", ["eqw", "merged", "no30", "rec6", "val5", "val6", "val7"]),
        )
        for v in vs
    ]
    rows += [f"B_{f}_f_same", f"B_{f}_b_same"]


def three(i, fn, V):
    for suf, v in zip(("", "_lo", "_hi"), V):
        o.add(i + suf, fn(v))


for r in rows:
    VB = r in ("A2_F1_f", "A2_F2_f", "B_F1_f", "B_F2_f")
    e = analyse(r, vb=VB)
    A = e.coupon
    reps = e.reps
    for k, v in (
        ("n_cells", e.nce),
        ("n_sub", e.nsub),
        ("n_groups", e.ngr),
        ("v_sub", e.sub),
        ("v_coup", e.coup),
        ("v_cell", e.cell),
        ("icc", e.icc),
        ("icc_coupon", e.iccc),
        ("G", len(e.units)),
    ):
        o.add(f"{r}.{k}", v)
    lo, hi = jack_ends(e.icc, [q.icc for q in reps], "atanh")
    o.add(f"{r}.icc_lo", lo)
    o.add(f"{r}.icc_hi", hi)
    if VB:
        lo, hi = jack_plain(e.vb, [q.vb for q in reps])
        old = v_batch_old(r)
        o.add(f"{r}.v_batch", e.vb)
        o.add(f"{r}.v_batch_lo", lo)
        o.add(f"{r}.v_batch_hi", hi)
        o.add(f"{r}.v_batch_old", old)
        if not A:
            full = goetz60(e.vb, e.sub, e.cell)
            lo, hi = jack_ends(full, [goetz60(q.vb, q.sub, q.cell) for q in reps], "logit")
            o.add(f"{r}.goetz60", full)
            o.add(f"{r}.goetz60_lo", lo)
            o.add(f"{r}.goetz60_hi", hi)
            o.add(f"{r}.goetz60_old", goetz60(old, e.sub, e.cell))
    pl = PLACE["A" if A else "B"]
    for K, m in pl:
        V = Vpl(e, K, m)
        V3 = (V, *jack_ends(V, [Vpl(q, K, m) for q in reps], "log"))
        p = f"{K}x{m}"
        three(f"{r}.S_{p}", S_need, V3)
        if r not in MAIN:
            continue
        three(f"{r}.S05_{p}", lambda v: S_need(v, 0.5), V3)
        three(f"{r}.S2_{p}", lambda v: S_need(v, 2.0), V3)
        for n in (3, 5, 10, 20):
            three(f"{r}.gain{n}_{p}", lambda v: gain_at(v, n), V3)
        N = N_need(max(e.sub, 0) + max(e.coup, 0) + max(e.cell, 0))
        Si = max(2, math.ceil(N / (K * m)))
        o.add(f"{r}.Nind_{p}", N)
        o.add(f"{r}.Sind_{p}", Si)
        o.add(f"{r}.pow_{p}", power(1.0, 2 * V / Si, df_block(Si)))
    if r in MAIN:
        V = Vpl(e, *PRIM["A" if A else "B"])
        for b in (1, 2, 6):
            o.add(f"{r}.S_b{b}", S_need(V, 1.0, b))
        for t, v in (("0", 0.0), ("025", 0.25), ("05", 0.5)):
            o.add(f"{r}.S_tau{t}", S_tau(V, v))
        if not A:
            o.add(f"{r}.S_remain", S_need(max(e.sub, 0) + e.cell * (1 / e.c[e.keep].groupby("film").size()).mean()))
        ck = e.c[e.keep]
        s, cp, ce = reml(e.y[e.keep], ck.grp.to_numpy(), ck.film.to_numpy(), ck.cpn.to_numpy(), A)
        K, m = PRIM["A" if A else "B"]
        o.add(f"{r}.reml_sub", s)
        o.add(f"{r}.reml_coup", cp)
        o.add(f"{r}.reml_cell", ce)
        o.add(f"{r}.reml_S", S_need(s + cp / K + ce / (K * m)))
for s in ("A2", "A1", "B"):
    for q in ("voc", "jsc", "ff"):
        e = analyse(f"{s}_F1_f", q)
        lo, hi = jack_ends(e.icc, [z.icc for z in e.reps], "atanh")
        o.add(f"{s}_F1_{q}.icc", e.icc)
        o.add(f"{s}_F1_{q}.icc_lo", lo)
        o.add(f"{s}_F1_{q}.icc_hi", hi)
for s in ("A2", "A2i", "A1", "B"):
    d = base(s)
    el = d.pf.between(0, 30)
    for f in ("F1", "F2"):
        o.add(f"cnt.{s}_{f}.eligible", int(el.sum()))
        o.add(f"cnt.{s}_{f}.removed", int((el & ~valid(d, f, "f")).sum()))
    o.add(f"cnt.{s}.outside", int((~el).sum()))
o.write("design")
