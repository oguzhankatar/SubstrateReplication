from extra_common import *

o = ExtraOut()
COL = dict(pce="pf", voc="voc", jsc="jsc", ff="ff")
raw = pd.read_csv(os.path.join(DATA, "laboratory_A", "set1_labels.csv"))
extra = pd.DataFrame(
    dict(
        film=raw["sub"].astype(str),
        pos=raw.patch.astype(int),
        T=raw.meanThickness / 100,
        Lr=np.log10(raw.rmsThickness),
        Lp=np.log10(raw.peak2valleyThickness),
    )
)
assert not extra.duplicated(["film", "pos"]).any()
MOD = {
    "0": [],
    "1": ["Tb", "Tw"],
    "2": ["Tb", "Tw", "Qw"],
    "3a": ["Tb", "Tw", "Lrb", "Lrw"],
    "3b": ["Tb", "Tw", "Lpb", "Lpw"],
}
NAME = dict(Tb="b_Tb", Tw="b_Tw", Qw="b_Qw", Lrb="b_Lb", Lrw="b_Lw", Lpb="b_Lb", Lpw="b_Lw")


def prep(c):
    P = (c.pos.to_numpy()[:, None] == np.unique(c.pos)).astype(float)
    F = (c.film.to_numpy()[:, None] == np.unique(c.film)).astype(float)
    step = lambda v: v - P @ ((P.T @ v) / P.sum(0))
    fm = lambda v: F @ ((F.T @ v) / F.sum(0))
    T = c["T"].to_numpy()
    d = {}
    for n, v in (("T", T), ("Lr", c.Lr.to_numpy()), ("Lp", c.Lp.to_numpy())):
        s = step(v)
        d[n + "b"] = fm(s)
        d[n + "w"] = s - fm(s)
    q = step((T - T.mean()) ** 2)
    d["Qw"] = q - fm(q)
    d["Tb_raw"] = fm(T)
    d["Tw_raw"] = T - fm(T)
    d["one"] = np.ones(len(T))
    d["P"] = P
    d["pre"] = (c.film.str[:2].to_numpy()[:, None] == np.unique(c.film.str[:2])).astype(float)
    d["step"] = step
    return d


def one(y, X, c, start=(), dense=False):
    R = Reml(y, np.column_stack(X), pd.factorize(c.film)[0], c.cpn.to_numpy()).fit(start)
    if dense:
        R.dense_check()
    return R


def models(c, dense=False, prev=None):
    d = prep(c)
    r = {}
    keep = {}
    for q, k in COL.items():
        y = d["step"](c[k].to_numpy(float) * (1000 if q == "voc" else 1))
        c0 = None
        for M, cols in MOD.items():
            R = one(y, [d["one"]] + [d[x] for x in cols], c, () if prev is None else (prev[q, M],), dense)
            keep[q, M] = R.r
            b = f"{q}.m{M}."
            v = np.array([R.sub, R.coup, R.cell])
            c0 = v if M == "0" else c0
            for n, x in zip(("film", "coup", "cell"), v):
                r[b + n] = x
            if M == "0":
                continue
            for i, x in enumerate(cols):
                r[b + NAME[x]] = R.beta[1 + i]
            r[b + "diff"] = R.beta[1] - R.beta[2]
            for n, x, z in zip(("film", "coup", "cell"), v, c0):
                r[b + "d_" + n] = z - x
                r[b + "pct_" + n] = 100 * (1 - x / z) if z > 0 else np.nan
    return r, keep, d


def sens(c, d, dense=False):
    r = {}
    y = c.pf.to_numpy(float)
    ys = d["step"](y)
    for n, yy, X, k in (
        ("si", ys, [d["pre"], d["Tb"], d["Tw"]], d["pre"].shape[1]),
        ("sii", y, [d["one"], d["Tb_raw"], d["Tw_raw"]], 1),
        ("siii", y, [d["one"], d["P"][:, 1:], d["Tb_raw"], d["Tw_raw"]], d["P"].shape[1]),
    ):
        R = one(yy, X, c, dense=dense)
        r[n + ".b_Tb"], r[n + ".b_Tw"] = R.beta[k], R.beta[k + 1]
    return r


for fl in ("F1", "F2"):
    c = used(f"A1_{fl}_f")
    n0 = len(c)
    c = c.merge(extra, on=["film", "pos"], how="left", validate="one_to_one")
    assert len(c) == n0 and np.isfinite(c[["T", "Lr", "Lp"]]).all().all()
    films = np.unique(c.film)
    assert len(films) == 38
    full, st, d = models(c, True)
    reps = []
    S = sens(c, d, True) if fl == "F1" else {}
    SR = []
    for f in films:
        u = c[c.film != f].reset_index(drop=True)
        r, _, du = models(u, prev=st)
        reps.append(r)
        if fl == "F1":
            SR.append(sens(u, du))
    for q in COL:
        for M in MOD:
            b = f"{q}.m{M}."
            for n in [k[len(b) :] for k in full if k.startswith(b)]:
                if n.startswith("pct_") and not np.isfinite(full[b + n]):
                    print("not calculated, component of model 0 is zero:", fl, b + n)
                    continue
                i = f"R2.{fl}_{b}{n}"
                o.add(i, full[b + n])
                if n.startswith(("b_", "d_")) or n == "diff":
                    lo, hi = tint(full[b + n], [r[b + n] for r in reps], 37)
                    o.add(i + "_lo", lo)
                    o.add(i + "_hi", hi)
        b = f"{q}.m2."
        lo, hi = tint(full[b + "b_Qw"], [r[b + "b_Qw"] for r in reps], 37)
        T = c["T"]
        Topt = T.mean() - full[b + "b_Tw"] / (2 * full[b + "b_Qw"])
        q5, q95 = np.quantile(T, [0.05, 0.95])
        ok = hi < 0 and q5 <= Topt <= q95
        print(
            f"optimum {fl} {q}: b_Qw interval {lo:.4g} {hi:.4g}, vertex {Topt:.4g}, range {q5:.4g} {q95:.4g} ->",
            "reported" if ok else "no optimum was resolved",
        )
        if ok:
            o.add(f"R2.{fl}_{q}.m2.T_opt", Topt)
    if fl == "F1":
        T = c["T"].to_numpy()
        o.add(
            "R2.F1.T_posshare",
            sum((c.pos == p).sum() * (T[c.pos == p].mean() - T.mean()) ** 2 for p in np.unique(c.pos))
            / ((T - T.mean()) ** 2).sum(),
        )
        for k in S:
            lo, hi = tint(S[k], [r[k] for r in SR], 37)
            o.add("R2.F1_pce." + k, S[k])
            o.add(f"R2.F1_pce.{k}_lo", lo)
            o.add(f"R2.F1_pce.{k}_hi", hi)
o.write("R2")
