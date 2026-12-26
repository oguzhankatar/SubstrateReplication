from common2 import *
import itertools

rng = np.random.default_rng(7)


def brute(y, film, cpn):
    f = np.unique(film)
    gc, gs, gb = [], [], []
    for a in f:
        i = np.flatnonzero(film == a)
        w, b = [], []
        for p, q in itertools.combinations(i, 2):
            (w if cpn[p] == cpn[q] else b).append((y[p] - y[q]) ** 2 / 2)
        if w:
            gc.append(np.mean(w))
        if b:
            gs.append(np.mean(b))
    for a, b in itertools.combinations(f, 2):
        gb.append(np.mean([(p - q) ** 2 / 2 for p in y[film == a] for q in y[film == b]]))
    return np.mean(gc), np.mean(gs), np.mean(gb)


def fake(row, comp, rng, normal=True):
    c, _ = row_cells(row)
    f = pd.factorize(c.film)[0]
    k = pd.factorize(c.film + "/" + c.cpn.astype(str))[0]
    g = pd.factorize(c.grp)[0]
    dr = (lambda n: rng.normal(size=n)) if normal else (lambda n: rng.exponential(size=n) - 1)
    y = (
        math.sqrt(comp[0]) * dr(f.max() + 1)[f]
        + math.sqrt(comp[1]) * dr(k.max() + 1)[k]
        + math.sqrt(comp[2]) * dr(len(c))
        + 2 * rng.normal(size=g.max() + 1)[g]
    )
    if row[0] == "A":
        y = y + rng.normal(size=100)[c.pos]
    return c.assign(y=y)


c = fake("A2_F2_f", (1, 1, 3), rng)
i = split(c.grp.to_numpy())[1][1]
j = i[c.film.to_numpy()[i] < np.unique(c.film.to_numpy()[i])[3]]
y, fi, cp = c.y.to_numpy()[j], c.film.to_numpy()[j], c.cpn.to_numpy()[j]
print("pair matrix - loop", np.array(group_g(y, fi, cp)[:3]) - np.array(brute(y, fi, cp)))
for row, comp in (("A2_F1_f", (1.5, 1.2, 3.0)), ("A1_F1_f", (0.6, 1.0, 2.9)), ("B_F1_f", (5.0, 0.0, 9.0))):
    A = row[0] == "A"
    K, m = PRIM["A" if A else "B"]
    n = 60 if A else 300
    r1, r2, cov, covi = [], [], [], []
    V0 = comp[0] + comp[1] / K + comp[2] / (K * m)
    icc0 = comp[0] / sum(comp)
    for z in range(n):
        c = fake(row, comp, rng, normal=z % 2 == 0)
        e = estimate(c, A, A)
        r1.append((e.sub, e.coup, e.cell))
        if z < 12:
            r2.append(
                reml(e.y[e.keep], c.grp.to_numpy()[e.keep], c.film.to_numpy()[e.keep], c.cpn.to_numpy()[e.keep], A)
            )
        if row != "A1_F1_f":
            reps = [
                estimate(c[(c.unit != u).to_numpy()].reset_index(drop=True), A, A) for u in np.unique(c.unit[e.keep])
            ]
            lo, hi = jack_ends(Vpl(e, K, m), [Vpl(q, K, m) for q in reps], "log")
            cov.append(lo <= V0 <= hi)
            lo, hi = jack_ends(e.icc, [q.icc for q in reps], "atanh")
            covi.append(lo <= icc0 <= hi)
    r1 = np.array(r1)
    print(
        row,
        "true",
        comp,
        "mean",
        r1.mean(0).round(3),
        "+-",
        (r1.std(0) / math.sqrt(n)).round(3),
        "reml mean(12)",
        np.mean(r2, 0).round(3),
        "coverage V, icc",
        np.mean(cov) if cov else "-",
        np.mean(covi) if covi else "-",
        flush=True,
    )
import statsmodels.formula.api as smf, warnings

warnings.filterwarnings("ignore")
c, _ = row_cells("B_F1_f")
e = estimate(c, False, False)
r = smf.mixedlm("y ~ C(grp)", c, groups=c.film).fit(reml=True, method=["powell", "nm"], xtol=1e-10, ftol=1e-12)
print(
    "statsmodels B",
    float(r.cov_re.iloc[0, 0]),
    r.scale,
    "own",
    reml(e.y, c.grp.to_numpy(), c.film.to_numpy(), c.cpn.to_numpy(), False),
)
c, _ = row_cells("A1_F1_f")
e = estimate(c, True, True)
d = pd.DataFrame(dict(y=e.y, film=c.film, cpn=c.cpn))
r = smf.mixedlm("y ~ 1", d, groups=d.film, re_formula="1", vc_formula={"k": "0 + C(cpn)"}).fit(
    reml=True, method=["powell", "nm"], xtol=1e-10, ftol=1e-12
)
print(
    "statsmodels A1",
    float(r.cov_re.iloc[0, 0]),
    r.vcomp,
    r.scale,
    "own",
    reml(e.y, c.grp.to_numpy(), c.film.to_numpy(), c.cpn.to_numpy(), True),
)
for b, s, cc in ((0, 0, 1), (1, 2, 3), (0, 4, 3), (5, 0.1, 9), (2, 5, 9.0)):
    r = []
    for _ in range(4):
        y = (
            math.sqrt(b) * rng.normal(size=(50000, 3, 1, 1))
            + math.sqrt(s) * rng.normal(size=(50000, 3, 4, 1))
            + math.sqrt(cc) * rng.normal(size=(50000, 3, 4, 5))
        )
        y = y.reshape(-1, 60)
        r.append(np.mean(abs(y.mean(1)) < stats.t.ppf(0.975, 59) * y.std(1, ddof=1) / 60**0.5))
    print(
        "goetz60",
        (b, s, cc),
        "formula",
        goetz60(b, s, cc),
        "simulated",
        np.mean(r),
        "+-",
        math.sqrt(np.mean(r) * (1 - np.mean(r)) / 200000),
    )
for row, n in (("B_F1_f", 400), ("A2_F1_f", 80)):
    q, _ = row_cells(row)
    f = pd.factorize(q.film)[0]
    g = pd.factorize(q.grp)[0]
    k = pd.factorize(q.film + q.cpn.astype(str))[0]
    v = []
    for z in range(n):
        q["y"] = (
            2**0.5 * rng.normal(size=g.max() + 1)[g]
            + 2 * rng.normal(size=f.max() + 1)[f]
            + rng.normal(size=k.max() + 1)[k]
            + 3 * rng.normal(size=len(q))
        )
        v.append(v_batch(row, q, estimate(q, row[0] == "A", row[0] == "A")))
    print("v_batch", row, "true 2, mean", np.mean(v), "+-", np.std(v) / math.sqrt(n))
