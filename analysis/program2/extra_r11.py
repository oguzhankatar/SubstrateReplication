from extra_common import *

o = ExtraOut()
a = np.arange(1, 9)
col = (a - 1) // 2 + 1
rw = np.where(a % 2 == 1, 1, 2)
DIST = 16 * np.hypot(np.subtract.outer(col, col), np.subtract.outer(rw, rw))
up = np.triu(np.ones((8, 8), bool), 1)
KL = {
    k: up & (np.floor(DIST * 10 + 0.5) / 10 >= l) & (np.floor(DIST * 10 + 0.5) / 10 <= h)
    for k, l, h in (("near", 16.0, 22.6), ("mid", 32.0, 35.8), ("far", 48.0, 50.6))
}
assert sum(m.sum() for m in KL.values()) == 28 and {round(d, 1) for d in DIST[up]} == {
    16.0,
    22.6,
    32.0,
    35.8,
    48.0,
    50.6,
}


def mask(ps):
    m = np.zeros((8, 8), bool)
    m[tuple(np.array(ps).T - 1)] = True
    return m


M14, M34, MIN = mask([(1, 7), (1, 8), (2, 7), (2, 8)]), mask([(5, 7), (5, 8), (6, 7), (6, 8)]), mask([(1, 2), (7, 8)])


def nm(x):
    return x.mean() if len(x) else np.nan


def semi(c, films_day):
    y = center_pos(c.pos, c.y)
    out = {}
    n = dict.fromkeys((*KL, "matched"), 0)
    fi = c.film.to_numpy()
    cp = c.cpn.to_numpy()
    day = {}
    for f in np.unique(fi):
        i = np.flatnonzero(fi == f)
        Z = np.equal.outer(a, cp[i]).astype(float)
        k = Z.sum(1)
        H = 0.5 * np.subtract.outer(y[i], y[i]) ** 2
        with np.errstate(all="ignore"):
            P = (Z @ H @ Z.T) / np.outer(k, k)
        ok = np.isfinite(P)
        r = {"g_" + q: nm(P[m & ok]) for q, m in KL.items()}
        r["far_near"] = r["g_far"] - r["g_near"]
        r["matched"] = P[M14].mean() - P[MIN].mean() if (k[[0, 1, 6, 7]] > 0).all() else np.nan
        r["far_near_c4"] = nm(P[M14 & ok]) - nm(P[M34 & ok])
        out[f] = r
        day[f] = c.grp.iat[i[0]]
        for q, m in KL.items():
            n[q] += int((m & ok).sum())
        n["matched"] += int(np.isfinite(r["matched"]))
    t = pd.DataFrame(out).T
    g = t.groupby(pd.Series(day)).mean()
    w = pd.Series(films_day).reindex(g.index) - 1
    return {q: float((g[q] * w)[g[q].notna()].sum() / w[g[q].notna()].sum()) for q in t}, n


def pattern(c, y):
    d = c.assign(
        e=y - pd.Series(y).groupby(c.film.to_numpy()).transform("mean").to_numpy(), k=(c.cpn.to_numpy() - 1) // 2 + 1
    )
    N = len(d)
    g = d.groupby("pos").e
    P = g.ngroups
    q = (g.size() * g.mean() ** 2).sum() / (d.e**2).sum()
    r = {"posshare": 1 - (1 - q) * N / (N - P)}
    r["end"] = float((d[d.k == 4].groupby("film").e.mean() - d[d.k < 4].groupby("film").e.mean()).dropna().mean())
    cm = d.groupby(["k", "film"]).e.mean()
    for k in range(1, 5):
        r[f"m_c{k}"] = float(cm[k].mean())
    for p, v in g.mean().items():
        r[f"m_p{p}"] = float(v)
    return r


raw = pd.read_csv(os.path.join(DATA, "laboratory_A", "set1_labels.csv"))
TH = {(str(s), int(p)): t / 100 for s, p, t in zip(raw["sub"], raw.patch, raw.meanThickness)}
for st in ("A2", "A1"):
    for fl in ("F1", "F2"):
        c = used(f"{st}_{fl}_f")
        b = f"R11.{st}_{fl}."
        units = np.unique(c.unit)
        G = len(units)
        assert G == {"A2": 13, "A1": 38}[st] and c.cpn.between(1, 8).all() and (c.pos % 10).between(1, 4).all()
        fd = lambda x: x.groupby("grp").film.nunique().to_dict()
        sub = [c[c.unit != u].reset_index(drop=True) for u in units]
        full, n = semi(c, fd(c))
        reps = [semi(x, fd(x))[0] for x in sub]

        def put(name, v, r=None):
            assert np.isfinite(v), name
            o.add(b + name, v)
            if r is not None:
                assert len(r) == G and np.isfinite(r).all()
                lo, hi = tint(v, r)
                o.add(b + name + "_lo", lo)
                o.add(b + name + "_hi", hi)

        for q, v in full.items():
            put(q, v, [r[q] for r in reps])
        for q, v in n.items():
            o.add(b + "np_" + q, v)
        for pre in ("", "T_") if st == "A1" else ("",):
            val = (lambda x: np.array([TH[k] for k in zip(x.film, x.pos)])) if pre else (lambda x: x.y.to_numpy(float))
            F = pattern(c, val(c))
            R = [pattern(x, val(x))["end"] for x in sub]
            for q, v in F.items():
                put(pre + q, v, R if q == "end" else None)
o.write("R11")
