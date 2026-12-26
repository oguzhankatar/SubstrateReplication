from common2 import *
from numba import njit

NSH, NDR = 1000, 200000
o = Out()


@njit
def blocked(seed, ndraw, S, val, cptr, fptr, fixed, nf, tc):
    np.random.seed(seed)
    nb = S // 3
    df = 2 * S - nb - 1
    hp = hf = 0
    perm = np.arange(nf)
    v = np.empty(6)
    for _ in range(ndraw):
        eff = 0.0
        wss = 0.0
        for b in range(nb):
            for j in range(6):
                q = np.random.randint(j, nf)
                perm[j], perm[q] = perm[q], perm[j]
                f = perm[j]
                if fixed:
                    v[j] = val[f]
                else:
                    a, k = fptr[f], fptr[f + 1] - fptr[f]
                    idx = np.arange(k)
                    s = 0.0
                    for u in range(4):
                        w = np.random.randint(u, k)
                        idx[u], idx[w] = idx[w], idx[u]
                        c = a + idx[u]
                        s += val[np.random.randint(cptr[c], cptr[c + 1])]
                    v[j] = s / 4
            m = v.mean()
            wss += ((v - m) ** 2).sum()
            eff += (v[:3].mean() - v[3:].mean()) / nb
        rss = wss - S / 2 * eff**2
        se = np.sqrt(rss / df * 2 / S)
        hf += abs(eff) > tc * se
        hp += abs(eff + 1) > tc * se
    return hp, hf


for ir, r in enumerate(MAIN):
    A = r[0] == "A"
    c, _ = row_cells(r)
    e = estimate(c, A, A)
    rng = np.random.default_rng([2, ir])
    parts = [i for _, i in split(c.grp.to_numpy())]
    film, cpn = c.film.to_numpy(), c.cpn.to_numpy()
    hits = 0
    for _ in range(NSH):
        gs = []
        for i in parts:
            y, f, k = e.y[i], film[i], cpn[i]
            if not A:
                gs.append(group_g(rng.permutation(y), f, k, False))
                continue
            f2 = f.copy()
            for q in np.unique(k):
                j = np.flatnonzero(k == q)
                u, inv = np.unique(f[j], return_inverse=True)
                f2[j] = rng.permutation(u)[inv]
            gs.append(group_g(y, f2, k, True))
        z, _ = combine(gs)
        hits += z.sub >= e.sub
    p = hits / NSH
    o.add(f"{r}.p_shuffle", (1 + hits) / (1 + NSH), math.sqrt(p * (1 - p) / NSH))
    d = c[e.keep].assign(y=e.y[e.keep]).sort_values(["film", "cpn", "pos"], kind="stable").reset_index(drop=True)
    fm = d.groupby(["grp", "film"]).y.mean().reset_index()
    gm = fm.groupby("grp").y.transform("mean")
    k = fm.groupby("grp").film.transform("size")
    mu = dict(zip(fm.film, gm))
    sc = dict(zip(fm.film, np.sqrt(k / (k - 1))))
    d["y"] = (d.y - d.film.map(mu)) * d.film.map(sc)
    if A:
        d = d[d.groupby("film").cpn.transform("nunique") >= 4]
        S = S_need(Vpl(e, 4, 1))
        cs = d.groupby(["film", "cpn"]).size()
        cptr = np.r_[0, np.cumsum(cs.to_numpy())]
        fptr = np.r_[0, np.cumsum(cs.groupby(level=0).size().to_numpy())]
        val = d.y.to_numpy()
        nf = len(fptr) - 1
    else:
        S = S_need(max(e.sub, 0) + e.cell * (1 / d.groupby("film").size()).mean())
        val = d.groupby("film").y.mean().to_numpy()
        nf = len(val)
        cptr = fptr = np.zeros(1, dtype=np.int64)
    S2 = 3 * math.ceil(S / 3)
    tc = stats.t.ppf(0.975, 2 * S2 - S2 // 3 - 1)
    hp, hf = blocked(100 + ir, NDR, S2, val, cptr, fptr, not A, nf, tc)
    for n, h in (("chk_power", hp), ("chk_false", hf)):
        o.add(f"{r}.{n}", h / NDR, math.sqrt(h / NDR * (1 - h / NDR) / NDR))
    if len(sys.argv) > 1:
        V = Vpl(e, 4, 1) if A else max(e.sub, 0) + e.cell * (1 / d.groupby("film").size()).mean()
        vv = rng.normal(size=200000) * math.sqrt(V)
        t = blocked(9, NDR, S2, vv, cptr, fptr, True, len(vv), tc)
        print("CHECK", r, S2, t[0] / NDR, power(1.0, 2 * V / S2, df_block(S2)), t[1] / NDR, file=sys.stderr)
o.write("extras")
