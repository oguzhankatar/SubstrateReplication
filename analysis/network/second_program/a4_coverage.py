import sys
from common import *
import itertools

KS = [4, 8, 16, 32]


class Pool:
    def __init__(s, V, film, day_values):
        o = np.argsort(film, kind="stable")
        s.V = np.asarray(V, "f4")[o]
        u, b, c = np.unique(film[o], return_index=True, return_counts=True)
        s.b, s.c = b, c
        s.g = day_values[o][b]
        s.FM = np.add.reduceat(np.asarray(V, float)[o], b, 0) / c[:, None]

    def cell(s, F, nt, rg):
        B, k = F.shape
        mx = s.c.max()
        u = rg.random((B, k, mx), dtype="f4")
        u[np.arange(mx)[None, None] >= s.c[F][:, :, None]] = 9
        o = np.argsort(u, -1)
        return np.concatenate([s.b[F[:, j]][:, None] + o[:, j, : nt[j]] for j in range(k)], 1)


def measured(h, ix, nt, ger):
    X = h.V[ix].astype("f4")
    n = ix.shape[1]
    o = X.mean(1, dtype="f8")
    v = np.maximum((np.square(X - o[:, None].astype("f4"))).sum(1, dtype="f8"), 0) / (n - 1)
    wc = tq(n - 1) * np.sqrt(v / n)
    hc = np.abs(o - ger) <= wc
    if max(nt) == 1:
        return hc, wc, hc, wc
    bs = np.r_[0, np.cumsum(nt)[:-1]]
    M = np.add.reduceat(X, bs, axis=1) / np.array(nt)[None, :, None]
    k = len(nt)
    fo = M.mean(1)
    wf = tq(k - 1) * M.std(1, ddof=1) / np.sqrt(k)
    return hc, wc, np.abs(fo - ger) <= wf, wf


def run_draws(h, sema, B, rg, part=1000):
    nf = len(h.c)
    ger = h.FM.mean(0)
    top = [0, 0, 0, 0, 0]
    N = 0
    if sema == "iii":
        gl = [g for g in np.unique(h.g) if (h.g == g).sum() >= 4]
        dis = {g: h.FM[h.g != g].mean(0) for g in gl}
    while N < B:
        b = min(part, B - N)
        if sema == "i":
            F = rg.integers(0, nf, (b, 100))
            ix = h.b[F] + (rg.random((b, 100)) * h.c[F]).astype(int)
            nt = [1] * 100
            G = ger
        elif sema == "iii":
            gg = [gl[(N + j) % len(gl)] for j in range(b)]
            F = np.stack([rg.choice(np.where(h.g == g)[0], 4, replace=False) for g in gg])
            nt = [25] * 4
            ix = h.cell(F, nt, rg)
            G = np.stack([dis[g] for g in gg])
        else:
            k = sema
            F = rg.integers(0, nf, (b, k))
            nt = [100 // k + (j < 100 % k) for j in range(k)]
            ix = h.cell(F, nt, rg)
            G = ger
        a = measured(h, ix, nt, G)
        a = (*a, a[3] / a[1])
        for j in range(5):
            top[j] = top[j] + a[j].sum(0)
        N += b
    return np.array(top) / N


def fraction(h):
    N = h.c.sum()
    a = len(h.c)
    g = (h.FM * h.c[:, None]).sum(0) / N
    sb = (h.c[:, None] * (h.FM - g) ** 2).sum(0) / (a - 1)
    ti = (h.V.astype(float) ** 2).sum(0) - (h.c[:, None] * h.FM**2).sum(0)
    sw = ti / (N - a)
    n0 = (N - (h.c**2).sum() / N) / (a - 1)
    s = (sb - sw) / n0
    return s / (s + sw)


def number_labels(z):
    CP = list(itertools.combinations(range(4), 2))
    WP = list(itertools.combinations(range(1, 6), 2))
    L = []

    def extra(label_, ne, ch, wi):
        if ch is not None:
            L.extend((label_, ne, "channels", f"{CHANNELS[a]}-{CHANNELS[b]}", ch[:, a] - ch[:, b]) for a, b in CP)
        if wi is not None:
            L.extend((label_, ne, "windows", f"{a+1}-{b+1}", wi[:, a] - wi[:, b]) for a, b in WP)

    for ne in ["trained", "random", "shuffled"]:
        for label_ in ["eg", "occ"]:
            V = np.abs(z[f"{label_}_{ne}"].astype(float))
            extra(label_, ne, V.sum(2), V.sum(1) / SECONDS)
        extra("hrc", ne, None, np.abs(z["hrc_" + ne].astype(float)) / SECONDS)
        p = z["pred_" + ne].astype(float)
        L.append(("prediction", ne, "value", "mean", p.reshape(len(p), -1).mean(1)))
    V = np.abs(z["input"].astype(float))
    extra("input", "time integral", (V * SECONDS).sum(2), V.sum(1))
    extra("input", "plain sum of windows", V.sum(2), None)
    return L


if __name__ == "__main__":
    K = sys.argv[1]
    m = meta()
    if K == "sim":
        rg = np.random.default_rng(int(sys.argv[2]))
        npop = int(sys.argv[3])
        a = m[m.main]
        a = a[a.groupby("film").film.transform("size") >= 25]
        f = a.film.values
        g = a.date.values
        fi = pd.factorize(f)[0]
        P = np.r_[0, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
        o = {s: 0 for s in ["i", *KS, "iii"]}
        for q in range(npop):
            V = (
                np.sqrt(P) * rg.standard_normal(fi.max() + 1)[fi][:, None]
                + np.sqrt(1 - P) * rg.standard_normal(len(f))[:, None]
            )
            h = Pool(V, f, g)
            for s in o:
                o[s] = o[s] + run_draws(h, s, 33, rg) / npop
        pd.concat(
            [
                pd.DataFrame(dict(draw=str(s), share=P, cover_cells=v[0], cover_films=v[2], ratio=v[3] / v[1]))
                for s, v in o.items()
            ]
        ).to_csv(T + f"sim_{sys.argv[2]}.csv", index=False)
        sys.exit()
    tag = sys.argv[2].replace("none", "")
    B, BJ = int(sys.argv[4]), int(sys.argv[5])
    for r in map(int, sys.argv[3].split(",")):
        z = np.load(f"{K}/attributions_{r}{tag}.npz")
        q = m.loc[z["row"]]
        f = q.film.values
        g = q.date.values
        i = pd.Series(f).groupby(f).transform("size").values >= 25
        L = number_labels(z)
        V = np.stack([l[4] for l in L], 1)
        V = V / V.std(0)
        rg = np.random.default_rng([20261226, r])
        h = Pool(V[i], f[i], g[i])
        out = []
        ps = fraction(h)
        print(
            r,
            "films",
            len(h.c),
            "days",
            len(np.unique(h.g)),
            "days with 4 films",
            sum((h.g == d).sum() >= 4 for d in np.unique(h.g)),
            V.shape,
            flush=True,
        )

        def append_rows(v, s, removed, p):
            out.append(
                pd.DataFrame(
                    dict(
                        refit=r,
                        deleted=removed,
                        draw=str(s),
                        source=[l[0] for l in L],
                        network=[l[1] for l in L],
                        group=[l[2] for l in L],
                        pair=[l[3] for l in L],
                        cover_cells=v[0],
                        width_cells=v[1],
                        cover_films=v[2],
                        width_films=v[3],
                        mean_ratio=v[4],
                        share=p,
                    )
                )
            )

        for s in ["i", *KS, "iii"]:
            append_rows(run_draws(h, s, B, rg), s, 0, ps)
        for d in np.unique(h.g):
            j = i & (g != d)
            hj = Pool(V[j], f[j], g[j])
            pj = fraction(hj)
            for s in ["i", *KS, "iii"]:
                append_rows(run_draws(hj, s, BJ, rg), s, d, pj)
        pd.concat(out).to_csv(T + f"coverage_{r}{tag}.csv.gz", index=False)
        print("done", r, flush=True)
