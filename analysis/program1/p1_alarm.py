from common import *

rng = np.random.default_rng(202)


def tt(x, y, df):
    d = x.mean(1) - y.mean(1)
    n = x.shape[1]
    return abs(d) / np.sqrt((x.var(1, ddof=1) + y.var(1, ddof=1)) / n) > T.ppf(0.975, df), d


def draw_test(D, n, p):
    R, k, a, b = D.shape
    u = rng.random(D.shape)
    u[np.isnan(D)] = 9
    if p.endswith("c"):
        t = np.isfinite(D).sum(3) == 4
        w = rng.random((R, k, a))
        w[~t] = 9
        j = w.argmin(2)
        return np.take_along_axis(D, j[:, :, None, None], 2)[:, :, 0, :]
    if p.endswith("s"):
        h = np.take_along_axis(D, u.argmin(3)[..., None], 3)[..., 0]
        w = rng.random((R, k, a))
        w[np.isnan(h)] = 9
        j = np.argpartition(w, 4, axis=2)[:, :, :4] if a > 4 else w.argsort(2)[:, :, :4]
        return np.take_along_axis(h, j, 2)
    u = u.reshape(R, k, -1)
    j = (np.argpartition(u, n, axis=2) if n < u.shape[2] else u.argsort(2))[:, :, :n]
    return np.take_along_axis(D.reshape(R, k, -1), j, 2)


def valid(M, p, n):
    c = np.isfinite(M).sum((1, 2))
    if p.endswith("c"):
        return (np.isfinite(M).sum(2) == 4).any(1)
    if p.endswith("s"):
        return (np.isfinite(M).any(2)).sum(1) >= 4
    return c >= n


def matrix(z, y, by_coupon):
    o = {}
    for g, ix in z.groupby("g").indices.items():
        f, fu = pd.factorize(z.film.values[ix])
        M = np.full((len(fu), 8, 4) if by_coupon else (len(fu), 1, 8), np.nan)
        if by_coupon:
            M[f, z.coupon.values[ix] - 1, z.pos.values[ix] % 10 - 1] = y[ix]
        else:
            s = pd.Series(f).groupby(f).cumcount().values
            M[f, 0, s] = y[ix]
        o[g] = M
    return o


def run_sets(sets, seed):
    global rng
    rng = np.random.default_rng(seed)
    for label_, x, by_coupon in [
        q for q in (("A2", A2(), True), ("A1", A1(), True), ("B", B(), False)) if q[0] in sets
    ]:
        for F in ("F1", "F2"):
            z = two_or_more(sec(x, F)).reset_index(drop=True)
            v = Data(z, by_coupon)
            unit = z.drop_duplicates("g").set_index("g").unit
            for mode in ("pos", "raw") if by_coupon else ("pos",):
                Ms = matrix(z, v.centre() if mode == "pos" else z.y.values, by_coupon)
                for S, n, p in (
                    [
                        (1, 4, "1x4c"),
                        (1, 4, "1x4s"),
                        (1, 6, "1x6"),
                        (1, 16, "1x16"),
                        (2, 8, "2x8"),
                        (4, 4, "4x4"),
                        (3, 6, "3x6"),
                    ]
                    if by_coupon
                    else [(1, 4, "1x4"), (1, 6, "1x6"), (3, 6, "3x6")]
                ):
                    U = {g: M[valid(M, p, n)] for g, M in Ms.items()}
                    U = {g: M for g, M in U.items() if len(M) >= 2 * S}
                    if label_ != "A1" and unit.loc[list(U)].nunique() < 2:
                        if mode == "pos":
                            write("%s_%s_f.fa_%s_%s_ng" % (label_, F, mode, p), len(U))
                            write(
                                "%s_%s_f.fa_%s_%s_npair" % (label_, F, mode, p),
                                sum(len(M) == 2 * S for M in U.values()),
                            )
                        continue
                    R = 200000 if len(U) == 1 else 40000
                    bas = {k: [] for k in ("", "_sm", "_sh", "_known")}
                    w = []
                    drawn_rows = {}
                    for g, M in U.items():
                        k = len(M)
                        w.append(k - 1)
                        sc = {k_: [] for k_ in bas}
                        ixs = []
                        al = M[np.isfinite(M)]
                        sg = al.std(ddof=1)
                        for _ in range(math.ceil(R / 4000)):
                            r = 4000
                            ix = rng.random((r, k)).argsort(1)[:, : 2 * S]
                            X = draw_test(M[ix], n, p)
                            a, d = tt(X[:, :S].reshape(r, -1), X[:, S:].reshape(r, -1), 2 * S * n - 2)
                            sc[""].append(a)
                            ixs.append(ix)
                            if mode == "pos":
                                sc["_known"].append(abs(d) > 1.96 * sg * math.sqrt(2 / (S * n)))
                                if S > 1:
                                    m = X.mean(2)
                                    sc["_sm"].append(tt(m[:, :S], m[:, S:], 2 * S - 2)[0])
                                q = np.argpartition(rng.random((r, len(al))), min(2 * S * n, len(al) - 1), axis=1)[
                                    :, : 2 * S * n
                                ]
                                Y = al[rng.permuted(q, axis=1)]
                                sc["_sh"].append(tt(Y[:, : S * n], Y[:, S * n :], 2 * S * n - 2)[0])
                        for k_ in sc:
                            bas[k_].append(np.concatenate(sc[k_]) if sc[k_] else None)
                        drawn_rows[g] = np.concatenate(ixs)
                    w = np.array(w, float)
                    on = "%s_%s_f.fa_%s_%s" % (label_, F, mode, p)
                    for k_ in bas:
                        if bas[k_][0] is None:
                            continue
                        r = np.array([b.mean() for b in bas[k_]])
                        nR = np.array([len(b) for b in bas[k_]])
                        e = (w * r).sum() / w.sum()
                        mc = math.sqrt((w**2 * r * (1 - r) / nR).sum()) / w.sum()
                        if len(U) > 1 or label_ != "A1":
                            un = unit.loc[list(U)].values
                            j = [(w * r)[un != q].sum() / w[un != q].sum() for q in np.unique(un)]
                        else:
                            ix = list(drawn_rows.values())[0]
                            b = bas[k_][0]
                            j = [b[~(ix == i).any(1)].mean() for i in range(int(w[0]) + 1)] if k_ != "_sh" else [e, e]
                        write(on + k_, e, mc)
                        nb = len(bas[k_][0]) // 4000
                        par = []
                        for q_ in range(nb):
                            rb = np.array([b[q_ * 4000 : (q_ + 1) * 4000].mean() for b in bas[k_]])
                            if len(U) > 1 or label_ != "A1":
                                uq = unit.loc[list(U)].values
                                par.append(jk([(w * rb)[uq != q].sum() / w[uq != q].sum() for q in np.unique(uq)]))
                            elif k_ != "_sh":
                                ip = list(drawn_rows.values())[0][q_ * 4000 : (q_ + 1) * 4000]
                                bp = bas[k_][0][q_ * 4000 : (q_ + 1) * 4000]
                                par.append(jk([bp[~(ip == i).any(1)].mean() for i in range(int(w[0]) + 1)]))
                        if k_ != "_sh":
                            write(on + k_ + "_se", jk(j), np.std(par, ddof=1) / len(par) ** 0.5)
                    if mode == "pos":
                        write(on + "_ng", len(U))
                        write(on + "_npair", sum(len(M) == 2 * S for M in U.values()))


if __name__ == "__main__":
    run_sets(("A2", "A1", "B"), 202)
