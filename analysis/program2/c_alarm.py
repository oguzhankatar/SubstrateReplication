from common2 import *
from numba import njit

PL = {
    "A": [
        ("1x4c", 1, 4, 1),
        ("1x4s", 1, 4, 2),
        ("1x6", 1, 6, 0),
        ("1x16", 1, 16, 0),
        ("2x8", 2, 8, 0),
        ("4x4", 4, 4, 0),
        ("3x6", 3, 6, 0),
    ],
    "B": [("1x4", 1, 4, 0), ("1x6", 1, 6, 0), ("3x6", 3, 6, 0)],
}


@njit
def pick(idx, k):
    for u in range(k):
        w = np.random.randint(u, len(idx))
        t = idx[u]
        idx[u] = idx[w]
        idx[w] = t


@njit
def tabs(a, b):
    n = len(a)
    d = a.mean() - b.mean()
    s = (((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / (2 * n - 2)
    return abs(d) / np.sqrt(s * 2 / n) if s > 0 else (np.inf if d != 0 else 0.0)


@njit
def sim(seed, nd, yp, yr, fptr, cptr, S, n, mode, tc, tm, s0):
    np.random.seed(seed)
    nf = len(fptr) - 1
    N = len(yp)
    hit = np.zeros(5, np.int64)
    inc = np.zeros((nf, 3), np.int64)
    fl = np.arange(nf)
    al = np.arange(N)
    sel = np.empty(2 * S * n, np.int64)
    T = S * n
    for _ in range(nd):
        pick(fl, 2 * S)
        for j in range(2 * S):
            f = fl[j]
            c0, c1 = fptr[f], fptr[f + 1]
            if mode == 0:
                ix = np.arange(cptr[c0], cptr[c1])
                pick(ix, n)
                sel[j * n : (j + 1) * n] = ix[:n]
            elif mode == 1:
                full = np.array([c for c in range(c0, c1) if cptr[c + 1] - cptr[c] >= 4])
                c = full[np.random.randint(0, len(full))]
                ix = np.arange(cptr[c], cptr[c + 1])
                pick(ix, 4)
                sel[j * 4 : j * 4 + 4] = ix[:4]
            else:
                cs = np.arange(c0, c1)
                pick(cs, 4)
                for u in range(4):
                    sel[j * 4 + u] = np.random.randint(cptr[cs[u]], cptr[cs[u] + 1])
        x = yp[sel]
        r0 = tabs(x[:T], x[T:]) > tc
        hit[0] += r0
        hit[4] += abs(x[:T].mean() - x[T:].mean()) > 1.96 * s0 * np.sqrt(2 / T)
        z = yr[sel]
        r1 = tabs(z[:T], z[T:]) > tc
        hit[1] += r1
        if S > 1:
            fm = np.empty(2 * S)
            for j in range(2 * S):
                fm[j] = x[j * n : (j + 1) * n].mean()
            hit[2] += tabs(fm[:S], fm[S:]) > tm
        pick(al, 2 * T)
        x = yp[al[: 2 * T]]
        hit[3] += tabs(x[:T], x[T:]) > tc
        for j in range(2 * S):
            inc[fl[j], 0] += 1
            inc[fl[j], 1] += r0
            inc[fl[j], 2] += r1
    return hit, inc


def jse(v):
    v = np.asarray(v, float)
    G = len(v)
    return math.sqrt((G - 1) / G * ((v - v.mean()) ** 2).sum()) if G > 1 else np.nan


def run(d, st, S, n, mode, seed, nd, reps):
    sz = d.groupby("film").film.transform("size")
    cs = d.groupby(["film", "cpn"]).film.transform("size")
    if mode == 0:
        u = sz >= n
    elif mode == 1:
        u = (cs >= 4).groupby(d.film).transform("any")
    else:
        u = d.groupby("film").cpn.transform("nunique") >= 4
    d = d[u].sort_values(["grp", "film", "cpn", "pos"], kind="stable")
    tc = stats.t.ppf(0.975, 2 * S * n - 2)
    tm = stats.t.ppf(0.975, 2 * S - 2) if S > 1 else 0.0
    W, U, H, I = [], [], [], []
    for ig, (g, x) in enumerate(d.groupby("grp")):
        nf = x.film.nunique()
        if nf < 2 * S:
            continue
        k = x.groupby(["film", "cpn"]).size()
        cptr = np.r_[0, np.cumsum(k.to_numpy())]
        fptr = np.r_[0, np.cumsum(k.groupby(level=0).size().to_numpy())]
        q = [
            sim(
                seed + 1000 * ig + 7 * j,
                nd,
                x.yp.to_numpy(),
                x.yr.to_numpy(),
                fptr,
                cptr,
                S,
                n,
                mode,
                tc,
                tm,
                x.yp.std(ddof=1),
            )
            for j in range(reps)
        ]
        W.append(nf - 1)
        U.append(x.unit.iloc[0])
        H.append([a[0] for a in q])
        I.append([a[1] for a in q])
    nu = len(set(U))
    ng, np_ = len(W), sum(z == 2 * S - 1 for z in W)
    if nu < (1 if st == "A1" else 2):
        return NS(ng=ng, npair=np_, val=None)
    W = np.array(W, float)
    U = np.array(U)
    H = np.array(H, float)
    w = W / W.sum()
    P = H.sum(1) / (nd * reps)
    val = w @ P
    mc = np.sqrt((w[:, None] ** 2 * P * (1 - P) / (nd * reps)).sum(0))

    def ses(h, inc, N):
        if st == "A1":
            return [jse((h[0, k] - inc[0][:, 1 + k]) / (N - inc[0][:, 0])) for k in (0, 1)]
        out = []
        for k in (0, 1):
            out.append(
                jse([(W[U != a] @ (h[U != a, k] / N)) / W[U != a].sum() for a in np.unique(U)])
                if len(np.unique(U)) > 1
                else np.nan
            )
        return out

    se = ses(H.sum(1), [sum(z) for z in I], nd * reps)
    rs = np.array([ses(H[:, j], [z[j] for z in I], nd) for j in range(reps)])
    return NS(val=val, mc=mc, se=se, semc=rs.std(0, ddof=1) / math.sqrt(reps), ng=ng, npair=np_)


def main(rows, part):
    o = Out()
    for r in rows:
        ir = FAROWS.index(r)
        A = r[0] == "A"
        st = r.split("_")[0]
        c, _ = row_cells(r)
        e = estimate(c, A, A)
        d = c.assign(yp=e.y, yr=c.y.to_numpy())
        for ip, (nm, S, n, mode) in enumerate(PL["A" if A else "B"]):
            q = run(d, st, S, n, mode, 10**6 * (ir + 1) + 10**5 * ip, 100000 if st == "A1" else 8000, 10)
            for k, t in enumerate(("pos", "raw") if A else ("pos",)):
                b = f"{r}.fa_{t}_{nm}"
                o.add(b + "_ng", q.ng)
                o.add(b + "_npair", q.npair)
                if q.val is not None:
                    o.add(b, q.val[k], q.mc[k])
                    o.add(b + "_se", q.se[k], q.semc[k])
            if q.val is None:
                continue
            b = f"{r}.fa_pos_{nm}"
            if S > 1:
                o.add(b + "_sm", q.val[2], q.mc[2])
            o.add(b + "_sh", q.val[3], q.mc[3])
            o.add(b + "_known", q.val[4], q.mc[4])
    o.write(part)
