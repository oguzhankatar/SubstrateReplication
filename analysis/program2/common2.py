import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
import re, sys, hashlib, time, math
from types import SimpleNamespace as NS
import numpy as np, pandas as pd
from scipy import stats, optimize

sys.dont_write_bytecode = True

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "analysis", "results")
FILT = {"F1": (20.0, 90.0), "F2": (40.0, 82.0)}
MAIN = ["A2_F1_f", "A2_F2_f", "A2i_F1_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f"]
FAROWS = ["A2_F1_f", "A2_F2_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f"]
PLACE = {"A": [(1, 1), (1, 4), (4, 1), (8, 1), (8, 2)], "B": [(1, 1), (1, 4), (1, 6), (1, 8)]}
PRIM = {"A": (4, 1), "B": (1, 6)}
BASE_COLUMNS = ["grp", "film", "cpn", "pos", "unit"]


class Out:
    def __init__(self):
        self.rows = []
        self.seen = set()

    def add(self, i, v, se=None):
        assert i not in self.seen, i
        self.seen.add(i)
        self.rows.append((i, v, se))

    def write(self, part):
        def f(x):
            if x is None:
                return ""
            if isinstance(x, str):
                return x
            if isinstance(x, (int, np.integer)):
                return str(int(x))
            return repr(float(x))

        txt = "id,value,mc_se\n" + "".join(f"{i},{f(v)},{f(s)}\n" for i, v, s in self.rows)
        os.makedirs(RESULTS, exist_ok=True)
        target = os.path.join(RESULTS, f"p2_{part}.csv")
        temporary = os.path.join(RESULTS, f"p2_{part}.{os.getpid()}.tmp")
        with open(temporary, "w", newline="\n", encoding="utf-8") as h:
            h.write(txt)
        for _ in range(200):
            try:
                os.replace(temporary, target)
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            raise SystemExit("not written")
        print("sha256", hashlib.sha256(txt.encode()).hexdigest(), "n", len(self.rows))
        print(txt, end="")


def percent(x):
    x = pd.to_numeric(x, errors="coerce").astype(float)
    fin = x[np.isfinite(x)]
    return x * 100 if fin.quantile(0.99) <= 1.5 else x


def load_A2(all_conditions=False):
    d = pd.read_csv(os.path.join(DATA, "laboratory_A", "set2_identity.csv.gz"))
    out = pd.DataFrame(
        dict(
            grp=d.date.astype(str),
            film=d.expID.astype(str),
            pos=d.patchID.astype(int),
            cpn=d.patchID.astype(int) // 10,
            unit=d.date.astype(str),
            pf=d.PCE_forward,
            pb=d.PCE_backward,
            ff=percent(d.FF_forward),
            fb=percent(d.FF_backward),
            voc=d.VOC_forward,
            jsc=d.JSC_forward.abs(),
            plqy=d.PLQY,
            evac=d.evac_duration,
            mol=d.molarity.round(3),
            ratio=d.ratio,
            date=d.date,
        )
    )
    if all_conditions:
        return out
    k = (out.evac == 720) & (out.mol == 0.67) & (out.ratio == 1)
    return out[k].reset_index(drop=True)


def load_A1(prefix=False):
    d = pd.read_csv(os.path.join(DATA, "laboratory_A", "set1_labels.csv"))
    s = d["sub"].astype(str)
    return pd.DataFrame(
        dict(
            grp=s.str[:2] if prefix else "A1",
            film=s,
            pos=d.patch.astype(int),
            cpn=d.patch.astype(int) // 10,
            unit=s,
            pf=d.pce_forward,
            pb=d.pce_backward,
            ff=percent(d.ff_forward),
            fb=percent(d.ff_backward),
            voc=d.voc_forward,
            jsc=d.jsc_forward.abs(),
        )
    )


def load_B(merged=False):
    x = pd.read_excel(os.path.join(DATA, "laboratory_B", "nz2c00463_si_004.xlsx"), header=None)
    x.columns = ["name", "batch", "m", "sup", "bottle", "vf", "jf", "ff", "pf", "vb", "jb", "fb", "pb"]
    x = x.iloc[3:]
    x = x[x.name.notna()].reset_index(drop=True)
    pat = re.compile(r"^(\d{6})_[A-Za-z]*\d+[A-Za-z]*_(.+?)_p(\d+)_IV")
    keys, copies, state = [], [], {}
    for nm, b, bo in zip(x.name.astype(str), x.batch, x.bottle):
        g = pat.match(nm)
        assert g, nm
        unit = f"{g[1]}|{int(b)}"
        grp = f"{unit}|{int(bo)}"
        key = (grp, g[2])
        c = 0
        if not merged:
            c, names = state.get(key, (0, set()))
            if nm in names and not ("A35" in nm and g[2] == "d4"):
                c, names = c + 1, set()
            names.add(nm)
            state[key] = (c, names)
        keys.append((unit, grp, g[2], int(g[3])))
        copies.append(c)
    k = pd.DataFrame(keys, columns=["unit", "grp", "sname", "cell"])
    num = lambda c: pd.to_numeric(x[c], errors="coerce").astype(float)
    o = pd.DataFrame(
        dict(
            grp=k.grp,
            film=k.grp + "|" + k.sname + "#" + pd.Series(copies).astype(str),
            cpn=0,
            pos=k.cell,
            unit=k.unit,
            sname=k.sname,
            bottle=x.bottle.astype(int),
            m=num("m"),
            pf=num("pf"),
            pb=num("pb"),
            ff=num("ff"),
            fb=num("fb"),
            voc=num("vf"),
            jsc=num("jf").abs(),
        )
    )
    o = o.sort_values("m", kind="stable").drop_duplicates(["film", "pos"], keep="first").sort_index()
    return o.reset_index(drop=True)


_cache = {}


def base(name, var=None):
    key = (name, var if var in ("pref", "merged") else None)
    if key not in _cache:
        if name in ("A2", "A2i"):
            d = load_A2()
            _cache[key] = d[d.date != 20230425].reset_index(drop=True) if name == "A2" else d
        elif name == "A1":
            _cache[key] = load_A1(var == "pref")
        elif name == "B":
            _cache[key] = load_B(var == "merged")
    return _cache[key]


def valid(d, filt, direc):
    e = {"f": d.pf.between(0, 30), "b": d.pb.between(0, 30)}
    lo, hi = FILT.get(filt, (None, None))
    w = lambda c: pd.Series(True, d.index) if lo is None else c.between(lo, hi)
    f = {"f": w(d.ff), "b": w(d.fb)}
    if direc in "fb":
        k = e[direc] & f[direc]
    else:
        k = e["f"] & e["b"] & f["f"] & f["b"]
    if filt == "G8":
        k &= d.pf > 8
    return k


def row_cells(row, ycol=None, drop_single=True):
    p = row.split("_")
    st, filt, direc, var = p[0], p[1], p[2], (p[3] if len(p) > 3 else None)
    d = base(st, var)
    k = valid(d, filt, direc)
    if var == "same":
        k = valid(d, filt, "f") & valid(d, filt, "b")
    if var == "no30":
        k &= ~d.sname.str.contains("3,0", regex=False)
    if var == "rec6":
        k &= d.groupby("film").film.transform("size") >= 6
    y = d.pf if direc == "f" else d.pb if direc == "b" else (d.pf + d.pb) / 2
    if ycol:
        y = d[ycol]
    c = d.assign(y=y)[k & y.notna()]
    if var and var.startswith("val"):
        c = c[c.groupby("film").film.transform("size") >= int(var[3:])]
    if drop_single:
        c = c[c.groupby("grp").film.transform("nunique") >= 2]
    return c.reset_index(drop=True), var


def center_pos(pos, y):
    t = pd.Series(y).groupby(np.asarray(pos)).transform("mean").to_numpy()
    return np.asarray(y, float) - t


def group_g(y, film, cpn, coupon=True):
    y = np.asarray(y, float)
    uf, fi = np.unique(film, return_inverse=True)
    nf = len(uf)
    D = 0.5 * np.subtract.outer(y, y) ** 2
    Z = np.zeros((nf, len(y)))
    Z[fi, np.arange(len(y))] = 1.0
    n = Z.sum(1)
    blk = Z @ D @ Z.T
    off = ~np.eye(nf, dtype=bool)
    gb = (blk / np.outer(n, n))[off].mean() if nf > 1 else np.nan
    tot, npair = np.diag(blk) / 2, n * (n - 1) / 2
    if not coupon:
        k = npair > 0
        g = (tot[k] / npair[k]).mean() if k.any() else np.nan
        return g, g, gb, nf
    same = np.equal.outer(cpn, cpn)
    Dc = D * same
    ic = np.einsum("ij,ij->i", Z @ Dc, Z) / 2
    nc = (np.einsum("ij,ij->i", Z @ same, Z) - n) / 2
    isx, ns = tot - ic, npair - nc
    kc, ks = nc > 0.5, ns > 0.5
    gc = (ic[kc] / nc[kc]).mean() if kc.any() else np.nan
    gs = (isx[ks] / ns[ks]).mean() if ks.any() else np.nan
    return gc, gs, gb, nf


def split(grp):
    u, i = np.unique(grp, return_inverse=True)
    return [(g, np.flatnonzero(i == k)) for k, g in enumerate(u)]


def combine(gs, eqw=False):
    a = np.array([g[:3] for g in gs], float).reshape(-1, 3)
    nf = np.array([g[3] for g in gs], float)
    ok = np.isfinite(a).all(1) & (nf >= 2)
    if not ok.any():
        return None, ok
    w = np.ones(ok.sum()) if eqw else nf[ok] - 1
    gc, gs_, gb = (w[:, None] * a[ok]).sum(0) / w.sum()
    cell, coup, sub = gc, gs_ - gc, gb - gs_
    return NS(cell=cell, coup=coup, sub=sub, gb=gb, icc=sub / gb, iccc=(sub + coup) / gb), ok


def estimate(c, coupon, pos_step, eqw=False):
    y = center_pos(c.pos, c.y) if pos_step else c.y.to_numpy(float)
    film, cpn = c.film.to_numpy(), c.cpn.to_numpy()
    parts = split(c.grp.to_numpy())
    gs = [group_g(y[i], film[i], cpn[i], coupon) for _, i in parts]
    e, ok = combine(gs, eqw)
    if e is None:
        return None
    keep = np.zeros(len(c), bool)
    for (g, i), o in zip(parts, ok):
        keep[i] = o
    e.keep = keep
    e.y = y
    e.ngr = int(ok.sum())
    e.nce = int(keep.sum())
    e.nsub = int(sum(g[3] for g, o in zip(gs, ok) if o))
    return e


def Vpl(e, K, m):
    return max(e.sub, 0) + max(e.coup, 0) / K + e.cell / (K * m)


def jack_plain(full, reps):
    q = np.asarray(reps, float)
    G = len(q)
    h = stats.t.ppf(0.975, G - 1) * math.sqrt((G - 1) / G * ((q - q.mean()) ** 2).sum())
    return full - h, full + h


def jack_ends(full, reps, scale):
    f, inv = {
        "log": (np.log, np.exp),
        "atanh": (np.arctanh, np.tanh),
        "logit": (lambda p: np.log(p / (1 - p)), lambda z: 1 / (1 + np.exp(-z))),
    }[scale]
    q = f(np.asarray(reps, float))
    G = len(q)
    se = math.sqrt((G - 1) / G * ((q - q.mean()) ** 2).sum())
    h = stats.t.ppf(0.975, G - 1) * se
    z = f(full)
    return float(inv(z - h)), float(inv(z + h))


def analyse(row, ycol=None, vb=False):
    c, var = row_cells(row, ycol)
    coupon = not row.startswith("B")
    ps = coupon and var != "nopos"
    eq = var == "eqw"
    e = estimate(c, coupon, ps, eq)
    units = np.unique(c.unit.to_numpy()[e.keep])
    reps = []
    for u in units:
        r = estimate(c[(c.unit != u).to_numpy()].reset_index(drop=True), coupon, ps, eq)
        assert r is not None, (row, u)
        if vb:
            r.vb = v_batch(row, c[(c.unit != u).to_numpy()].reset_index(drop=True), r)
        reps.append(r)
    if vb:
        e.vb = v_batch(row, c, e)
    e.c = c
    e.units = units
    e.reps = reps
    e.coupon = coupon
    return e


def v_batch(row, c, e):
    d = pd.DataFrame(dict(g=c.grp, f=c.film, y=e.y))[e.keep]
    info = []
    for g, x in d.groupby("g"):
        m = x.groupby("f").y.mean().to_numpy()
        info.append((g.split("|")[2] if row[0] == "B" else "x", m.mean(), m.var(ddof=1) / len(m)))
    b = pd.DataFrame(info, columns=["bot", "M", "h"])
    num = den = 0.0
    for _, z in b.groupby("bot"):
        if len(z) < 2:
            continue
        M, h = z.M.to_numpy(), z.h.to_numpy()
        v = (np.subtract.outer(M, M) ** 2 - np.add.outer(h, h)) / 2
        num += (len(z) - 1) * v[np.triu_indices(len(z), 1)].mean()
        den += len(z) - 1
    return num / den


def v_batch_old(row, c_all=None, e=None, c=None):
    if c_all is None:
        c_all, _ = row_cells(row, drop_single=False)
    if e is None:
        c, _ = row_cells(row)
        e = estimate(c, not row.startswith("B"), not row.startswith("B"))
    y = c_all.y.to_numpy(float).copy()
    if not row.startswith("B"):
        pm = c.groupby("pos").y.mean()
        y -= c_all.pos.map(pm).to_numpy()
        assert np.isfinite(y).all()
    t = pd.DataFrame(dict(g=c_all.grp, f=c_all.film, y=y, y2=y**2))
    fm = t.groupby(["g", "f"])[["y", "y2"]].mean()
    gm = fm.groupby(level=0).mean()
    M, E, names = gm.y.to_numpy(), gm.y2.to_numpy(), list(gm.index)
    bott = np.array([g.split("|")[2] if row.startswith("B") else "x" for g in names])
    num = den = 0.0
    for b in np.unique(bott):
        idx = np.flatnonzero(bott == b)
        if len(idx) < 2:
            continue
        pv = [(E[a] + E[d] - 2 * M[a] * M[d]) / 2 for i, a in enumerate(idx) for d in idx[i + 1 :]]
        w = len(idx) - 1
        num += w * np.mean(pv)
        den += w
    return num / den - e.gb


def power(D, var_diff, df):
    tc = stats.t.ppf(0.975, df)
    with np.errstate(all="ignore"):
        return stats.ncf.sf(tc**2, 1, df, D**2 / var_diff)


def df_block(S, b=3):
    return 2 * S - math.ceil(S / b) - 1


def smallest(ok, lo=2):
    if ok(lo):
        return lo
    hi = lo * 2
    while not ok(hi):
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def S_need(V, D=1.0, b=3):
    return smallest(lambda S: power(D, 2 * V / S, df_block(S, b)) >= 0.8)


def N_need(v, D=1.0):
    return smallest(lambda N: power(D, 2 * v / N, 2 * N - 2) >= 0.8)


def gain_at(V, S):
    return optimize.brentq(
        lambda D: power(D, 2 * V / S, df_block(S)) - 0.8, 1e-6, 100 * math.sqrt(2 * V / S), xtol=1e-13, rtol=1e-14
    )


def S_tau(V, tau, D=1.0):
    S = 4
    while True:
        G = math.ceil(S / 3)
        if G >= 2 and power(D, 2 * V / S + tau**2 / G, G - 1) >= 0.8:
            return S
        S += 1


def goetz60(b, s, c):
    from scipy import integrate

    b, s, c = (max(v, 0.0) for v in (b, s, c))
    A = 3540 * (b / 3 + s / 12 + c / 60) / stats.t.ppf(0.975, 59) ** 2
    lam = np.array([A, -20 * (b + s / 4 + c / 20), -5 * (s + c / 5), -c])
    h = np.array([1, 2, 9, 48.0])
    lam = lam / np.abs(lam).max()
    g = lambda x: math.sin(0.5 * (h * np.arctan(lam * math.exp(x))).sum()) * math.exp(
        -0.25 * (h * np.log1p((lam * math.exp(x)) ** 2)).sum()
    )
    ed = np.linspace(-40, 40, 41)
    I = sum(integrate.quad(g, p, q, epsabs=1e-14, epsrel=1e-12, limit=300)[0] for p, q in zip(ed[:-1], ed[1:]))
    return 0.5 - I / math.pi


def reml(y, grp, film, cpn, coupon):
    y = np.asarray(y, float)
    y = y - y.mean()
    uf, fi = np.unique(film, return_inverse=True)
    nf = len(uf)
    n = np.bincount(fi)
    L = n.max()
    Y = np.zeros((nf, L))
    O = np.zeros((nf, L))
    C = np.full((nf, L), -1)
    G = np.empty(nf, int)
    ug, gi = np.unique(grp, return_inverse=True)
    for f in range(nf):
        i = np.flatnonzero(fi == f)
        Y[f, : len(i)] = y[i]
        O[f, : len(i)] = 1
        C[f, : len(i)] = cpn[i]
        G[f] = gi[i[0]]
    J = O[:, :, None] * O[:, None, :]
    JC = J * (C[:, :, None] == C[:, None, :])
    I = np.eye(L)[None]
    N, p = len(y), len(ug)
    rhs = np.stack([O, Y], 2)

    def core(rs, rc):
        V = I + rs * J + (rc * JC if coupon else 0)
        X = np.linalg.solve(V, rhs)
        ld = np.linalg.slogdet(V)[1].sum()
        a = np.bincount(G, (O * X[:, :, 0]).sum(1))
        b = np.bincount(G, (O * X[:, :, 1]).sum(1))
        q = (Y * X[:, :, 1]).sum()
        Q = q - (b**2 / a).sum()
        return ld + np.log(a).sum() + (N - p) * math.log(Q / (N - p)), Q / (N - p)

    def one(fun):
        grid = np.r_[0, np.geomspace(1e-4, 50, 60)]
        v = [fun(x) for x in grid]
        k = int(np.argmin(v))
        r = optimize.minimize_scalar(
            fun, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 60)]), method="bounded", options=dict(xatol=1e-11)
        )
        return (0.0, v[0]) if v[0] <= r.fun else (float(r.x), float(r.fun))

    if not coupon:
        rs, _ = one(lambda x: core(x, 0)[0])
        s2 = core(rs, 0)[1]
        return rs * s2, 0.0, s2
    cand = [(one(lambda x: core(x, 0)[0])[0], 0.0), (0.0, one(lambda x: core(0, x)[0])[0])]
    st = np.log(np.maximum([cand[0][0], cand[1][1]], 1e-3))
    r = optimize.minimize(
        lambda t: core(math.exp(t[0]), math.exp(t[1]))[0],
        st,
        method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000, maxfev=4000),
    )
    r = optimize.minimize(
        lambda t: core(math.exp(t[0]), math.exp(t[1]))[0],
        r.x,
        method="Nelder-Mead",
        options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000, maxfev=4000),
    )
    cand.append((math.exp(r.x[0]), math.exp(r.x[1])))
    rs, rc = min(cand, key=lambda t: core(*t)[0])
    s2 = core(rs, rc)[1]
    return rs * s2, rc * s2, s2
