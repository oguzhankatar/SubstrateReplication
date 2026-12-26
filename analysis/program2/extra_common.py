from common2 import *
from numba import njit
from scipy import integrate

EXTRA = os.path.join(RESULTS, "extra")
SET = {"A2": "A2", "A1": "A1", "B": "B"}


class ExtraOut(Out):
    def write(self, part):
        def f(x):
            if x is None:
                return ""
            if isinstance(x, (int, np.integer)):
                return str(int(x))
            return repr(float(x))

        txt = "id,value,mc_se\n" + "".join(f"{i},{f(v)},{f(s)}\n" for i, v, s in self.rows)
        D = os.path.join(EXTRA, "p2_part") if "_" in part else EXTRA
        os.makedirs(D, exist_ok=True)
        goal = os.path.join(D, f"p2_{part}.csv")
        tmp = f"{goal[:-4]}.{os.getpid()}.tmp"
        with open(tmp, "w", newline="\n", encoding="utf-8") as h:
            h.write(txt)
        for _ in range(200):
            try:
                os.replace(tmp, goal)
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            raise SystemExit("not written")
        print("sha256", hashlib.sha256(txt.encode()).hexdigest(), "n", len(self.rows))
        print(txt, end="")


def archive(name="p2_design.csv"):
    d = pd.read_csv(os.path.join(RESULTS, name))
    return dict(zip(d.id, d.value))


def close(a, b, rel=1e-9, ab=1e-9):
    return abs(a - b) <= max(rel * abs(b), ab)


def num(x):
    return f"{x:g}"


@njit
def kernel(y, pos, npos, cpn, fptr, fgrp, funit, forig, ng, nu, keep, coupon, pstep, dele, con):
    nf = len(fptr) - 1
    cnt = np.zeros(ng, np.int64)
    use = np.zeros(nf, np.bool_)
    for f in range(nf):
        if funit[f] == dele:
            continue
        for i in range(fptr[f], fptr[f + 1]):
            if keep[i]:
                use[f] = True
                break
        if use[f]:
            cnt[fgrp[f]] += 1
    z = np.empty(len(y))
    c = np.empty(len(y), np.int64)
    p = np.empty(len(y), np.int64)
    q = np.empty(nf + 1, np.int64)
    fi = np.empty(nf, np.int64)
    m = 0
    n = 0
    q[0] = 0
    for f in range(nf):
        if not use[f] or cnt[fgrp[f]] < 2:
            continue
        for i in range(fptr[f], fptr[f + 1]):
            if keep[i]:
                z[n] = y[i]
                c[n] = cpn[i]
                p[n] = pos[i]
                n += 1
        fi[m] = f
        m += 1
        q[m] = n
    if pstep:
        s = np.zeros(npos)
        k = np.zeros(npos)
        for i in range(n):
            s[p[i]] += z[i]
            k[p[i]] += 1
        for i in range(n):
            z[i] -= s[p[i]] / k[p[i]]
    con[:] = False
    W = 0.0
    Gc = 0.0
    Gs = 0.0
    Gb = 0.0
    ngc = 0
    a = 0
    while a < m:
        g = fgrp[fi[a]]
        b = a
        while b < m and fgrp[fi[b]] == g:
            b += 1
        gc = 0.0
        nc = 0
        gs = 0.0
        ns = 0
        gb = 0.0
        nb = 0
        for f in range(a, b):
            sw = 0.0
            kw = 0
            sx = 0.0
            kx = 0
            for i in range(q[f], q[f + 1]):
                for j in range(i + 1, q[f + 1]):
                    d = z[i] - z[j]
                    if coupon and c[i] != c[j]:
                        sx += d * d
                        kx += 1
                    else:
                        sw += d * d
                        kw += 1
            if kw > 0:
                gc += sw / kw / 2
                nc += 1
            if kx > 0:
                gs += sx / kx / 2
                ns += 1
            for h in range(f + 1, b):
                if forig[fi[f]] == forig[fi[h]]:
                    continue
                t = 0.0
                for i in range(q[f], q[f + 1]):
                    zi = z[i]
                    for j in range(q[h], q[h + 1]):
                        t += (zi - z[j]) * (zi - z[j])
                gb += t / ((q[f + 1] - q[f]) * (q[h + 1] - q[h])) / 2
                nb += 1
        if not coupon:
            gs = gc
            ns = nc
        if nc > 0 and ns > 0 and nb > 0:
            w = b - a - 1.0
            W += w
            Gc += w * gc / nc
            Gs += w * gs / ns
            Gb += w * gb / nb
            ngc += 1
            for f in range(a, b):
                con[funit[fi[f]]] = True
        a = b
    if W == 0:
        return np.nan, np.nan, np.nan, 0
    return Gc / W, Gs / W, Gb / W, ngc


@njit
def jack(y, pos, npos, cpn, fptr, fgrp, funit, forig, ng, nu, keep, coupon, pstep):
    con = np.zeros(nu, np.bool_)
    r = kernel(y, pos, npos, cpn, fptr, fgrp, funit, forig, ng, nu, keep, coupon, pstep, -1, con)
    dl = np.flatnonzero(con)
    R = np.empty((len(dl) + 1, 3))
    R[0] = np.array(r[:3])
    trash = np.zeros(nu, np.bool_)
    for i in range(len(dl)):
        t = kernel(y, pos, npos, cpn, fptr, fgrp, funit, forig, ng, nu, keep, coupon, pstep, dl[i], trash)
        R[i + 1] = np.array(t[:3])
    return R


class Lay:
    def __init__(s, c, setname):
        s.A = setname[0] == "A"
        s.K, s.m = PRIM["A" if s.A else "B"]
        s.c = c = c.sort_values(["grp", "film", "cpn", "pos"], kind="stable").reset_index(drop=True)
        fk = (c.grp + "\t" + c.film).to_numpy()
        st = np.flatnonzero(np.r_[True, fk[1:] != fk[:-1]])
        s.fptr = np.r_[st, len(c)].astype(np.int64)
        s.film = np.repeat(np.arange(len(st)), np.diff(s.fptr))
        h = c.iloc[st]
        s.fgrp, s.groups = pd.factorize(h.grp)
        s.funit, s.units = pd.factorize(h.unit)
        s.forig = np.arange(len(st))
        s.fgrp = s.fgrp.astype(np.int64)
        s.funit = s.funit.astype(np.int64)
        s.ng, s.nu = len(s.groups), len(s.units)
        s.pos, pl = pd.factorize(c.pos, sort=True)
        s.pos = s.pos.astype(np.int64)
        s.npos = len(pl)
        s.cpn = c.cpn.to_numpy(np.int64)
        s.y = c.y.to_numpy(float)
        s.all = np.ones(len(c), bool)
        s.cp = pd.factorize(pd.Series(s.film * 100 + s.cpn))[0]

    def g(s, y=None, keep=None):
        return jack(
            s.y if y is None else np.asarray(y, float),
            s.pos,
            s.npos,
            s.cpn,
            s.fptr,
            s.fgrp,
            s.funit,
            s.forig,
            s.ng,
            s.nu,
            s.all if keep is None else keep,
            s.A,
            s.A,
        )

    def one(s, y=None):
        return np.array(
            kernel(
                s.y if y is None else np.asarray(y, float),
                s.pos,
                s.npos,
                s.cpn,
                s.fptr,
                s.fgrp,
                s.funit,
                s.forig,
                s.ng,
                s.nu,
                s.all,
                s.A,
                s.A,
                -1,
                np.zeros(s.nu, bool),
            )[:3]
        )


def comps(R):
    R = np.asarray(R)
    return R[..., 2] - R[..., 1], R[..., 1] - R[..., 0], R[..., 0], R[..., 2]


def V_of(sub, coup, cell, K, m):
    return np.maximum(sub, 0) + np.maximum(coup, 0) / K + cell / (K * m)


def used(row, ycol=None):
    c, _ = row_cells(row, ycol)
    A = row[0] == "A"
    e = estimate(c, A, A)
    if A:
        assert e.keep.all()
    return c[e.keep].reset_index(drop=True)


def jse(reps):
    q = np.asarray(reps, float)
    return math.sqrt((len(q) - 1) / len(q) * ((q - q.mean()) ** 2).sum())


def tint(full, reps, df=None):
    G = len(reps)
    h = stats.t.ppf(0.975, G - 1 if df is None else df) * jse(reps)
    return full - h, full + h


class Reml:
    def __init__(s, y, X, film, cpn):
        o = np.lexsort((cpn, film))
        y, X, film, cpn = np.asarray(y, float)[o], np.asarray(X, float)[o], np.asarray(film)[o], np.asarray(cpn)[o]
        sc = np.where((X**2).sum(0) > 0, np.sqrt((X**2).sum(0)), 1)
        Q = []
        s.cols = []
        R = np.zeros((X.shape[1],) * 2)
        for j in range(X.shape[1]):
            v = X[:, j] / sc[j]
            for _ in range(2):
                for q in Q:
                    v = v - (q @ v) * q
            if np.linalg.norm(v) > 1e-9:
                Q.append(v / np.linalg.norm(v))
                s.cols.append(j)
        s.Q = np.array(Q).T
        s.p = len(Q)
        s.N = len(y)
        s.y = y
        s.X = X[:, s.cols]
        s.T = s.Q.T @ s.X
        s.film, s.cpn = film, cpn
        s.b0 = s.Q.T @ y
        W = np.column_stack([s.Q, y - s.Q @ s.b0])
        s.W2 = W.T @ W
        a = np.flatnonzero(np.r_[True, (film[1:] != film[:-1]) | (cpn[1:] != cpn[:-1])])
        s.nc = np.diff(np.r_[a, s.N]).astype(float)
        s.Sc = np.add.reduceat(W, a, axis=0)
        ff = film[a]
        s.fa = np.flatnonzero(np.r_[True, ff[1:] != ff[:-1]])
        s.ldT = 2 * np.linalg.slogdet(s.T)[1]

    def core(s, rs, rc):
        w = 1 / (1 + rc * s.nc)
        A = np.add.reduceat(s.nc * w, s.fa)
        t = np.add.reduceat(s.Sc * w[:, None], s.fa, axis=0)
        M = s.W2 - (s.Sc.T * (rc * w)) @ s.Sc - (t.T * (rs / (1 + rs * A))) @ t
        p = s.p
        b = np.linalg.solve(M[:p, :p], M[:p, p])
        q = M[p, p] - M[p, :p] @ b
        sg, la = np.linalg.slogdet(M[:p, :p])
        ld = (
            np.log(1 + rc * s.nc).sum()
            + np.log(1 + rs * A).sum()
            + (la + (1j * np.angle(sg) if np.iscomplexobj(M) else 0))
        )
        return ld + (s.N - p) * np.log(q / (s.N - p)), q / (s.N - p), b

    def f(s, rs, rc):
        return float(s.core(rs, rc)[0])

    def grad(s, rs, rc):
        h = 1e-30
        return np.array([s.core(rs + 1j * h, rc)[0].imag, s.core(rs, rc + 1j * h)[0].imag]) / h

    def line(s, k):
        pt = lambda x: (x, 0.0) if k == 0 else (0.0, x)
        d = lambda x: s.grad(*pt(x))[k]
        gr = np.r_[0, np.geomspace(1e-5, 100, 36)]
        v = [d(x) for x in gr]
        c = [0.0]
        for i in range(len(gr) - 1):
            if v[i] < 0 <= v[i + 1]:
                c.append(optimize.brentq(d, gr[i], gr[i + 1], xtol=1e-15, rtol=1e-13))
        c = min(c, key=lambda x: s.f(*pt(x)))
        return pt(c)

    def fit(s, start=()):
        cand = [(0.0, 0.0), s.line(0), s.line(1)]
        for st in [(max(cand[1][0], 0.05) / 2, max(cand[2][1], 0.05)), (0.3, 0.3), (2.0, 1.0), *start]:
            r = optimize.minimize(
                lambda t: s.f(*t),
                st,
                jac=lambda t: s.grad(*t),
                method="L-BFGS-B",
                bounds=[(0, None)] * 2,
                options=dict(ftol=1e-15, gtol=1e-9),
            )
            x = r.x.copy()
            if x.min() <= 1e-9:
                continue
            for _ in range(30):
                g = s.grad(*x)
                H = np.empty((2, 2))
                for i in range(2):
                    e = np.zeros(2)
                    e[i] = 1e-5 * x[i]
                    H[:, i] = (s.grad(*(x + e)) - s.grad(*(x - e))) / (2 * e[i])
                dx = np.linalg.solve(H, -g)
                if (x + dx).min() <= 0:
                    x = None
                    break
                x = x + dx
                if np.abs(dx / x).max() < 1e-12:
                    break
            if x is not None and np.isfinite(x).all():
                cand.append(tuple(x))
        rs, rc = min(cand, key=lambda t: s.f(*t))
        _, ve, b = s.core(rs, rc)
        s.r = (rs, rc)
        s.sub, s.coup, s.cell = float(rs * ve), float(rc * ve), float(ve)
        full = np.full(max(s.cols) + 1, np.nan)
        full[s.cols] = np.linalg.solve(s.T, b + s.b0)
        s.beta = full
        s.val = s.f(rs, rc) + (s.N - s.p) + s.ldT
        return s

    def dense_check(s):
        Zf = np.equal.outer(s.film, s.film).astype(float)
        Zc = Zf * np.equal.outer(s.cpn, s.cpn)
        L = np.linalg.cholesky(s.sub * Zf + s.coup * Zc + s.cell * np.eye(s.N))
        inv = lambda B: np.linalg.solve(L.T, np.linalg.solve(L, B))
        VX = inv(s.X)
        XVX = s.X.T @ VX
        b = np.linalg.solve(XVX, VX.T @ s.y)
        r = inv(s.y - s.X @ b)
        val = 2 * np.log(np.diag(L)).sum() + np.linalg.slogdet(XVX)[1] + (s.y - s.X @ b) @ r
        assert abs(val - s.val) < 1e-6, (val, s.val)
        assert np.allclose(b, s.beta[s.cols], rtol=1e-7, atol=1e-8)
        P = inv(np.eye(s.N)) - VX @ np.linalg.solve(XVX, VX.T)
        g = [(P * Z).sum() - r @ Z @ r for Z in (Zf, Zc, np.eye(s.N))]
        sc = [(P * Z).sum() for Z in (Zf, Zc, np.eye(s.N))]
        for v, d, k in zip((s.sub, s.coup, s.cell), g, sc):
            assert (abs(d) < 1e-6 * k) if v > 0 else d > -1e-6 * k, (v, d, k)
        return val


def quant(x, p):
    d = math.sqrt(p * (1 - p) / len(x))
    return np.quantile(x, p), np.quantile(x, max(p - d, 0)), np.quantile(x, min(p + d, 1))
