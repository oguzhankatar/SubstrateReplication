from extra_common import *

row = sys.argv[1]
F = int(sys.argv[2]) if len(sys.argv) > 2 else 1
o = ExtraOut()
ROWS = ["A2_F1_f", "A2_F2_f", "A1_F1_f", "A1_F2_f", "B_F1_f", "B_F2_f"]
BP, BT, BN = 10000 * F, 4000 * F, 10000 * F
rng = lambda k: np.random.default_rng([90210, 5, ROWS.index(row), k, F])
arc = archive()
A = row[0] == "A"
c0, _ = row_cells(row)
e = estimate(c0, A, A)
A1 = row.startswith("A1")
c0 = c0[c0.unit.isin(np.unique(c0.unit[e.keep]))].reset_index(drop=True)
L = Lay(c0, row)
K, m = L.K, L.m


def theta(R):
    s, k, w, gb = comps(R)
    with np.errstate(all="ignore"):
        return np.stack([np.log(V_of(s, k, w, K, m)), np.arctanh(s / gb)], -1)


R = L.g()
th = theta(R)
t0 = th[0]
se = np.array([jse(th[1:, i]) for i in (0, 1)])
G = len(R) - 1
assert G == L.nu == int(arc[row + ".G"])
s0, k0, w0, gb0 = (float(x) for x in comps(R[0]))
films = [np.flatnonzero(L.funit == u) for u in range(L.nu)]
cells = [np.concatenate([np.arange(L.fptr[f], L.fptr[f + 1]) for f in fs]) for fs in films]
size = np.diff(L.fptr)


def draw(u):
    ix = np.concatenate([cells[i] for i in u])
    fs = np.concatenate([films[i] for i in u])
    cu = np.repeat(np.arange(len(u)), [len(films[i]) for i in u]).astype(np.int64)
    fptr = np.r_[0, np.cumsum(size[fs])].astype(np.int64)
    if A1:
        grp, orig, ng = np.zeros(len(fs), np.int64), L.forig[fs], 1
    else:
        key = cu * L.ng + L.fgrp[fs]
        o_ = np.argsort(key, kind="stable")
        assert (o_ == np.arange(len(o_))).all()
        _, grp = np.unique(key, return_inverse=True)
        grp = grp.astype(np.int64)
        orig, ng = np.arange(len(fs)), grp.max() + 1
    return L.y[ix], L.pos[ix], L.npos, L.cpn[ix], fptr, grp, cu, orig, ng, len(u), np.ones(len(ix), bool), A, A


def add(name, ends, th):
    for q, f, z in zip(("V", "icc"), (np.exp, np.tanh), ends):
        for t, (v, a, b) in zip(("lo", "hi"), z):
            o.add(f"R5.{row}.{q}_{name}_{t}", float(f(v)), abs(float(f(b) - f(a))) / 2)
            if q == "V":
                o.add(
                    f"R5.{row}.S_{name}_{t}",
                    S_need(float(np.exp(v))),
                    abs(S_need(float(np.exp(b))) - S_need(float(np.exp(a)))) / 2,
                )


g = rng(1)
T = np.empty((BP, 2))
bad = 0
for i in range(BP):
    while True:
        a = draw(g.integers(0, G, G))
        T[i] = theta(np.array(kernel(*a[:11], A, A, -1, np.zeros(G, bool))[:3]))
        if np.isfinite(T[i]).all():
            break
        bad += 1
add("perc", [[quant(T[:, j], p) for p in (0.025, 0.975)] for j in (0, 1)], T)
g = rng(2)
T = np.empty((BT, 2))
red = 0
for i in range(BT):
    while True:
        u = g.integers(0, G, G)
        if len(np.unique(u)) > 1:
            t = theta(jack(*draw(u)))
            s = np.array([jse(t[1:, j]) for j in (0, 1)])
            if np.isfinite(t).all() and (s > 0).all():
                assert len(t) == G + 1
                T[i] = (t[0] - t0) / s
                break
        red += 1
E = []
for j in (0, 1):
    E.append([tuple(t0[j] - se[j] * x for x in quant(T[:, j], p)) for p in (0.975, 0.025)])
add("stud", E, T)
o.add(f"R5.{row}.nredraw", red, math.sqrt(red))
g = rng(3)
vs, vk, vw = max(s0, 0), max(k0, 0) if A else 0.0, w0
nc = L.cp.max() + 1
T = np.empty((BN, 2))
nf = len(L.fptr) - 1
for i in range(BN):
    y = (
        math.sqrt(vs) * g.standard_normal(nf)[L.film]
        + math.sqrt(vk) * g.standard_normal(nc)[L.cp]
        + math.sqrt(vw) * g.standard_normal(len(L.y))
    )
    T[i] = theta(L.one(y))
assert np.isfinite(T).all()
tc = np.array([math.log(vs + vk / K + vw / (K * m)), math.atanh(vs / (vs + vk + vw))])
add(
    "par",
    [[tuple(2 * tc[j] - x + t0[j] - tc[j] for x in quant(T[:, j], p)) for p in (0.975, 0.025)] for j in (0, 1)],
    T,
)
pl = [
    jack_ends(float(np.exp(t0[0])), np.exp(th[1:, 0]), "log"),
    jack_ends(float(np.tanh(t0[1])), np.tanh(th[1:, 1]), "atanh"),
]
assert close(pl[1][0], arc[row + ".icc_lo"], 1e-8) and close(pl[1][1], arc[row + ".icc_hi"], 1e-8)
print("jackknife interval: V", pl[0], "icc", pl[1], "redrawn in (i):", bad)
d = {i: v for i, v, _ in o.rows}
print("studentized / jackknife:", [round(d[f"R5.{row}.V_stud_{t}"] / x, 4) for t, x in zip(("lo", "hi"), pl[0])])
o.write(f"R5_{row}" + (f"_x{F}" if F > 1 else ""))
