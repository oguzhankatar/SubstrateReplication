from extra_common import *

o = ExtraOut()
NS_ = 10000 * (int(sys.argv[1]) if len(sys.argv) > 1 else 1)
arc = archive("p2_silicon.csv")
v = pd.read_pickle(os.path.join(DATA, "wafer", "thresholds.pkl"))
v.columns = ["x", "y", "gate", "vt"]
v = v.reset_index(drop=True)
order = {g: i for i, g in enumerate(v.gate[:27])}
dev, last, k = [], None, -1
for x, y, g in zip(v.x, v.y, v.gate):
    if last is None or (x, y) != last[:2] or order[g] <= last[2]:
        k += 1
    dev.append(k)
    last = (x, y, order[g])
v["dev"] = dev
v = v[v.dev < 232]
v = v.assign(z=1000 * (v.vt - v.groupby("gate").vt.transform("mean")))
print("electrodes per device:", v.groupby("dev").size().value_counts().to_dict())
D = (
    v.groupby("dev")
    .agg(x=("x", "first"), y=("y", "first"), z=("z", "mean"))
    .reset_index()
    .sort_values(["x", "y", "dev"])
)
Y = D.z.to_numpy().reshape(58, 4)
xy = D[["x", "y"]].to_numpy(float).reshape(58, 4, 2)
assert (xy == xy[:, :1]).all()
xy = xy[:, 0]
assert len(np.unique(xy, axis=0)) == 58
u, w_ = xy[:, 0] - 6.5, xy[:, 1] - 5
one = np.ones(58)
DES = {
    "none": [one],
    "lin": [one, u, w_],
    "rad": [one, u * u + w_ * w_],
    "radp": [one, u * u + (1.27 * w_) ** 2],
    "quad": [one, u, w_, u * u, w_ * w_, u * w_],
}
d2 = ((xy[:, None] - xy[None]) ** 2).sum(2)
WM = ((d2 > 0) & (d2 <= 2)).astype(float)
W = WM.sum()
assert W == 382
iu, ju = np.triu_indices(58, 1)
dd = d2[iu, ju]
CL = [(dd >= k * k - k + 1) & (dd <= k * k + k) for k in range(1, 9)]
npair = [int(c.sum()) for c in CL]
assert npair == [191, 236, 257, 382, 227, 198, 99, 50], npair
k = 9
while k * k - k + 1 <= dd.max():
    assert ((dd >= k * k - k + 1) & (dd <= k * k + k)).sum() < 30
    k += 1
bx = np.digitize(xy[:, 0], [4.5, 8.5])
by = np.digitize(xy[:, 1], [3.5, 6.5])
blk = by * 3 + bx
assert np.bincount(blk).tolist() == [3, 8, 3, 9, 12, 9, 3, 8, 3]


def est(Y):
    n = len(Y)
    z = Y.ravel()
    f = np.repeat(np.arange(n), 4)
    H = 0.5 * np.subtract.outer(z, z) ** 2
    same = np.equal.outer(f, f)
    gc = H[same].sum() / (n * 12)
    gb = H[~same].mean()
    return gb - gc, gc, (gb - gc) / gb


def imhof(lam):
    lam = lam[np.abs(lam) > 1e-12 * np.abs(lam).max()] / np.abs(lam).max()
    f = lambda t: math.sin(0.5 * np.arctan(lam * math.exp(t)).sum()) * math.exp(
        -0.25 * np.log1p((lam * math.exp(t)) ** 2).sum()
    )
    ed = np.linspace(-40, 40, 81)
    return (
        0.5
        + sum(integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-12, limit=300)[0] for a, b in zip(ed[:-1], ed[1:]))
        / math.pi
    )


def ends(x, p):
    a, b, c = quant(x, p)
    return a, (c - b) / 2


MEAN = Y.mean(1)
v0 = est(Y)[0]
EX = {"none": (-0.0175, 0.0675), "lin": (-0.0469, 0.0619), "rad": (-0.0293, 0.0660), "quad": (-0.0834, 0.0551)}
store = {}
for im, (n, cols) in enumerate(DES.items()):
    X = np.column_stack(cols)
    p = X.shape[1]
    b = f"R8.{n}."
    fit = lambda tr: np.linalg.lstsq(X[tr], MEAN[tr], rcond=None)[0]
    beta4 = np.linalg.lstsq(np.repeat(X, 4, 0), Y.ravel(), rcond=None)[0]
    res = Y - (X @ beta4)[:, None]
    assert np.allclose(X @ beta4, X @ fit(np.arange(58)))
    m = res.mean(1)
    store[n] = res
    vd, vv, ic = est(res)
    vdf = (m**2).sum() / (58 - p) - vv / 4
    o.add(b + "v_die", vd)
    o.add(b + "v_dev", vv)
    o.add(b + "icc", ic)
    o.add(b + "sd_die", math.sqrt(max(0, vd)))
    o.add(b + "v_die_df", vdf)
    o.add(b + "red", 1 - vd / v0)
    o.add(b + "red_df", 1 - vdf / v0)
    a = {"none": "raw", "quad": "det"}.get(n)
    if a:
        for q, x in (("v_die", vd), ("v_dev", vv), ("icc", ic)):
            assert close(x, arc[f"si_{a}.{q}"], 1e-8), (n, q)
    if n == "quad":
        reps = []
        for i in range(58):
            tr = np.arange(58) != i
            reps.append(est(Y[tr] - (X[tr] @ fit(tr))[:, None])[2])
        lo, hi = jack_ends(ic, reps, "atanh")
        assert close(lo, arc["si_det.icc_lo"], 1e-7, 1e-8) and close(hi, arc["si_det.icc_hi"], 1e-7, 1e-8)
        print("icc quad with interval", ic, lo, hi)
    for q, lab in (("r2_die", np.arange(58)), ("r2_block", blk)):
        A = B = 0.0
        for g in np.unique(lab):
            tr = lab != g
            A += ((MEAN[~tr] - X[~tr] @ fit(tr)) ** 2).sum()
            B += ((MEAN[~tr] - MEAN[tr].mean()) ** 2).sum()
        o.add(b + q, 1 - A / B if n != "none" else 0.0)
    z = m if n != "none" else MEAN - MEAN.mean()
    I = 58 / W * (z @ WM @ z) / (z @ z)
    M = np.eye(58) - X @ np.linalg.solve(X.T @ X, X.T)
    A = M @ WM @ M
    c = 58 / W
    q = 58 - p
    e1 = c * np.trace(A) / q
    e2 = c * c * (np.trace(A) ** 2 + 2 * (A * A).sum()) / (q * (q + 2))
    sd = math.sqrt(e2 - e1**2)
    if n in EX:
        assert abs(e1 - EX[n][0]) < 6e-5 and abs(sd - EX[n][1]) < 6e-5, (n, e1, sd)
    o.add(b + "moran", I)
    o.add(b + "moran_e", e1)
    o.add(b + "moran_sd", sd)
    g = np.random.default_rng([90210, 8, im])
    if n == "none":
        zz = np.array([g.permutation(z) for _ in range(NS_)])
        hit = c * ((zz @ WM) * zz).sum(1) / (z @ z) >= I
        h = int(hit.sum())
        pp = h / NS_
        o.add(b + "moran_p", (1 + h) / (1 + NS_), math.sqrt(pp * (1 - pp) / NS_))
    else:
        E = np.linalg.eigvalsh(A - I / c * M)
        pv = imhof(E)
        o.add(b + "moran_p", pv)
        s = g.standard_normal((NS_, 58)) @ M
        ps = (c * ((s @ WM) * s).sum(1) / (s * s).sum(1) >= I).mean()
        print("Moran", n, "Imhof", pv, "simulated", ps)
        assert abs(ps - pv) <= 4 * math.sqrt(max(pv * (1 - pv), 1 / NS_) / NS_)


def sv(m, s2):
    h = 0.5 * ((m[:, iu] - m[:, ju]) ** 2 + s2[..., iu] + s2[..., ju])
    return np.column_stack([h[:, c].mean(1) for c in CL])


for it, t in enumerate(("raw", "quad")):
    R = store["none" if t == "raw" else "quad"]
    m = R.mean(1)
    s2 = R.var(1)
    H = np.array([0.5 * np.subtract.outer(R[i], R[j]).ravel() ** 2 for i, j in zip(iu, ju)]).mean(1)
    ob = np.array([H[c].mean() for c in CL])
    assert np.allclose(ob, sv(m[None], s2)[0], rtol=1e-10)
    g = np.random.default_rng([90210, 8, 20 + it])
    S = []
    for _ in range(NS_ // 500):
        if t == "raw":
            P = np.array([g.permutation(58) for _ in range(500)])
            S.append(sv(m[P], s2[P]))
        else:
            X = np.column_stack(DES["quad"])
            q = g.standard_normal((500, 58)) @ (np.eye(58) - X @ np.linalg.solve(X.T @ X, X.T))
            q *= np.sqrt((m @ m) / (q * q).sum(1))[:, None]
            S.append(sv(q, s2))
    S = np.concatenate(S)
    assert len(S) == NS_
    o.add(f"R8.sv_{t}_same", est(R)[1])
    for k in range(8):
        b = f"R8.sv_{t}_{k + 1}"
        o.add(b, ob[k])
        o.add(b + "_lo", *ends(S[:, k], 0.025))
        o.add(b + "_hi", *ends(S[:, k], 0.975))
for k, n in enumerate(npair, 1):
    o.add(f"R8.svn_{k}", n)
o.write("R8")
