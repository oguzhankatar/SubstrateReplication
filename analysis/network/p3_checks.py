from network import *
from input_reference import input_abs
from scipy.stats import rankdata, t as tq

nr = int(sys.argv[1])
dev = "dev" in sys.argv
tag = "_dev" * dev
d, X = primary(*data(dev))
g, fi = d.date.to_numpy(), d.film.to_numpy()
n = len(d)
films = np.unique(fi)
fday = pd.Series(g).groupby(fi).first()[films].to_numpy()
days = np.unique(g)
Z = [dict(np.load(OUT + f"attributions_{r}{tag}.npz")) for r in range(nr)]
[z.update(input=input_abs(X, z["fold"])) for z in Z]
pairs = [(a, a + 1) for a in range(0, nr, 2)]
rows = []
filmmean = lambda v: pd.Series(v).groupby(fi).mean()[films].to_numpy()


def ival(v):
    v = np.asarray(v, float)
    a = np.nanmean(v, 0)
    J = np.stack([np.nanmean(v[fday != q], 0) for q in days])
    m = len(days)
    se = np.sqrt((m - 1) / m * ((J - J.mean(0)) ** 2).sum(0))
    h = tq.ppf(0.975, m - 1) * se
    return a, a - h, a + h


def spear(a, b):
    a, b = (np.apply_along_axis(rankdata, 1, v.reshape(n, -1)) for v in (a, b))
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return filmmean((a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1) + 1e-12))


def persec(A, m):
    return (A / SEC)[..., 2:] if m == "hrc" else (A / SEC)[..., 1:]


def add(check, method, what, v):
    a, lo, hi = ival(v)
    rows.append((check, method, what, a, lo, hi))


W = np.stack([X[:, :, a:b].mean(2) for a, b in WIN], 2).astype("f8")
C = np.corrcoef(W[:, :, 1:].reshape(n, -1).T)
hit = {m: [] for m in ("eg", "occ", "hrc")}
for c in range(4):
    for w in range(1, NW):
        f = OUT + f"target_{NW * c + w}{tag}.npz"
        if not os.path.exists(f):
            print("missing", f)
            continue
        z = np.load(f)
        yc = day_centre(z["y"][:, None], g)[:, 0]
        r2 = 1 - ((yc - z["pred"][:, 0]) ** 2).sum() / (yc**2).sum()
        for m in hit:
            A = np.abs(z[m]).mean(0)
            q = persec(A, m).ravel()
            top = int(q.argmax())
            t = 5 * c + w - 1
            if m == "hrc":
                if w >= 2:
                    hit[m].append((top == w - 2, top == w - 2, np.nan, r2))
            else:
                hit[m].append((top == t, C[t, top] >= 0.8, A.sum(1).argmax() == c, r2))
chance = (C >= 0.8).mean(1).sum()
for m, v in hit.items():
    if v:
        v = np.array(v, float)
        print(
            "check 1",
            m,
            "targets",
            len(v),
            "exact",
            int(v[:, 0].sum()),
            "exact or r >= 0.8",
            int(v[:, 1].sum()),
            "right channel",
            v[:, 2].sum(),
            "random pick expected",
            round(chance if m != "hrc" else len(v) / 4, 1),
            "R2 of the targets",
            v[:, 3].min().round(2),
            "to",
            v[:, 3].max().round(2),
        )
for m in ("eg", "occ", "hrc"):
    tt, tr, ts, ti, ss = [], [], [], [], []
    for a, b in pairs:
        A = {k: [persec(Z[r][f"{m}_{k}"], m) for r in (a, b)] for k in ("trained", "random", "shuffled")}
        T = A["trained"]
        tt.append(spear(abs(T[0]), abs(T[1])))
        ss.append(spear(T[0], T[1]))
        tr.append(spear(abs(T[0]), abs(A["random"][0])))
        ts.append(spear(abs(T[0]), abs(A["shuffled"][0])))
        if m != "hrc":
            ti.append(spear(abs(T[0]), persec(Z[a]["input"], m)))
    tt, tr, ts, ss = (np.mean(v, 0) for v in (tt, tr, ts, ss))
    add(2, m, "trained with trained", tt)
    add(2, m, "trained with random", tr)
    add(2, m, "trained with shuffled", ts)
    add(2, m, "margin to random", tt - tr)
    add(2, m, "margin to shuffled", tt - ts)
    if m != "hrc":
        add(2, m, "trained with input", np.mean(ti, 0))
    add(3, m, "signed agreement", ss)


def nets(r):
    o = {}
    for q, v in torch.load(OUT + f"ag_{r}{tag}.pt", weights_only=False).items():
        net = CNN()
        net.load_state_dict(v[0][0])
        o[q] = Net(net, *v[0][1:])
    return o


def effect(N, fo, order, steps, whole):
    out = np.zeros(n)
    for k in range(5):
        te = np.flatnonzero(fo == k)
        mean = X[fo != k].mean(0)
        base = np.mean([N[k, s](X[te]) for s in range(3)], 0)
        Q = X[te].copy()
        i = np.arange(len(te))
        for j in range(steps):
            for u in np.unique(order[te, j]):
                h = i[order[te, j] == u]
                c, w = (slice(None), u) if whole else divmod(u, NW)
                a, b = WIN[w]
                Q[h[:, None], np.arange(4) if whole else np.array([c]), a:b] = (
                    mean[None, c, a:b] if whole else mean[None, [c], a:b]
                )
            out[te] += np.abs(np.mean([N[k, s](Q) for s in range(3)], 0) - base) / steps
    return out


acc = {}
for p, (a, b) in enumerate(pairs):
    N = nets(b)
    fo = Z[b]["fold"]
    rng = np.random.default_rng(7000 + p)
    sd = X.std((0, 2))[None, :, None]
    amp = np.stack([np.abs(X / sd)[..., i:j].sum(-1) for i, j in WIN], -1)
    for m in ("eg", "occ", "hrc"):
        wh = m == "hrc"
        st = 2 if wh else 6
        off = 2 if wh else 0
        O_ = dict(
            marked=np.abs(Z[a][f"{m}_trained"]),
            amplitude=amp.sum(1) if wh else amp,
            random=rng.random((n, NW) if wh else (n, 4, NW)),
        )
        for w, v in O_.items():
            v = v[:, 2:] if wh else v.reshape(n, -1)
            acc.setdefault((m, w), []).append(filmmean(effect(N, fo, np.argsort(-v, 1) + off, st, wh)))
for m in ("eg", "occ", "hrc"):
    M_ = {w: np.mean(acc[m, w], 0) for w in ("marked", "amplitude", "random")}
    for w, v in M_.items():
        add(4, m, w, v)
    add(4, m, "marked minus random", M_["marked"] - M_["random"])
    add(4, m, "marked minus amplitude", M_["marked"] - M_["amplitude"])
for k in ("trained", "random", "shuffled"):
    A = np.mean([np.abs(z[f"eg_{k}"]).sum(1) for z in Z], 0)
    F = np.stack([filmmean(A[:, w]) for w in range(NW)], 1)
    a = F.mean(0)
    J = np.stack([F[fday != q].mean(0) for q in days])
    s = J[:, 0] / J.sum(1)
    m = len(days)
    h = tq.ppf(0.975, m - 1) * np.sqrt((m - 1) / m * ((s - s.mean()) ** 2).sum())
    rows.append((5, "eg", f"share of window 1, {k}", a[0] / a.sum(), a[0] / a.sum() - h, a[0] / a.sum() + h))
o = pd.DataFrame(rows, columns="check method what value lo hi".split())
o.to_csv(OUT + f"checks{tag}.csv", index=False, float_format="%.6f")
print(o.round(4).to_string())
