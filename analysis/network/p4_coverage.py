import time
from itertools import combinations
from network import *
from input_reference import input_abs
from scipy.stats import t as tq

dev = "dev" in sys.argv
r0, r1, D = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
d, X = primary(*data(dev))
g, fi = d.date.to_numpy(), d.film.to_numpy()
P4, P6 = list(combinations(range(4), 2)), list(combinations(range(1, NW), 2))
size = pd.Series(fi).value_counts()
ok = np.sort(size.index[size >= 25].to_numpy())
fd = pd.Series(g).groupby(fi).first()
days = np.unique(g)
M = np.full((len(ok), 32), -1)
for i, f in enumerate(ok):
    k = np.flatnonzero(fi == f)
    M[i, : len(k)] = k
oday = fd[ok].to_numpy()
print(
    "films with at least 25 cells", len(ok), "of", len(size), "per day", {int(q): int((oday == q).sum()) for q in days}
)


def pick(F, m, rng):
    o = []
    for j in range(F.shape[1]):
        c = M[F[:, j]]
        key = rng.random(c.shape)
        key[c < 0] = 2
        o.append(np.take_along_axis(c, np.argpartition(key, m[j] - 1, 1)[:, : m[j]], 1))
    return np.concatenate(o, 1)


def quantity(A):
    A = np.abs(A.reshape(len(A), -1, NW))
    w = A.sum(1) / SEC
    out = [w[:, a] - w[:, b] for a, b in P6]
    if A.shape[1] == 4:
        c = A.sum(2)
        out = [c[:, a] - c[:, b] for a, b in P4] + out
    return np.stack(out, 1)


V = {}
for r in range(r0, r1 + 1):
    z = np.load(OUT + f'attributions_{r}{"_dev" * dev}.npz')
    assert (z["row"] == d.row.to_numpy()).all()
    for n in (
        "eg_trained",
        "eg_random",
        "eg_shuffled",
        "occ_trained",
        "occ_random",
        "occ_shuffled",
        "hrc_trained",
        "hrc_random",
        "hrc_shuffled",
    ):
        V[n, r] = quantity(z[n].astype("f8"))
    if r == r0:
        V["input", -1] = quantity(input_abs(X, z["fold"]))
FM = {q: np.stack([v[M[i][M[i] >= 0]].mean(0) for i in range(len(ok))]) for q, v in V.items()}
out = []
for left in [-1] + list(range(len(days))):
    t0 = time.time()
    use = np.flatnonzero(oday != days[left]) if left >= 0 else np.arange(len(ok))
    for si, k in enumerate((100, 4, 8, 16, 32, "day")):
        rng = np.random.default_rng(3000 + 100 * (left + 1) + si)
        if k == "day":
            qs = [q for q in days if (oday[use] == q).sum() >= 4]
            dd = rng.integers(0, len(qs), D)
            F = np.zeros((D, 4), int)
            for i, q in enumerate(qs):
                u = use[oday[use] == q]
                h = np.flatnonzero(dd == i)
                F[h] = u[np.argsort(rng.random((len(h), len(u))), 1)[:, :4]]
            m = [25] * 4
        else:
            F = use[rng.integers(0, len(use), (D, k))]
            m = [100 // k + (j < 100 % k) for j in range(k)]
        I = pick(F, m, rng)
        at = np.r_[0, np.cumsum(m)[:-1]]
        n = len(m)
        tc, tf = tq.ppf(0.975, 99), tq.ppf(0.975, n - 1)
        for (name, r), v in V.items():
            fm = FM[name, r]
            ref = fm[use].mean(0) if k != "day" else np.stack([fm[use[oday[use] != q]].mean(0) for q in qs])[dd]
            x = v[I]
            a = x.mean(1)
            sc = x.std(1, ddof=1) / 10
            y = np.add.reduceat(x, at, axis=1) / np.array(m)[None, :, None]
            b = y.mean(1)
            sf = y.std(1, ddof=1) / np.sqrt(n)
            cc, cf = (np.abs(a - ref) <= tc * sc).mean(0), (np.abs(b - ref) <= tf * sf).mean(0)
            ww = (tf * sf).mean(0) / (tc * sc).mean(0)
            nc = v.shape[1] - len(P6)
            for j in range(v.shape[1]):
                out.append(
                    (
                        left,
                        k,
                        name,
                        r,
                        "channels" if j < nc else "windows",
                        j if j < nc else j - nc,
                        cc[j],
                        cf[j],
                        ww[j],
                    )
                )
    print("left out", left, round(time.time() - t0), "s", flush=True)
o = pd.DataFrame(out, columns="left films quantity refit kind pair cells films_unit width".split())
o.to_csv(OUT + f'coverage_{r0}_{r1}{"_dev" * dev}.csv', index=False, float_format="%.6f")
print(
    o[o.left == -1].groupby(["kind", "quantity", "films"])[["cells", "films_unit", "width"]].mean().round(3).to_string()
)
